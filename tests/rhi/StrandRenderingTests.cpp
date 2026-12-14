#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "harness/Fixtures.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomRayTracingParameters.h"
#include "Runtime/Render/Core/NamedResourceParameters.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/StrandMeshRasterParameters.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Scene/GroomBuilder.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/USDGroomImporter.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string_view>

namespace metallic::tests {
namespace {
using namespace render;

bool rhiBenchmarksEnabled()
{
    const char* enabled = std::getenv("METALLIC_RUN_BENCHMARKS");
    return enabled != nullptr && std::string_view(enabled) == "1";
}
class NativeStrandTest final : public RHITest
{
public:
    NativeStrandTest()
    {
        name = "native_strand_visibility";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            SceneMaterialData hair;
            hair.textureParams[2] = float(MaterialProgramId::RTXCRChiang);
            hair.rtxcrHairBaseColor[3] = 1;
            auto generation = MaterialGeneration::create(std::span(&hair, 1), 1, log);
            require(generation && generation->supports(MaterialEvaluationTarget::StrandVisibility, log), log);
            require(!generation->supports(MaterialEvaluationTarget::VisibilityBuffer, log),
                    "Opaque VBuffer accepted Fiber");
            const auto fixture = std::filesystem::absolute(context.outputDirectory / "Layers.strands.json");
            nlohmann::json asset{{"version", 1},
                                 {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                                 {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                                 {"strands", nlohmann::json::array()}};
            for (int i = 0; i < 3; ++i) {
                asset["strands"].push_back({{"id", i == 2 ? 0x80000030u : uint32_t(10 + i * 10)},
                                            {"material", 0},
                                            {"opacity", 0.5},
                                            {"points",
                                             {{{"position", {-0.7, 0.0, i * 0.1}}, {"radius", 0.04}},
                                              {{"position", {0.7, 0.0, i * 0.1}}, {"radius", 0.04}}}}});
            }
            std::ofstream(fixture) << asset.dump(2);
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto& vp = sample.graph.findNode("Strands")->properties;
            vp["path"] = fixture.string();
            vp["capacity"] = 4;
            sample.graph.findNode("Fiber")->properties["shadows"] = false;
            sample.graph.markDirty();
            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)), "Initialize strand renderer");
            preview.setRawReadbackEnabled(true);
            constexpr uint32_t w = 129, h = 97;
            const size_t center = (size_t(h / 2) * w + w / 2) * 4;
            auto capture = [&](const char* output) {
                require(bool(preview.render(sample.graph, w, h, output)), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == w * h * 16,
                    std::string("Unexpected readback size for ") + output + ": " +
                    std::to_string(preview.readbackBytes().size()) + " bytes, " +
                    std::to_string(preview.width()) + "x" + std::to_string(preview.height()) +
                    ", format " + std::to_string(uint32_t(preview.readbackFormat())));
                return preview.readbackBytes();
            };
            auto floats = [&](const char* output) {
                auto data = capture(output);
                std::vector<float> result(data.size() / 4);
                std::memcpy(result.data(), data.data(), data.size());
                for (float v : result) {
                    require(std::isfinite(v), "Nonfinite strand output");
                }
                return result;
            };
            auto counts = capture("Strands.counts");
            std::array<uint32_t, 4> count;
            std::memcpy(count.data(), counts.data() + center * 4, 16);
            require(count[0] == 3 && count[1] == 0 && count[2] == 3, "Multi-layer visibility missing");
            auto image = floats("Fiber.color");
            require(std::abs(image[center + 3] - 0.875f) < 1e-5f, "Front-to-back coverage compositing failed");
            require(image == floats("Fiber.color"), "Static strand coverage is not deterministic");
            auto ids = capture("Fiber.identity");
            std::array<uint32_t, 4> identity;
            std::memcpy(identity.data(), ids.data() + center * 4, 16);
            require(identity[0] == 0x80000030u && identity[1] == 0,
                    "Nearest stable strand identity lost uint32 precision");
            auto staticMotion = floats("Fiber.motion");
            require(std::abs(staticMotion[center]) + std::abs(staticMotion[center + 1]) < 1e-4f,
                    "Static strand motion is nonzero: " + std::to_string(staticMotion[center]) + ", " +
                        std::to_string(staticMotion[center + 1]));
            const auto runtime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        "Set runtime property");
            };
            runtime("Strands", "phase", 0.7);
            auto motion = floats("Fiber.motion");
            require(motion[center] < -0.1f && std::abs(motion[center + 1]) < 1e-4f,
                    "Root-pinned deformation motion missing/wrong direction: " + std::to_string(motion[center]));
            float u = motion[center + 2], depth = motion[center + 3];
            float expected = -std::sin(0.7f) * 0.15f * u * float(h) * 0.5f / (depth * std::tan(45.0f * 0.00872664626f));
            require(std::abs(motion[center] - expected) < 1e-4f, "Material-coordinate reprojection failed");
            auto stopped = floats("Fiber.motion");
            require(std::abs(stopped[center]) < 1e-4f, "Stopped deformation retained motion");
            runtime("Strands", "phase", 0.0);
            runtime("Strands", "density", 0.0);
            auto empty = floats("Fiber.color");
            require(empty[center + 3] == 0, "LOD zero retained coverage");
            runtime("Strands", "density", 1.0);
            auto restored = floats("Fiber.color");
            require(restored == image, "LOD restored a different strand image");
            vp["capacity"] = 2;
            sample.graph.markDirty();
            counts = capture("Strands.counts");
            std::memcpy(count.data(), counts.data() + center * 4, 16);
            require(count[0] == 2 && count[1] == 1, "Overflow capacity/count contract failed");
            auto overflow = floats("Fiber.color");
            require(overflow[center] == 1 && overflow[center + 1] == 0 && overflow[center + 2] == 1,
                    "Overflow was silently discarded");
            runtime("Fiber", "overflowPolicy", "nearest");
            auto nearest = floats("Fiber.color");
            require(std::abs(nearest[center + 3] - 0.75f) < 1e-5f, "Nearest-K compositing failed");

            // A joint still contributes one layer, even when that strand is discarded by K.
            for (auto& strand : asset["strands"]) {
                strand["points"].insert(
                    strand["points"].begin() + 1,
                    nlohmann::json{{"position", {0.0, 0.0, strand["points"][0]["position"][2].get<double>()}},
                                   {"radius", 0.04}});
            }
            std::ofstream(fixture) << asset.dump(2);
            vp["capacity"] = 1;
            sample.graph.markDirty();
            counts = capture("Strands.counts");
            std::memcpy(count.data(), counts.data() + center * 4, 16);
            require(count[0] == 1 && count[1] == 2 && count[2] == 3, "Joint union depended on layer capacity");
            vp["capacity"] = 4;
            sample.graph.markDirty();
            require(std::abs(floats("Fiber.color")[center + 3] - 0.875f) < 1e-5f, "Joint doubled opacity");

            // The editor's shared RenderView must drive native strands and camera motion.
            RenderView view;
            require(view.setRenderResolution(w, h), "Set strand render resolution");
            ViewCamera camera;
            camera.eye = {0, 0, 2.4f};
            camera.center = {0, 0, 0};
            camera.fovDegrees = 45;
            require(view.setCamera(camera), "Set strand camera");
            preview.bindRenderView(&view);
            floats("Fiber.motion");
            floats("Fiber.motion");
            camera.eye[0] = camera.center[0] = 0.01f;
            require(view.setCamera(camera), "Move strand camera");
            auto cameraMotion = floats("Fiber.motion");
            const float cameraExpected =
                0.01f * float(h) * 0.5f / (cameraMotion[center + 3] * std::tan(45.0f * 0.00872664626f));
            require(std::abs(cameraMotion[center] - cameraExpected) < 1e-4f,
                    "Shared camera motion/reprojection failed");
            view.cameraCut();
            counts = capture("Strands.counts");
            std::memcpy(count.data(), counts.data() + center * 4, 16);
            require(count[3] == 0, "Camera cut retained stale history");
            camera.eye[0] = camera.center[0] = 0;
            camera.nearPlane = 2.35f;
            require(view.setCamera(camera), "Set near plane");
            counts = capture("Strands.counts");
            std::memcpy(count.data(), counts.data() + center * 4, 16);
            require(count[0] == 1, "Near-plane clipping failed");
            camera.nearPlane = 0.05f;
            camera.orthographic = true;
            require(view.setCamera(camera), "Set orthographic camera");
            require(std::abs(floats("Fiber.color")[center + 3] - 0.875f) < 1e-5f, "Orthographic coverage failed");
            preview.bindRenderView(nullptr);

            // A single thin strand should conserve coverage under subpixel translation.
            auto thin = asset;
            thin["strands"].erase(thin["strands"].begin() + 1, thin["strands"].end());
            for (auto& point : thin["strands"][0]["points"]) {
                point["radius"] = 0.003;
            }
            std::ofstream(fixture) << thin.dump(2);
            sample.graph.markDirty();
            camera.orthographic = false;
            camera.eye = {0, 0, 2.4f};
            camera.center = {0, 0, 0};
            view.setCamera(camera);
            preview.bindRenderView(&view);
            double referenceCoverage = 0;
            for (int step = 0; step < 5; ++step) {
                camera.eye[1] = camera.center[1] = float(step) * 0.005f;
                view.setCamera(camera);
                auto translated = floats("Fiber.color");
                double coverage = 0;
                for (size_t pixel = 0; pixel < translated.size(); pixel += 4) {
                    coverage += translated[pixel + 3];
                }
                if (step == 0) {
                    referenceCoverage = coverage;
                }
                require(referenceCoverage > 1 && std::abs(coverage - referenceCoverage) / referenceCoverage < 0.08,
                        "Subpixel silhouette lost coverage: " + std::to_string(coverage) + " / " +
                            std::to_string(referenceCoverage));
            }
            preview.bindRenderView(nullptr);
            std::ofstream(fixture) << asset.dump(2);
            sample.graph.markDirty();

            // Optional opaque inputs use scene-linear RGB and positive linear view Z.
            auto base = floats("Fiber.color");
            require(sample.graph.addNode("ClearColorPass", "Opaque", {{"color", {0.2, 0.4, 0.6, 1.0}}}) != nullptr,
                    "Add opaque background");
            require(sample.graph.addEdge("Opaque.color", "Fiber.opaqueColor") != nullptr, "Bind opaque color");
            auto composite = floats("Fiber.color");
            const float background[3] = {0.2f, 0.4f, 0.6f};
            // Alpha is unchanged; check the background contribution at a completely uncovered pixel.
            for (size_t c = 0; c < 3; ++c) {
                require(std::abs(composite[c] - background[c]) < 0.005f, "Opaque background composition failed");
            }
            for (size_t c = 0; c < 3; ++c) {
                require(std::abs(composite[center + c] - base[center + c] - (background[c] - 0.025f) * 0.125f) < 0.001f,
                        "Opaque background used incorrect transmittance");
            }
            require(sample.graph.addNode("ClearColorPass", "Depth", {{"color", {1.0, 0.0, 0.0, 1.0}}}) != nullptr,
                    "Add opaque depth");
            auto* depthEdge = sample.graph.addEdge("Depth.color", "Strands.opaqueDepth");
            require(depthEdge != nullptr, "Bind opaque depth");
            const auto depthEdgeId = depthEdge->id;
            require(floats("Fiber.color")[center + 3] == 0, "Opaque surface did not occlude strands");
            sample.graph.removeEdge(depthEdgeId);
            sample.graph.removeNode(sample.graph.findNode("Opaque")->id);
            sample.graph.removeNode(sample.graph.findNode("Depth")->id);

            // Transmissive self shadow: blocker is outside the camera ray, on the key-light ray.
            auto shadowAsset = asset;
            shadowAsset["strands"].erase(shadowAsset["strands"].begin() + 2);
            for (auto& point : shadowAsset["strands"][1]["points"]) {
                point["position"][1] = 0.1;
                point["position"][2] = 0.2;
            }
            std::ofstream(fixture) << shadowAsset.dump(2);
            sample.graph.markDirty();
            runtime("Fiber", "shadows", false);
            auto lit = floats("Fiber.color");
            runtime("Fiber", "shadows", true);
            auto shadowed = floats("Fiber.color");
            float shadowDifference = 0;
            for (size_t c = 0; c < 3; ++c) {
                require(shadowed[center + c] <= lit[center + c] + 1e-6f, "Shadow added energy");
                shadowDifference += lit[center + c] - shadowed[center + c];
            }
            require(shadowDifference > 1e-5f, "Native strand shadow did not attenuate key light");

            // Reload a private material instance through the same asset library/generation path.
            const auto materialRoot = std::filesystem::absolute(context.outputDirectory / "ReloadAssets");
            std::filesystem::create_directories(materialRoot / "Materials/Examples");
            std::filesystem::copy_file(PROJECT_SOURCE_DIR "/Asset/Materials/RTXCRChiang.materialdef",
                                       materialRoot / "Materials/RTXCRChiang.materialdef",
                                       std::filesystem::copy_options::overwrite_existing);
            nlohmann::json materialInstance;
            std::ifstream(PROJECT_SOURCE_DIR "/Asset/Materials/Examples/ChestnutFiber.material") >> materialInstance;
            const auto instancePath = materialRoot / "Materials/Examples/ChestnutFiber.material";
            std::ofstream(instancePath) << materialInstance.dump(2);
            shadowAsset["materialRoot"] = materialRoot.string();
            std::ofstream(fixture) << shadowAsset.dump(2);
            sample.graph.markDirty();
            auto beforeReload = floats("Fiber.color");
            materialInstance["parameters"]["melanin"] = 0.05;
            std::ofstream(instancePath) << materialInstance.dump(2);
            sample.graph.markDirty();
            auto afterReload = floats("Fiber.color");
            float reloadDifference = 0;
            for (size_t c = 0; c < 3; ++c) {
                reloadDifference += std::abs(afterReload[center + c] - beforeReload[center + c]);
            }
            require(reloadDifference > 1e-5f && afterReload[center + 3] == beforeReload[center + 3],
                    "Fiber material reload failed or altered geometric coverage");

            // Tile sort cap (> 2048 segments in one tile): must flag overflow explicitly without
            // corrupting joint union on the canonically sorted prefix.
            {
                nlohmann::json denseAsset{{"version", 1},
                                          {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                                          {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                                          {"strands", nlohmann::json::array()}};
                for (uint32_t s = 0; s < 1025u; ++s) {
                    const double z = s == 0u ? 0.0 : -0.1;
                    denseAsset["strands"].push_back(
                        {{"id", 1000u + s},
                         {"material", 0},
                         {"opacity", 0.5},
                         {"points",
                          {{{"position", {-0.7, 0.0, z}}, {"radius", 0.04}},
                           {{"position", {0.0, 0.0, z}}, {"radius", 0.04}},
                           {{"position", {0.7, 0.0, z}}, {"radius", 0.04}}}}});
                }
                std::ofstream(fixture) << denseAsset.dump();
                sample.graph.findNode("Strands")->properties["path"] = fixture.string();
                sample.graph.findNode("Strands")->properties["capacity"] = 1;
                sample.graph.markDirty();
                runtime("Fiber", "shadows", false);
                runtime("Fiber", "overflowPolicy", "diagnostic");
                auto denseCounts = capture("Strands.counts");
                std::array<uint32_t, 4> denseCount{};
                std::memcpy(denseCount.data(), denseCounts.data() + center * 4, 16);
                require(denseCount[1] >= 2u,
                        "Tile sort truncation (> 2048 segs) did not report overflow: " + std::to_string(denseCount[1]));
                auto denseDiag = floats("Fiber.color");
                require(denseDiag[center] == 1.0f && denseDiag[center + 1] == 0.0f && denseDiag[center + 2] == 1.0f,
                        "Tile sort truncation was not diagnosed as magenta");
                runtime("Fiber", "overflowPolicy", "nearest");
                auto denseNearest = floats("Fiber.color");
                require(std::abs(denseNearest[center + 3] - 0.5f) < 1e-4f,
                        "Tile sort truncation corrupted joint union coverage: " + std::to_string(denseNearest[center + 3]));
                // Binding an opaque occluder in front of all 2050 segments must cull them in Hi-Z
                // BEFORE tile binning, eliminating tile sort overflow completely (counts.y == 0).
                auto* hizDepthNode = sample.graph.addNode("ClearColorPass", "HiZDepth", {{"color", {1.0, 0.0, 0.0, 1.0}}});
                require(hizDepthNode != nullptr, "Add Hi-Z opaque depth occluder");
                auto* hizEdge = sample.graph.addEdge("HiZDepth.color", "Strands.opaqueDepth");
                require(hizEdge != nullptr, "Bind Hi-Z opaque depth");
                const auto hizEdgeId = hizEdge->id;
                sample.graph.markDirty();
                auto hizCounts = capture("Strands.counts");
                std::array<uint32_t, 4> hizCount{};
                std::memcpy(hizCount.data(), hizCounts.data() + center * 4, 16);
                require(hizCount[0] == 0u && hizCount[1] == 0u && hizCount[2] == 0u,
                        "Hi-Z culling failed to cull occluded strands before tile binning: counts=" +
                            std::to_string(hizCount[0]) + "," + std::to_string(hizCount[1]) + "," +
                            std::to_string(hizCount[2]));
                sample.graph.removeEdge(hizEdgeId);
                sample.graph.removeNode(sample.graph.findNode("HiZDepth")->id);
                runtime("Fiber", "overflowPolicy", "diagnostic");
            }

            // Hair -> Opaque cast shadow must be neutral under neutral ambient (no hardcoded bisque tint).
            {
                nlohmann::json castAsset{
                    {"version", 1},
                    {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                    {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                    {"strands", nlohmann::json::array()}};
                // Cover the center receiver's light ray for both the tangent and front-lit directions.
                for (int row = 0; row < 33; ++row) {
                    const double z = 1.36 + 0.005 * row;
                    castAsset["strands"].push_back(
                        {{"id", 5000u + uint32_t(row)},
                         {"material", 0},
                         {"opacity", 1.0},
                         {"points",
                          {{{"position", {-0.08, 0.18, z}}, {"radius", 0.02}},
                           {{"position", {-0.04, 0.18, z}}, {"radius", 0.02}},
                           {{"position", {0.0, 0.18, z}}, {"radius", 0.02}},
                           {{"position", {0.04, 0.18, z}}, {"radius", 0.02}},
                           {{"position", {0.08, 0.18, z}}, {"radius", 0.02}}}}});
                }
                std::ofstream(fixture) << castAsset.dump();
                auto* opaqueNode = sample.graph.addNode("ClearColorPass", "CastOpaque", {{"color", {1.0, 1.0, 1.0, 1.0}}});
                auto* depthNode = sample.graph.addNode("ClearColorPass", "CastDepth", {{"color", {1.0, 0.0, 0.0, 1.0}}});
                require(opaqueNode != nullptr && depthNode != nullptr, "Add cast shadow opaque fixtures");
                auto* eColor = sample.graph.addEdge("CastOpaque.color", "Fiber.opaqueColor");
                auto* eVisDepth = sample.graph.addEdge("CastDepth.color", "Strands.opaqueDepth");
                auto* eLitDepth = sample.graph.addEdge("CastDepth.color", "Fiber.opaqueDepth");
                require(eColor != nullptr && eVisDepth != nullptr && eLitDepth != nullptr, "Bind cast shadow edges");
                const auto eColorId = eColor->id, eVisDepthId = eVisDepth->id, eLitDepthId = eLitDepth->id;
                auto& svp = sample.graph.findNode("Strands")->properties;
                auto& flp = sample.graph.findNode("Fiber")->properties;
                svp["path"] = fixture.string();
                svp["capacity"] = 4;
                svp["lightDirection"] = {0.0, 1.0, 0.0};
                flp["lightDirection"] = {0.0, 1.0, 0.0};
                flp["ambientTop"] = {1.0, 1.0, 1.0};
                sample.graph.markDirty();
                runtime("Fiber", "shadows", true);
                runtime("Fiber", "shadowMode", "deepOpacityMap");
                runtime("Fiber", "hairOnOpaqueShadow", 1.0);
                runtime("Fiber", "hairOnOpaqueShadowFloor", 0.36);
                const auto tangentImg = floats("Fiber.color");
                require(tangentImg[center + 3] == 0.0f && std::abs(tangentImg[center] - 1.0f) < 1e-4f,
                        "A tangent DOM light shadowed the camera-facing opaque plane");
                runtime("Strands", "lightDirection", {0.0, 1.0, 0.5});
                runtime("Fiber", "lightDirection", {0.0, 1.0, 0.5});
                auto castImg = floats("Fiber.color");
                const float r = castImg[center + 0], g = castImg[center + 1], b = castImg[center + 2], a = castImg[center + 3];
                require(a == 0.0f && r < 0.95f && r >= 0.34f,
                        "Hair->Opaque DOM cast shadow did not attenuate background: rgba=" + std::to_string(r) + "," +
                            std::to_string(g) + "," + std::to_string(b) + "," + std::to_string(a));
                require(std::abs(r - g) < 1e-4f && std::abs(g - b) < 1e-4f,
                        "Hair->Opaque cast shadow retained non-neutral hardcoded tint: rgb=" + std::to_string(r) + "," +
                            std::to_string(g) + "," + std::to_string(b));
                sample.graph.removeEdge(eColorId);
                sample.graph.removeEdge(eVisDepthId);
                sample.graph.removeEdge(eLitDepthId);
                sample.graph.removeNode(sample.graph.findNode("CastOpaque")->id);
                sample.graph.removeNode(sample.graph.findNode("CastDepth")->id);
                sample.graph.findNode("Strands")->properties.erase("lightDirection");
                sample.graph.findNode("Fiber")->properties.erase("lightDirection");
                runtime("Fiber", "hairOnOpaqueShadow", 0.0);
                runtime("Fiber", "shadowMode", "auto");
            }

            // Off-origin groom with useSceneLights must align Visibility DOM and Lighting dominant light
            // around the true groom AABB center rather than a hardcoded origin offset.
            {
                nlohmann::json offOriginAsset{
                    {"version", 1},
                    {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                    {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                    {"strands",
                     {{{"id", 6000u},
                       {"material", 0},
                       {"opacity", 1.0},
                       {"points",
                        {{{"position", {11.8, 0.0, 0.0}}, {"radius", 0.04}},
                         {{"position", {12.2, 0.0, 0.0}}, {"radius", 0.04}}}}}}}};
                for (int row = 0; row < 17; ++row) {
                    const double z = -0.04 + 0.005 * row;
                    offOriginAsset["strands"].push_back(
                        {{"id", 6001u + uint32_t(row)},
                         {"material", 0},
                         {"opacity", 1.0},
                         {"points",
                          {{{"position", {11.92, 0.22, z}}, {"radius", 0.02}},
                           {{"position", {11.96, 0.22, z}}, {"radius", 0.02}},
                           {{"position", {12.00, 0.22, z}}, {"radius", 0.02}},
                           {{"position", {12.04, 0.22, z}}, {"radius", 0.02}},
                           {{"position", {12.08, 0.22, z}}, {"radius", 0.02}}}}});
                }
                std::ofstream(fixture) << offOriginAsset.dump();
                scene::LightingSettings lighting{};
                scene::PunctualLight originLight{};
                originLight.name = "OriginLight";
                originLight.properties.type = "point";
                originLight.position = {0.0f, 0.24f, 0.5f};
                originLight.properties.color = {1.0f, 0.0f, 0.0f};
                originLight.properties.intensity = 25.0;
                originLight.properties.range = 40.0;
                originLight.enabled = true;
                scene::PunctualLight localLight{};
                localLight.name = "LocalLight";
                localLight.properties.type = "point";
                localLight.position = {12.0f, 0.65f, 0.0f};
                localLight.properties.color = {0.0f, 1.0f, 0.0f};
                localLight.properties.intensity = 25.0;
                localLight.properties.range = 40.0;
                localLight.enabled = true;
                lighting.lights = {originLight, localLight};
                require(preview.setLighting(lighting), "Set off-origin scene lights");

                RenderView offOriginView;
                require(offOriginView.setRenderResolution(w, h), "Set off-origin resolution");
                ViewCamera offCam;
                offCam.eye = {12.0f, 0.0f, 2.4f};
                offCam.center = {12.0f, 0.0f, 0.0f};
                offCam.fovDegrees = 45.0f;
                require(offOriginView.setCamera(offCam), "Set off-origin camera");
                preview.bindRenderView(&offOriginView);

                auto& svp = sample.graph.findNode("Strands")->properties;
                auto& flp = sample.graph.findNode("Fiber")->properties;
                svp["path"] = fixture.string();
                svp["capacity"] = 4;
                flp["ambientIntensity"] = 0.0;
                sample.graph.markDirty();
                runtime("Strands", "useSceneLights", true);
                runtime("Fiber", "useSceneLights", true);
                runtime("Fiber", "shadowMode", "deepOpacityMap");
                runtime("Fiber", "lightIntensity", 0.0);
                runtime("Fiber", "multiScatter", 0.0);
                runtime("Fiber", "shadowDensity", 3.0);
                runtime("Fiber", "shadows", false);
                auto unshadowedLocal = floats("Fiber.color");
                runtime("Fiber", "shadows", true);
                auto shadowedLocal = floats("Fiber.color");
                require(unshadowedLocal[center + 1] > 1e-4f,
                        "Off-origin local scene light did not illuminate strand: G=" +
                            std::to_string(unshadowedLocal[center + 1]));
                require(shadowedLocal[center + 1] < unshadowedLocal[center + 1] * 0.85f,
                        "Off-origin DOM/Lighting dominant light mismatch: unshadowedG=" +
                            std::to_string(unshadowedLocal[center + 1]) +
                            " shadowedG=" + std::to_string(shadowedLocal[center + 1]));

                preview.bindRenderView(nullptr);
                preview.setLighting(scene::LightingSettings{});
                runtime("Strands", "useSceneLights", false);
                runtime("Fiber", "useSceneLights", false);
                runtime("Fiber", "shadowMode", "auto");
                runtime("Fiber", "lightIntensity", 3.0);
                runtime("Fiber", "multiScatter", 0.55);
                runtime("Fiber", "shadowDensity", 1.25);
                flp.erase("ambientIntensity");
            }

            // addNode may relocate node storage: reacquire properties after graph edits.
            sample.graph.findNode("Strands")->properties["path"] =
                PROJECT_SOURCE_DIR "/Asset/Strands/NativeGroom.strands.json";
            sample.graph.findNode("Strands")->properties["capacity"] = 8;
            sample.graph.findNode("Fiber")->properties["shadows"] = true;
            sample.graph.markDirty();
            runtime("Fiber", "bcsdfMode", "chiang");
            require(bool(preview.render(sample.graph, 512, 512, "FinalBlit.color")), preview.lastLog());
            const auto chiangPixels = preview.pixels();
            require(saveRgba8Png(context.outputDirectory / "NativeGroom_Chiang.png",
                                 reinterpret_cast<const uint8_t*>(chiangPixels.data()), 512, 512, log),
                    log);
            runtime("Fiber", "bcsdfMode", "farField");
            require(bool(preview.render(sample.graph, 512, 512, "FinalBlit.color")), preview.lastLog());
            const auto farFieldPixels = preview.pixels();
            require(saveRgba8Png(context.outputDirectory / "NativeGroom_FarField.png",
                                 reinterpret_cast<const uint8_t*>(farFieldPixels.data()), 512, 512, log),
                    log);
            runtime("Fiber", "bcsdfMode", "adaptive");
            require(bool(preview.render(sample.graph, 512, 512, "FinalBlit.color")), preview.lastLog());
            const auto adaptivePixels = preview.pixels();
            require(saveRgba8Png(context.outputDirectory / "NativeGroom.png",
                                 reinterpret_cast<const uint8_t*>(adaptivePixels.data()), 512, 512, log),
                    log);
            require(bool(preview.render(sample.graph, 512, 512, "Strands.counts")), preview.lastLog());
            const auto& groomCounts = preview.readbackBytes();
            uint32_t maximumLayers = 0, maximumCandidates = 0, coveredPixels = 0, overflowPixels = 0;
            double adaptiveAbsSum = 0.0, adaptiveSqSum = 0.0, farFieldAbsSum = 0.0, farFieldSqSum = 0.0;
            double chiangLumSum = 0.0, adaptiveLumSum = 0.0, farFieldLumSum = 0.0;
            const auto* cBytes = reinterpret_cast<const uint8_t*>(chiangPixels.data());
            const auto* aBytes = reinterpret_cast<const uint8_t*>(adaptivePixels.data());
            const auto* fBytes = reinterpret_cast<const uint8_t*>(farFieldPixels.data());
            for (size_t px = 0; px < 512u * 512u; ++px) {
                std::array<uint32_t, 4> pixel;
                std::memcpy(pixel.data(), groomCounts.data() + px * 16, 16);
                overflowPixels += pixel[1] != 0;
                maximumLayers = std::max(maximumLayers, pixel[0]);
                maximumCandidates = std::max(maximumCandidates, pixel[2]);
                if (pixel[0] != 0) {
                    ++coveredPixels;
                    const size_t bOff = px * 4;
                    double cLum = 0.0, aLum = 0.0, fLum = 0.0;
                    static constexpr double kLumW[3]{0.2126, 0.7152, 0.0722};
                    for (int ch = 0; ch < 3; ++ch) {
                        const double cv = cBytes[bOff + ch] / 255.0;
                        const double av = aBytes[bOff + ch] / 255.0;
                        const double fv = fBytes[bOff + ch] / 255.0;
                        const double da = av - cv;
                        const double df = fv - cv;
                        adaptiveAbsSum += std::abs(da);
                        adaptiveSqSum += da * da;
                        farFieldAbsSum += std::abs(df);
                        farFieldSqSum += df * df;
                        cLum += cv * kLumW[ch];
                        aLum += av * kLumW[ch];
                        fLum += fv * kLumW[ch];
                    }
                    chiangLumSum += cLum;
                    adaptiveLumSum += aLum;
                    farFieldLumSum += fLum;
                }
            }
            require(coveredPixels > 1000, "Default groom was not visible");
            const double normSamples = double(coveredPixels) * 3.0;
            const double adaptiveMae = adaptiveAbsSum / normSamples;
            const double adaptiveRmse = std::sqrt(adaptiveSqSum / normSamples);
            const double farFieldMae = farFieldAbsSum / normSamples;
            const double farFieldRmse = std::sqrt(farFieldSqSum / normSamples);
            const double adaptiveLumRatio = chiangLumSum > 0.0 ? adaptiveLumSum / chiangLumSum : 0.0;
            const double farFieldLumRatio = chiangLumSum > 0.0 ? farFieldLumSum / chiangLumSum : 0.0;
            require(adaptiveRmse < 0.08 && adaptiveLumRatio > 0.75 && adaptiveLumRatio < 1.25,
                    "Adaptive FarField BCSDF diverged from Chiang reference: rmse=" + std::to_string(adaptiveRmse) +
                        " lumRatio=" + std::to_string(adaptiveLumRatio));
            std::ofstream(context.outputDirectory / "NativeStrandMetrics.json") << nlohmann::json{
                {"width",512},{"height",512},{"capacity",8},{"maximumLayers",maximumLayers},
                {"maximumCandidates",maximumCandidates},{"coveredPixels",coveredPixels},
                {"overflowPixels",overflowPixels},{"shadowRgbDifference",shadowDifference},
                {"materialReloadRgbDifference",reloadDifference},{"subpixelCoverageRelativeTolerance",0.08},
                {"adaptiveVsChiangMae",adaptiveMae},{"adaptiveVsChiangRmse",adaptiveRmse},
                {"adaptiveVsChiangLumRatio",adaptiveLumRatio},
                {"farFieldVsChiangMae",farFieldMae},{"farFieldVsChiangRmse",farFieldRmse},
                {"farFieldVsChiangLumRatio",farFieldLumRatio}}.dump(2);
            require(overflowPixels == 0, "Default sample overflowed its declared capacity: " + std::to_string(maximumCandidates));
            return RHITestResult::pass(
                "Native curves: layers, joints, IDs, deformation/camera motion, cuts, near clip, orthographic view, "
                "subpixel coverage, LOD, overflow, opaque composition, shadows and material reload; Fiber groom "
                "captured");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(NativeStrandTest);

class GroomCountersObserver final : public render::IRenderDebugObserver
{
public:
    explicit GroomCountersObserver(uint32_t width, uint32_t height)
        : tileTotal_(((width + kStrandTileSize - 1u) / kStrandTileSize) *
                     ((height + kStrandTileSize - 1u) / kStrandTileSize))
    {
    }
    bool requiresResourceReadback() const override { return true; }
    void compiled(debug::DebugValue) override {}
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override
    {
        device_ = &device;
        if (!readback_) {
            auto created = device.createBuffer(BufferDesc{
                .size = 80 + sizeof(StrandFrame),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            if (created && *created) {
                readback_ = std::move(*created);
            }
        }
        sawTileMeta_ = false;
        sawSortArgs_ = false;
        sawIndirectArgs_ = false;
        sawFrame_ = false;
        tileEntriesTotal = 0;
        activeSortTiles = 0;
        activeVisibilityTiles = 0;
        emptyVisibilityTiles = 0;
        activeLightingTiles = 0;
        shadowOnlyLightingTiles = 0;
        backgroundLightingTiles = 0;
        frame = {};
    }
    void boundary(render::CommandBuffer& cmd, std::string_view checkpoint, uint32_t, std::string_view,
                  std::span<const render::DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        if (!readback_ || checkpoint != "AfterPass") { return; }
        for (const auto& b : resources) {
            if (!sawTileMeta_ && b.buffer && b.id == "Strands.tileMeta") {
                const uint64_t off = uint64_t(tileTotal_) * 3ull * sizeof(uint32_t);
                if (b.buffer->desc().size >= off + sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({off, sizeof(uint32_t)});
                    auto dst = readback_->slice({0, sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawTileMeta_ = true;
                    }
                    const MemoryBarrierDesc post{
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                    (void)cmd.synchronize({.memory = {&post, 1}});
                }
            }
            if (!sawSortArgs_ && b.buffer && b.id == "Strands.sortIndirectArgs") {
                if (b.buffer->desc().size >= 9ull * sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({0, 9ull * sizeof(uint32_t)});
                    auto dst = readback_->slice({4, 9ull * sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawSortArgs_ = true;
                    }
                }
            }
            if (!sawFrame_ && b.buffer && b.id == "Strands.frame") {
                if (b.buffer->desc().size >= sizeof(StrandFrame)) {
                    auto src = b.buffer->slice({0, sizeof(StrandFrame)});
                    auto dst = readback_->slice({80, sizeof(StrandFrame)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawFrame_ = true;
                    }
                }
            }
            if (!sawIndirectArgs_ && b.buffer && b.id == "Fiber.lightingIndirectArgs") {
                if (b.buffer->desc().size >= 9ull * sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({0, 9ull * sizeof(uint32_t)});
                    auto dst = readback_->slice({40, 9ull * sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawIndirectArgs_ = true;
                    }
                }
            }
        }
    }
    void endExecution(bool) override {}
    void readCompletedCounters()
    {
        if (!readback_) { return; }
        void* mapped = readback_->map();
        if (!mapped) { return; }
        readback_->invalidate({0, 80 + sizeof(StrandFrame)});
        if (sawTileMeta_) {
            std::memcpy(&tileEntriesTotal, mapped, sizeof(uint32_t));
        }
        if (sawSortArgs_) {
            uint32_t visArgs[9]{};
            std::memcpy(visArgs, static_cast<const uint8_t*>(mapped) + 4, sizeof(visArgs));
            activeSortTiles = visArgs[0];
            activeVisibilityTiles = visArgs[3];
            emptyVisibilityTiles = visArgs[6];
        }
        if (sawIndirectArgs_) {
            uint32_t args[9]{};
            std::memcpy(args, static_cast<const uint8_t*>(mapped) + 40, sizeof(args));
            activeLightingTiles = args[0];
            shadowOnlyLightingTiles = args[3];
            backgroundLightingTiles = args[6];
        }
        if (sawFrame_) {
            std::memcpy(&frame, static_cast<const uint8_t*>(mapped) + 80, sizeof(StrandFrame));
        }
        readback_->unmap();
    }

    uint32_t tileEntriesTotal = 0;
    uint32_t activeSortTiles = 0;
    uint32_t activeVisibilityTiles = 0;
    uint32_t emptyVisibilityTiles = 0;
    uint32_t activeLightingTiles = 0;
    uint32_t shadowOnlyLightingTiles = 0;
    uint32_t backgroundLightingTiles = 0;
    StrandFrame frame{};

private:
    uint32_t tileTotal_ = 0;
    render::Device* device_ = nullptr;
    std::unique_ptr<render::Buffer> readback_;
    bool sawTileMeta_ = false;
    bool sawSortArgs_ = false;
    bool sawIndirectArgs_ = false;
    bool sawFrame_ = false;
};

class GroomRealtimeBenchmarkTest final : public RHITest
{
public:
    GroomRealtimeBenchmarkTest()
    {
        name = "groom_realtime_benchmark";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands", sample, log), log);
            sample.graph.findNode("Strands")->properties["rasterMode"] = "compute";
            sample.graph.markDirty();
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene: " + sample.desc.scenePath);

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            // Disable validation during GPU timing collection for accurate release timings.
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false)), "Initialize Groom benchmark preview");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920;
            constexpr uint32_t kHeight = 1080;
            constexpr uint32_t kWarmup = 8;
            constexpr uint32_t kSamples = 24;

            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        std::string("Set runtime property ") + node + "." + key);
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };
            auto meanOf = [](const std::vector<double>& values) -> double {
                if (values.empty()) { return 0.0; }
                return std::accumulate(values.begin(), values.end(), 0.0) / double(values.size());
            };

            // 1. Capture exact Hi-Z tile-entry counts & Indirect lighting tile split (single synchronized frames).
            GroomCountersObserver observer(kWidth, kHeight);
            preview.setDebugObserver(&observer);
            setRuntime("Strands", "enableHiZ", false);
            setRuntime("Fiber", "bcsdfMode", "adaptive");
            require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
            observer.readCompletedCounters();
            const uint32_t tileEntriesHiZOff = observer.tileEntriesTotal;
            const uint32_t activeSortTilesHiZOff = observer.activeSortTiles;
            const uint32_t activeVisTilesHiZOff = observer.activeVisibilityTiles;
            const uint32_t activeTilesHiZOff = observer.activeLightingTiles;

            setRuntime("Strands", "enableHiZ", true);
            require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
            observer.readCompletedCounters();
            const uint32_t tileEntriesHiZOn = observer.tileEntriesTotal;
            const uint32_t activeSortTilesHiZOn = observer.activeSortTiles;
            const uint32_t activeVisTilesHiZOn = observer.activeVisibilityTiles;
            const uint32_t emptyVisTilesHiZOn = observer.emptyVisibilityTiles;
            const uint32_t activeTiles = observer.activeLightingTiles;
            const uint32_t shadowOnlyTiles = observer.shadowOnlyLightingTiles;
            const uint32_t bgTiles = observer.backgroundLightingTiles;
            preview.setDebugObserver(nullptr);
            (void)preview.collectCompletedGpuExecutionStats();
            require(tileEntriesHiZOff > 0 && tileEntriesHiZOn > 0 && activeTiles > 0,
                    "Failed to read back Groom Hi-Z or Indirect tile counters");

            // 2. Capture 1080p visual A/B (chiang vs adaptive) and coverage stats.
            preview.setRawReadbackEnabled(true);
            setRuntime("Strands", "enableHiZ", true);
            setRuntime("Fiber", "bcsdfMode", "chiang");
            require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
            const auto chiangPixels = preview.pixels();
            require(saveRgba8Png(context.outputDirectory / "Groom1080p_Chiang.png",
                                 reinterpret_cast<const uint8_t*>(chiangPixels.data()), kWidth, kHeight, log),
                    log);
            setRuntime("Fiber", "bcsdfMode", "adaptive");
            require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
            const auto adaptivePixels = preview.pixels();
            require(saveRgba8Png(context.outputDirectory / "Groom1080p_Adaptive.png",
                                 reinterpret_cast<const uint8_t*>(adaptivePixels.data()), kWidth, kHeight, log),
                    log);
            require(bool(preview.render(sample.graph, kWidth, kHeight, "Strands.counts", true)), preview.lastLog());
            const auto& countsBytes = preview.readbackBytes();
            uint32_t coveredPixels = 0, overflowPixels = 0, maxLayers = 0, maxCandidates = 0;
            double absSum = 0.0, sqSum = 0.0, cLumSum = 0.0, aLumSum = 0.0;
            const auto* cBytes = reinterpret_cast<const uint8_t*>(chiangPixels.data());
            const auto* aBytes = reinterpret_cast<const uint8_t*>(adaptivePixels.data());
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                std::array<uint32_t, 4> c{};
                std::memcpy(c.data(), countsBytes.data() + px * 16, 16);
                overflowPixels += c[1] != 0;
                maxLayers = std::max(maxLayers, c[0]);
                maxCandidates = std::max(maxCandidates, c[2]);
                if (c[0] != 0) {
                    ++coveredPixels;
                    const size_t bOff = px * 4;
                    static constexpr double kW[3]{0.2126, 0.7152, 0.0722};
                    for (int ch = 0; ch < 3; ++ch) {
                        const double cv = cBytes[bOff + ch] / 255.0;
                        const double av = aBytes[bOff + ch] / 255.0;
                        const double d = av - cv;
                        absSum += std::abs(d);
                        sqSum += d * d;
                        cLumSum += cv * kW[ch];
                        aLumSum += av * kW[ch];
                    }
                }
            }
            preview.setRawReadbackEnabled(false);
            (void)preview.collectCompletedGpuExecutionStats();

            // 3. Timed GPU benchmark across 4 configurations (no readback, no debug observer).
            struct BenchConfig {
                const char* id;
                bool enableHiZ;
                const char* bcsdfMode;
            };
            constexpr BenchConfig kConfigs[]{
                {"hiz_off_chiang", false, "chiang"},
                {"hiz_on_chiang", true, "chiang"},
                {"hiz_on_adaptive", true, "adaptive"},
                {"hiz_on_farfield", true, "farField"},
            };

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"warmupFrames", kWarmup},
                {"sampleFrames", kSamples},
                {"tileEntriesHiZOff", tileEntriesHiZOff},
                {"tileEntriesHiZOn", tileEntriesHiZOn},
                {"hizTileEntryReductionPct",
                 tileEntriesHiZOff > 0 ? 100.0 * double(tileEntriesHiZOff - tileEntriesHiZOn) / double(tileEntriesHiZOff) : 0.0},
                {"binTileSize", kStrandTileSize},
                {"binTotalTiles",
                 ((kWidth + kStrandTileSize - 1u) / kStrandTileSize) *
                     ((kHeight + kStrandTileSize - 1u) / kStrandTileSize)},
                {"sortActiveTilesHiZOff", activeSortTilesHiZOff},
                {"sortActiveTilesHiZOn", activeSortTilesHiZOn},
                {"visibilityActiveTiles8x8HiZOff", activeVisTilesHiZOff},
                {"visibilityActiveTiles8x8HiZOn", activeVisTilesHiZOn},
                {"visibilityEmptyTiles8x8HiZOn", emptyVisTilesHiZOn},
                {"visibilityActiveTilePct",
                 (activeVisTilesHiZOn + emptyVisTilesHiZOn) > 0
                     ? 100.0 * double(activeVisTilesHiZOn) / double(activeVisTilesHiZOn + emptyVisTilesHiZOn)
                     : 0.0},
                {"lightingTotalTiles8x8", activeTiles + shadowOnlyTiles + bgTiles},
                {"lightingHairActiveTiles8x8HiZOff", activeTilesHiZOff},
                {"lightingHairActiveTiles8x8", activeTiles},
                {"lightingShadowOnlyTiles8x8", shadowOnlyTiles},
                {"lightingBackgroundTiles8x8", bgTiles},
                {"lightingHairActiveTilePct",
                 (activeTiles + shadowOnlyTiles + bgTiles) > 0
                     ? 100.0 * double(activeTiles) / double(activeTiles + shadowOnlyTiles + bgTiles)
                     : 0.0},
                {"lightingShadowOnlyTilePct",
                 (activeTiles + shadowOnlyTiles + bgTiles) > 0
                     ? 100.0 * double(shadowOnlyTiles) / double(activeTiles + shadowOnlyTiles + bgTiles)
                     : 0.0},
                {"coveredPixels", coveredPixels},
                {"coveredPixelPct", 100.0 * double(coveredPixels) / double(size_t(kWidth) * kHeight)},
                {"overflowPixels", overflowPixels},
                {"maxLayers", maxLayers},
                {"maxCandidates", maxCandidates},
                {"adaptiveVsChiang1080pMae", coveredPixels > 0 ? absSum / (double(coveredPixels) * 3.0) : 0.0},
                {"adaptiveVsChiang1080pRmse", coveredPixels > 0 ? std::sqrt(sqSum / (double(coveredPixels) * 3.0)) : 0.0},
                {"adaptiveVsChiang1080pLumRatio", cLumSum > 0.0 ? aLumSum / cLumSum : 0.0},
                {"configs", nlohmann::json::object()},
            };

            for (const auto& cfg : kConfigs) {
                setRuntime("Strands", "enableHiZ", cfg.enableHiZ);
                setRuntime("Fiber", "bcsdfMode", cfg.bcsdfMode);
                std::vector<double> totalGpu, strandsGpu, fiberGpu, vbufferGpu, deferredGpu;
                std::map<std::string, std::vector<double>> sectionGpu;
                for (uint32_t frame = 0; frame < kWarmup + kSamples; ++frame) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)),
                            preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    require(bool(preview.collectCompletedGpuExecutionStats().transform(
                                [&](auto value) { completed = std::move(value); })) &&
                                !completed.empty(),
                            "Missing GPU execution stats");
                    const auto& stats = completed.back();
                    require(stats.gpuTimingAvailable && !stats.profilingOverflow,
                            "GPU timing unavailable or overflowed");
                    if (frame >= kWarmup) {
                        totalGpu.push_back(stats.gpuMilliseconds);
                        for (const auto& node : stats.nodes) {
                            if (node.name == "Strands") { strandsGpu.push_back(node.gpuMilliseconds); }
                            else if (node.name == "Fiber") { fiberGpu.push_back(node.gpuMilliseconds); }
                            else if (node.name == "VBuffer") { vbufferGpu.push_back(node.gpuMilliseconds); }
                            else if (node.name == "Deferred") { deferredGpu.push_back(node.gpuMilliseconds); }
                            for (const auto& sec : node.sections) {
                                if (sec.gpuTimingAvailable && sec.name.starts_with("Strand")) {
                                    sectionGpu[sec.name].push_back(sec.gpuMilliseconds);
                                }
                            }
                        }
                    }
                }
                nlohmann::json sectionsJson = nlohmann::json::object();
                for (const auto& [secName, values] : sectionGpu) {
                    sectionsJson[secName] = {
                        {"medianMs", medianOf(values)},
                        {"meanMs", meanOf(values)},
                    };
                }
                report["configs"][cfg.id] = {
                    {"totalGpuMedianMs", medianOf(totalGpu)},
                    {"totalGpuMeanMs", meanOf(totalGpu)},
                    {"strandsGpuMedianMs", medianOf(strandsGpu)},
                    {"strandsGpuMeanMs", meanOf(strandsGpu)},
                    {"fiberGpuMedianMs", medianOf(fiberGpu)},
                    {"fiberGpuMeanMs", meanOf(fiberGpu)},
                    {"vbufferGpuMedianMs", medianOf(vbufferGpu)},
                    {"deferredGpuMedianMs", medianOf(deferredGpu)},
                    {"sections", std::move(sectionsJson)},
                };
            }

            std::ofstream(context.outputDirectory / "GroomRealtimeBenchmark.json") << report.dump(2);
            return RHITestResult::pass("Groom 15K-strand 1080p GPU benchmark recorded to GroomRealtimeBenchmark.json");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomRealtimeBenchmarkTest);

class GroomDistanceLodBenchmarkTest final : public RHITest
{
public:
    GroomDistanceLodBenchmarkTest()
    {
        name = "groom_distance_lod_benchmark";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands", sample, log), log);
            sample.graph.findNode("Strands")->properties["rasterMode"] = "compute";
            sample.graph.markDirty();
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene: " + sample.desc.scenePath);

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false)), "Initialize Groom LOD benchmark preview");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920;
            constexpr uint32_t kHeight = 1080;
            constexpr uint32_t kWarmup = 16;
            constexpr uint32_t kSamples = 32;

            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        std::string("Set runtime property ") + node + "." + key);
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            struct ViewPreset {
                const char* id;
                std::array<float, 3> eye;
                std::array<float, 3> center;
            };
            constexpr ViewPreset kViews[]{
                {"near_2_15m", {0.0f, 0.06f, 2.15f}, {0.0f, 0.02f, 0.0f}},
                {"mid_4_80m", {0.0f, 0.08f, 4.80f}, {0.0f, 0.02f, 0.0f}},
                {"far_10_50m", {0.0f, 0.12f, 10.50f}, {0.0f, 0.02f, 0.0f}},
            };
            auto makeCamera = [](const ViewPreset& vp) -> nlohmann::json {
                return {
                    {"eye", {vp.eye[0], vp.eye[1], vp.eye[2]}},
                    {"center", {vp.center[0], vp.center[1], vp.center[2]}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
            };

            setRuntime("Strands", "enableHiZ", true);
            setRuntime("Fiber", "bcsdfMode", "adaptive");

            struct ModeCapture {
                StrandFrame frame{};
                uint32_t tileEntries = 0;
                uint32_t visActive = 0;
                uint32_t lightHair = 0;
                uint32_t coveredPixels = 0;
                uint32_t maxCandidates = 0;
                double strandsGpuMedianMs = 0.0;
                double fiberGpuMedianMs = 0.0;
                double totalGpuMedianMs = 0.0;
                nlohmann::json sections = nlohmann::json::object();
                std::vector<uint32_t> pixels;
                std::vector<uint8_t> mask;
            };
            std::array<std::array<ModeCapture, 2>, 3> captures{};

            // Stage 1: Pure GPU timing loop (FinalBlit.color only, zero mid-loop recompiles/readbacks/PNGs)
            // so GPU boost clocks stay steady and VBuffer streaming settles before captures.
            for (size_t vIdx = 0; vIdx < 3; ++vIdx) {
                const auto cam = makeCamera(kViews[vIdx]);
                setRuntime("VBuffer", "camera", cam);
                setRuntime("Strands", "camera", cam);
                for (int lodIdx = 0; lodIdx < 2; ++lodIdx) {
                    setRuntime("Strands", "autoLod", lodIdx == 1);
                    std::vector<double> totalGpu, strandsGpu, fiberGpu;
                    std::map<std::string, std::vector<double>> sectionGpu;
                    for (uint32_t fIdx = 0; fIdx < kWarmup + kSamples; ++fIdx) {
                        require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)),
                                preview.lastLog());
                        std::vector<RenderGraphExecutionStats> completed;
                        require(bool(preview.collectCompletedGpuExecutionStats().transform(
                                    [&](auto value) { completed = std::move(value); })) &&
                                    !completed.empty(),
                                "Missing GPU stats");
                        const auto& stats = completed.back();
                        require(stats.gpuTimingAvailable && !stats.profilingOverflow, "GPU timing unavailable");
                        if (fIdx >= kWarmup) {
                            totalGpu.push_back(stats.gpuMilliseconds);
                            for (const auto& node : stats.nodes) {
                                if (node.name == "Strands") { strandsGpu.push_back(node.gpuMilliseconds); }
                                else if (node.name == "Fiber") { fiberGpu.push_back(node.gpuMilliseconds); }
                                for (const auto& sec : node.sections) {
                                    if (sec.gpuTimingAvailable && sec.name.starts_with("Strand")) {
                                        sectionGpu[sec.name].push_back(sec.gpuMilliseconds);
                                    }
                                }
                            }
                        }
                    }
                    auto& cap = captures[vIdx][lodIdx];
                    cap.strandsGpuMedianMs = medianOf(strandsGpu);
                    cap.fiberGpuMedianMs = medianOf(fiberGpu);
                    cap.totalGpuMedianMs = medianOf(totalGpu);
                    for (const auto& [secName, values] : sectionGpu) {
                        cap.sections[secName] = medianOf(values);
                    }
                }
            }

            // Stage 2: Exact counters + StrandFrame + 1080p visual capture (FinalBlit.color only, observer on once).
            GroomCountersObserver observer(kWidth, kHeight);
            preview.setDebugObserver(&observer);
            for (size_t vIdx = 0; vIdx < 3; ++vIdx) {
                const auto cam = makeCamera(kViews[vIdx]);
                setRuntime("VBuffer", "camera", cam);
                setRuntime("Strands", "camera", cam);
                setRuntime("Strands", "autoLod", false);
                for (uint32_t settle = 0; settle < 4; ++settle) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)),
                            preview.lastLog());
                }
                for (int lodIdx = 0; lodIdx < 2; ++lodIdx) {
                    setRuntime("Strands", "autoLod", lodIdx == 1);
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)),
                            preview.lastLog());
                    observer.readCompletedCounters();
                    auto& cap = captures[vIdx][lodIdx];
                    cap.tileEntries = observer.tileEntriesTotal;
                    cap.visActive = observer.activeVisibilityTiles;
                    cap.lightHair = observer.activeLightingTiles;
                    cap.frame = observer.frame;
                    cap.pixels = preview.pixels();
                }
            }
            preview.setDebugObserver(nullptr);
            (void)preview.collectCompletedGpuExecutionStats();

            // Stage 3: Exact Strands.counts coverage mask capture (Strands.counts only, raw readback on once).
            preview.setRawReadbackEnabled(true);
            for (size_t vIdx = 0; vIdx < 3; ++vIdx) {
                const auto cam = makeCamera(kViews[vIdx]);
                setRuntime("VBuffer", "camera", cam);
                setRuntime("Strands", "camera", cam);
                setRuntime("Strands", "autoLod", false);
                for (uint32_t settle = 0; settle < 2; ++settle) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "Strands.counts", false)),
                            preview.lastLog());
                }
                for (int lodIdx = 0; lodIdx < 2; ++lodIdx) {
                    setRuntime("Strands", "autoLod", lodIdx == 1);
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "Strands.counts", true)),
                            preview.lastLog());
                    const auto& countsBytes = preview.readbackBytes();
                    auto& cap = captures[vIdx][lodIdx];
                    cap.coveredPixels = 0;
                    cap.maxCandidates = 0;
                    cap.mask.assign(size_t(kWidth) * kHeight, 0);
                    for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                        std::array<uint32_t, 4> c{};
                        std::memcpy(c.data(), countsBytes.data() + px * 16, 16);
                        if (c[0] != 0) {
                            ++cap.coveredPixels;
                            cap.mask[px] = 1;
                        }
                        cap.maxCandidates = std::max(cap.maxCandidates, c[2]);
                    }
                }
            }
            preview.setRawReadbackEnabled(false);
            (void)preview.collectCompletedGpuExecutionStats();

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"warmupFrames", kWarmup},
                {"sampleFrames", kSamples},
                {"views", nlohmann::json::object()},
            };
            auto modeToJson = [](const ModeCapture& cap) -> nlohmann::json {
                return {
                    {"density", cap.frame.density},
                    {"lodRadiusScale", cap.frame.lodParams[0]},
                    {"lodOpacityScale", cap.frame.lodParams[1]},
                    {"lodDomScale", cap.frame.lodParams[2]},
                    {"screenCoverage", cap.frame.lodParams[3]},
                    {"tileEntries", cap.tileEntries},
                    {"visibilityActiveTiles8x8", cap.visActive},
                    {"lightingHairActiveTiles8x8", cap.lightHair},
                    {"coveredPixels", cap.coveredPixels},
                    {"maxCandidates", cap.maxCandidates},
                    {"strandsGpuMedianMs", cap.strandsGpuMedianMs},
                    {"fiberGpuMedianMs", cap.fiberGpuMedianMs},
                    {"totalGpuMedianMs", cap.totalGpuMedianMs},
                    {"sections", cap.sections},
                };
            };

            for (size_t vIdx = 0; vIdx < 3; ++vIdx) {
                const auto& vp = kViews[vIdx];
                const auto& offCap = captures[vIdx][0];
                const auto& onCap = captures[vIdx][1];
                require(saveRgba8Png(context.outputDirectory / (std::string("GroomLod_") + vp.id + "_Off.png"),
                                     reinterpret_cast<const uint8_t*>(offCap.pixels.data()), kWidth, kHeight, log),
                        log);
                require(saveRgba8Png(context.outputDirectory / (std::string("GroomLod_") + vp.id + "_On.png"),
                                     reinterpret_cast<const uint8_t*>(onCap.pixels.data()), kWidth, kHeight, log),
                        log);

                double absSum = 0.0, sqSum = 0.0, offLum = 0.0, onLum = 0.0;
                uint32_t unionPx = 0;
                const auto* offB = reinterpret_cast<const uint8_t*>(offCap.pixels.data());
                const auto* onB = reinterpret_cast<const uint8_t*>(onCap.pixels.data());
                static constexpr double kW[3]{0.2126, 0.7152, 0.0722};
                for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                    if (offCap.mask[px] || onCap.mask[px]) {
                        ++unionPx;
                        const size_t bOff = px * 4;
                        for (int ch = 0; ch < 3; ++ch) {
                            const double a = offB[bOff + ch] / 255.0;
                            const double b = onB[bOff + ch] / 255.0;
                            const double d = b - a;
                            absSum += std::abs(d);
                            sqSum += d * d;
                            offLum += a * kW[ch];
                            onLum += b * kW[ch];
                        }
                    }
                }
                const double mae = unionPx > 0 ? absSum / (double(unionPx) * 3.0) : 0.0;
                const double rmse = unionPx > 0 ? std::sqrt(sqSum / (double(unionPx) * 3.0)) : 0.0;
                const double lumRatio = offLum > 0.0 ? onLum / offLum : 1.0;
                const double areaRatio = offCap.coveredPixels > 0
                                             ? double(onCap.coveredPixels) / double(offCap.coveredPixels)
                                             : 1.0;

                report["views"][vp.id] = {
                    {"lodOff", modeToJson(offCap)},
                    {"lodOn", modeToJson(onCap)},
                    {"hairUnionPixels", unionPx},
                    {"coveredAreaRatio", areaRatio},
                    {"lumRatio", lumRatio},
                    {"mae", mae},
                    {"rmse", rmse},
                };
            }

            std::ofstream(context.outputDirectory / "GroomDistanceLodBenchmark.json") << report.dump(2);

            for (const auto& vp : kViews) {
                const auto& v = report["views"][vp.id];
                if (std::string_view(vp.id) == "near_2_15m") {
                    require(v["lodOn"]["density"].get<double>() > 0.999 && v["mae"].get<double>() < 1e-6,
                            "Near close-up should keep 100% strands: screenCov=" +
                                std::to_string(v["lodOn"]["screenCoverage"].get<double>()) +
                                " density=" + std::to_string(v["lodOn"]["density"].get<double>()) +
                                " mae=" + std::to_string(v["mae"].get<double>()));
                } else {
                    require(v["lodOn"]["tileEntries"].get<uint32_t>() < v["lodOff"]["tileEntries"].get<uint32_t>(),
                            std::string("Distance LOD failed to reduce tileEntries at ") + vp.id);
                    require(v["coveredAreaRatio"].get<double>() >= 0.85 && v["coveredAreaRatio"].get<double>() <= 1.15,
                            std::string("Distance LOD silhouette area drift out of bounds at ") + vp.id +
                                " areaRatio=" + std::to_string(v["coveredAreaRatio"].get<double>()));
                    require(v["lodOn"]["strandsGpuMedianMs"].get<double>() < v["lodOff"]["strandsGpuMedianMs"].get<double>(),
                            std::string("Distance LOD did not speed up Strands pass at ") + vp.id);
                }
            }
            return RHITestResult::pass("Groom Distance LOD near/mid/far benchmark recorded");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomDistanceLodBenchmarkTest);

class GroomMultiLightDomBenchmarkTest final : public RHITest
{
public:
    GroomMultiLightDomBenchmarkTest()
    {
        name = "groom_multi_light_dom_benchmark";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands", sample, log), log);
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene: " + sample.desc.scenePath);

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false)), "Initialize Groom Multi-DOM benchmark preview");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920;
            constexpr uint32_t kHeight = 1080;
            constexpr uint32_t kWarmup = 12;
            constexpr uint32_t kSamples = 24;

            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        std::string("Set runtime property ") + node + "." + key);
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };
            auto makeCamera = [](std::array<float, 3> eye, std::array<float, 3> center) -> nlohmann::json {
                return {
                    {"eye", {eye[0], eye[1], eye[2]}},
                    {"center", {center[0], center[1], center[2]}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
            };

            setRuntime("Strands", "enableHiZ", true);
            setRuntime("Strands", "autoLod", false);
            setRuntime("Fiber", "bcsdfMode", "adaptive");

            struct ModeResult {
                uint32_t domViewCount = 0;
                std::array<float, 4> domViewWeights{};
                double strandsGpuMedianMs = 0.0;
                double fiberGpuMedianMs = 0.0;
                double totalGpuMedianMs = 0.0;
                nlohmann::json sections = nlohmann::json::object();
                std::vector<uint32_t> pixels;
            };
            auto toJson = [](const ModeResult& m) -> nlohmann::json {
                return {
                    {"domViewCount", m.domViewCount},
                    {"domViewWeights", {m.domViewWeights[0], m.domViewWeights[1], m.domViewWeights[2], m.domViewWeights[3]}},
                    {"strandsGpuMedianMs", m.strandsGpuMedianMs},
                    {"fiberGpuMedianMs", m.fiberGpuMedianMs},
                    {"totalGpuMedianMs", m.totalGpuMedianMs},
                    {"sections", m.sections},
                };
            };

            auto runTiming = [&](int maxDomLights, ModeResult& out) {
                setRuntime("Strands", "maxDomLights", maxDomLights);
                std::vector<double> totalGpu, strandsGpu, fiberGpu;
                std::map<std::string, std::vector<double>> sectionGpu;
                for (uint32_t fIdx = 0; fIdx < kWarmup + kSamples; ++fIdx) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)),
                            preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    require(bool(preview.collectCompletedGpuExecutionStats().transform(
                                [&](auto value) { completed = std::move(value); })) &&
                                !completed.empty(),
                            "Missing GPU stats");
                    const auto& stats = completed.back();
                    require(stats.gpuTimingAvailable && !stats.profilingOverflow, "GPU timing unavailable");
                    if (fIdx >= kWarmup) {
                        totalGpu.push_back(stats.gpuMilliseconds);
                        for (const auto& node : stats.nodes) {
                            if (node.name == "Strands") { strandsGpu.push_back(node.gpuMilliseconds); }
                            else if (node.name == "Fiber") { fiberGpu.push_back(node.gpuMilliseconds); }
                            for (const auto& sec : node.sections) {
                                if (sec.gpuTimingAvailable && sec.name.starts_with("Strand")) {
                                    sectionGpu[sec.name].push_back(sec.gpuMilliseconds);
                                }
                            }
                        }
                    }
                }
                out.strandsGpuMedianMs = medianOf(strandsGpu);
                out.fiberGpuMedianMs = medianOf(fiberGpu);
                out.totalGpuMedianMs = medianOf(totalGpu);
                out.sections = nlohmann::json::object();
                for (const auto& [secName, values] : sectionGpu) {
                    out.sections[secName] = medianOf(values);
                }
            };

            auto captureVisualAndFrame = [&](GroomCountersObserver& observer, int maxDomLights, ModeResult& out) {
                setRuntime("Strands", "maxDomLights", maxDomLights);
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)),
                        preview.lastLog());
                observer.readCompletedCounters();
                out.domViewCount = observer.frame.domViewCount;
                for (size_t i = 0; i < 4; ++i) {
                    out.domViewWeights[i] = observer.frame.domViewWeights[i];
                }
                out.pixels = preview.pixels();
            };

            auto compareAndSaveDiff = [&](const std::vector<uint32_t>& aPx, const std::vector<uint32_t>& bPx,
                                          const std::string& diffPngName) -> nlohmann::json {
                const auto* aB = reinterpret_cast<const uint8_t*>(aPx.data());
                const auto* bB = reinterpret_cast<const uint8_t*>(bPx.data());
                std::vector<uint8_t> diffRgba(size_t(kWidth) * kHeight * 4u, 255u);
                double absSum = 0.0, sqSum = 0.0, maxDiff = 0.0;
                uint32_t changedPx = 0;
                for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                    const size_t off = px * 4u;
                    double pxMax = 0.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        const double d = std::abs(double(bB[off + ch]) - double(aB[off + ch])) / 255.0;
                        absSum += d;
                        sqSum += d * d;
                        pxMax = std::max(pxMax, d);
                        diffRgba[off + ch] = uint8_t(std::clamp(std::round(d * 4.0 * 255.0), 0.0, 255.0));
                    }
                    maxDiff = std::max(maxDiff, pxMax);
                    if (pxMax >= 2.0 / 255.0) { ++changedPx; }
                }
                require(saveRgba8Png(context.outputDirectory / (diffPngName + ".png"),
                                     diffRgba.data(), kWidth, kHeight, log),
                        log);
                const double n = double(size_t(kWidth) * kHeight * 3u);
                return {
                    {"fullFrameMae", absSum / n},
                    {"fullFrameRmse", std::sqrt(sqSum / n)},
                    {"maxChannelDiff", maxDiff},
                    {"changedPixelsGe2", changedPx},
                };
            };

            const auto frontCam = makeCamera({0.0f, 0.06f, 2.15f}, {0.0f, 0.02f, 0.0f});
            const auto sideCam = makeCamera({-1.55f, 0.14f, 1.45f}, {0.0f, 0.02f, 0.0f});

            // Stage 1: Pure GPU timings (default 3-light studio rig, front portrait + 4-light studio rig, front portrait)
            ModeResult front1Dom{}, front3Dom{}, side1Dom{}, side3Dom{}, rig4_1Dom{}, rig4_4Dom{};
            setRuntime("VBuffer", "camera", frontCam);
            setRuntime("Strands", "camera", frontCam);
            runTiming(1, front1Dom);
            runTiming(4, front3Dom);

            setRuntime("VBuffer", "camera", sideCam);
            setRuntime("Strands", "camera", sideCam);
            runTiming(1, side1Dom);
            runTiming(4, side3Dom);

            // Build 4-light studio rig by adding a strong warm-left side key softbox.
            scene::LightingSettings lighting4 = document.lighting();
            scene::RectLight sideFill{};
            sideFill.name = "Studio Left Side Softbox";
            sideFill.position = {-1.75f, 0.95f, 0.85f};
            sideFill.direction = {0.822f, -0.421f, -0.382f};
            sideFill.color = {1.0f, 0.92f, 0.82f};
            sideFill.width = 1.15f;
            sideFill.height = 0.90f;
            sideFill.luminance = 3.2f;
            sideFill.range = 10.0f;
            sideFill.enabled = true;
            lighting4.rectLights.push_back(sideFill);

            preview.setLighting(lighting4);
            setRuntime("VBuffer", "camera", frontCam);
            setRuntime("Strands", "camera", frontCam);
            runTiming(1, rig4_1Dom);
            runTiming(4, rig4_4Dom);

            // Stage 2: Visual + StrandFrame captures with observer attached once.
            GroomCountersObserver observer(kWidth, kHeight);
            preview.setDebugObserver(&observer);

            preview.setLighting(document.lighting());
            setRuntime("VBuffer", "camera", frontCam);
            setRuntime("Strands", "camera", frontCam);
            for (int s = 0; s < 3; ++s) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)), preview.lastLog());
            }
            captureVisualAndFrame(observer, 1, front1Dom);
            captureVisualAndFrame(observer, 4, front3Dom);

            setRuntime("VBuffer", "camera", sideCam);
            setRuntime("Strands", "camera", sideCam);
            for (int s = 0; s < 3; ++s) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)), preview.lastLog());
            }
            captureVisualAndFrame(observer, 1, side1Dom);
            captureVisualAndFrame(observer, 4, side3Dom);

            preview.setLighting(lighting4);
            setRuntime("VBuffer", "camera", frontCam);
            setRuntime("Strands", "camera", frontCam);
            for (int s = 0; s < 3; ++s) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)), preview.lastLog());
            }
            captureVisualAndFrame(observer, 1, rig4_1Dom);
            captureVisualAndFrame(observer, 4, rig4_4Dom);
            preview.setDebugObserver(nullptr);

            auto savePx = [&](const std::vector<uint32_t>& px, const char* filename) {
                require(saveRgba8Png(context.outputDirectory / filename,
                                     reinterpret_cast<const uint8_t*>(px.data()), kWidth, kHeight, log),
                        log);
            };
            savePx(front1Dom.pixels, "GroomMultiDom_front_1Dom.png");
            savePx(front3Dom.pixels, "GroomMultiDom_front_3Dom.png");
            savePx(side1Dom.pixels, "GroomMultiDom_side_1Dom.png");
            savePx(side3Dom.pixels, "GroomMultiDom_side_3Dom.png");
            savePx(rig4_1Dom.pixels, "GroomMultiDom_4Light_1Dom.png");
            savePx(rig4_4Dom.pixels, "GroomMultiDom_4Light_4Dom.png");

            const auto frontDiff = compareAndSaveDiff(front1Dom.pixels, front3Dom.pixels, "GroomMultiDom_front_Diff4x");
            const auto sideDiff = compareAndSaveDiff(side1Dom.pixels, side3Dom.pixels, "GroomMultiDom_side_Diff4x");
            const auto rig4Diff = compareAndSaveDiff(rig4_1Dom.pixels, rig4_4Dom.pixels, "GroomMultiDom_4Light_Diff4x");

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"warmupFrames", kWarmup},
                {"sampleFrames", kSamples},
                {"front_3lights", {{"dom1", toJson(front1Dom)}, {"domMulti", toJson(front3Dom)}, {"diff", frontDiff}}},
                {"side_3lights", {{"dom1", toJson(side1Dom)}, {"domMulti", toJson(side3Dom)}, {"diff", sideDiff}}},
                {"front_4lights", {{"dom1", toJson(rig4_1Dom)}, {"domMulti", toJson(rig4_4Dom)}, {"diff", rig4Diff}}},
            };
            std::ofstream(context.outputDirectory / "GroomMultiLightDomBenchmark.json") << report.dump(2);

            require(front1Dom.domViewCount == 1u && front3Dom.domViewCount == 3u,
                    "Expected 1 vs 3 DOM views on default 3-light studio scene");
            require(rig4_1Dom.domViewCount == 1u && rig4_4Dom.domViewCount == 4u,
                    "Expected 1 vs 4 DOM views on 4-light studio scene");
            require(frontDiff["changedPixelsGe2"].get<uint32_t>() > 5000u &&
                        sideDiff["changedPixelsGe2"].get<uint32_t>() > 5000u &&
                        rig4Diff["changedPixelsGe2"].get<uint32_t>() > 5000u,
                    "Multi-light DOM Atlas did not produce measurable secondary-light shadow differences");
            return RHITestResult::pass("Groom Multi-Light DOM Atlas benchmark recorded");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomMultiLightDomBenchmarkTest);

class GroomHardwareOpaqueShadowTest final : public RHITest
{
public:
    GroomHardwareOpaqueShadowTest()
    {
        name = "groom_hardware_opaque_shadow";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;

            // 1. Write a minimal strand curtain at Z = 0 spanning [-0.5, 0.5] in X/Y.
            const auto strandPath = std::filesystem::absolute(context.outputDirectory / "HardwareOpaqueShadow.strands.json");
            nlohmann::json strandAsset{
                {"version", 1},
                {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                {"strands", nlohmann::json::array()},
            };
            for (int i = 0; i < 16; ++i) {
                const float x = -0.35f + (0.70f * float(i)) / 15.0f;
                strandAsset["strands"].push_back({
                    {"id", uint32_t(100 + i)},
                    {"material", 0},
                    {"opacity", 1.0},
                    {"points",
                     {{{"position", {x, -0.35, 0.0}}, {"radius", 0.025}},
                      {{"position", {x, 0.35, 0.0}}, {"radius", 0.025}}}},
                });
            }
            std::ofstream(strandPath) << strandAsset.dump(2);

            // 2. Write a giant 4m x 4m 2-triangle opaque quad glTF (covers all 512x512 DOM texels;
            //    the legacy >128-texel software rasterizer dropped both triangles completely).
            const auto binPath = std::filesystem::absolute(context.outputDirectory / "GiantBlockerQuad.bin");
            const auto gltfPath = std::filesystem::absolute(context.outputDirectory / "GiantBlockerQuad.gltf");
            const std::array<float, 12> quadPositions{
                -2.0f, -2.0f, 0.0f,
                 2.0f, -2.0f, 0.0f,
                 2.0f,  2.0f, 0.0f,
                -2.0f,  2.0f, 0.0f,
            };
            const std::array<uint16_t, 6> quadIndices{0, 1, 2, 0, 2, 3};
            {
                std::ofstream bin(binPath, std::ios::binary);
                bin.write(reinterpret_cast<const char*>(quadPositions.data()), sizeof(quadPositions));
                bin.write(reinterpret_cast<const char*>(quadIndices.data()), sizeof(quadIndices));
            }
            nlohmann::json gltf{
                {"asset", {{"version", "2.0"}}},
                {"scene", 0},
                {"scenes", {{{"nodes", {0}}}}},
                {"nodes", {{{"mesh", 0}}}},
                {"meshes",
                 {{{"primitives",
                    {{{"attributes", {{"POSITION", 0}}},
                      {"indices", 1}}}}}}},
                {"buffers", {{{"uri", binPath.filename().string()}, {"byteLength", 60}}}},
                {"bufferViews",
                 {{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}, {"target", 34962}},
                  {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 12}, {"target", 34963}}}},
                {"accessors",
                 {{{"bufferView", 0},
                   {"componentType", 5126},
                   {"count", 4},
                   {"type", "VEC3"},
                   {"min", {-2.0, -2.0, 0.0}},
                   {"max", {2.0, 2.0, 0.0}}},
                  {{"bufferView", 1},
                   {"componentType", 5123},
                   {"count", 6},
                   {"type", "SCALAR"}}}},
            };
            std::ofstream(gltfPath) << gltf.dump(2);

            scene::Scene blockerScene;
            require(blockerScene.load(gltfPath), "Load giant blocker quad glTF: " + blockerScene.lastLoadResult().error);
            require(!blockerScene.renderNodes().empty(), "Blocker scene missing render node");
            const uint64_t initialResourceId = blockerScene.resourceIdentity();

            auto setBlockerZ = [&](float z) {
                float4x4 xform = float4x4::Identity();
                xform.a23 = z;
                require(blockerScene.setRenderNodeWorldTransform(0, xform), "Update blocker world transform");
            };
            setBlockerZ(0.45f); // Between light (+Z) and hair strands (Z = 0)

            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            require(sample.graph.addEdge("Strands.opaqueDomDepth", "Fiber.opaqueDomDepth") != nullptr,
                    "Connect Strands.opaqueDomDepth -> Fiber.opaqueDomDepth");

            auto& sp = sample.graph.findNode("Strands")->properties;
            sp["path"] = strandPath.string();
            sp["capacity"] = 4;
            sp["castOpaqueShadows"] = true;
            sp["lightDirection"] = {0.0, 0.0, 1.0};
            sp["camera"] = {
                {"eye", {0.0, 0.0, 2.0}},
                {"center", {0.0, 0.0, 0.0}},
                {"up", {0.0, 1.0, 0.0}},
                {"fovDegrees", 45.0},
            };

            auto& fp = sample.graph.findNode("Fiber")->properties;
            fp["shadows"] = true;
            fp["lightDirection"] = {0.0, 0.0, 1.0};
            fp["lightIntensity"] = 6.0;
            fp["rimIntensity"] = 0.0;
            fp["ambientIntensity"] = 0.02;
            fp["opaqueHeadShadow"] = 1.0;
            fp["opaqueShadowBias"] = 0.015;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize hardware opaque shadow test renderer");
            preview.bindRuntimeScene(&blockerScene);
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kW = 128;
            constexpr uint32_t kH = 128;
            auto measureHairMeanLuminance = [&]() -> double {
                require(bool(preview.render(sample.graph, kW, kH, "Fiber.color")), preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 16u, "Unexpected Fiber.color readback size");
                std::vector<float> rgba(size_t(kW) * kH * 4u);
                std::memcpy(rgba.data(), bytes.data(), bytes.size());
                double lumSum = 0.0;
                uint32_t hairPixels = 0;
                for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                    const float a = rgba[i * 4u + 3u];
                    if (a > 0.5f) {
                        const double lum = 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] +
                                           0.0722 * rgba[i * 4u + 2u];
                        require(std::isfinite(lum), "Non-finite hair luminance");
                        lumSum += lum;
                        ++hairPixels;
                    }
                }
                require(hairPixels > 500u, "Expected >500 covered hair pixels, got " + std::to_string(hairPixels));
                return lumSum / double(hairPixels);
            };

            // A. Blocker in front of hair (+0.45m): giant 2-triangle quad MUST cast opaque shadow.
            const double shadowedLum = measureHairMeanLuminance();

            // B. Move blocker BEHIND hair (-0.45m, still inside DOM bounds) without changing resourceIdentity().
            setBlockerZ(-0.45f);
            require(blockerScene.resourceIdentity() == initialResourceId,
                    "Transform-only update unexpectedly invalidated scene resourceIdentity");
            const double behindLum = measureHairMeanLuminance();

            // C. Disable castOpaqueShadows completely as reference unshadowed luminance.
            require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode("Strands")->id, "castOpaqueShadows", false),
                    "Disable castOpaqueShadows");
            const double unshadowedLum = measureHairMeanLuminance();

            // D. Re-enable castOpaqueShadows and move blocker back in front (+0.45m).
            require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode("Strands")->id, "castOpaqueShadows", true),
                    "Re-enable castOpaqueShadows");
            setBlockerZ(0.45f);
            const double reShadowedLum = measureHairMeanLuminance();

            require(unshadowedLum > 0.05, "Unshadowed hair too dark: " + std::to_string(unshadowedLum));
            require(shadowedLum < unshadowedLum * 0.35,
                    "Giant 2-triangle blocker failed to shadow hair (shadowed=" + std::to_string(shadowedLum) +
                        ", unshadowed=" + std::to_string(unshadowedLum) + ")");
            require(std::abs(behindLum - unshadowedLum) < unshadowedLum * 0.05,
                    "Dynamic transform behind hair did not clear shadow (behind=" + std::to_string(behindLum) +
                        ", unshadowed=" + std::to_string(unshadowedLum) + ")");
            require(std::abs(reShadowedLum - shadowedLum) < unshadowedLum * 0.02,
                    "Re-positioned blocker shadow did not match initial shadow (reShadowed=" +
                        std::to_string(reShadowedLum) + ", shadowed=" + std::to_string(shadowedLum) + ")");

            return RHITestResult::pass("Hardware depth-only opaque shadow verified (unshadowed=" +
                                       std::to_string(unshadowedLum) + ", shadowed=" + std::to_string(shadowedLum) +
                                       ", behind=" + std::to_string(behindLum) + ")");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomHardwareOpaqueShadowTest);

class GroomTemporalLayeredAATest final : public RHITest
{
public:
    GroomTemporalLayeredAATest()
    {
        name = "groom_temporal_layered_aa";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;

            // Build a synthetic two-zone strand fixture:
            // - Left half (x in [-0.60, -0.08]): dense thin sub-pixel core strands (opacity = 0.95, r = 0.0028)
            //   to stress sub-pixel fine-hair aliasing.
            // - Right half (x in [0.10, 0.55]): sparse low-opacity flyaway wisps (opacity = 0.28, r = 0.009)
            //   swinging horizontally with phase over a bright background to stress flyaway motion ghosting.
            const auto strandPath = std::filesystem::absolute(context.outputDirectory / "TemporalLayeredAA.strands.json");
            nlohmann::json strandAsset{
                {"version", 1},
                {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                {"strands", nlohmann::json::array()},
            };
            uint32_t nextId = 1;
            for (int i = 0; i < 36; ++i) {
                const float x = -0.40f + (0.35f * float(i)) / 35.0f;
                const float z = -0.02f + 0.01f * float(i & 3);
                // Slanted sub-pixel/1px core strands over the bright RGB triangle so core opacity >= 0.75.
                for (int sub = 0; sub < 2; ++sub) {
                    const float xOff = sub == 0 ? 0.0f : 0.0022f;
                    strandAsset["strands"].push_back({
                        {"id", nextId++},
                        {"material", 0},
                        {"opacity", 0.95},
                        {"points",
                         {{{"position", {x + xOff, -0.35, z}}, {"radius", 0.0048}},
                          {{"position", {x + xOff + 0.05f, 0.35, z}}, {"radius", 0.0048}}}},
                    });
                }
            }
            for (int i = 0; i < 12; ++i) {
                const float x = 0.05f + (0.36f * float(i)) / 11.0f;
                strandAsset["strands"].push_back({
                    {"id", nextId++},
                    {"material", 0},
                    {"opacity", 0.28},
                    {"points",
                     {{{"position", {x, -0.35, 0.02}}, {"radius", 0.009}},
                      {{"position", {x, 0.35, 0.02}}, {"radius", 0.009}}}},
                });
            }
            std::ofstream(strandPath) << strandAsset.dump(2);

            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto* strandsNode = sample.graph.findNode("Strands");
            auto* fiberNode = sample.graph.findNode("Fiber");
            require(strandsNode != nullptr && fiberNode != nullptr, "Missing Strands/Fiber nodes");

            strandsNode->properties["path"] = strandPath.string();
            strandsNode->properties["capacity"] = 8;
            strandsNode->properties["temporalJitter"] = false;
            strandsNode->properties["amplitude"] = 0.25;
            strandsNode->properties["phase"] = 0.0;
            strandsNode->properties["camera"] = {
                {"eye", {0.0, 0.0, 1.9}},
                {"center", {0.0, 0.0, 0.0}},
                {"up", {0.0, 1.0, 0.0}},
                {"fovDegrees", 45.0},
                {"znear", 0.05},
                {"zfar", 100.0},
            };

            fiberNode->properties["shadows"] = false;
            fiberNode->properties["lightDirection"] = {0.2, 0.4, 1.0};
            fiberNode->properties["lightIntensity"] = 3.5;
            fiberNode->properties["ambientIntensity"] = 0.25;
            fiberNode->properties["background"] = {0.82, 0.84, 0.88};
            fiberNode->properties["exportTemporalLayers"] = true;
            fiberNode->properties["coreOpacityThreshold"] = 0.50;
            fiberNode->properties["coreTransitionBand"] = 0.08;

            auto* backdropNode = sample.graph.addNode(
                "TriangleRasterPass", "Backdrop", RenderGraphProperties::object(), 150.0f, -200.0f);
            require(backdropNode != nullptr, "Add TriangleRasterPass backdrop node");
            require(sample.graph.addEdge("Backdrop.color", "Fiber.opaqueColor") != nullptr, "Wire Backdrop -> opaqueColor");

            auto* resolveNode = sample.graph.addNode(
                "StrandTemporalResolvePass",
                "Resolve",
                {{"temporalAA", true}, {"blendAlpha", 0.12}, {"varianceGamma", 1.25}, {"motionWeight", 0.35}},
                520.0f,
                0.0f);
            require(resolveNode != nullptr, "Add StrandTemporalResolvePass node");
            require(sample.graph.addEdge("Fiber.baseColor", "Resolve.baseColor") != nullptr, "Wire baseColor");
            require(sample.graph.addEdge("Fiber.fringeColor", "Resolve.fringeColor") != nullptr, "Wire fringeColor");
            require(sample.graph.addEdge("Fiber.depth", "Resolve.depth") != nullptr, "Wire depth");
            require(sample.graph.addEdge("Fiber.motionVectors", "Resolve.motionVectors") != nullptr, "Wire motionVectors");
            require(sample.graph.addEdge("Fiber.motion", "Resolve.strandMotion") != nullptr, "Wire strandMotion");
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize temporal layered AA preview");
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kW = 192;
            constexpr uint32_t kH = 128;
            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        std::string("Set runtime property ") + node + "." + key);
            };
            auto captureRgba32f = [&](const char* output) -> std::vector<float> {
                require(bool(preview.render(sample.graph, kW, kH, output)), preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 16u,
                        std::string("Unexpected RGBA32F readback size for ") + output);
                std::vector<float> out(size_t(kW) * kH * 4u);
                std::memcpy(out.data(), bytes.data(), bytes.size());
                return out;
            };
            auto captureR32f = [&](const char* output) -> std::vector<float> {
                require(bool(preview.render(sample.graph, kW, kH, output)), preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 4u,
                        std::string("Unexpected R32F readback size for ") + output);
                std::vector<float> out(size_t(kW) * kH);
                std::memcpy(out.data(), bytes.data(), bytes.size());
                return out;
            };
            auto halfToFloat = [](uint16_t h) -> float {
                const uint32_t sign = (uint32_t(h) & 0x8000u) << 16u;
                uint32_t exp = (uint32_t(h) >> 10u) & 0x1fu;
                uint32_t mant = uint32_t(h) & 0x3ffu;
                uint32_t bits = 0u;
                if (exp == 0u) {
                    if (mant != 0u) {
                        exp = 127u - 14u;
                        while ((mant & 0x400u) == 0u) { mant <<= 1u; --exp; }
                        mant &= 0x3ffu;
                        bits = sign | (exp << 23u) | (mant << 13u);
                    } else {
                        bits = sign;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7f800000u | (mant << 13u);
                } else {
                    bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            auto captureRg16f = [&](const char* output) -> std::vector<std::array<float, 2>> {
                require(bool(preview.render(sample.graph, kW, kH, output)), preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 4u,
                        std::string("Unexpected RG16F readback size for ") + output);
                std::vector<std::array<float, 2>> out(size_t(kW) * kH);
                for (size_t i = 0; i < out.size(); ++i) {
                    uint16_t raw[2]{};
                    std::memcpy(raw, bytes.data() + i * 4u, 4u);
                    out[i] = {halfToFloat(raw[0]), halfToFloat(raw[1])};
                }
                return out;
            };

            auto captureRgba8Norm = [&](const char* output) -> std::vector<float> {
                require(bool(preview.render(sample.graph, kW, kH, output)), preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 4u,
                        std::string("Unexpected RGBA8 readback size for ") + output);
                std::vector<float> out(size_t(kW) * kH * 4u);
                for (size_t i = 0; i < out.size(); ++i) {
                    out[i] = float(bytes[i]) / 255.0f;
                }
                return out;
            };

            // ------------------------------------------------------------------
            // 1. Exact energy conservation + Core/Fringe depth & motion contracts
            // ------------------------------------------------------------------
            setRuntime("Strands", "temporalJitter", false);
            setRuntime("Strands", "phase", 0.0);
            setRuntime("Resolve", "temporalAA", false);
            const auto backdropBg = captureRgba8Norm("Backdrop.color");
            const auto refComposite = captureRgba32f("Fiber.color");
            const auto layeredComposite = captureRgba32f("Resolve.color");
            const auto baseLayer = captureRgba32f("Fiber.baseColor");
            const auto depthGuide = captureR32f("Fiber.depth");

            double energyAbsSum = 0.0;
            double energyMaxDiff = 0.0;
            uint32_t coreDepthPixels = 0;
            uint32_t fringeCleanBgPixels = 0;
            for (uint32_t y = 0; y < kH; ++y) {
                for (uint32_t x = 0; x < kW; ++x) {
                    const size_t i = size_t(y) * kW + x;
                    for (int c = 0; c < 3; ++c) {
                        const double d = std::abs(double(layeredComposite[i * 4u + c]) - double(refComposite[i * 4u + c]));
                        energyAbsSum += d;
                        energyMaxDiff = std::max(energyMaxDiff, d);
                    }
                    const float hairA = refComposite[i * 4u + 3u];
                    if (x < kW / 2u && hairA >= 0.65f && depthGuide[i] < 0.99f) {
                        ++coreDepthPixels;
                    }
                    if (x > kW / 2u && hairA > 0.12f && hairA < 0.38f) {
                        // Flyaway pixel: baseColor must stay clean background and depth must stay 1.0!
                        const float bgErr = std::abs(baseLayer[i * 4u + 0u] - backdropBg[i * 4u + 0u]) +
                                            std::abs(baseLayer[i * 4u + 1u] - backdropBg[i * 4u + 1u]) +
                                            std::abs(baseLayer[i * 4u + 2u] - backdropBg[i * 4u + 2u]);
                        require(bgErr < 2e-3f && depthGuide[i] > 0.999f,
                                "Flyaway pixel polluted baseColor or depth (bgErr=" + std::to_string(bgErr) +
                                    ", depth=" + std::to_string(depthGuide[i]) + ")");
                        ++fringeCleanBgPixels;
                    }
                }
            }
            const double energyMae = energyAbsSum / double(size_t(kW) * kH * 3u);
            require(energyMae < 2e-4 && energyMaxDiff < 3e-3,
                    "Core/Fringe split broke energy conservation (mae=" + std::to_string(energyMae) +
                        ", maxDiff=" + std::to_string(energyMaxDiff) + ")");
            require(coreDepthPixels > 100u && fringeCleanBgPixels > 100u,
                    "Insufficient core/fringe test pixels (core=" + std::to_string(coreDepthPixels) +
                        ", fringe=" + std::to_string(fringeCleanBgPixels) + ")");

            // Stationary camera + Halton jitter MUST still produce zero UV motionVectors.
            setRuntime("Strands", "temporalJitter", true);
            (void)captureRgba32f("Fiber.color"); // prime history
            const auto staticMv = captureRg16f("Fiber.motionVectors");
            float maxStaticMv = 0.0f;
            for (const auto& mv : staticMv) {
                require(std::isfinite(mv[0]) && std::isfinite(mv[1]), "Non-finite motionVector");
                maxStaticMv = std::max(maxStaticMv, std::max(std::abs(mv[0]), std::abs(mv[1])));
            }
            require(maxStaticMv < 1e-3f, "Jitter leaked into stationary motionVectors: max=" + std::to_string(maxStaticMv));

            // ------------------------------------------------------------------
            // 2. Sub-pixel fine-hair AA (Halton jitter + Hair-TAA vs unjittered)
            // ------------------------------------------------------------------
            // Accumulate a 16-frame Halton-jittered Monte Carlo reference on the left dense sub-pixel core strands.
            setRuntime("Strands", "temporalJitter", true);
            setRuntime("Strands", "phase", 0.0);
            setRuntime("Resolve", "temporalAA", false);
            std::vector<double> jitterAvgRef(size_t(kW) * kH * 3u, 0.0);
            constexpr int kRefSamples = 16;
            for (int s = 0; s < kRefSamples; ++s) {
                const auto f = captureRgba32f("Fiber.color");
                for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        jitterAvgRef[i * 3u + c] += double(f[i * 4u + c]) / double(kRefSamples);
                    }
                }
            }
            // Single unjittered frame vs 12-frame Hair-TAA convergence on the left fine-hair half.
            setRuntime("Strands", "temporalJitter", false);
            const auto noTaaFrame = captureRgba32f("Fiber.color");

            setRuntime("Strands", "temporalJitter", true);
            setRuntime("Resolve", "temporalAA", true);
            setRuntime("Resolve", "resetSerial", 1);
            std::vector<float> taaFrame;
            for (int fIdx = 0; fIdx < 16; ++fIdx) {
                taaFrame = captureRgba32f("Resolve.color");
            }
            auto computeLeftHalfRmse = [&](const std::vector<float>& img) -> double {
                double sq = 0.0;
                uint64_t n = 0;
                for (uint32_t y = 8; y < kH - 8; ++y) {
                    for (uint32_t x = 8; x < kW / 2u - 4; ++x) {
                        const size_t i = size_t(y) * kW + x;
                        for (int c = 0; c < 3; ++c) {
                            const double d = double(img[i * 4u + c]) - jitterAvgRef[i * 3u + c];
                            sq += d * d;
                            ++n;
                        }
                    }
                }
                return std::sqrt(sq / double(std::max<uint64_t>(n, 1u)));
            };
            const double noTaaRmse = computeLeftHalfRmse(noTaaFrame);
            const double taaRmse = computeLeftHalfRmse(taaFrame);
            require(taaRmse < noTaaRmse * 0.85,
                    "Hair-TAA did not meaningfully reduce sub-pixel fine-hair aliasing (noTaaRmse=" +
                        std::to_string(noTaaRmse) + ", taaRmse=" + std::to_string(taaRmse) + ")");

            // ------------------------------------------------------------------
            // 3. Moving flyaway ghosting elimination: Layered Core/Fringe vs Naive TAA
            // ------------------------------------------------------------------
            auto runFlyawaySway = [&](float coreThreshold, int resetId) -> std::vector<float> {
                setRuntime("Strands", "temporalJitter", true);
                setRuntime("Fiber", "coreOpacityThreshold", coreThreshold);
                setRuntime("Resolve", "temporalAA", true);
                setRuntime("Resolve", "resetSerial", resetId);
                std::vector<float> last;
                for (int step = 0; step < 12; ++step) {
                    setRuntime("Strands", "phase", double(step) * 0.14);
                    last = captureRgba32f("Resolve.color");
                }
                return last;
            };
            const auto naiveSway = runFlyawaySway(0.0f, 10);
            const auto layeredSway = runFlyawaySway(0.50f, 20);

            // Ground truth on the final frame (phase = 11 * 0.14, jitter off for exact instantaneous background+flyaway).
            setRuntime("Strands", "temporalJitter", false);
            setRuntime("Strands", "phase", 11.0 * 0.14);
            const auto swayTruth = captureRgba32f("Fiber.color");

            // Measure ghosting error across the right half (moving low-opacity flyaways + vacated RGB triangle edge).
            auto rightHalfError = [&](const std::vector<float>& img, double& maxErr, double& wakeMae) -> double {
                double absSum = 0.0, wakeSum = 0.0;
                uint64_t n = 0, wakeN = 0;
                maxErr = 0.0;
                for (uint32_t y = 8; y < kH - 8; ++y) {
                    for (uint32_t x = kW / 2u + 4; x < kW - 8; ++x) {
                        const size_t i = size_t(y) * kW + x;
                        const bool isBackgroundWake = swayTruth[i * 4u + 3u] < 0.05f;
                        for (int c = 0; c < 3; ++c) {
                            const double d = std::abs(double(img[i * 4u + c]) - double(swayTruth[i * 4u + c]));
                            absSum += d;
                            maxErr = std::max(maxErr, d);
                            ++n;
                            if (isBackgroundWake) {
                                wakeSum += d;
                                ++wakeN;
                            }
                        }
                    }
                }
                wakeMae = wakeSum / double(std::max<uint64_t>(wakeN, 1u));
                return absSum / double(std::max<uint64_t>(n, 1u));
            };
            double naiveMaxGhost = 0.0, layeredMaxGhost = 0.0;
            double naiveWakeMae = 0.0, layeredWakeMae = 0.0;
            const double naiveGhostMae = rightHalfError(naiveSway, naiveMaxGhost, naiveWakeMae);
            const double layeredGhostMae = rightHalfError(layeredSway, layeredMaxGhost, layeredWakeMae);
            require(layeredGhostMae < naiveGhostMae * 0.90 && layeredMaxGhost < naiveMaxGhost * 0.85 &&
                        layeredWakeMae < naiveWakeMae * 0.85,
                    "Layered Core/Fringe did not cut moving flyaway ghosting (naiveMae=" +
                        std::to_string(naiveGhostMae) + ", layeredMae=" + std::to_string(layeredGhostMae) +
                        ", naiveMax=" + std::to_string(naiveMaxGhost) + ", layeredMax=" +
                        std::to_string(layeredMaxGhost) + ", naiveWakeMae=" + std::to_string(naiveWakeMae) +
                        ", layeredWakeMae=" + std::to_string(layeredWakeMae) + ")");

            return RHITestResult::pass(
                "Temporal layered AA verified (energyMae=" + std::to_string(energyMae) +
                ", fineHairRmse=" + std::to_string(noTaaRmse) + "->" + std::to_string(taaRmse) +
                ", flyawayGhostMae=" + std::to_string(naiveGhostMae) + "->" + std::to_string(layeredGhostMae) +
                ", wakeMae=" + std::to_string(naiveWakeMae) + "->" + std::to_string(layeredWakeMae) + ")");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomTemporalLayeredAATest);

class GroomTemporalAABenchmarkTest final : public RHITest
{
public:
    GroomTemporalAABenchmarkTest()
    {
        name = "groom_temporal_aa_benchmark";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands", sample, log), log);
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene: " + sample.desc.scenePath);

            // Rewire graph:
            // VBuffer (temporalJitter=true) + Deferred (exportUpscalerGuides=true)
            // -> Strands (rasterInfo <- VBuffer.rasterInfo)
            // -> Fiber (opaqueMotion <- Deferred.motionVectors, exportTemporalLayers=true)
            // -> Resolve (StrandTemporalResolvePass)
            // -> AutoExposure -> FinalBlit
            auto* vbufNode = sample.graph.findNode("VBuffer");
            auto* defNode = sample.graph.findNode("Deferred");
            auto* strandsNode = sample.graph.findNode("Strands");
            auto* fiberNode = sample.graph.findNode("Fiber");
            require(vbufNode && defNode && strandsNode && fiberNode, "Missing core groom graph nodes");
            vbufNode->properties["temporalJitter"] = true;
            defNode->properties["exportUpscalerGuides"] = true;
            strandsNode->properties["rasterMode"] = "compute";
            fiberNode->properties["exportTemporalLayers"] = true;
            fiberNode->properties["coreOpacityThreshold"] = 0.50;
            fiberNode->properties["coreTransitionBand"] = 0.08;
            if (auto* simNode = sample.graph.findNode("SimGuides")) {
                simNode->properties["wind"] = {0.0f, 0.0f, 0.0f};
                simNode->properties["gravity"] = {0.0f, 0.0f, 0.0f};
            }

            auto hasEdge = [](const RenderGraph& g, const char* sp, const char* sf, const char* dp, const char* df) {
                for (const auto& e : g.edges()) {
                    if (e.srcPass == sp && e.srcField == sf && e.dstPass == dp && e.dstField == df) {
                        return true;
                    }
                }
                return false;
            };
            if (!hasEdge(sample.graph, "VBuffer", "rasterInfo", "Strands", "rasterInfo")) {
                require(sample.graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire rasterInfo");
            }
            if (!hasEdge(sample.graph, "Deferred", "motionVectors", "Fiber", "opaqueMotion")) {
                require(sample.graph.addEdge("Deferred.motionVectors", "Fiber.opaqueMotion") != nullptr, "Wire opaqueMotion");
            }
            auto* backdropNode = sample.graph.addNode(
                "TriangleRasterPass", "Backdrop", RenderGraphProperties::object(), 150.0f, -200.0f);
            require(backdropNode != nullptr, "Add TriangleRasterPass backdrop node");
            require(sample.graph.addEdge("Backdrop.color", "Fiber.opaqueColor") != nullptr, "Wire Backdrop -> opaqueColor");

            auto* resolveNode = sample.graph.findNode("Resolve");
            if (resolveNode == nullptr) {
                uint32_t oldEdgeId = 0;
                for (const auto& edge : sample.graph.edges()) {
                    if (edge.srcPass == "Fiber" && edge.srcField == "color" &&
                        edge.dstPass == "AutoExposure" && edge.dstField == "source") {
                        oldEdgeId = edge.id;
                        break;
                    }
                }
                require(oldEdgeId != 0 && sample.graph.removeEdge(oldEdgeId), "Remove Fiber.color -> AutoExposure.source");
                resolveNode = sample.graph.addNode(
                    "StrandTemporalResolvePass",
                    "Resolve",
                    {{"temporalAA", true}, {"blendAlpha", 0.10}, {"varianceGamma", 1.25}, {"motionWeight", 0.35}},
                    880.0f,
                    160.0f);
                require(resolveNode != nullptr, "Add Resolve node");
                require(sample.graph.addEdge("Fiber.baseColor", "Resolve.baseColor") != nullptr, "Wire Resolve.baseColor");
                require(sample.graph.addEdge("Fiber.fringeColor", "Resolve.fringeColor") != nullptr, "Wire Resolve.fringeColor");
                require(sample.graph.addEdge("Fiber.depth", "Resolve.depth") != nullptr, "Wire Resolve.depth");
                require(sample.graph.addEdge("Fiber.motionVectors", "Resolve.motionVectors") != nullptr, "Wire Resolve.motionVectors");
                require(sample.graph.addEdge("Fiber.motion", "Resolve.strandMotion") != nullptr, "Wire Resolve.strandMotion");
                require(sample.graph.addEdge("Resolve.color", "AutoExposure.source") != nullptr, "Wire Resolve.color");
            } else {
                resolveNode->properties["temporalAA"] = true;
                resolveNode->properties["blendAlpha"] = 0.10;
                resolveNode->properties["varianceGamma"] = 1.25;
                resolveNode->properties["motionWeight"] = 0.35;
            }
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false, false, {}, true)),
                    "Initialize Groom Temporal AA benchmark preview with Streamline");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920;
            constexpr uint32_t kHeight = 1080;
            constexpr uint32_t kWarmup = 12;
            constexpr uint32_t kSamples = 24;

            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                        std::string("Set runtime property ") + node + "." + key);
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };
            auto makeCamera = [](std::array<float, 3> eye, std::array<float, 3> center) -> nlohmann::json {
                return {
                    {"eye", {eye[0], eye[1], eye[2]}},
                    {"center", {center[0], center[1], center[2]}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
            };

            const auto frontCam = makeCamera({0.0f, 0.06f, 2.15f}, {0.0f, 0.02f, 0.0f});
            setRuntime("VBuffer", "camera", frontCam);
            setRuntime("Strands", "camera", frontCam);
            setRuntime("Strands", "enableHiZ", true);
            setRuntime("Strands", "autoLod", false);
            setRuntime("Fiber", "bcsdfMode", "adaptive");

            // 1. Measure 1080p steady-state GPU timings for Layered Hair-TAA (with 3-light DOM Atlas).
            std::vector<double> totalGpu, strandsGpu, fiberGpu, resolveGpu;
            for (uint32_t fIdx = 0; fIdx < kWarmup + kSamples; ++fIdx) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", false)), preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                require(bool(preview.collectCompletedGpuExecutionStats().transform(
                            [&](auto value) { completed = std::move(value); })) &&
                            !completed.empty(),
                        "Missing GPU stats");
                const auto& stats = completed.back();
                require(stats.gpuTimingAvailable && !stats.profilingOverflow, "GPU timing unavailable");
                if (fIdx >= kWarmup) {
                    totalGpu.push_back(stats.gpuMilliseconds);
                    for (const auto& node : stats.nodes) {
                        if (node.name == "Strands") { strandsGpu.push_back(node.gpuMilliseconds); }
                        else if (node.name == "Fiber") { fiberGpu.push_back(node.gpuMilliseconds); }
                        else if (node.name == "Resolve") { resolveGpu.push_back(node.gpuMilliseconds); }
                    }
                }
            }

            // 2. Capture 1080p visual comparisons under active hair sway (phase sweep across 12 frames).
            auto savePx = [&](const std::vector<uint32_t>& px, const char* filename) {
                require(saveRgba8Png(context.outputDirectory / filename,
                                     reinterpret_cast<const uint8_t*>(px.data()), kWidth, kHeight, log),
                        log);
            };
            auto runSwayCapture = [&](bool jitter, bool temporalAA, float coreThreshold, int resetId,
                                      double& temporalFlickerMae) -> std::vector<uint32_t> {
                setRuntime("VBuffer", "temporalJitter", jitter);
                setRuntime("Strands", "amplitude", 0.015);
                setRuntime("Fiber", "coreOpacityThreshold", coreThreshold);
                setRuntime("Resolve", "temporalAA", temporalAA);
                setRuntime("Resolve", "resetSerial", resetId);
                std::vector<uint32_t> prevPx, currPx;
                double flickerAccum = 0.0;
                int flickerPairs = 0;
                for (int step = 0; step < 10; ++step) {
                    const float angle = float(step) * 0.008f; // subtle camera micro-orbit + sway
                    const auto cam = makeCamera({std::sin(angle) * 2.15f, 0.06f, std::cos(angle) * 2.15f},
                                                {0.0f, 0.02f, 0.0f});
                    setRuntime("VBuffer", "camera", cam);
                    setRuntime("Strands", "camera", cam);
                    setRuntime("Strands", "phase", double(step) * 0.16);
                    const bool readBack = (step >= 7);
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", readBack)),
                            preview.lastLog());
                    if (readBack) {
                        currPx = preview.pixels();
                        if (!prevPx.empty()) {
                            const auto* a = reinterpret_cast<const uint8_t*>(prevPx.data());
                            const auto* b = reinterpret_cast<const uint8_t*>(currPx.data());
                            double sum = 0.0;
                            for (size_t i = 0; i < size_t(kWidth) * kHeight * 4u; i += 4u) {
                                sum += (std::abs(int(b[i]) - int(a[i])) + std::abs(int(b[i + 1]) - int(a[i + 1])) +
                                        std::abs(int(b[i + 2]) - int(a[i + 2]))) /
                                       (3.0 * 255.0);
                            }
                            flickerAccum += sum / double(size_t(kWidth) * kHeight);
                            ++flickerPairs;
                        }
                        prevPx = currPx;
                    }
                }
                temporalFlickerMae = flickerPairs > 0 ? flickerAccum / double(flickerPairs) : 0.0;
                return currPx;
            };

            double noTaaFlicker = 0.0, naiveTaaFlicker = 0.0, layeredTaaFlicker = 0.0;
            const auto noTaaPx = runSwayCapture(false, false, 0.50f, 1, noTaaFlicker);
            const auto naiveTaaPx = runSwayCapture(true, true, 0.0f, 2, naiveTaaFlicker);
            const auto layeredTaaPx = runSwayCapture(true, true, 0.50f, 3, layeredTaaFlicker);

            // Capture BaseLayer & FringeLayer diagnostic visualizations on the final frame.
            setRuntime("VBuffer", "temporalJitter", false);
            setRuntime("Strands", "phase", 9.0 * 0.16);
            setRuntime("Fiber", "coreOpacityThreshold", 0.50f);
            setRuntime("Resolve", "temporalAA", false);
            setRuntime("Resolve", "fringeStrength", 0.0f);
            require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
            const auto baseOnlyPx = preview.pixels();
            setRuntime("Resolve", "fringeStrength", 1.0f);

            savePx(noTaaPx, "GroomTemporal_NoTAA.png");
            savePx(naiveTaaPx, "GroomTemporal_NaiveTAA.png");
            savePx(layeredTaaPx, "GroomTemporal_LayeredTAA.png");
            savePx(baseOnlyPx, "GroomTemporal_BaseLayerOnly.png");

            // Compute Naive vs Layered pixel difference on the moving portrait (highlights flyaway halo reduction).
            double naiveVsLayeredMae = 0.0;
            uint32_t flyawayChangedPx = 0;
            {
                const auto* a = reinterpret_cast<const uint8_t*>(naiveTaaPx.data());
                const auto* b = reinterpret_cast<const uint8_t*>(layeredTaaPx.data());
                std::vector<uint8_t> diff(size_t(kWidth) * kHeight * 4u, 255u);
                for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                    const size_t o = px * 4u;
                    double pxMax = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        const double d = std::abs(double(b[o + c]) - double(a[o + c])) / 255.0;
                        naiveVsLayeredMae += d;
                        pxMax = std::max(pxMax, d);
                        diff[o + c] = uint8_t(std::clamp(std::round(d * 6.0 * 255.0), 0.0, 255.0));
                    }
                    if (pxMax >= 2.0 / 255.0) { ++flyawayChangedPx; }
                }
                naiveVsLayeredMae /= double(size_t(kWidth) * kHeight * 3u);
                require(saveRgba8Png(context.outputDirectory / "GroomTemporal_NaiveVsLayered_Diff6x.png",
                                     diff.data(), kWidth, kHeight, log),
                        log);
            }

            // 3. Verify direct DLSS-SR (DLAA) + Post-DLSS Fringe Composite graph contract!
            RenderSampleLoadResult dlssSample;
            require(loadBuiltInRenderSample("groom-realtime-strands", dlssSample, log), log);
            dlssSample.graph.findNode("VBuffer")->properties["temporalJitter"] = true;
            dlssSample.graph.findNode("Deferred")->properties["exportUpscalerGuides"] = true;
            dlssSample.graph.findNode("Fiber")->properties["exportTemporalLayers"] = true;
            if (auto* existingResolve = dlssSample.graph.findNode("Resolve")) {
                require(dlssSample.graph.removeNode(existingResolve->id), "Remove default Resolve for DLSS path");
            }
            for (const auto& edge : dlssSample.graph.edges()) {
                if (edge.dstPass == "AutoExposure" && edge.dstField == "source") {
                    require(dlssSample.graph.removeEdge(edge.id), "Remove old AutoExposure.source edge");
                    break;
                }
            }
            if (!hasEdge(dlssSample.graph, "VBuffer", "rasterInfo", "Strands", "rasterInfo")) {
                require(dlssSample.graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire DLSS rasterInfo");
            }
            if (!hasEdge(dlssSample.graph, "Deferred", "motionVectors", "Fiber", "opaqueMotion")) {
                require(dlssSample.graph.addEdge("Deferred.motionVectors", "Fiber.opaqueMotion") != nullptr, "Wire DLSS opaqueMotion");
            }
            auto* dlssNode = dlssSample.graph.addNode(
                "StreamlineDLSSSRPass",
                "DLSSSR",
                {{"mode", "DLAA"}, {"useRasterCamera", true}},
                840.0f,
                160.0f);
            auto* postDlssComposite = dlssSample.graph.addNode(
                "StrandTemporalResolvePass",
                "FringeComposite",
                {{"temporalAA", false}},
                1040.0f,
                160.0f);
            require(dlssNode != nullptr && postDlssComposite != nullptr, "Add DLSSSR + FringeComposite nodes");
            require(dlssSample.graph.addEdge("Fiber.baseColor", "DLSSSR.inputColor") != nullptr, "Wire DLSSSR.inputColor");
            require(dlssSample.graph.addEdge("Fiber.depth", "DLSSSR.depth") != nullptr, "Wire DLSSSR.depth");
            require(dlssSample.graph.addEdge("Fiber.motionVectors", "DLSSSR.motionVectors") != nullptr, "Wire DLSSSR.motionVectors");
            require(dlssSample.graph.addEdge("VBuffer.rasterInfo", "DLSSSR.rasterInfo") != nullptr, "Wire DLSSSR.rasterInfo");
            require(dlssSample.graph.addEdge("DLSSSR.color", "FringeComposite.baseColor") != nullptr, "Wire Post-DLSS baseColor");
            require(dlssSample.graph.addEdge("Fiber.fringeColor", "FringeComposite.fringeColor") != nullptr, "Wire Post-DLSS fringe");
            require(dlssSample.graph.addEdge("FringeComposite.color", "AutoExposure.source") != nullptr, "Wire Post-DLSS output");
            dlssSample.graph.markDirty();

            std::vector<double> dlssTotalGpu, dlssNodeGpu, fringeCompGpu;
            for (uint32_t fIdx = 0; fIdx < 6; ++fIdx) {
                require(bool(preview.render(dlssSample.graph, kWidth, kHeight, "FinalBlit.color", fIdx == 5)),
                        preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty() && fIdx >= 2) {
                    const auto& stats = completed.back();
                    dlssTotalGpu.push_back(stats.gpuMilliseconds);
                    for (const auto& node : stats.nodes) {
                        if (node.name == "DLSSSR") { dlssNodeGpu.push_back(node.gpuMilliseconds); }
                        else if (node.name == "FringeComposite") { fringeCompGpu.push_back(node.gpuMilliseconds); }
                    }
                }
            }
            savePx(preview.pixels(), "GroomTemporal_DLAA_PostFringe.png");

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"layeredTaa",
                 {{"strandsGpuMedianMs", medianOf(strandsGpu)},
                  {"fiberGpuMedianMs", medianOf(fiberGpu)},
                  {"resolveGpuMedianMs", medianOf(resolveGpu)},
                  {"totalGpuMedianMs", medianOf(totalGpu)}}},
                {"swayFlickerMae",
                 {{"noTaa", noTaaFlicker},
                  {"naiveTaa", naiveTaaFlicker},
                  {"layeredTaa", layeredTaaFlicker},
                  {"naiveVsLayeredMae", naiveVsLayeredMae},
                  {"flyawayChangedPixelsGe2", flyawayChangedPx}}},
                {"dlssDlaaPostFringe",
                 {{"dlssGpuMedianMs", medianOf(dlssNodeGpu)},
                  {"fringeCompositeGpuMedianMs", medianOf(fringeCompGpu)},
                  {"totalGpuMedianMs", medianOf(dlssTotalGpu)}}},
            };
            std::ofstream(context.outputDirectory / "GroomTemporalAABenchmark.json") << report.dump(2);

            require(medianOf(resolveGpu) < 1.0,
                    "StrandTemporalResolvePass too slow at 1080p: " + std::to_string(medianOf(resolveGpu)) + " ms");
            require(layeredTaaFlicker < noTaaFlicker,
                    "Layered Hair-TAA did not reduce frame-to-frame shimmer under motion (noTaa=" +
                        std::to_string(noTaaFlicker) + ", layered=" + std::to_string(layeredTaaFlicker) + ")");
            require(flyawayChangedPx > 1000u,
                    "Expected measurable flyaway separation between Naive and Layered TAA");
            return RHITestResult::pass("Groom Temporal Layered AA + DLAA Post-Fringe benchmark recorded");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomTemporalAABenchmarkTest);

class GroomSubsystemMultiInstanceTest final : public RHITest
{
public:
    GroomSubsystemMultiInstanceTest()
    {
        name = "groom_subsystem_multi_instance";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            auto makeTranslation = [](float x, float y, float z) {
                float4x4 m = float4x4::Identity();
                m.SetupByTranslation(float3(x, y, z));
                return m;
            };

            // 1. Copy tiny self-contained glTF fixture into test output dir so save/load sidecar stays isolated.
            std::filesystem::create_directories(context.outputDirectory);
            const auto hostGltfPath = std::filesystem::absolute(context.outputDirectory / "GroomHostBoxes.gltf");
            const auto hostSidecarPath = scene::SceneDocument::sidecarPathForSource(hostGltfPath);
            std::error_code ec;
            std::filesystem::remove(hostSidecarPath, ec);
            std::filesystem::copy_file(
                std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/MeshDistanceField/BoxInstances.gltf",
                hostGltfPath,
                std::filesystem::copy_options::overwrite_existing);

            // Create a reusable strand clump fixture centered around the origin.
            const auto strandFixturePath =
                std::filesystem::absolute(context.outputDirectory / "MultiInstanceClump.strands.json");
            nlohmann::json strandAsset{
                {"version", 1},
                {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                {"materials", {"asset://Materials/HairLibrary/JetBlackHair.material"}},
                {"strands", nlohmann::json::array()},
            };
            constexpr uint32_t kFixtureStrands = 12u;
            constexpr uint32_t kSegmentsPerStrand = 4u;
            for (uint32_t s = 0; s < kFixtureStrands; ++s) {
                const float xOff = -0.18f + (0.36f * float(s) / float(kFixtureStrands - 1u));
                nlohmann::json pts = nlohmann::json::array();
                for (uint32_t p = 0; p <= kSegmentsPerStrand; ++p) {
                    const float t = float(p) / float(kSegmentsPerStrand);
                    pts.push_back({
                        {"position", {xOff, 0.30f - 0.60f * t, 0.0f}},
                        {"radius", 0.028f},
                    });
                }
                strandAsset["strands"].push_back({
                    {"id", 100u + s},
                    {"material", 0},
                    {"opacity", 0.92f},
                    {"points", std::move(pts)},
                });
            }
            std::ofstream(strandFixturePath) << strandAsset.dump(2);

            scene::SceneDocument document;
            require(document.load(hostGltfPath), "Failed to load isolated BoxInstances.gltf host scene");
            require(!document.renderNodes().empty(), "Expected at least one RenderNode in BoxInstances.gltf");
            require(document.setRenderNodeWorldTransform(0, makeTranslation(0.45f, 0.0f, 0.0f)),
                    "Failed to place host RenderNode 0");

            // Validate boundary rejections on SceneDocument groom mutators.
            {
                scene::GroomInstance badId;
                badId.id = 0;
                badId.assetPath = strandFixturePath;
                require(!document.setGroomInstance(badId), "GroomInstance with id=0 should be rejected");

                scene::GroomInstance badPath;
                badPath.id = 99;
                require(!document.setGroomInstance(badPath), "GroomInstance with empty assetPath should be rejected");

                scene::GroomInstance badNode;
                badNode.id = 99;
                badNode.assetPath = strandFixturePath;
                badNode.attachedRenderNode = 9999;
                require(!document.setGroomInstance(badNode), "GroomInstance with out-of-range attachedRenderNode should be rejected");

                scene::GroomInstance badLod;
                badLod.id = 99;
                badLod.assetPath = strandFixturePath;
                badLod.lodBias = std::numeric_limits<float>::quiet_NaN();
                require(!document.setGroomInstance(badLod), "GroomInstance with NaN lodBias should be rejected");
            }

            scene::GroomInstance leftGroom;
            leftGroom.id = 1;
            leftGroom.name = "LeftGroom";
            leftGroom.assetPath = strandFixturePath;
            leftGroom.localTransform = makeTranslation(-0.45f, 0.0f, 0.0f);
            leftGroom.attachedRenderNode = scene::kInvalidSceneIndex;
            leftGroom.lodBias = 1.25f;
            leftGroom.densityScale = 1.0f;
            leftGroom.visible = true;

            scene::GroomInstance rightGroom;
            rightGroom.id = 2;
            rightGroom.name = "RightAttachedGroom";
            rightGroom.assetPath = strandFixturePath;
            rightGroom.localTransform = float4x4::Identity();
            rightGroom.attachedRenderNode = 0;
            rightGroom.lodBias = 1.0f;
            rightGroom.densityScale = 1.0f;
            rightGroom.visible = true;

            require(document.setGroomInstance(leftGroom), "Failed to add left GroomInstance");
            require(document.setGroomInstance(rightGroom), "Failed to add right GroomInstance");
            require(document.groomInstances().size() == 2u, "Expected 2 authored groom instances");

            const float4x4 rightWorld = document.groomInstanceWorldMatrix(document.groomInstances()[1]);
            const float4 rightOrigin = rightWorld * float4(0.0f, 0.0f, 0.0f, 1.0f);
            require(std::abs(rightOrigin.x - 0.45f) < 1e-4f && std::abs(rightOrigin.y) < 1e-4f,
                    "Attached GroomInstance did not inherit RenderNode worldMatrix");

            // Verify SceneDocument save/load JSON sidecar round-trip for world.grooms.
            std::string saveMessage;
            require(document.save(saveMessage), "SceneDocument::save failed: " + saveMessage);
            require(!document.dirty(), "SceneDocument should be clean after save");
            {
                scene::SceneDocument reloaded;
                require(reloaded.load(hostGltfPath), "SceneDocument reload failed after saving grooms");
                require(reloaded.groomInstances().size() == 2u, "Reloaded SceneDocument lost groom instances");
                const auto& r0 = reloaded.groomInstances()[0];
                const auto& r1 = reloaded.groomInstances()[1];
                require(r0.id == 1u && r0.name == "LeftGroom" && r0.attachedRenderNode == scene::kInvalidSceneIndex &&
                            std::abs(r0.lodBias - 1.25f) < 1e-5f && r0.visible,
                        "Reloaded LeftGroom mismatch");
                require(r1.id == 2u && r1.name == "RightAttachedGroom" && r1.attachedRenderNode == 0 && r1.visible,
                        "Reloaded RightAttachedGroom mismatch");
            }

            // 2. Render both instances via GroomSubsystem + StrandVisibilityPass(useSceneGrooms=true).
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto& vp = sample.graph.findNode("Strands")->properties;
            vp["useSceneGrooms"] = true;
            vp["capacity"] = 4;
            vp["amplitude"] = 0.0;
            sample.graph.findNode("Fiber")->properties["shadows"] = false;
            sample.graph.findNode("Fiber")->properties["lightIntensity"] = 5.0;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize multi-instance groom preview");
            preview.bindRuntimeScene(&document);
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;

            auto captureFloats = [&](const char* output) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, output)), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        std::string("Unexpected float readback size for ") + output);
                std::vector<float> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                return out;
            };
            auto captureCounts = [&]() {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "Strands.counts")), preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        "Unexpected Strands.counts readback size");
                std::vector<uint32_t> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                return out;
            };
            struct HalfStats {
                uint32_t leftPx = 0;
                uint32_t rightPx = 0;
                double leftLumSum = 0.0;
                double rightLumSum = 0.0;
                double rightYSum = 0.0;
            };
            auto analyzeHalves = [&](const std::vector<float>& rgba) {
                HalfStats st{};
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const size_t idx = (size_t(y) * kWidth + x) * 4u;
                        const float alpha = rgba[idx + 3u];
                        if (alpha > 0.1f) {
                            const double lum = 0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1u] + 0.0722 * rgba[idx + 2u];
                            if (x < kWidth / 2u) {
                                ++st.leftPx;
                                st.leftLumSum += lum;
                            }
                            else {
                                ++st.rightPx;
                                st.rightLumSum += lum;
                                st.rightYSum += double(y);
                            }
                        }
                    }
                }
                return st;
            };

            const auto colorFrame1 = captureFloats("Fiber.color");
            const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
            require(groomSub != nullptr, "GroomSubsystem was not activated by StrandVisibilityPass(useSceneGrooms=true)");
            {
                const auto& snap = groomSub->snapshot();
                require(snap.valid(), "GroomSnapshot should be valid after frame 1");
                require(snap.visibleInstanceCount == 2u, "Expected 2 visible groom instances in snapshot");
                require(snap.segmentCount == 2u * kFixtureStrands * kSegmentsPerStrand,
                        "Unexpected combined multi-instance segment count: " + std::to_string(snap.segmentCount));
                require(snap.assetCacheMisses == 1u && snap.assetCacheHits >= 1u,
                        "Expected shared StrandAsset cache hit across 2 instances (misses=" +
                            std::to_string(snap.assetCacheMisses) + ", hits=" + std::to_string(snap.assetCacheHits) + ")");
                require(snap.geometryUploadCount == 1u && snap.materialUploadCount == 1u,
                        "Expected exactly 1 geometry + 1 material upload on frame 1");
            }
            const HalfStats stats1 = analyzeHalves(colorFrame1);
            require(stats1.leftPx > 200u && stats1.rightPx > 200u,
                    "Expected both left and right groom instances visible (left=" + std::to_string(stats1.leftPx) +
                        ", right=" + std::to_string(stats1.rightPx) + ")");
            const double leftLumBefore = stats1.leftLumSum / double(stats1.leftPx);
            const double rightLumBefore = stats1.rightLumSum / double(stats1.rightPx);
            const double rightCenterYBefore = stats1.rightYSum / double(stats1.rightPx);

            // Clean frame 2: zero redundant GPU uploads.
            (void)captureFloats("Fiber.color");
            {
                const auto& snap = groomSub->snapshot();
                require(snap.geometryUploadCount == 1u && snap.materialUploadCount == 1u,
                        "Clean frame triggered redundant GroomSubsystem GPU upload");
            }

            // 3. Material-only override on RightAttachedGroom: zero geometry re-upload, brighter right hair.
            const uint64_t geomRevBeforeMat = document.groomGeometryRevision();
            const uint64_t matRevBeforeMat = document.groomMaterialRevision();
            rightGroom.materialOverrides = {"asset://Materials/HairLibrary/SilverWhiteHair.material"};
            require(document.setGroomInstance(rightGroom), "Failed to apply material override on RightAttachedGroom");
            require(document.groomGeometryRevision() == geomRevBeforeMat,
                    "Material-only override must not bump groomGeometryRevision");
            require(document.groomMaterialRevision() == matRevBeforeMat + 1u,
                    "Material-only override must bump groomMaterialRevision");

            const auto colorFrame3 = captureFloats("Fiber.color");
            {
                const auto& snap = groomSub->snapshot();
                require(snap.geometryUploadCount == 1u,
                        "Material-only override must NOT re-upload segmentsBuffer (geomUploads=" +
                            std::to_string(snap.geometryUploadCount) + ")");
                require(snap.materialUploadCount == 2u,
                        "Material-only override should increment materialUploadCount to 2");
            }
            const HalfStats stats3 = analyzeHalves(colorFrame3);
            require(stats3.leftPx > 200u && stats3.rightPx > 200u, "Both grooms should remain visible after material override");
            const double leftLumAfter = stats3.leftLumSum / double(stats3.leftPx);
            const double rightLumAfter = stats3.rightLumSum / double(stats3.rightPx);
            require(rightLumAfter > rightLumBefore * 1.5,
                    "SilverWhiteHair override did not brighten right groom (before=" + std::to_string(rightLumBefore) +
                        ", after=" + std::to_string(rightLumAfter) + ")");
            require(std::abs(leftLumAfter - leftLumBefore) < 0.02,
                    "Left groom luminance changed unexpectedly when overriding only right groom");

            // 4. Move attached RenderNode 0 upward: right groom follows node & emits non-zero motion.
            require(document.setRenderNodeWorldTransform(0, makeTranslation(0.45f, 0.35f, 0.0f)),
                    "Failed to move attached RenderNode 0");
            const auto motionFrame4 = captureFloats("Fiber.motion");
            {
                const auto& snap = groomSub->snapshot();
                require(snap.geometryUploadCount == 2u,
                        "Moving attached RenderNode should upload updated geometry (geomUploads=" +
                            std::to_string(snap.geometryUploadCount) + ")");
                require(snap.materialUploadCount == 2u,
                        "Moving attached RenderNode must NOT redundantly re-upload materialsBuffer");
            }
            const auto colorFrame5 = captureFloats("Fiber.color"); // settle frame (node stationary at new pose)
            const HalfStats stats5 = analyzeHalves(colorFrame5);
            require(stats5.rightPx > 200u, "Moved right groom should remain visible");
            const double rightCenterYAfter = stats5.rightYSum / double(stats5.rightPx);
            require(rightCenterYAfter < rightCenterYBefore - 10.0,
                    "Attached groom did not move upward with RenderNode (yBefore=" +
                        std::to_string(rightCenterYBefore) + ", yAfter=" + std::to_string(rightCenterYAfter) + ")");

            float maxLeftMotion = 0.0f;
            float maxRightMotionY = 0.0f;
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const size_t idx = (size_t(y) * kWidth + x) * 4u;
                    const float m = std::hypot(motionFrame4[idx], motionFrame4[idx + 1u]);
                    if (x < kWidth / 2u) {
                        maxLeftMotion = std::max(maxLeftMotion, m);
                    }
                    else {
                        maxRightMotionY = std::max(maxRightMotionY, std::abs(motionFrame4[idx + 1u]));
                    }
                }
            }
            require(maxRightMotionY > 0.01f,
                    "Expected non-zero vertical motion on moved attached groom (maxRightMotionY=" +
                        std::to_string(maxRightMotionY) + ")");
            require(maxLeftMotion < 1e-4f,
                    "Static left groom reported unexpected motion (" + std::to_string(maxLeftMotion) + ")");

            // Steady clean frame after settle: zero uploads.
            const uint64_t geomUploadsAfterSettle = groomSub->snapshot().geometryUploadCount;
            (void)captureFloats("Fiber.color");
            require(groomSub->snapshot().geometryUploadCount == geomUploadsAfterSettle,
                    "Steady frame after motion settle triggered redundant geometry upload");

            // 5. Toggle visibility: hide left groom, then hide right groom (0-segment empty frame).
            require(document.setGroomInstanceVisible(1, false), "Failed to hide LeftGroom");
            const auto colorLeftHidden = captureFloats("Fiber.color");
            const HalfStats statsLeftHidden = analyzeHalves(colorLeftHidden);
            require(statsLeftHidden.leftPx == 0u && statsLeftHidden.rightPx > 200u,
                    "Hiding LeftGroom should leave only RightAttachedGroom visible");
            require(groomSub->snapshot().visibleInstanceCount == 1u, "Expected 1 visible instance after hiding LeftGroom");

            require(document.setGroomInstanceVisible(2, false), "Failed to hide RightAttachedGroom");
            const auto countsEmpty = captureCounts();
            uint32_t nonZeroCounts = 0u;
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                if (countsEmpty[px * 4u] != 0u) {
                    ++nonZeroCounts;
                }
            }
            require(nonZeroCounts == 0u, "All-hidden groom frame should produce 0 covered hair pixels");
            require(groomSub->snapshot().visibleInstanceCount == 0u && groomSub->snapshot().segmentCount == 0u,
                    "All-hidden groom snapshot should report 0 instances and 0 segments");

            return RHITestResult::pass("GroomSubsystem multi-instance hosting, dirty tracking, and SceneDocument round-trip passed");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomSubsystemMultiInstanceTest);

class GroomUsdMgrmV2PipelineTest final : public RHITest
{
public:
    GroomUsdMgrmV2PipelineTest()
    {
        name = "groom_usd_mgrm_v2_pipeline";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };

            std::filesystem::create_directories(context.outputDirectory);
            const auto usdaPath = std::filesystem::absolute(context.outputDirectory / "UsdGroomTest.usda");
            const auto cookedManifestPath = std::filesystem::absolute(context.outputDirectory / "UsdGroomTest.strands.json");

            // Author a .usda scene with a scalp quad and 16 cubic pinned catmullRom strands (in meters, Y-up).
            {
                std::ostringstream usda;
                usda << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1.0\n)\n\n";
                usda << "def Xform \"GroomRoot\"\n{\n";
                usda << "    def Mesh \"Scalp\"\n    {\n";
                usda << "        int[] faceVertexCounts = [4]\n";
                usda << "        int[] faceVertexIndices = [0, 1, 2, 3]\n";
                usda << "        point3f[] points = [(-0.6, 0.4, -0.2), (0.6, 0.4, -0.2), (0.6, 0.4, 0.2), (-0.6, 0.4, 0.2)]\n";
                usda << "    }\n\n";
                usda << "    def BasisCurves \"HairStrands\"\n    {\n";
                usda << "        uniform token type = \"cubic\"\n";
                usda << "        uniform token basis = \"catmullRom\"\n";
                usda << "        uniform token wrap = \"pinned\"\n";
                usda << "        int[] curveVertexCounts = [";
                constexpr uint32_t kCurves = 16u;
                for (uint32_t i = 0; i < kCurves; ++i) {
                    if (i > 0u) { usda << ", "; }
                    usda << "4";
                }
                usda << "]\n";
                usda << "        point3f[] points = [\n";
                for (uint32_t i = 0; i < kCurves; ++i) {
                    const float x = -0.48f + 0.96f * float(i) / float(kCurves - 1u);
                    const float z = (i & 1u) ? 0.04f : -0.04f;
                    usda << "            (" << x << ", 0.40, " << z << "), "
                         << "(" << (x * 1.04f) << ", 0.15, " << (z + 0.03f) << "), "
                         << "(" << (x * 1.08f) << ", -0.15, " << (z + 0.01f) << "), "
                         << "(" << (x * 1.12f) << ", -0.42, " << z << ")";
                    if (i + 1u < kCurves) { usda << ","; }
                    usda << "\n";
                }
                usda << "        ]\n";
                usda << "        float[] widths = [0.056] (interpolation = \"constant\")\n";
                usda << "    }\n";
                usda << "}\n";
                std::ofstream(usdaPath, std::ios::trunc) << usda.str();
            }

            std::string error;
            scene::UsdGroomImportOptions importOpts;
            importOpts.defaultMaterials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
            importOpts.cubicSubdivisionsPerSegment = 4u;
            importOpts.autoGuideRatio = 0.25f;
            importOpts.generateGuidesIfMissing = true;
            importOpts.bindToScalpMesh = true;

            scene::UsdGroomImportResult imported;
            require(scene::importUsdGroom(usdaPath, importOpts, imported, error), error);
            require(imported.importedCurveCount == 16u, "Expected 16 imported USD curves");
            require(imported.importedGuideCount == 4u, "Expected 4 auto-generated guides");
            require(imported.importedScalpTriangles == 2u, "Expected 2 scalp triangles");
            require(imported.asset.hasGuides() && imported.asset.hasScalpBindings(),
                    "Imported USD groom missing guides or scalp bindings");

            require(scene::saveStrandAsset(cookedManifestPath, imported.asset, error), error);

            // Mount cooked .mgrm v2 asset as a SceneDocument GroomInstance and render via GroomSubsystem.
            scene::SceneDocument document;
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "UsdImportedGroom";
            inst.assetPath = cookedManifestPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to attach cooked .mgrm v2 GroomInstance");

            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto& vp = sample.graph.findNode("Strands")->properties;
            vp["useSceneGrooms"] = true;
            vp["capacity"] = 4;
            vp["amplitude"] = 0.0;
            sample.graph.findNode("Fiber")->properties["shadows"] = false;
            sample.graph.findNode("Fiber")->properties["lightIntensity"] = 4.5;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize USD/.mgrm v2 groom preview");
            preview.bindRuntimeScene(&document);
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;
            require(bool(preview.render(sample.graph, kWidth, kHeight, "Fiber.color")), preview.lastLog());
            require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
            require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u, "Unexpected Fiber.color size");

            std::vector<float> rgba(size_t(kWidth) * kHeight * 4u);
            std::memcpy(rgba.data(), preview.readbackBytes().data(), preview.readbackBytes().size());

            uint32_t coveredPx = 0u;
            double lumSum = 0.0;
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                const float r = rgba[px * 4u + 0u];
                const float g = rgba[px * 4u + 1u];
                const float b = rgba[px * 4u + 2u];
                const float a = rgba[px * 4u + 3u];
                require(std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && std::isfinite(a),
                        "Nonfinite pixel from USD/.mgrm v2 groom render");
                if (a > 0.1f) {
                    ++coveredPx;
                    lumSum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                }
            }
            const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
            require(groomSub != nullptr && groomSub->snapshot().valid(), "GroomSubsystem snapshot invalid");
            require(groomSub->snapshot().segmentCount == imported.asset.segmentCount,
                    "GroomSubsystem segmentCount mismatch with cooked .mgrm v2 asset");
            require(coveredPx > 500u && (lumSum / double(coveredPx)) > 0.05,
                    "USD/.mgrm v2 groom render produced insufficient coverage/radiance (coveredPx=" +
                        std::to_string(coveredPx) + ")");

            return RHITestResult::pass("USD BasisCurves -> .mgrm v2 -> GroomSubsystem live GPU render passed");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomUsdMgrmV2PipelineTest);

class GroomXpbdSimulationTest final : public RHITest
{
public:
    GroomXpbdSimulationTest()
    {
        name = "groom_xpbd_simulation_and_interpolation";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };

            std::filesystem::create_directories(context.outputDirectory);
            const auto cookedManifest = std::filesystem::absolute(context.outputDirectory / "XpbdCurtain.strands.json");

            // Build a 24-strand vertical curtain hanging from y=+0.45 to y=-0.35 (8 segments/strand, 4 guides).
            scene::StrandAsset curtain;
            curtain.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
            curtain.materials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
            constexpr uint32_t kStrands = 24u;
            constexpr uint32_t kPtsPerStrand = 9u;
            for (uint32_t s = 0; s < kStrands; ++s) {
                const float x = -0.18f + 0.36f * float(s) / float(kStrands - 1u);
                scene::NativeStrand st;
                st.id = 10u + s;
                st.material = 0u;
                st.opacity = 0.92f;
                st.normal = {0.0f, 0.0f, 1.0f};
                for (uint32_t p = 0; p < kPtsPerStrand; ++p) {
                    const float t = float(p) / float(kPtsPerStrand - 1u);
                    const std::array<float, 3> pos{x, 0.45f - 0.80f * t, 0.0f};
                    st.points.push_back({pos, pos, 0.022f});
                }
                curtain.segmentCount += (kPtsPerStrand - 1u);
                curtain.strands.push_back(std::move(st));
            }
            std::string error;
            scene::GroomGuideBuildOptions gOpts;
            gOpts.guideRatio = 0.17f; // 4 guides
            require(scene::buildGroomGuides(curtain, gOpts, error), error);
            require(curtain.guides.size() == 4u && curtain.hasGuides(), "Expected 4 FPS guides on curtain");
            require(scene::saveStrandAsset(cookedManifest, curtain, error), error);

            scene::SceneDocument document;
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "XpbdCurtain";
            inst.assetPath = cookedManifest;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to add XpbdCurtain GroomInstance");

            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto* simNode = sample.graph.addNode(
                "GroomSimulateGuidesPass",
                "SimGuides",
                {{"substeps", 4},
                 {"constraintIters", 2},
                 {"deltaTime", 1.0f / 60.0f},
                 {"gravity", {0.0f, -9.81f, 0.0f}},
                 {"wind", {18.0f, 0.0f, 0.0f}},
                 {"windTurbulence", 0.0f},
                 {"damping", 1.2f},
                 {"stretchCompliance", 0.0f},
                 {"bendCompliance", 0.0005f},
                 {"rootStiffness", 1.5f},
                 {"resetSerial", 0}},
                -420.0f,
                0.0f);
            auto* interpNode = sample.graph.addNode(
                "GroomInterpolateStrandsPass",
                "InterpStrands",
                {{"clumpScale", 0.0f}},
                -210.0f,
                0.0f);
            require(simNode != nullptr && interpNode != nullptr, "Failed to add XPBD simulation nodes");
            require(sample.graph.addEdge("SimGuides.guideState", "InterpStrands.guideState") != nullptr,
                    "Wire SimGuides -> InterpStrands");
            require(sample.graph.addEdge("InterpStrands.segments", "Strands.simulatedSegments") != nullptr,
                    "Wire InterpStrands -> Strands.simulatedSegments");

            auto& vp = sample.graph.findNode("Strands")->properties;
            vp["useSceneGrooms"] = true;
            vp["capacity"] = 4;
            vp["amplitude"] = 0.0;
            sample.graph.findNode("Fiber")->properties["shadows"] = false;
            sample.graph.findNode("Fiber")->properties["lightIntensity"] = 4.5;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize XPBD simulation preview");
            preview.bindRuntimeScene(&document);
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;

            auto captureFloats = [&](const char* output) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, output)), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        std::string("Unexpected readback size for ") + output);
                std::vector<float> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) {
                    require(std::isfinite(v), std::string("Nonfinite value in ") + output);
                }
                return out;
            };

            struct CurtainMetrics {
                uint32_t coveredPx = 0;
                double rootMeanX = 0.0;
                double tipMeanX = 0.0;
                uint32_t colliderBoxPx = 0;
            };
            auto measureCurtain = [&](const std::vector<float>& rgba) {
                CurtainMetrics m{};
                uint32_t rootPx = 0u, tipPx = 0u;
                // Root sits near top (y in [25..55]), tip near bottom (y in [85..135]);
                // Collider at world (0.28, -0.05, 0) radius 0.20 projects roughly to x in [142..182], y in [65..105].
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const float a = rgba[(size_t(y) * kWidth + x) * 4u + 3u];
                        if (a > 0.1f) {
                            ++m.coveredPx;
                            if (y >= 25u && y <= 55u) {
                                m.rootMeanX += double(x);
                                ++rootPx;
                            }
                            if (y >= 85u && y <= 140u) {
                                m.tipMeanX += double(x);
                                ++tipPx;
                            }
                            if (x >= 145u && x <= 178u && y >= 70u && y <= 102u) {
                                ++m.colliderBoxPx;
                            }
                        }
                    }
                }
                if (rootPx > 0u) { m.rootMeanX /= double(rootPx); }
                if (tipPx > 0u) { m.tipMeanX /= double(tipPx); }
                return m;
            };

            // Frame 0: reset frame -> rest pose, zero motion.
            const auto restColor = captureFloats("Fiber.color");
            const CurtainMetrics restM = measureCurtain(restColor);
            require(restM.coveredPx > 500u, "Expected visible curtain on rest frame");
            const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
            require(groomSub != nullptr && groomSub->snapshot().hasSimulationData(),
                    "GroomSubsystem did not upload GPU guide/binding simulation buffers");

            // Step 12 frames under strong +X wind: verify tip swings right while root stays pinned, and motion is non-zero.
            std::vector<float> windColor;
            std::vector<float> windMotion;
            for (int f = 0; f < 10; ++f) {
                windColor = captureFloats("Fiber.color");
            }
            windMotion = captureFloats("Fiber.motion");
            windColor = captureFloats("Fiber.color");

            const CurtainMetrics windM = measureCurtain(windColor);
            require(windM.coveredPx > 400u, "Wind-deflected curtain lost visibility");
            require(std::abs(windM.rootMeanX - restM.rootMeanX) < 6.0,
                    "Pinned root drifted excessively (restX=" + std::to_string(restM.rootMeanX) +
                        ", windX=" + std::to_string(windM.rootMeanX) + ")");
            require(windM.tipMeanX > restM.tipMeanX + 14.0,
                    "XPBD wind did not swing hair tip rightward (restTipX=" + std::to_string(restM.tipMeanX) +
                        ", windTipX=" + std::to_string(windM.tipMeanX) + ")");

            float maxMotionX = 0.0f;
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                maxMotionX = std::max(maxMotionX, std::abs(windMotion[px * 4u + 0u]));
            }
            require(maxMotionX > 0.05f,
                    "Expected non-zero true double-buffered motion from XPBD simulation (maxMotionX=" +
                        std::to_string(maxMotionX) + ")");

            // Reset simulation and place a sphere collider blocking the +X swing path!
            require(sample.graph.setNodeRuntimeProperty(simNode->id, "resetSerial", 1), "Set resetSerial=1");
            simNode->properties["colliders"] = nlohmann::json::array({
                {{"center", {0.28f, -0.05f, 0.0f}}, {"radius", 0.22f}},
            });
            sample.graph.markDirty();
            for (int f = 0; f < 13; ++f) {
                windColor = captureFloats("Fiber.color");
            }
            const CurtainMetrics colM = measureCurtain(windColor);
            require(colM.coveredPx > 400u, "Collided curtain lost visibility");
            require(colM.colliderBoxPx < windM.colliderBoxPx,
                    "Sphere collider did not push simulated strands out of its interior (uncollidedPx=" +
                        std::to_string(windM.colliderBoxPx) + ", collidedPx=" + std::to_string(colM.colliderBoxPx) + ")");

            return RHITestResult::pass("GPU XPBD Guide simulation, collider exclusion, and 3-guide interpolation passed");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomXpbdSimulationTest);

class GroomXpbd15kBenchmarkTest final : public RHITest
{
public:
    GroomXpbd15kBenchmarkTest()
    {
        name = "groom_xpbd_15k_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            std::string log;
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands", sample, log), log);
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene: " + sample.desc.scenePath);

            // Load ChestnutLob (15,442 strands / 249,117 segments), synthesize 463 FPS guides, and save .mgrm v2.
            const auto srcStrandPath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                sample.graph.findNode("Strands")->properties.value("path", std::string());
            scene::StrandAsset asset;
            std::string assetErr;
            require(scene::loadStrandAsset(srcStrandPath, asset, assetErr), assetErr);
            scene::GroomGuideBuildOptions gOpts;
            gOpts.guideRatio = 0.03f;
            gOpts.maxGuides = 512u;
            require(scene::buildGroomGuides(asset, gOpts, assetErr), assetErr);

            std::filesystem::create_directories(context.outputDirectory);
            const auto cookedV2Path = std::filesystem::absolute(context.outputDirectory / "ChestnutLobV2.strands.json");
            require(scene::saveStrandAsset(cookedV2Path, asset, assetErr), assetErr);

            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "ChestnutLobV2";
            inst.assetPath = cookedV2Path;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount ChestnutLobV2 GroomInstance");

            auto* simNode = sample.graph.findNode("SimGuides");
            if (simNode == nullptr) {
                simNode = sample.graph.addNode(
                    "GroomSimulateGuidesPass",
                    "SimGuides",
                    {{"substeps", 4},
                     {"constraintIters", 2},
                     {"deltaTime", 1.0f / 60.0f},
                     {"gravity", {0.0f, -9.81f, 0.0f}},
                     {"wind", {2.5f, 0.0f, 0.6f}},
                     {"windTurbulence", 0.45f},
                     {"damping", 3.5f},
                     {"stretchCompliance", 0.0f},
                     {"bendCompliance", 0.0008f},
                     {"rootStiffness", 16.0f},
                     {"colliders", nlohmann::json::array({{{"p0", {0.0f, 0.14f, 0.0f}}, {"r0", 0.11f},
                                                           {"p1", {0.0f, 0.30f, -0.01f}}, {"r1", 0.115f}}})}},
                    -420.0f,
                    160.0f);
            }
            auto* interpNode = sample.graph.findNode("InterpStrands");
            if (interpNode == nullptr) {
                interpNode = sample.graph.addNode(
                    "GroomInterpolateStrandsPass",
                    "InterpStrands",
                    {{"maxSegments", 262144}, {"clumpScale", 0.0f}},
                    -210.0f,
                    160.0f);
                require(simNode != nullptr && interpNode != nullptr, "Add SimGuides + InterpStrands nodes");
                require(sample.graph.addEdge("SimGuides.guideState", "InterpStrands.guideState") != nullptr,
                        "Wire SimGuides -> InterpStrands");
                require(sample.graph.addEdge("InterpStrands.segments", "Strands.simulatedSegments") != nullptr,
                        "Wire InterpStrands -> Strands");
            }

            auto& strandsProps = sample.graph.findNode("Strands")->properties;
            strandsProps["useSceneGrooms"] = true;
            strandsProps["maxSegments"] = 262144;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false)), "Initialize 15K XPBD benchmark preview");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920u;
            constexpr uint32_t kHeight = 1080u;
            constexpr uint32_t kWarmup = 12u;
            constexpr uint32_t kSamples = 24u;

            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            std::vector<double> simMs, interpMs, strandsMs, fiberMs, totalMs;
            for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
                require(bool(preview.render(sample.graph, kWidth, kHeight, "FinalBlit.color", i == kWarmup + kSamples - 1u)),
                        preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty() && i >= kWarmup) {
                    const auto& st = completed.back();
                    totalMs.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "SimGuides") { simMs.push_back(n.gpuMilliseconds); }
                        else if (n.name == "InterpStrands") { interpMs.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Strands") { strandsMs.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Fiber") { fiberMs.push_back(n.gpuMilliseconds); }
                    }
                }
            }

            const double simMed = medianOf(simMs);
            const double interpMed = medianOf(interpMs);
            const double strandsMed = medianOf(strandsMs);
            const double fiberMed = medianOf(fiberMs);
            const double totalMed = medianOf(totalMs);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"renderStrands", asset.strands.size()},
                {"renderSegments", asset.segmentCount},
                {"guideCount", asset.guides.size()},
                {"guideSegments", asset.guideSegmentCount},
                {"simGuidesGpuMedianMs", simMed},
                {"interpStrandsGpuMedianMs", interpMed},
                {"simPlusInterpGpuMedianMs", simMed + interpMed},
                {"strandsGpuMedianMs", strandsMed},
                {"fiberGpuMedianMs", fiberMed},
                {"totalGpuMedianMs", totalMed},
            };
            std::ofstream(context.outputDirectory / "GroomXpbd15kBenchmark.json") << report.dump(2);

            require(simMed + interpMed < 1.5,
                    "15K XPBD simulation + interpolation exceeded 1.5 ms budget: sim=" +
                        std::to_string(simMed) + " ms, interp=" + std::to_string(interpMed) + " ms");

            return RHITestResult::pass(
                "15K XPBD benchmark: SimGuides=" + std::to_string(simMed) + " ms, InterpStrands=" +
                std::to_string(interpMed) + " ms, Total=" + std::to_string(totalMed) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomXpbd15kBenchmarkTest);

class GroomMeshShaderPpllParityTest final : public RHITest
{
public:
    GroomMeshShaderPpllParityTest()
    {
        name = "groom_mesh_shader_ppll_parity";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };

            std::string log;
            RenderSampleLoadResult computeSample, meshSample;
            require(loadBuiltInRenderSample("native-strands", computeSample, log), log);
            require(loadBuiltInRenderSample("native-strands", meshSample, log), log);

            computeSample.graph.findNode("Strands")->properties["capacity"] = 8;
            computeSample.graph.findNode("Strands")->properties["rasterMode"] = "compute";
            computeSample.graph.findNode("Strands")->properties["amplitude"] = 0.0;
            computeSample.graph.findNode("Fiber")->properties["shadows"] = true;
            computeSample.graph.markDirty();

            meshSample.graph.findNode("Strands")->properties["capacity"] = 8;
            meshSample.graph.findNode("Strands")->properties["rasterMode"] = "meshShader";
            meshSample.graph.findNode("Strands")->properties["ppllNodeBudget"] = 1048576;
            meshSample.graph.findNode("Strands")->properties["amplitude"] = 0.0;
            meshSample.graph.findNode("Fiber")->properties["shadows"] = true;
            meshSample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize Mesh Shader PPLL parity preview");
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;

            auto captureFloats = [&](RenderGraph& graph, const char* output) {
                require(bool(preview.render(graph, kWidth, kHeight, output)), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        std::string("Unexpected float readback size for ") + output);
                std::vector<float> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) {
                    require(std::isfinite(v), std::string("Nonfinite value in ") + output);
                }
                return out;
            };

            const auto computeColor = captureFloats(computeSample.graph, "Fiber.color");
            const auto meshColor = captureFloats(meshSample.graph, "Fiber.color");

            uint32_t computeCovered = 0u, meshCovered = 0u;
            double absDiffSum = 0.0;
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                const size_t o = px * 4u;
                if (computeColor[o + 3u] > 0.05f) { ++computeCovered; }
                if (meshColor[o + 3u] > 0.05f) { ++meshCovered; }
                for (int c = 0; c < 4; ++c) {
                    absDiffSum += std::abs(double(meshColor[o + c]) - double(computeColor[o + c]));
                }
            }
            const double mae = absDiffSum / double(size_t(kWidth) * kHeight * 4u);
            require(computeCovered > 1000u && meshCovered > 1000u,
                    "Expected substantial strand coverage (compute=" + std::to_string(computeCovered) +
                        ", mesh=" + std::to_string(meshCovered) + ")");
            const double coverRatio = double(meshCovered) / double(computeCovered);
            require(coverRatio >= 0.98 && coverRatio <= 1.02,
                    "Mesh Shader PPLL coverage diverged from Compute reference (ratio=" +
                        std::to_string(coverRatio) + ", compute=" + std::to_string(computeCovered) +
                        ", mesh=" + std::to_string(meshCovered) + ")");
            require(mae < 0.005,
                    "Mesh Shader PPLL color diverged from Compute reference (MAE=" + std::to_string(mae) + ")");

            return RHITestResult::pass(
                "Hardware Task+Mesh+PPLL matches Compute reference (coverRatio=" + std::to_string(coverRatio) +
                ", MAE=" + std::to_string(mae) + ")");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomMeshShaderPpllParityTest);

class GroomMeshShader1MBenchmarkTest final : public RHITest
{
public:
    GroomMeshShader1MBenchmarkTest()
    {
        name = "groom_mesh_shader_1m_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& message) {
                if (!ok) {
                    throw std::runtime_error(message);
                }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };
            auto makeTranslation = [](float x, float y, float z) {
                float4x4 m = float4x4::Identity();
                m.SetupByTranslation(float3(x, y, z));
                return m;
            };

            std::string log;
            RenderSampleLoadResult compute15k, mesh15k, mesh1M;
            require(loadBuiltInRenderSample("groom-realtime-strands", compute15k, log), log);
            require(loadBuiltInRenderSample("groom-realtime-strands", mesh15k, log), log);
            require(loadBuiltInRenderSample("groom-realtime-strands", mesh1M, log), log);

            scene::SceneDocument document;
            require(document.load(compute15k.desc.scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, false, false)), "Initialize Mesh Shader 1M benchmark preview");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1920u;
            constexpr uint32_t kHeight = 1080u;
            constexpr uint32_t kWarmup = 10u;
            constexpr uint32_t kSamples = 20u;

            struct BenchResult {
                double simGuidesMs = 0.0;
                double interpStrandsMs = 0.0;
                double strandsMs = 0.0;
                double fiberMs = 0.0;
                double resolveMs = 0.0;
                double totalMs = 0.0;
                nlohmann::json sections = nlohmann::json::object();
                nlohmann::json fiberSections = nlohmann::json::object();
                nlohmann::json deferredSections = nlohmann::json::object();
                nlohmann::json skinSssSections = nlohmann::json::object();
                nlohmann::json allPasses = nlohmann::json::object();
                std::vector<uint32_t> pixels;
            };
            auto runBench = [&](RenderGraph& graph) {
                std::vector<double> simV, interpV, strandsV, fiberV, resolveV, totalV;
                std::map<std::string, std::vector<double>> secMap;
                std::map<std::string, std::vector<double>> fiberSecMap;
                std::map<std::string, std::vector<double>> deferredSecMap;
                std::map<std::string, std::vector<double>> skinSssSecMap;
                std::map<std::string, std::vector<double>> passMap;
                for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", i == kWarmup + kSamples - 1u)),
                            preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && i >= kWarmup) {
                        const auto& st = completed.back();
                        totalV.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            passMap[n.name].push_back(n.gpuMilliseconds);
                            if (n.name == "SimGuides") {
                                simV.push_back(n.gpuMilliseconds);
                            }
                            else if (n.name == "InterpStrands") {
                                interpV.push_back(n.gpuMilliseconds);
                            }
                            else if (n.name == "Strands") {
                                strandsV.push_back(n.gpuMilliseconds);
                                for (const auto& s : n.sections) {
                                    secMap[s.name].push_back(s.gpuMilliseconds);
                                }
                            }
                            else if (n.name == "Fiber") {
                                fiberV.push_back(n.gpuMilliseconds);
                                for (const auto& s : n.sections) {
                                    fiberSecMap[s.name].push_back(s.gpuMilliseconds);
                                }
                            }
                            else if (n.name == "Deferred") {
                                for (const auto& s : n.sections) {
                                    deferredSecMap[s.name].push_back(s.gpuMilliseconds);
                                }
                            }
                            else if (n.name == "SkinSSS") {
                                for (const auto& s : n.sections) {
                                    skinSssSecMap[s.name].push_back(s.gpuMilliseconds);
                                }
                            }
                            else if (n.name == "Resolve") {
                                resolveV.push_back(n.gpuMilliseconds);
                            }
                        }
                    }
                }
                BenchResult out;
                out.simGuidesMs = medianOf(simV);
                out.interpStrandsMs = medianOf(interpV);
                out.strandsMs = medianOf(strandsV);
                out.fiberMs = medianOf(fiberV);
                out.resolveMs = medianOf(resolveV);
                out.totalMs = medianOf(totalV);
                for (const auto& [k, v] : secMap) {
                    out.sections[k] = medianOf(v);
                }
                for (const auto& [k, v] : fiberSecMap) {
                    out.fiberSections[k] = medianOf(v);
                }
                for (const auto& [k, v] : deferredSecMap) {
                    out.deferredSections[k] = medianOf(v);
                }
                for (const auto& [k, v] : skinSssSecMap) {
                    out.skinSssSections[k] = medianOf(v);
                }
                for (const auto& [k, v] : passMap) {
                    out.allPasses[k] = medianOf(v);
                }
                out.pixels = preview.pixels();
                return out;
            };

            // Part A: 15K ChestnutLob (249,117 segments) Compute vs MeshShader+PPLL at 1080p.
            compute15k.graph.findNode("Strands")->properties["rasterMode"] = "compute";
            compute15k.graph.markDirty();
            const BenchResult resCompute15k = runBench(compute15k.graph);

            mesh15k.graph.findNode("Strands")->properties["rasterMode"] = "meshShader";
            mesh15k.graph.findNode("Strands")->properties["ppllNodeBudget"] = int(kStrandDefaultPpllNodes);
            mesh15k.graph.markDirty();
            const BenchResult resMesh15k = runBench(mesh15k.graph);

            // Compute pixel MAE between Compute and MeshShader+PPLL on full 1080p 15K LookDev portrait.
            double portraitDiff = 0.0;
            {
                const auto* a = reinterpret_cast<const uint8_t*>(resCompute15k.pixels.data());
                const auto* b = reinterpret_cast<const uint8_t*>(resMesh15k.pixels.data());
                for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                    for (int c = 0; c < 3; ++c) {
                        portraitDiff += std::abs(double(b[px * 4u + c]) - double(a[px * 4u + c])) / 255.0;
                    }
                }
                portraitDiff /= double(size_t(kWidth) * kHeight * 3u);
            }

            // Part B: 1.25 Million segments (5x ChestnutLob = 77,210 strands / 1,245,585 segments) via GroomSubsystem!
            const auto chestnutPath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                mesh1M.graph.findNode("Strands")->properties.value("path", std::string());
            const std::array<std::array<float, 3>, 5> offsets{{
                {0.0f, 0.0f, 0.0f},
                {-0.42f, 0.0f, -0.18f},
                {0.42f, 0.0f, -0.18f},
                {-0.82f, 0.0f, -0.36f},
                {0.82f, 0.0f, -0.36f},
            }};
            for (uint32_t i = 0; i < 5u; ++i) {
                scene::GroomInstance inst;
                inst.id = i + 1u;
                inst.name = "ChestnutCrowd_" + std::to_string(i);
                inst.assetPath = chestnutPath;
                inst.localTransform = makeTranslation(offsets[i][0], offsets[i][1], offsets[i][2]);
                inst.visible = true;
                require(document.setGroomInstance(inst), "Failed adding 1.25M crowd GroomInstance");
            }

            if (auto* m1Sim = mesh1M.graph.findNode("SimGuides")) {
                m1Sim->properties["maxGuidePoints"] = 65536;
            }
            if (auto* m1Interp = mesh1M.graph.findNode("InterpStrands")) {
                m1Interp->properties["maxSegments"] = 1310720;
            }
            auto& m1Props = mesh1M.graph.findNode("Strands")->properties;
            m1Props["useSceneGrooms"] = true;
            m1Props["rasterMode"] = "meshShader";
            m1Props["maxSegments"] = 1310720;
            m1Props["ppllNodeBudget"] = int(kStrandDefaultPpllNodes);
            m1Props["camera"] = {
                {"eye", {0.0f, 0.22f, 2.85f}},
                {"center", {0.0f, 0.16f, -0.10f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 40.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };
            mesh1M.graph.markDirty();

            const BenchResult resMesh1M = runBench(mesh1M.graph);
            const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
            require(groomSub != nullptr && groomSub->snapshot().segmentCount > 1000000u,
                    "Expected > 1,000,000 active segments in 1.25M benchmark");
            require(saveRgba8Png(context.outputDirectory / "GroomMeshShader_15k_Compute.png",
                                 reinterpret_cast<const uint8_t*>(resCompute15k.pixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomMeshShader_15k_MeshPpll.png",
                                 reinterpret_cast<const uint8_t*>(resMesh15k.pixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomMeshShader_1_25M_Crowd.png",
                                 reinterpret_cast<const uint8_t*>(resMesh1M.pixels.data()), kWidth, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"portrait15kMaeComputeVsMesh", portraitDiff},
                {"compute15k",
                 {{"segments", 249117},
                  {"simGuidesMs", resCompute15k.simGuidesMs},
                  {"interpStrandsMs", resCompute15k.interpStrandsMs},
                  {"strandsMs", resCompute15k.strandsMs},
                  {"fiberMs", resCompute15k.fiberMs},
                  {"resolveMs", resCompute15k.resolveMs},
                  {"totalMs", resCompute15k.totalMs},
                  {"sections", resCompute15k.sections},
                  {"fiberSections", resCompute15k.fiberSections}}},
                {"meshPpll15k",
                 {{"segments", 249117},
                  {"simGuidesMs", resMesh15k.simGuidesMs},
                  {"interpStrandsMs", resMesh15k.interpStrandsMs},
                  {"strandsMs", resMesh15k.strandsMs},
                  {"fiberMs", resMesh15k.fiberMs},
                  {"resolveMs", resMesh15k.resolveMs},
                  {"totalMs", resMesh15k.totalMs},
                  {"sections", resMesh15k.sections},
                  {"fiberSections", resMesh15k.fiberSections}}},
                {"meshPpll1_25M",
                 {{"instances", 5},
                  {"segments", groomSub->snapshot().segmentCount},
                  {"simGuidesMs", resMesh1M.simGuidesMs},
                  {"interpStrandsMs", resMesh1M.interpStrandsMs},
                  {"strandsMs", resMesh1M.strandsMs},
                  {"fiberMs", resMesh1M.fiberMs},
                  {"resolveMs", resMesh1M.resolveMs},
                  {"totalMs", resMesh1M.totalMs},
                  {"sections", resMesh1M.sections},
                  {"fiberSections", resMesh1M.fiberSections},
                  {"deferredSections", resMesh1M.deferredSections},
                  {"skinSssSections", resMesh1M.skinSssSections},
                  {"allPasses", resMesh1M.allPasses}}},
            };
            std::ofstream(context.outputDirectory / "GroomMeshShader1MBenchmark.json") << report.dump(2);

            require(portraitDiff < 0.01,
                    "1080p 15K LookDev MeshShader+PPLL diverged from Compute (MAE=" + std::to_string(portraitDiff) + ")");
            require(resMesh1M.totalMs < 40.0,
                    "1.25M-segment 1080p MeshShader+PPLL frame too slow: " + std::to_string(resMesh1M.totalMs) + " ms");

            return RHITestResult::pass(
                "15K Compute=" + std::to_string(resCompute15k.totalMs) + " ms vs Mesh=" +
                std::to_string(resMesh15k.totalMs) + " ms (MAE=" + std::to_string(portraitDiff) +
                "); 1.25M Mesh=" + std::to_string(resMesh1M.totalMs) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomMeshShader1MBenchmarkTest);

class GroomRayTracingLssAndAabbParityTest final : public RHITest
{
public:
    GroomRayTracingLssAndAabbParityTest()
    {
        name = "groom_ray_tracing_lss_and_aabb_parity";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };

            const auto scenePath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json";
            if (!std::filesystem::exists(scenePath)) {
                return RHITestResult::skip("Missing GroomLookDev.metallic_scene.json for Groom RT test");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainPath = std::filesystem::absolute(context.outputDirectory / "GroomRtCurtain.strands.json");

            // Build a 24-strand golden hair curtain hanging in front of the bust face (z = +0.62)
            // so primary rays hit hair via SceneFiberPath and shadow rays darken the skin behind it.
            scene::StrandAsset curtain;
            curtain.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
            curtain.materials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
            constexpr uint32_t kStrands = 24u;
            constexpr uint32_t kPtsPerStrand = 7u;
            for (uint32_t s = 0; s < kStrands; ++s) {
                const float x = -0.24f + 0.48f * float(s) / float(kStrands - 1u);
                scene::NativeStrand st;
                st.id = 100u + s;
                st.material = 0u;
                st.opacity = 1.0f;
                st.normal = {0.0f, 0.0f, 1.0f};
                for (uint32_t p = 0; p < kPtsPerStrand; ++p) {
                    const float t = float(p) / float(kPtsPerStrand - 1u);
                    const std::array<float, 3> pos{x, 0.42f - 0.72f * t, 0.62f};
                    st.points.push_back({pos, pos, 0.011f});
                }
                curtain.segmentCount += (kPtsPerStrand - 1u);
                curtain.strands.push_back(std::move(st));
            }
            std::string error;
            require(scene::saveStrandAsset(curtainPath, curtain, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load GroomLookDev scene");
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "RtCurtain";
            inst.assetPath = curtainPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount RtCurtain GroomInstance");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for Groom RT test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());
            preview.setRawReadbackEnabled(true);

            const bool hasLss = preview.device() != nullptr &&
                preview.device()->capabilities().rayTracingLinearSweptSpheres;

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;

            auto makeGraph = [&](const char* curveMode) {
                RenderGraph graph;
                const nlohmann::json portraitCam = {
                    {"eye", {0.0f, 0.06f, 2.15f}},
                    {"center", {0.0f, 0.02f, 0.0f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
                auto* asNode = graph.addNode(
                    "SceneAccelerationStructurePass",
                    "SceneAS",
                    {{"groomCurveMode", curveMode},
                     {"AsyncComputePreferred", false},
                     {"camera", portraitCam}},
                    -240.0f,
                    0.0f);
                auto* ptNode = graph.addNode(
                    "ScenePathTracePass",
                    "PathTrace",
                    {{"bsdf", "openpbr"},
                     {"samples", 16},
                     {"maxDepth", 4},
                     {"accumulate", false},
                     {"cacheMode", "off"},
                     {"outputLinear", false},
                     {"camera", portraitCam}},
                    0.0f,
                    0.0f);
                auto* blitNode = graph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
                require(asNode && ptNode && blitNode, "Failed to construct Groom RT graph");
                require(graph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                        "Failed to wire SceneAS -> PathTrace.accelerationStructure");
                require(graph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                        "Failed to wire PathTrace -> FinalBlit");
                graph.markDirty();
                return graph;
            };

            auto captureLinear = [&](const char* curveMode) {
                RenderGraph graph = makeGraph(curveMode);
                require(bool(preview.render(graph, kWidth, kHeight, "PathTrace.color")),
                        std::string("Render failed for mode=") + curveMode + ": " + preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        "Unexpected PathTrace.color readback size");
                std::vector<float> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) {
                    require(std::isfinite(v), std::string("Non-finite PT pixel in mode=") + curveMode);
                }
                return out;
            };

            const auto offImg = captureLinear("off");
            const auto aabbImg = captureLinear("aabb");

            auto compareImages = [&](const std::vector<float>& a, const std::vector<float>& b,
                                     uint32_t& outChangedPx, uint32_t& outDarkenedPx) {
                double sumAbs = 0.0;
                outChangedPx = 0u;
                outDarkenedPx = 0u;
                const size_t pixelCount = size_t(kWidth) * kHeight;
                for (size_t i = 0; i < pixelCount; ++i) {
                    const float da = std::abs(a[i * 4 + 0] - b[i * 4 + 0]) +
                                     std::abs(a[i * 4 + 1] - b[i * 4 + 1]) +
                                     std::abs(a[i * 4 + 2] - b[i * 4 + 2]);
                    sumAbs += double(da) / 3.0;
                    if (da > 0.08f) { ++outChangedPx; }
                    const float lumA = 0.2126f * a[i * 4 + 0] + 0.7152f * a[i * 4 + 1] + 0.0722f * a[i * 4 + 2];
                    const float lumB = 0.2126f * b[i * 4 + 0] + 0.7152f * b[i * 4 + 1] + 0.0722f * b[i * 4 + 2];
                    if (lumB < lumA - 0.05f) { ++outDarkenedPx; }
                }
                return sumAbs / double(pixelCount);
            };

            uint32_t aabbChanged = 0u, aabbDarkened = 0u;
            const double aabbVsOffMae = compareImages(offImg, aabbImg, aabbChanged, aabbDarkened);
            require(aabbChanged > 250u && aabbVsOffMae > 0.005,
                    "AABB Groom Curve BLAS produced insufficient visible hair/shadow delta (changedPx=" +
                        std::to_string(aabbChanged) + ", mae=" + std::to_string(aabbVsOffMae) + ")");
            require(aabbDarkened > 40u,
                    "Expected ray-traced Hair->Opaque shadow darkening on bust (darkenedPx=" +
                        std::to_string(aabbDarkened) + ")");

            std::string summary = "AABB vs off changedPx=" + std::to_string(aabbChanged) +
                " darkenedPx=" + std::to_string(aabbDarkened);
            if (hasLss) {
                const auto lssImg = captureLinear("lss");
                uint32_t lssChanged = 0u, lssDarkened = 0u;
                const double lssVsOffMae = compareImages(offImg, lssImg, lssChanged, lssDarkened);
                uint32_t lssVsAabbChanged = 0u, unusedDark = 0u;
                const double lssVsAabbMae = compareImages(lssImg, aabbImg, lssVsAabbChanged, unusedDark);
                require(lssChanged > 250u && lssVsOffMae > 0.005,
                        "LSS Groom Curve BLAS produced insufficient visible hair/shadow delta (changedPx=" +
                            std::to_string(lssChanged) + ", mae=" + std::to_string(lssVsOffMae) + ")");
                require(lssDarkened > 40u,
                        "Expected LSS ray-traced Hair->Opaque shadow darkening (darkenedPx=" +
                            std::to_string(lssDarkened) + ")");
                require(lssVsAabbMae < 0.06,
                        "LSS vs AABB Groom Curve BLAS diverged excessively (MAE=" + std::to_string(lssVsAabbMae) + ")");
                summary += "; LSS supported=true changedPx=" + std::to_string(lssChanged) +
                    " darkenedPx=" + std::to_string(lssDarkened) +
                    " LSS_vs_AABB_MAE=" + std::to_string(lssVsAabbMae);
            } else {
                summary += "; LSS supported=false (AABB fallback validated)";
            }
            return RHITestResult::pass(summary);
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomRayTracingLssAndAabbParityTest);

class GroomRayTracing15kBenchmarkTest final : public RHITest
{
public:
    GroomRayTracing15kBenchmarkTest()
    {
        name = "groom_ray_tracing_15k_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            const auto scenePath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json";
            if (!std::filesystem::exists(scenePath)) {
                return RHITestResult::skip("Missing GroomLookDev.metallic_scene.json");
            }

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, true, false)), "Initialize ray-query preview for 15K PT benchmark");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            const bool hasLss = preview.device() != nullptr &&
                preview.device()->capabilities().rayTracingLinearSweptSpheres;
            constexpr uint32_t kWidth = 1280u;
            constexpr uint32_t kHeight = 720u;

            struct PtBench {
                double blasInputMs = 0.0;
                double blasBuildMs = 0.0;
                double tlasBuildMs = 0.0;
                double pathTraceMs = 0.0;
                double totalMs = 0.0;
                std::vector<uint32_t> pixels;
                nlohmann::json sections = nlohmann::json::object();
            };

            auto runMode = [&](const char* mode) -> PtBench {
                RenderGraph graph;
                const nlohmann::json portraitCam = {
                    {"eye", {0.0f, 0.06f, 2.15f}},
                    {"center", {0.0f, 0.02f, 0.0f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
                auto* asNode = graph.addNode(
                    "SceneAccelerationStructurePass",
                    "SceneAS",
                    {{"groomCurveMode", mode},
                     {"AsyncComputePreferred", false},
                     {"camera", portraitCam}},
                    -240.0f,
                    0.0f);
                auto* ptNode = graph.addNode(
                    "ScenePathTracePass",
                    "PathTrace",
                    {{"bsdf", "openpbr"},
                     {"samples", 1},
                     {"maxDepth", 4},
                     {"accumulate", true},
                     {"cacheMode", "off"},
                     {"outputLinear", false},
                     {"camera", portraitCam}},
                    0.0f,
                    0.0f);
                auto* blitNode = graph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
                require(asNode && ptNode && blitNode, "Failed to build 15K PT graph");
                require(graph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                        "Wire SceneAS -> PathTrace");
                require(graph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                        "Wire PathTrace -> FinalBlit");
                graph.markDirty();

                PtBench out{};
                // Frame 0 captures cold BLAS + merged TLAS build cost.
                require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", true)), preview.lastLog());
                {
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); })) {
                        for (const auto& st : completed) {
                            for (const auto& n : st.nodes) {
                                if (n.name != "SceneAS") { continue; }
                                for (const auto& s : n.sections) {
                                    if (s.name == "GroomLssBlasInput" || s.name == "GroomAabbBlasInput") {
                                        out.blasInputMs = s.gpuMilliseconds;
                                    } else if (s.name == "GroomLssBlasBuild" || s.name == "GroomAabbBlasBuild") {
                                        out.blasBuildMs = s.gpuMilliseconds;
                                    } else if (s.name == "GroomMergedTlasBuild") {
                                        out.tlasBuildMs = s.gpuMilliseconds;
                                    }
                                }
                            }
                        }
                    }
                }

                // Warmup + 16 accumulated steady-state frames (BLAS reused, 0 rebuild cost).
                constexpr uint32_t kWarmup = 4u;
                constexpr uint32_t kSamples = 16u;
                std::vector<double> totals;
                std::vector<double> ptTimes;
                std::map<std::string, std::vector<double>> secSamples;
                for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", i == kWarmup + kSamples - 1u)),
                            preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && i >= kWarmup) {
                        const auto& st = completed.back();
                        totals.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "PathTrace") {
                                ptTimes.push_back(n.gpuMilliseconds);
                            }
                            for (const auto& s : n.sections) {
                                secSamples[s.name].push_back(s.gpuMilliseconds);
                            }
                        }
                    }
                }
                out.totalMs = medianOf(totals);
                out.pathTraceMs = medianOf(ptTimes);
                for (const auto& [k, v] : secSamples) {
                    out.sections[k] = medianOf(v);
                }
                out.pixels = preview.pixels();
                return out;
            };

            const PtBench aabbBench = runMode("aabb");
            std::filesystem::create_directories(context.outputDirectory);
            require(saveRgba8Png(context.outputDirectory / "GroomRayTracing_15k_AABB.png",
                                 reinterpret_cast<const uint8_t*>(aabbBench.pixels.data()), kWidth, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"segments", 249117},
                {"lssSupported", hasLss},
                {"aabb",
                 {{"blasInputMs", aabbBench.blasInputMs},
                  {"blasBuildMs", aabbBench.blasBuildMs},
                  {"tlasBuildMs", aabbBench.tlasBuildMs},
                  {"pathTraceMs", aabbBench.pathTraceMs},
                  {"totalMs", aabbBench.totalMs},
                  {"sections", aabbBench.sections}}},
            };

            std::string msg = "15K PT 720p AABB=" + std::to_string(aabbBench.pathTraceMs) +
                " ms (BLAS=" + std::to_string(aabbBench.blasBuildMs) + " ms)";
            if (hasLss) {
                const PtBench lssBench = runMode("lss");
                require(saveRgba8Png(context.outputDirectory / "GroomRayTracing_15k_LSS.png",
                                     reinterpret_cast<const uint8_t*>(lssBench.pixels.data()), kWidth, kHeight, log),
                        log);
                double mae = 0.0;
                const auto* pa = reinterpret_cast<const uint8_t*>(aabbBench.pixels.data());
                const auto* pl = reinterpret_cast<const uint8_t*>(lssBench.pixels.data());
                const size_t pxCount = size_t(kWidth) * kHeight;
                for (size_t i = 0; i < pxCount; ++i) {
                    mae += (std::abs(int(pl[i * 4 + 0]) - int(pa[i * 4 + 0])) +
                            std::abs(int(pl[i * 4 + 1]) - int(pa[i * 4 + 1])) +
                            std::abs(int(pl[i * 4 + 2]) - int(pa[i * 4 + 2]))) /
                           (3.0 * 255.0);
                }
                mae /= double(pxCount);
                report["lss"] = {
                    {"blasInputMs", lssBench.blasInputMs},
                    {"blasBuildMs", lssBench.blasBuildMs},
                    {"tlasBuildMs", lssBench.tlasBuildMs},
                    {"pathTraceMs", lssBench.pathTraceMs},
                    {"totalMs", lssBench.totalMs},
                    {"sections", lssBench.sections},
                };
                report["lssVsAabbMae"] = mae;
                report["lssTraceSpeedup"] = lssBench.pathTraceMs > 0.0 ? (aabbBench.pathTraceMs / lssBench.pathTraceMs) : 0.0;
                msg += "; LSS=" + std::to_string(lssBench.pathTraceMs) +
                    " ms (BLAS=" + std::to_string(lssBench.blasBuildMs) +
                    " ms, speedup=" + std::to_string(aabbBench.pathTraceMs / std::max(lssBench.pathTraceMs, 1e-6)) +
                    "x, MAE=" + std::to_string(mae) + ")";
            }

            std::ofstream(context.outputDirectory / "GroomRayTracingBenchmark.json") << report.dump(2);
            return RHITestResult::pass(msg);
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomRayTracing15kBenchmarkTest);

class GroomXpbdDynamicLssPathTraceTest final : public RHITest
{
public:
    GroomXpbdDynamicLssPathTraceTest()
    {
        name = "groom_xpbd_dynamic_lss_path_trace";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };

            const auto scenePath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json";
            if (!std::filesystem::exists(scenePath)) {
                return RHITestResult::skip("Missing GroomLookDev.metallic_scene.json for dynamic LSS PT test");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainPath = std::filesystem::absolute(
                context.outputDirectory / "GroomXpbdDynamicRtCurtain.strands.json");

            // Build a 24-strand golden curtain with 4 FPS guides hanging in front of the bust
            // (z = +0.62) so XPBD wind visibly swings both strands and ray-traced Hair->Skin shadows.
            scene::StrandAsset curtain;
            curtain.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
            curtain.materials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
            constexpr uint32_t kStrands = 24u;
            constexpr uint32_t kPtsPerStrand = 7u;
            for (uint32_t s = 0; s < kStrands; ++s) {
                const float x = -0.24f + 0.48f * float(s) / float(kStrands - 1u);
                scene::NativeStrand st;
                st.id = 200u + s;
                st.material = 0u;
                st.opacity = 1.0f;
                st.normal = {0.0f, 0.0f, 1.0f};
                for (uint32_t p = 0; p < kPtsPerStrand; ++p) {
                    const float t = float(p) / float(kPtsPerStrand - 1u);
                    const std::array<float, 3> pos{x, 0.42f - 0.72f * t, 0.62f};
                    st.points.push_back({pos, pos, 0.011f});
                }
                curtain.segmentCount += (kPtsPerStrand - 1u);
                curtain.strands.push_back(std::move(st));
            }
            std::string error;
            scene::GroomGuideBuildOptions gOpts;
            gOpts.guideRatio = 0.17f; // 4 guides
            require(scene::buildGroomGuides(curtain, gOpts, error), error);
            require(curtain.guides.size() == 4u && curtain.hasGuides(), "Expected 4 FPS guides on dynamic RT curtain");
            require(scene::saveStrandAsset(curtainPath, curtain, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load GroomLookDev scene");
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "DynamicRtCurtain";
            inst.assetPath = curtainPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount DynamicRtCurtain GroomInstance");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for dynamic Groom LSS PT test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());
            preview.setRawReadbackEnabled(true);

            const bool hasLss = preview.device() != nullptr &&
                preview.device()->capabilities().rayTracingLinearSweptSpheres;
            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;

            const nlohmann::json portraitCam = {
                {"eye", {0.0f, 0.06f, 2.15f}},
                {"center", {0.0f, 0.02f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 38.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };

            auto readLinearFrame = [&](const char* label) {
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * 16u,
                        std::string("Unexpected PathTrace.color readback size for ") + label);
                std::vector<float> out(size_t(kWidth) * kHeight * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) {
                    require(std::isfinite(v), std::string("Non-finite PT pixel in ") + label);
                }
                return out;
            };

            // Baseline without groom so we can measure exact horizontal displacement of hair + ray-traced shadow.
            std::vector<float> offImg;
            {
                RenderGraph offGraph;
                auto* asNode = offGraph.addNode(
                    "SceneAccelerationStructurePass", "SceneAS",
                    {{"groomCurveMode", "off"}, {"AsyncComputePreferred", false}, {"camera", portraitCam}},
                    -240.0f, 0.0f);
                auto* ptNode = offGraph.addNode(
                    "ScenePathTracePass", "PathTrace",
                    {{"bsdf", "openpbr"}, {"samples", 16}, {"maxDepth", 4},
                     {"accumulate", false}, {"cacheMode", "off"}, {"outputLinear", false},
                     {"camera", portraitCam}},
                    0.0f, 0.0f);
                auto* blitNode = offGraph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
                require(asNode && ptNode && blitNode, "Failed to build off baseline graph");
                require(offGraph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                        "Wire off SceneAS -> PathTrace");
                require(offGraph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                        "Wire off PathTrace -> FinalBlit");
                offGraph.markDirty();
                require(bool(preview.render(offGraph, kWidth, kHeight, "PathTrace.color")), preview.lastLog());
                offImg = readLinearFrame("off");
            }

            auto makeDynamicGraph = [&](bool blasRefit) {
                RenderGraph graph;
                auto* simNode = graph.addNode(
                    "GroomSimulateGuidesPass", "SimGuides",
                    {{"substeps", 4},
                     {"constraintIters", 2},
                     {"deltaTime", 1.0f / 60.0f},
                     {"gravity", {0.0f, -9.81f, 0.0f}},
                     {"wind", {18.0f, 0.0f, 0.0f}},
                     {"windTurbulence", 0.0f},
                     {"damping", 1.5f},
                     {"stretchCompliance", 0.0f},
                     {"bendCompliance", 0.002f},
                     {"rootStiffness", 4.0f},
                     {"autoHeadColliders", false},
                     {"maxSpeed", 8.0f}},
                    -720.0f, 0.0f);
                auto* interpNode = graph.addNode(
                    "GroomInterpolateStrandsPass", "InterpStrands",
                    {{"maxSegments", 4096}, {"clumpScale", 0.0f}, {"autoHeadColliders", false}},
                    -480.0f, 0.0f);
                auto* asNode = graph.addNode(
                    "SceneAccelerationStructurePass", "SceneAS",
                    {{"groomCurveMode", "auto"},
                     {"groomBlasRefit", blasRefit},
                     {"AsyncComputePreferred", false},
                     {"camera", portraitCam}},
                    -240.0f, 0.0f);
                auto* ptNode = graph.addNode(
                    "ScenePathTracePass", "PathTrace",
                    {{"bsdf", "openpbr"},
                     {"samples", 16},
                     {"maxDepth", 4},
                     {"accumulate", false},
                     {"cacheMode", "off"},
                     {"outputLinear", false},
                     {"diagnosticSampleFrame", 42},
                     {"camera", portraitCam}},
                    0.0f, 0.0f);
                auto* blitNode = graph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
                require(simNode && interpNode && asNode && ptNode && blitNode,
                        "Failed to build dynamic XPBD->LSS->PT graph");
                require(graph.addEdge("SimGuides.guideState", "InterpStrands.guideState") != nullptr,
                        "Wire SimGuides -> InterpStrands");
                require(graph.addEdge("InterpStrands.segments", "SceneAS.simulatedSegments") != nullptr,
                        "Wire InterpStrands -> SceneAS.simulatedSegments");
                require(graph.addEdge("InterpStrands.segments", "PathTrace.simulatedSegments") != nullptr,
                        "Wire InterpStrands -> PathTrace.simulatedSegments");
                require(graph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                        "Wire SceneAS -> PathTrace.accelerationStructure");
                require(graph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                        "Wire PathTrace -> FinalBlit");
                graph.markDirty();
                return graph;
            };

            struct DynamicRun {
                std::vector<float> frame0;
                std::vector<float> frame12;
                bool sawBuild = false;
                bool sawUpdate = false;
            };

            auto runDynamicSequence = [&](bool blasRefit) -> DynamicRun {
                RenderGraph graph = makeDynamicGraph(blasRefit);
                DynamicRun out;
                constexpr uint32_t kLastFrame = 12u;
                for (uint32_t f = 0; f <= kLastFrame; ++f) {
                    const bool readback = (f == 0u || f == kLastFrame);
                    require(bool(preview.render(graph, kWidth, kHeight, "PathTrace.color", readback)),
                            std::string("Dynamic render failed (refit=") + (blasRefit ? "true" : "false") +
                                ", frame=" + std::to_string(f) + "): " + preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); })) {
                        for (const auto& st : completed) {
                            for (const auto& n : st.nodes) {
                                if (n.name != "SceneAS") { continue; }
                                for (const auto& s : n.sections) {
                                    if (s.name == "GroomLssBlasBuild" || s.name == "GroomAabbBlasBuild") {
                                        out.sawBuild = true;
                                    } else if (s.name == "GroomLssBlasUpdate" || s.name == "GroomAabbBlasUpdate") {
                                        out.sawUpdate = true;
                                    }
                                }
                            }
                        }
                    }
                    if (f == 0u) {
                        out.frame0 = readLinearFrame(blasRefit ? "refit_f0" : "rebuild_f0");
                    } else if (f == kLastFrame) {
                        out.frame12 = readLinearFrame(blasRefit ? "refit_f12" : "rebuild_f12");
                    }
                }
                return out;
            };

            const DynamicRun refitRun = runDynamicSequence(true);
            const DynamicRun rebuildRun = runDynamicSequence(false);

            require(refitRun.sawBuild && refitRun.sawUpdate,
                    "Expected refit run to execute initial BLAS Build and subsequent in-place BLAS Update");
            require(rebuildRun.sawBuild && !rebuildRun.sawUpdate,
                    "Expected rebuild run to execute BLAS Build without in-place Update");

            auto diffStats = [&](const std::vector<float>& a, const std::vector<float>& b,
                                 uint32_t& outChangedPx, double& outCentroidX) {
                double sumAbs = 0.0;
                double weightSum = 0.0;
                double weightedX = 0.0;
                outChangedPx = 0u;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const size_t i = size_t(y) * kWidth + x;
                        const float da = std::abs(a[i * 4 + 0] - b[i * 4 + 0]) +
                                         std::abs(a[i * 4 + 1] - b[i * 4 + 1]) +
                                         std::abs(a[i * 4 + 2] - b[i * 4 + 2]);
                        sumAbs += double(da) / 3.0;
                        if (da > 0.08f) {
                            ++outChangedPx;
                            weightSum += double(da);
                            weightedX += double(da) * double(x);
                        }
                    }
                }
                outCentroidX = weightSum > 0.0 ? (weightedX / weightSum) : 0.0;
                return sumAbs / double(size_t(kWidth) * kHeight);
            };

            uint32_t restChanged = 0u, windChanged = 0u, motionChanged = 0u, parityChanged = 0u;
            double restCentroidX = 0.0, windCentroidX = 0.0, motionCentroidX = 0.0, parityCentroidX = 0.0;
            const double restVsOffMae = diffStats(offImg, refitRun.frame0, restChanged, restCentroidX);
            const double windVsOffMae = diffStats(offImg, refitRun.frame12, windChanged, windCentroidX);
            const double motionMae = diffStats(refitRun.frame0, refitRun.frame12, motionChanged, motionCentroidX);
            const double refitVsRebuildMae = diffStats(refitRun.frame12, rebuildRun.frame12, parityChanged, parityCentroidX);

            require(restChanged > 250u && restVsOffMae > 0.005,
                    "Dynamic Frame 0 rest curtain missing in PT (changedPx=" + std::to_string(restChanged) + ")");
            require(windChanged > 250u && windVsOffMae > 0.005,
                    "Dynamic Frame 12 wind curtain missing in PT (changedPx=" + std::to_string(windChanged) + ")");
            require(motionChanged > 300u && motionMae > 0.008,
                    "Expected visible XPBD wind motion in LSS PathTrace (motionChangedPx=" +
                        std::to_string(motionChanged) + ", motionMae=" + std::to_string(motionMae) + ")");
            require(windCentroidX > restCentroidX + 4.0,
                    "Expected +X wind to shift hair+shadow centroid rightward (restX=" +
                        std::to_string(restCentroidX) + ", windX=" + std::to_string(windCentroidX) + ")");
            require(refitVsRebuildMae < 0.025,
                    "Multi-bounce PT diverged between LSS BLAS Update (refit) and fresh Build (MAE=" +
                        std::to_string(refitVsRebuildMae) + ")");

            return RHITestResult::pass(
                std::string(hasLss ? "LSS" : "AABB") + " dynamic XPBD->PT: motionChangedPx=" +
                std::to_string(motionChanged) + " centroidX=" + std::to_string(restCentroidX) + "->" +
                std::to_string(windCentroidX) + " refit_vs_rebuild_MAE=" + std::to_string(refitVsRebuildMae));
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomXpbdDynamicLssPathTraceTest);

class GroomXpbdDynamicLss15kBenchmarkTest final : public RHITest
{
public:
    GroomXpbdDynamicLss15kBenchmarkTest()
    {
        name = "groom_xpbd_dynamic_lss_15k_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            const auto scenePath = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json";
            if (!std::filesystem::exists(scenePath)) {
                return RHITestResult::skip("Missing GroomLookDev.metallic_scene.json");
            }

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, true, false)),
                    "Initialize ray-query preview for 15K dynamic LSS benchmark");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            const bool hasLss = preview.device() != nullptr &&
                preview.device()->capabilities().rayTracingLinearSweptSpheres;
            const char* curveMode = hasLss ? "lss" : "aabb";
            constexpr uint32_t kWidth = 1280u;
            constexpr uint32_t kHeight = 720u;

            struct DynamicBench {
                double simGuidesMs = 0.0;
                double interpStrandsMs = 0.0;
                double blasInputMs = 0.0;
                double blasOpMs = 0.0;
                double tlasBuildMs = 0.0;
                double sceneAsMs = 0.0;
                double pathTraceMs = 0.0;
                double totalMs = 0.0;
                std::vector<uint32_t> pixels;
                nlohmann::json sections = nlohmann::json::object();
            };

            auto runDynamicMode = [&](bool blasRefit) -> DynamicBench {
                RenderGraph graph;
                const nlohmann::json portraitCam = {
                    {"eye", {0.0f, 0.06f, 2.15f}},
                    {"center", {0.0f, 0.02f, 0.0f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 38.0f},
                    {"projection", "perspective"},
                    {"znear", 0.05f},
                    {"zfar", 100.0f},
                };
                auto* simNode = graph.addNode(
                    "GroomSimulateGuidesPass", "SimGuides",
                    {{"substeps", 4},
                     {"constraintIters", 2},
                     {"deltaTime", 1.0f / 60.0f},
                     {"gravity", {0.0f, -9.81f, 0.0f}},
                     {"wind", {3.2f, 0.0f, 0.65f}},
                     {"windTurbulence", 0.45f},
                     {"damping", 3.5f},
                     {"stretchCompliance", 0.0f},
                     {"bendCompliance", 0.0008f},
                     {"rootStiffness", 16.0f},
                     {"autoHeadColliders", true},
                     {"collisionMargin", 0.008f},
                     {"friction", 0.45f},
                     {"maxSpeed", 6.0f}},
                    -720.0f, 0.0f);
                auto* interpNode = graph.addNode(
                    "GroomInterpolateStrandsPass", "InterpStrands",
                    {{"maxSegments", 262144},
                     {"clumpScale", 0.0f},
                     {"autoHeadColliders", true},
                     {"collisionMargin", 0.006f}},
                    -480.0f, 0.0f);
                auto* asNode = graph.addNode(
                    "SceneAccelerationStructurePass", "SceneAS",
                    {{"groomCurveMode", curveMode},
                     {"groomBlasRefit", blasRefit},
                     {"AsyncComputePreferred", false},
                     {"camera", portraitCam}},
                    -240.0f, 0.0f);
                auto* ptNode = graph.addNode(
                    "ScenePathTracePass", "PathTrace",
                    {{"bsdf", "openpbr"},
                     {"samples", 1},
                     {"maxDepth", 4},
                     {"accumulate", false},
                     {"cacheMode", "off"},
                     {"outputLinear", false},
                     {"diagnosticSampleFrame", 42},
                     {"camera", portraitCam}},
                    0.0f, 0.0f);
                auto* blitNode = graph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
                require(simNode && interpNode && asNode && ptNode && blitNode,
                        "Failed to construct 15K dynamic LSS benchmark graph");
                require(graph.addEdge("SimGuides.guideState", "InterpStrands.guideState") != nullptr,
                        "Wire SimGuides -> InterpStrands");
                require(graph.addEdge("InterpStrands.segments", "SceneAS.simulatedSegments") != nullptr,
                        "Wire InterpStrands -> SceneAS.simulatedSegments");
                require(graph.addEdge("InterpStrands.segments", "PathTrace.simulatedSegments") != nullptr,
                        "Wire InterpStrands -> PathTrace.simulatedSegments");
                require(graph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                        "Wire SceneAS -> PathTrace.accelerationStructure");
                require(graph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                        "Wire PathTrace -> FinalBlit");
                graph.markDirty();

                constexpr uint32_t kWarmup = 4u;
                constexpr uint32_t kSamples = 16u;
                std::vector<double> simTimes, interpTimes, sceneAsTimes, ptTimes, totals;
                std::map<std::string, std::vector<double>> secSamples;
                for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
                    const bool readback = (i == kWarmup + kSamples - 1u);
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", readback)),
                            preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && i >= kWarmup) {
                        const auto& st = completed.back();
                        totals.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "SimGuides") { simTimes.push_back(n.gpuMilliseconds); }
                            else if (n.name == "InterpStrands") { interpTimes.push_back(n.gpuMilliseconds); }
                            else if (n.name == "SceneAS") { sceneAsTimes.push_back(n.gpuMilliseconds); }
                            else if (n.name == "PathTrace") { ptTimes.push_back(n.gpuMilliseconds); }
                            for (const auto& s : n.sections) {
                                secSamples[s.name].push_back(s.gpuMilliseconds);
                            }
                        }
                    }
                }

                DynamicBench out{};
                out.simGuidesMs = medianOf(simTimes);
                out.interpStrandsMs = medianOf(interpTimes);
                out.sceneAsMs = medianOf(sceneAsTimes);
                out.pathTraceMs = medianOf(ptTimes);
                out.totalMs = medianOf(totals);
                for (const auto& [k, v] : secSamples) {
                    const double med = medianOf(v);
                    out.sections[k] = med;
                    if (k == "GroomLssBlasInput" || k == "GroomAabbBlasInput") {
                        out.blasInputMs = med;
                    } else if (k == "GroomLssBlasUpdate" || k == "GroomAabbBlasUpdate" ||
                               k == "GroomLssBlasBuild" || k == "GroomAabbBlasBuild") {
                        out.blasOpMs = med;
                    } else if (k == "GroomMergedTlasBuild") {
                        out.tlasBuildMs = med;
                    }
                }
                out.pixels = preview.pixels();
                return out;
            };

            const DynamicBench rebuildBench = runDynamicMode(false);
            const DynamicBench refitBench = runDynamicMode(true);

            std::filesystem::create_directories(context.outputDirectory);
            require(saveRgba8Png(context.outputDirectory / "GroomDynamicLss_15k_Rebuild.png",
                                 reinterpret_cast<const uint8_t*>(rebuildBench.pixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomDynamicLss_15k_Refit.png",
                                 reinterpret_cast<const uint8_t*>(refitBench.pixels.data()), kWidth, kHeight, log),
                    log);

            double mae = 0.0;
            const auto* pb = reinterpret_cast<const uint8_t*>(rebuildBench.pixels.data());
            const auto* pr = reinterpret_cast<const uint8_t*>(refitBench.pixels.data());
            const size_t pxCount = size_t(kWidth) * kHeight;
            for (size_t i = 0; i < pxCount; ++i) {
                mae += (std::abs(int(pr[i * 4 + 0]) - int(pb[i * 4 + 0])) +
                        std::abs(int(pr[i * 4 + 1]) - int(pb[i * 4 + 1])) +
                        std::abs(int(pr[i * 4 + 2]) - int(pb[i * 4 + 2]))) /
                       (3.0 * 255.0);
            }
            mae /= double(pxCount);

            auto benchJson = [](const DynamicBench& b) {
                return nlohmann::json{
                    {"simGuidesMs", b.simGuidesMs},
                    {"interpStrandsMs", b.interpStrandsMs},
                    {"blasInputMs", b.blasInputMs},
                    {"blasOpMs", b.blasOpMs},
                    {"tlasBuildMs", b.tlasBuildMs},
                    {"sceneAsMs", b.sceneAsMs},
                    {"pathTraceMs", b.pathTraceMs},
                    {"totalMs", b.totalMs},
                    {"sections", b.sections},
                };
            };

            const double blasSpeedup = refitBench.blasOpMs > 0.0 ? (rebuildBench.blasOpMs / refitBench.blasOpMs) : 0.0;
            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"segments", 249117},
                {"curveMode", curveMode},
                {"lssSupported", hasLss},
                {"rebuild", benchJson(rebuildBench)},
                {"refit", benchJson(refitBench)},
                {"blasRefitSpeedup", blasSpeedup},
                {"refitVsRebuildMae", mae},
            };
            std::ofstream(context.outputDirectory / "GroomDynamicLssBenchmark.json") << report.dump(2);

            require(mae < 0.05,
                    "15K dynamic Refit vs Rebuild diverged excessively (MAE=" + std::to_string(mae) + ")");

            return RHITestResult::pass(
                std::string(curveMode) + " 15K dynamic 720p: Rebuild BLAS=" + std::to_string(rebuildBench.blasOpMs) +
                " ms (PT=" + std::to_string(rebuildBench.pathTraceMs) + " ms, total=" +
                std::to_string(rebuildBench.totalMs) + " ms) vs Refit BLAS=" + std::to_string(refitBench.blasOpMs) +
                " ms (" + std::to_string(blasSpeedup) + "x, PT=" + std::to_string(refitBench.pathTraceMs) +
                " ms, total=" + std::to_string(refitBench.totalMs) + " ms, MAE=" + std::to_string(mae) + ")");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomXpbdDynamicLss15kBenchmarkTest);

class GroomPathTracingLssSampleSmokeTest final : public RHITest
{
public:
    GroomPathTracingLssSampleSmokeTest()
    {
        name = "groom_pathtracing_lss_sample_smoke";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };

            RenderSampleLoadResult sample;
            std::string log;
            require(loadBuiltInRenderSample("groom-pathtracing-lss", sample, log),
                    "Failed to load built-in sample groom-pathtracing-lss: " + log);
            require(!sample.desc.scenePath.empty() && std::filesystem::exists(sample.desc.scenePath),
                    "Missing scene for groom-pathtracing-lss: " + sample.desc.scenePath);

            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for groom-pathtracing-lss smoke test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 256u;
            constexpr uint32_t kHeight = 160u;
            bool sawBuild = false;
            bool sawUpdate = false;
            for (uint32_t f = 0; f < 4u; ++f) {
                if (f == 2u) {
                    if (auto* deform = sample.graph.findNode("DeformScalp")) {
                        deform->runtimeProperties["deformEnabled"] = true;
                        deform->runtimeProperties["yawAmplitudeDeg"] = 8.0f;
                    }
                }
                require(bool(preview.render(sample.graph, kWidth, kHeight, sample.desc.previewOutput, f == 3u)),
                        "Render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); })) {
                    for (const auto& st : completed) {
                        for (const auto& n : st.nodes) {
                            if (n.name != "SceneAS") { continue; }
                            for (const auto& s : n.sections) {
                                if (s.name == "GroomLssBlasBuild" || s.name == "GroomAabbBlasBuild") {
                                    sawBuild = true;
                                } else if (s.name == "GroomLssBlasUpdate" || s.name == "GroomAabbBlasUpdate") {
                                    sawUpdate = true;
                                }
                            }
                        }
                    }
                }
            }

            require(sawBuild && sawUpdate,
                    "Expected groom-pathtracing-lss to execute initial BLAS Build and subsequent Update refit");
            const auto& px = preview.pixels();
            require(px.size() == size_t(kWidth) * kHeight, "Unexpected FinalBlit pixel buffer size");
            uint32_t nonBlack = 0u;
            const auto* rgba = reinterpret_cast<const uint8_t*>(px.data());
            for (size_t i = 0; i < px.size(); ++i) {
                if (rgba[i * 4 + 0] > 8u || rgba[i * 4 + 1] > 8u || rgba[i * 4 + 2] > 8u) {
                    ++nonBlack;
                }
            }
            require(nonBlack > px.size() / 2u, "Expected bright portrait output from groom-pathtracing-lss");
            return RHITestResult::pass(
                "groom-pathtracing-lss sample smoke passed (DeformScalp+XPBD+LSS Refit+AutoExposure+ACES2, nonBlack=" +
                std::to_string(nonBlack) + "/" + std::to_string(px.size()) + ")");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomPathTracingLssSampleSmokeTest);

class GroomRasterVsPathTraceLssCompareTest final : public RHITest
{
public:
    GroomRasterVsPathTraceLssCompareTest()
    {
        name = "groom_raster_vs_pathtrace_lss_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            RenderSampleLoadResult rasterSample;
            RenderSampleLoadResult ptSample;
            std::string log;
            require(loadBuiltInRenderSample("groom-realtime-strands", rasterSample, log),
                    "Failed to load groom-realtime-strands: " + log);
            require(loadBuiltInRenderSample("groom-pathtracing-lss", ptSample, log),
                    "Failed to load groom-pathtracing-lss: " + log);
            require(std::filesystem::exists(rasterSample.desc.scenePath), "Missing GroomLookDev scene");

            scene::SceneDocument document;
            require(document.load(rasterSample.desc.scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, false, true, false)),
                    "Initialize ray-query preview for raster-vs-PT comparison");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1280u;
            constexpr uint32_t kHeight = 720u;
            constexpr uint32_t kFrames = 16u;
            constexpr uint32_t kWarmup = 4u;

            // 1. Real-time rasterization (Mesh+PPLL + 3-DOM + Zinke Dual-Scattering + SkinSSS + Hair-TAA + AutoExposure + ACES2)
            rasterSample.graph.markDirty();
            std::vector<double> rasterTotals;
            std::map<std::string, std::vector<double>> rasterNodes;
            for (uint32_t f = 0; f < kFrames; ++f) {
                require(bool(preview.render(rasterSample.graph, kWidth, kHeight, rasterSample.desc.previewOutput, f == kFrames - 1u)),
                        "Raster render failed: " + preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty() && f >= kWarmup) {
                    const auto& st = completed.back();
                    rasterTotals.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        rasterNodes[n.name].push_back(n.gpuMilliseconds);
                    }
                }
            }
            require(rasterNodes.contains("Strands") && rasterNodes.contains("Fiber") && !rasterNodes.contains("PathTrace"),
                    "Expected realtime raster graph to execute Strands + Fiber passes");
            const std::vector<uint32_t> rasterPixels = preview.pixels();
            require(rasterPixels.size() == size_t(kWidth) * kHeight, "Unexpected raster pixel count");

            // 2. Dynamic hardware LSS Path Tracing (DeformScalp -> SimGuides -> InterpStrands -> SceneAS(LSS+Refit) -> PathTrace -> AutoExposure -> ACES2)
            ptSample.graph.markDirty();
            std::vector<double> pt1sppTotals;
            std::map<std::string, std::vector<double>> pt1sppNodes;
            std::map<std::string, std::vector<double>> pt1sppSections;
            for (uint32_t f = 0; f < kFrames - 1u; ++f) {
                require(bool(preview.render(ptSample.graph, kWidth, kHeight, ptSample.desc.previewOutput, false)),
                        "PT 1spp render failed: " + preview.lastLog());
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty() && f >= kWarmup) {
                    const auto& st = completed.back();
                    pt1sppTotals.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        pt1sppNodes[n.name].push_back(n.gpuMilliseconds);
                        for (const auto& s : n.sections) {
                            pt1sppSections[s.name].push_back(s.gpuMilliseconds);
                        }
                    }
                }
            }
            require(pt1sppNodes.contains("SceneAS") && pt1sppNodes.contains("PathTrace") && !pt1sppNodes.contains("VBuffer"),
                    "Expected groom-pathtracing-lss graph to execute SceneAS + PathTrace passes");

            // Bump final frame (frame 15, exact same animated XPBD pose & converged AutoExposure) to 16 spp via runtimeProperties.
            if (auto* ptNode = ptSample.graph.findNode("PathTrace")) {
                ptNode->runtimeProperties["samples"] = 16;
            }
            require(bool(preview.render(ptSample.graph, kWidth, kHeight, ptSample.desc.previewOutput, true)),
                    "PT 16spp reference render failed: " + preview.lastLog());
            double pt16sppMs = 0.0;
            {
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty()) {
                    for (const auto& n : completed.back().nodes) {
                        if (n.name == "PathTrace") { pt16sppMs = n.gpuMilliseconds; }
                    }
                }
            }
            const std::vector<uint32_t> ptPixels = preview.pixels();
            require(ptPixels.size() == size_t(kWidth) * kHeight, "Unexpected PT pixel count");

            // Save individual renders and side-by-side comparison (Left: Real-Time Raster, Right: Hardware LSS PT 16 spp).
            std::filesystem::create_directories(context.outputDirectory);
            require(saveRgba8Png(context.outputDirectory / "GroomCompare_15k_RealtimeRaster.png",
                                 reinterpret_cast<const uint8_t*>(rasterPixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomCompare_15k_PathTraceLss_16spp.png",
                                 reinterpret_cast<const uint8_t*>(ptPixels.data()), kWidth, kHeight, log),
                    log);

            std::vector<uint8_t> sideBySide(size_t(kWidth) * 2u * kHeight * 4u, 255u);
            const auto* rBytes = reinterpret_cast<const uint8_t*>(rasterPixels.data());
            const auto* pBytes = reinterpret_cast<const uint8_t*>(ptPixels.data());
            for (uint32_t y = 0; y < kHeight; ++y) {
                std::memcpy(&sideBySide[size_t(y) * (kWidth * 2u) * 4u],
                            &rBytes[size_t(y) * kWidth * 4u], size_t(kWidth) * 4u);
                std::memcpy(&sideBySide[(size_t(y) * (kWidth * 2u) + kWidth) * 4u],
                            &pBytes[size_t(y) * kWidth * 4u], size_t(kWidth) * 4u);
                // 2px subtle white center divider
                for (uint32_t dx = 0; dx < 2u; ++dx) {
                    const size_t idx = (size_t(y) * (kWidth * 2u) + (kWidth - 1u + dx)) * 4u;
                    sideBySide[idx + 0] = 220u;
                    sideBySide[idx + 1] = 220u;
                    sideBySide[idx + 2] = 220u;
                    sideBySide[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomCompare_15k_SideBySide.png",
                                 sideBySide.data(), kWidth * 2u, kHeight, log),
                    log);

            // Compute quantitative metrics (full frame + central portrait ROI + hair/skin sub-regions).
            auto regionStats = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                double mae = 0.0, rmseSq = 0.0;
                double rLum = 0.0, pLum = 0.0;
                double rRgb[3]{0.0, 0.0, 0.0}, pRgb[3]{0.0, 0.0, 0.0};
                size_t count = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        const double rr = rBytes[i + 0] / 255.0, rg = rBytes[i + 1] / 255.0, rb = rBytes[i + 2] / 255.0;
                        const double pr = pBytes[i + 0] / 255.0, pg = pBytes[i + 1] / 255.0, pb = pBytes[i + 2] / 255.0;
                        const double dr = std::abs(rr - pr), dg = std::abs(rg - pg), db = std::abs(rb - pb);
                        mae += (dr + dg + db) / 3.0;
                        rmseSq += (dr * dr + dg * dg + db * db) / 3.0;
                        rLum += 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
                        pLum += 0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
                        rRgb[0] += rr; rRgb[1] += rg; rRgb[2] += rb;
                        pRgb[0] += pr; pRgb[1] += pg; pRgb[2] += pb;
                        ++count;
                    }
                }
                const double inv = count > 0u ? (1.0 / double(count)) : 0.0;
                return nlohmann::json{
                    {"mae", mae * inv},
                    {"rmse", std::sqrt(rmseSq * inv)},
                    {"rasterMeanLum", rLum * inv},
                    {"ptMeanLum", pLum * inv},
                    {"rasterMeanRgb", {rRgb[0] * inv, rRgb[1] * inv, rRgb[2] * inv}},
                    {"ptMeanRgb", {pRgb[0] * inv, pRgb[1] * inv, pRgb[2] * inv}},
                };
            };

            nlohmann::json rasterNodeMed = nlohmann::json::object();
            for (const auto& [k, v] : rasterNodes) { rasterNodeMed[k] = medianOf(v); }
            nlohmann::json ptNodeMed = nlohmann::json::object();
            for (const auto& [k, v] : pt1sppNodes) { ptNodeMed[k] = medianOf(v); }
            nlohmann::json ptSecMed = nlohmann::json::object();
            for (const auto& [k, v] : pt1sppSections) { ptSecMed[k] = medianOf(v); }

            const auto fullStats = regionStats(0u, 0u, kWidth, kHeight);
            const auto portraitStats = regionStats(380u, 20u, 900u, 690u);
            const auto hairCrownStats = regionStats(430u, 35u, 850u, 175u);
            const auto faceSkinStats = regionStats(505u, 185u, 775u, 485u);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"animatedFrameIndex", kFrames - 1u},
                {"lssSupported", preview.device() != nullptr && preview.device()->capabilities().rayTracingLinearSweptSpheres},
                {"realtimeRaster",
                 {{"sample", "groom-realtime-strands"},
                  {"totalMs", medianOf(rasterTotals)},
                  {"nodesMs", rasterNodeMed}}},
                {"pathTraceLss",
                 {{"sample", "groom-pathtracing-lss"},
                  {"interactive1sppTotalMs", medianOf(pt1sppTotals)},
                  {"referenceSamples", 16},
                  {"reference16sppPathTraceMs", pt16sppMs},
                  {"maxDepth", 6},
                  {"nodesMs", ptNodeMed},
                  {"sectionsMs", ptSecMed}}},
                {"comparison",
                 {{"fullFrame", fullStats},
                  {"portraitRoi", portraitStats},
                  {"hairCrownRoi", hairCrownStats},
                  {"faceSkinRoi", faceSkinStats}}},
            };
            std::ofstream(context.outputDirectory / "GroomRasterVsPtLssCompare.json") << report.dump(2);

            const double portraitMae = portraitStats["mae"].get<double>();
            require(portraitMae < 0.25,
                    "Unexpectedly large divergence between realtime raster and LSS PT reference (portraitMAE=" +
                        std::to_string(portraitMae) + ")");

            return RHITestResult::pass(
                "1280x720 Raster=" + std::to_string(medianOf(rasterTotals)) + " ms vs Dynamic LSS PT(1spp)=" +
                std::to_string(medianOf(pt1sppTotals)) + " ms; fullMAE=" +
                std::to_string(fullStats["mae"].get<double>()) + " portraitMAE=" + std::to_string(portraitMae));
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomRasterVsPathTraceLssCompareTest);

class GroomPathTracingLssDLSSRRBenchmarkTest final : public RHITest
{
public:
    GroomPathTracingLssDLSSRRBenchmarkTest()
    {
        name = "groom_pathtracing_lss_dlss_rr_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!rhiBenchmarksEnabled()) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            RenderSampleLoadResult rrSample;
            RenderSampleLoadResult rawSample;
            std::string log;
            require(loadBuiltInRenderSample("groom-pathtracing-lss-dlss-rr", rrSample, log),
                    "Failed to load groom-pathtracing-lss-dlss-rr: " + log);
            require(loadBuiltInRenderSample("groom-pathtracing-lss", rawSample, log),
                    "Failed to load groom-pathtracing-lss: " + log);
            require(std::filesystem::exists(rrSample.desc.scenePath), "Missing GroomLookDev scene");

            scene::SceneDocument document;
            require(document.load(rrSample.desc.scenePath), "Failed to load GroomLookDev scene");

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false, {}, true)) {
                return RHITestResult::skip("Streamline DLSS-RR runtime unavailable: " + preview.lastLog());
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 1280u;
            constexpr uint32_t kHeight = 720u;
            constexpr uint32_t kFrames = 20u;
            constexpr uint32_t kWarmup = 6u;

            // 1. Raw noisy 1 spp 6-bounce dynamic LSS baseline (frame 19) + 16 spp reference (frame 19)
            rawSample.graph.markDirty();
            for (uint32_t f = 0; f < kFrames; ++f) {
                require(bool(preview.render(rawSample.graph, kWidth, kHeight, rawSample.desc.previewOutput, f == kFrames - 1u)),
                        "Raw 1spp PT render failed: " + preview.lastLog());
            }
            const std::vector<uint32_t> raw1sppPixels = preview.pixels();

            // 2. Dynamic LSS + DLSS-RR helper (Quality and DLAA)
            struct DLSSRRRun {
                double totalMs = 0.0;
                double pathTraceMs = 0.0;
                double dlssRrMs = 0.0;
                double sceneAsMs = 0.0;
                double blasUpdateMs = 0.0;
                std::vector<uint32_t> pixels;
                nlohmann::json nodesMs = nlohmann::json::object();
            };

            auto runDlssRrMode = [&](const char* mode) -> DLSSRRRun {
                RenderSampleLoadResult s;
                require(loadBuiltInRenderSample("groom-pathtracing-lss-dlss-rr", s, log), log);
                if (auto* rrNode = s.graph.findNode("DLSSRR")) {
                    rrNode->properties["mode"] = mode;
                }
                s.graph.markDirty();

                std::vector<double> totals, ptTimes, rrTimes, asTimes, updateTimes;
                std::map<std::string, std::vector<double>> nodeSamples;
                for (uint32_t f = 0; f < kFrames; ++f) {
                    require(bool(preview.render(s.graph, kWidth, kHeight, s.desc.previewOutput, f == kFrames - 1u)),
                            std::string("DLSS-RR mode=") + mode + " failed: " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= kWarmup) {
                        const auto& st = completed.back();
                        totals.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            nodeSamples[n.name].push_back(n.gpuMilliseconds);
                            if (n.name == "PathTrace") { ptTimes.push_back(n.gpuMilliseconds); }
                            else if (n.name == "DLSSRR") { rrTimes.push_back(n.gpuMilliseconds); }
                            else if (n.name == "SceneAS") {
                                asTimes.push_back(n.gpuMilliseconds);
                                for (const auto& sec : n.sections) {
                                    if (sec.name == "GroomLssBlasUpdate" || sec.name == "GroomAabbBlasUpdate") {
                                        updateTimes.push_back(sec.gpuMilliseconds);
                                    }
                                }
                            }
                        }
                    }
                }
                DLSSRRRun out{};
                out.totalMs = medianOf(totals);
                out.pathTraceMs = medianOf(ptTimes);
                out.dlssRrMs = medianOf(rrTimes);
                out.sceneAsMs = medianOf(asTimes);
                out.blasUpdateMs = medianOf(updateTimes);
                for (const auto& [k, v] : nodeSamples) { out.nodesMs[k] = medianOf(v); }
                out.pixels = preview.pixels();
                require(!updateTimes.empty(), std::string("Expected in-place Groom BLAS Update in DLSS-RR mode=") + mode);
                require(!rrTimes.empty(), std::string("Expected DLSSRR pass execution in mode=") + mode);
                return out;
            };

            const DLSSRRRun qualityRun = runDlssRrMode("Quality");
            const DLSSRRRun dlaaRun = runDlssRrMode("DLAA");

            // Measure high-frequency skin/portrait spatial noise (mean absolute neighbor gradient in face ROI)
            // to quantify denoising effectiveness: DLSS-RR must dramatically cut 1 spp noise!
            auto faceNoiseMetric = [&](const std::vector<uint32_t>& px) -> double {
                const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                double sumGrad = 0.0;
                size_t cnt = 0u;
                // Smooth cheek/forehead ROI (x: 540..740, y: 200..440)
                for (uint32_t y = 200u; y < 440u; ++y) {
                    for (uint32_t x = 540u; x < 740u; ++x) {
                        const size_t i0 = (size_t(y) * kWidth + x) * 4u;
                        const size_t ix = (size_t(y) * kWidth + (x + 1u)) * 4u;
                        const size_t iy = (size_t(y + 1u) * kWidth + x) * 4u;
                        const double gx = (std::abs(int(b[i0 + 0]) - int(b[ix + 0])) +
                                           std::abs(int(b[i0 + 1]) - int(b[ix + 1])) +
                                           std::abs(int(b[i0 + 2]) - int(b[ix + 2]))) / (3.0 * 255.0);
                        const double gy = (std::abs(int(b[i0 + 0]) - int(b[iy + 0])) +
                                           std::abs(int(b[i0 + 1]) - int(b[iy + 1])) +
                                           std::abs(int(b[i0 + 2]) - int(b[iy + 2]))) / (3.0 * 255.0);
                        sumGrad += 0.5 * (gx + gy);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sumGrad / double(cnt)) : 0.0;
            };

            const double rawNoise = faceNoiseMetric(raw1sppPixels);
            const double qualityNoise = faceNoiseMetric(qualityRun.pixels);
            const double dlaaNoise = faceNoiseMetric(dlaaRun.pixels);

            std::filesystem::create_directories(context.outputDirectory);
            require(saveRgba8Png(context.outputDirectory / "GroomDlssRrLss_1sppRaw.png",
                                 reinterpret_cast<const uint8_t*>(raw1sppPixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomDlssRrLss_Quality.png",
                                 reinterpret_cast<const uint8_t*>(qualityRun.pixels.data()), kWidth, kHeight, log),
                    log);
            require(saveRgba8Png(context.outputDirectory / "GroomDlssRrLss_DLAA.png",
                                 reinterpret_cast<const uint8_t*>(dlaaRun.pixels.data()), kWidth, kHeight, log),
                    log);

            // 3-panel comparison strip: Raw 1 spp | DLSS-RR Quality | DLSS-RR DLAA (crop center portrait 640x720 each -> 1920x720)
            constexpr uint32_t kCropW = 640u;
            constexpr uint32_t kCropX = (kWidth - kCropW) / 2u;
            std::vector<uint8_t> strip(size_t(kCropW * 3u) * kHeight * 4u, 255u);
            const uint8_t* srcs[3]{
                reinterpret_cast<const uint8_t*>(raw1sppPixels.data()),
                reinterpret_cast<const uint8_t*>(qualityRun.pixels.data()),
                reinterpret_cast<const uint8_t*>(dlaaRun.pixels.data()),
            };
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t panel = 0; panel < 3u; ++panel) {
                    std::memcpy(&strip[(size_t(y) * (kCropW * 3u) + panel * kCropW) * 4u],
                                &srcs[panel][(size_t(y) * kWidth + kCropX) * 4u],
                                size_t(kCropW) * 4u);
                }
                for (uint32_t div = 1u; div <= 2u; ++div) {
                    const size_t idx = (size_t(y) * (kCropW * 3u) + div * kCropW) * 4u;
                    strip[idx + 0] = 220u; strip[idx + 1] = 220u; strip[idx + 2] = 220u; strip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomDlssRrLss_CompareStrip.png",
                                 strip.data(), kCropW * 3u, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"segments", 249117},
                {"maxDepth", 6},
                {"samples", 1},
                {"faceSpatialNoiseGradient",
                 {{"raw1spp", rawNoise},
                  {"dlssRrQuality", qualityNoise},
                  {"dlssRrDlaa", dlaaNoise},
                  {"qualityNoiseReductionRatio", qualityNoise > 0.0 ? (rawNoise / qualityNoise) : 0.0},
                  {"dlaaNoiseReductionRatio", dlaaNoise > 0.0 ? (rawNoise / dlaaNoise) : 0.0}}},
                {"dlssRrQuality",
                 {{"totalMs", qualityRun.totalMs},
                  {"fps", qualityRun.totalMs > 0.0 ? (1000.0 / qualityRun.totalMs) : 0.0},
                  {"pathTraceMs", qualityRun.pathTraceMs},
                  {"dlssRrMs", qualityRun.dlssRrMs},
                  {"sceneAsMs", qualityRun.sceneAsMs},
                  {"blasUpdateMs", qualityRun.blasUpdateMs},
                  {"nodesMs", qualityRun.nodesMs}}},
                {"dlssRrDlaa",
                 {{"totalMs", dlaaRun.totalMs},
                  {"fps", dlaaRun.totalMs > 0.0 ? (1000.0 / dlaaRun.totalMs) : 0.0},
                  {"pathTraceMs", dlaaRun.pathTraceMs},
                  {"dlssRrMs", dlaaRun.dlssRrMs},
                  {"sceneAsMs", dlaaRun.sceneAsMs},
                  {"blasUpdateMs", dlaaRun.blasUpdateMs},
                  {"nodesMs", dlaaRun.nodesMs}}},
            };
            std::ofstream(context.outputDirectory / "GroomDlssRrLssBenchmark.json") << report.dump(2);

            require(qualityNoise < rawNoise * 0.35,
                    "Expected DLSS-RR Quality to cut 1 spp spatial noise by >65% (raw=" +
                        std::to_string(rawNoise) + ", quality=" + std::to_string(qualityNoise) + ")");
            require(dlaaNoise < rawNoise * 0.35,
                    "Expected DLSS-RR DLAA to cut 1 spp spatial noise by >65% (raw=" +
                        std::to_string(rawNoise) + ", dlaa=" + std::to_string(dlaaNoise) + ")");

            return RHITestResult::pass(
                "15K Dynamic LSS + DLSS-RR (720p 1spp 6-bounce): Quality=" + std::to_string(qualityRun.totalMs) +
                " ms (" + std::to_string(1000.0 / std::max(qualityRun.totalMs, 1e-6)) + " FPS, noise " +
                std::to_string(rawNoise / std::max(qualityNoise, 1e-6)) + "x lower); DLAA=" +
                std::to_string(dlaaRun.totalMs) + " ms (" + std::to_string(1000.0 / std::max(dlaaRun.totalMs, 1e-6)) +
                " FPS, noise " + std::to_string(rawNoise / std::max(dlaaNoise, 1e-6)) + "x lower)");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomPathTracingLssDLSSRRBenchmarkTest);

class GroomLumenTranslucencyVolumeCornellCompareTest final : public RHITest
{
public:
    GroomLumenTranslucencyVolumeCornellCompareTest()
    {
        name = "groom_lumen_translucency_volume_cornell_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const auto scenePath = root / "Asset/Lumen/CornellBox.metallic_scene.json";
            const auto cornellGraphPath = root / "Pipelines/Samples/lumen_cornell_box.metallic_graph.json";
            if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(cornellGraphPath)) {
                return RHITestResult::skip("Missing CornellBox scene or lumen_cornell_box graph");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainsPath = std::filesystem::absolute(
                context.outputDirectory / "CornellSilverHairCurtains.strands.json");

            // Build two dense silver-white hair curtains inside CornellBox (z = +0.55, clear of tall/short boxes):
            // Left curtain hugs the RED wall (x in [-0.84, -0.38]); Right curtain hugs the GREEN wall (x in [+0.38, +0.84]).
            scene::StrandAsset curtains;
            curtains.materialRoot = root / "Asset";
            curtains.materials = {"asset://Materials/HairLibrary/SilverWhiteHair.material"};
            constexpr uint32_t kPerSide = 64u;
            constexpr uint32_t kPts = 10u;
            auto addCurtain = [&](float xMin, float xMax, uint32_t baseId) {
                for (uint32_t s = 0; s < kPerSide; ++s) {
                    const float u = float(s) / float(kPerSide - 1u);
                    const float x = xMin + (xMax - xMin) * u;
                    const float zOff = 0.025f * std::sin(u * 22.0f);
                    scene::NativeStrand st;
                    st.id = baseId + s;
                    st.material = 0u;
                    st.opacity = 1.0f;
                    st.normal = {0.0f, 0.0f, 1.0f};
                    for (uint32_t p = 0; p < kPts; ++p) {
                        const float t = float(p) / float(kPts - 1u);
                        const float waveX = 0.012f * std::sin(t * 7.0f + u * 5.0f);
                        const std::array<float, 3> pos{x + waveX, 1.56f - 0.88f * t, 0.55f + zOff};
                        st.points.push_back({pos, pos, 0.0065f});
                    }
                    curtains.segmentCount += (kPts - 1u);
                    curtains.strands.push_back(std::move(st));
                }
            };
            addCurtain(-0.84f, -0.38f, 100u);
            addCurtain(0.38f, 0.84f, 200u);
            std::string error;
            require(scene::saveStrandAsset(curtainsPath, curtains, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load CornellBox.metallic_scene.json");
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "CornellSilverCurtains";
            inst.assetPath = curtainsPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount CornellSilverCurtains GroomInstance");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for CornellBox Lumen-Strand test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 512u;
            constexpr uint32_t kHeight = 512u;
            const nlohmann::json cornellCam = {
                {"eye", {0.0f, 1.03f, 3.55f}},
                {"center", {0.0f, 0.98f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 43.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 8.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(cornellCam), "Set CornellBox RenderView camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set CornellBox RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            preview.bindRenderView(&sharedView);

            auto buildRealtimeCornellGraph = [&](bool connectLumenVolume, bool enableHdriIbl) {
                RenderSampleLoadResult loaded;
                require(loadBuiltInRenderSample("lumen-cornell-box", loaded, error), error);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["camera"] = cornellCam;
                }
                // Remove old Temporal.color -> FinalBlit.source edge so Fiber composites over Lumen Temporal.color.
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass == "FinalBlit" && edge.dstField == "source") {
                        require(graph.removeEdge(edge.id), "Remove Temporal -> FinalBlit edge");
                        break;
                    }
                }
                // Remove debug visualization nodes to keep benchmark focused.
                for (const char* dbg : {"LumenSceneDebug", "LumenProbeDebug"}) {
                    if (auto* n = graph.findNode(dbg)) {
                        graph.removeNode(n->id);
                    }
                }

                auto* strandsNode = graph.addNode(
                    "StrandVisibilityPass", "Strands",
                    {{"useSceneGrooms", true},
                     {"rasterMode", "compute"},
                     {"capacity", 8},
                     {"useSceneLights", false},
                     {"castOpaqueShadows", false},
                     {"opaqueDepthMode", "auto"},
                     {"camera", cornellCam}},
                    665.0f, -120.0f);
                auto* fiberNode = graph.addNode(
                    "StrandLightingPass", "Fiber",
                    {{"overflowPolicy", "nearest"},
                     {"shadows", true},
                     {"shadowMode", "deepOpacityMap"},
                     {"useEnvironmentLighting", enableHdriIbl},
                     {"envBackground", false},
                     {"useSceneLights", false},
                     {"lightIntensity", 0.0f},
                     {"rimIntensity", 0.0f},
                     {"multiScatter", 0.70f},
                     {"shadowDensity", 1.5f},
                     {"rootAO", 0.0f},
                     {"lumenGiIntensity", 1.0f},
                     {"ambientTop", {0.45f, 0.45f, 0.45f}},
                     {"ambientIntensity", 0.45f},
                     {"ambientBottom", {0.25f, 0.25f, 0.25f}}},
                    1040.0f, -120.0f);
                require(strandsNode && fiberNode, "Add Strands + Fiber nodes to CornellBox Lumen graph");
                require(graph.addEdge("VBuffer.depth", "Strands.opaqueDepth") != nullptr, "Wire depth -> Strands");
                require(graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire rasterInfo -> Strands");
                require(graph.addEdge("Temporal.color", "Fiber.opaqueColor") != nullptr, "Wire Temporal.color -> Fiber");
                require(graph.addEdge("VBuffer.depth", "Fiber.opaqueDepth") != nullptr, "Wire depth -> Fiber");
                for (const char* fPort : {"segments", "materials", "frame", "records", "counts", "domDepth", "domOpacity"}) {
                    require(graph.addEdge(std::string("Strands.") + fPort, std::string("Fiber.") + fPort) != nullptr,
                            std::string("Wire Strands -> Fiber.") + fPort);
                }
                require(graph.addEdge("Fiber.color", "FinalBlit.source") != nullptr, "Wire Fiber -> FinalBlit");

                if (connectLumenVolume) {
                    auto* volNode = graph.addNode(
                        "LumenTranslucencyVolumePass", "TranslucencyVolume",
                        {{"gridPixelSize", 16},
                         {"endDistanceMeters", 8.0f},
                         {"spatialFilter", true},
                         {"jitter", false}},
                        665.0f, 340.0f);
                    require(volNode != nullptr, "Add LumenTranslucencyVolumePass");
                    require(graph.addEdge("VBuffer.depth", "TranslucencyVolume.depth") != nullptr, "Wire depth -> Volume");
                    require(graph.addEdge("VBuffer.rasterInfo", "TranslucencyVolume.rasterInfo") != nullptr, "Wire rasterInfo -> Volume");
                    for (const char* gPort : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                        require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                              std::string("TranslucencyVolume.") + gPort) != nullptr,
                                std::string("Wire GDF -> Volume.") + gPort);
                    }
                    require(graph.addEdge("SurfaceCache.cards", "TranslucencyVolume.cards") != nullptr, "Wire cards -> Volume");
                    require(graph.addEdge("SurfaceCache.scene", "TranslucencyVolume.cardScene") != nullptr, "Wire cardScene -> Volume");
                    require(graph.addEdge("SurfaceCache.depth", "TranslucencyVolume.cardDepth") != nullptr, "Wire cardDepth -> Volume");
                    require(graph.addEdge("Radiosity.lighting", "TranslucencyVolume.cardLighting") != nullptr, "Wire Radiosity -> Volume");
                    for (const char* vPort : {"giAmbient", "giDirectional", "giGrid"}) {
                        require(graph.addEdge(std::string("TranslucencyVolume.") + vPort,
                                              std::string("Fiber.") + vPort) != nullptr,
                                std::string("Wire Volume -> Fiber.") + vPort);
                    }
                }
                graph.markDirty();
                return graph;
            };

            struct RunResult {
                std::vector<uint32_t> pixels;
                double volumeMs = 0.0;
                double fiberMs = 0.0;
                double totalMs = 0.0;
            };

            auto runGraphFrames = [&](RenderGraph& graph, uint32_t frameCount) -> RunResult {
                std::vector<double> volSamples, fibSamples, totSamples;
                for (uint32_t f = 0; f < frameCount; ++f) {
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", f == frameCount - 1u)),
                            "Render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= 2u) {
                        const auto& st = completed.back();
                        totSamples.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "TranslucencyVolume") { volSamples.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Fiber") { fibSamples.push_back(n.gpuMilliseconds); }
                        }
                    }
                }
                return {preview.pixels(), medianOf(volSamples), medianOf(fibSamples), medianOf(totSamples)};
            };

            // 1. No-Lumen Strand baseline (8 frames so opaque room Lumen converges)
            RenderGraph noLumenGraph = buildRealtimeCornellGraph(false, false);
            const RunResult noLumenRes = runGraphFrames(noLumenGraph, 8u);

            // 2. Phase L1 Lumen-Strand (LumenTranslucencyVolume -> StrandLightingPass)
            RenderGraph lumenGraph = buildRealtimeCornellGraph(true, false);
            const RunResult lumenRes = runGraphFrames(lumenGraph, 8u);

            // 3. No-double-counting check: keep bright HDRI active while Lumen Volume is wired,
            // toggling ONLY Fiber.useEnvironmentLighting (false vs true) -> HDRI IBL must NOT double-count!
            // Also verify the same bright HDRI WITHOUT Lumen would drastically brighten the hair.
            const auto brightHdrPath = root / "Asset/ABeautifulGame/environment.hdr";
            {
                EnvironmentSettings env = document.environment();
                env.enabled = true;
                env.path = brightHdrPath;
                env.intensity = 2.0f;
                env.visible = false;
                preview.setEnvironment(env);
            }
            RenderGraph noLumenHdriGraph = buildRealtimeCornellGraph(false, true);
            const RunResult noLumenHdriRes = runGraphFrames(noLumenHdriGraph, 8u);
            RenderGraph lumenWithEnvOffGraph = buildRealtimeCornellGraph(true, false);
            const RunResult lumenWithEnvOffRes = runGraphFrames(lumenWithEnvOffGraph, 8u);
            RenderGraph lumenWithEnvOnGraph = buildRealtimeCornellGraph(true, true);
            const RunResult lumenWithEnvOnRes = runGraphFrames(lumenWithEnvOnGraph, 8u);
            preview.setEnvironment(document.environment());

            // 4. Hardware LSS Path Tracing Ground Truth (6 bounces, 128 spp accumulated)
            RenderGraph ptGraph;
            auto* asNode = ptGraph.addNode(
                "SceneAccelerationStructurePass", "SceneAS",
                {{"groomCurveMode", "auto"}, {"AsyncComputePreferred", false}, {"camera", cornellCam}},
                -240.0f, 0.0f);
            auto* ptNode = ptGraph.addNode(
                "ScenePathTracePass", "PathTrace",
                {{"bsdf", "openpbr"},
                 {"samples", 16},
                 {"maxDepth", 6},
                 {"accumulate", true},
                 {"cacheMode", "off"},
                 {"outputLinear", true},
                 {"camera", cornellCam}},
                0.0f, 0.0f);
            auto* blitNode = ptGraph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
            require(asNode && ptNode && blitNode, "Build CornellBox LSS PT reference graph");
            require(ptGraph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                    "Wire Cornell SceneAS -> PathTrace");
            require(ptGraph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                    "Wire Cornell PathTrace -> FinalBlit");
            ptGraph.markDirty();
            const RunResult ptRes = runGraphFrames(ptGraph, 8u); // 8 x 16 = 128 spp

            // Project exact curtain centers (-0.61, 1.12, 0.55) and (+0.61, 1.12, 0.55) under shared 43-deg square camera:
            // d = 3.0m -> halfExtent = 3.0 * tan(21.5 deg) = 1.182m -> x in [-0.78, -0.44] => u in [0.17, 0.31] => px in [90, 158];
            // right x in [+0.44, +0.78] => u in [0.69, 0.83] => px in [354, 422]; y in [0.76, 1.48] => py in [148, 300].
            // Use inner curtain core boxes so 100% of sampled pixels sit on hair strands (zero wall overlap).
            constexpr uint32_t kLeftX0 = 100u, kLeftX1 = 152u;
            constexpr uint32_t kRightX0 = 360u, kRightX1 = 412u;
            constexpr uint32_t kCurtainY0 = 165u, kCurtainY1 = 290u;
            auto roiRgb = [&](const std::vector<uint32_t>& px, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum[0] += b[i + 0] / 255.0;
                        sum[1] += b[i + 1] / 255.0;
                        sum[2] += b[i + 2] / 255.0;
                        ++cnt;
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto roiMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            const auto noLumenL = roiRgb(noLumenRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto noLumenR = roiRgb(noLumenRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto lumenL = roiRgb(lumenRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto lumenR = roiRgb(lumenRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto ptL = roiRgb(ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto ptR = roiRgb(ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);

            const double noLumenLeftRG = noLumenL[0] / std::max(noLumenL[1], 1e-4);
            const double noLumenRightRG = noLumenR[0] / std::max(noLumenR[1], 1e-4);
            const double lumenLeftRG = lumenL[0] / std::max(lumenL[1], 1e-4);
            const double lumenRightGR = lumenR[1] / std::max(lumenR[0], 1e-4);
            const double ptLeftRG = ptL[0] / std::max(ptL[1], 1e-4);
            const double ptRightGR = ptR[1] / std::max(ptR[0], 1e-4);

            const double hdriDoubleCountDeltaL = roiMae(
                lumenWithEnvOffRes.pixels, lumenWithEnvOnRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const double hdriDoubleCountDeltaR = roiMae(
                lumenWithEnvOffRes.pixels, lumenWithEnvOnRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const double noLumenHdriDelta = 0.5 * (
                roiMae(noLumenRes.pixels, noLumenHdriRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(noLumenRes.pixels, noLumenHdriRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));

            const double noLumenVsPtCurtainMae = 0.5 * (
                roiMae(noLumenRes.pixels, ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(noLumenRes.pixels, ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));
            const double lumenVsPtCurtainMae = 0.5 * (
                roiMae(lumenRes.pixels, ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(lumenRes.pixels, ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));

            // Save 3-panel side-by-side comparison PNG (Left: No-Lumen | Center: Lumen-Strand | Right: LSS PathTrace 64 spp)
            std::vector<uint8_t> strip(size_t(kWidth * 3u) * kHeight * 4u, 255u);
            const uint8_t* srcs[3]{
                reinterpret_cast<const uint8_t*>(noLumenRes.pixels.data()),
                reinterpret_cast<const uint8_t*>(lumenRes.pixels.data()),
                reinterpret_cast<const uint8_t*>(ptRes.pixels.data()),
            };
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t panel = 0; panel < 3u; ++panel) {
                    std::memcpy(&strip[(size_t(y) * (kWidth * 3u) + panel * kWidth) * 4u],
                                &srcs[panel][size_t(y) * kWidth * 4u],
                                size_t(kWidth) * 4u);
                }
                for (uint32_t div = 1u; div <= 2u; ++div) {
                    const size_t idx = (size_t(y) * (kWidth * 3u) + div * kWidth) * 4u;
                    strip[idx + 0] = 230u; strip[idx + 1] = 230u; strip[idx + 2] = 230u; strip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomLumenCornell_3WayCompare.png",
                                 strip.data(), kWidth * 3u, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"noLumen",
                 {{"leftCurtainRgb", noLumenL},
                  {"rightCurtainRgb", noLumenR},
                  {"leftRtoG", noLumenLeftRG},
                  {"rightRtoG", noLumenRightRG},
                  {"fiberMs", noLumenRes.fiberMs},
                  {"totalMs", noLumenRes.totalMs},
                  {"curtainMaeVsPt", noLumenVsPtCurtainMae}}},
                {"lumenStrand",
                 {{"leftCurtainRgb", lumenL},
                  {"rightCurtainRgb", lumenR},
                  {"leftRtoG", lumenLeftRG},
                  {"rightGtoR", lumenRightGR},
                  {"volumeMs", lumenRes.volumeMs},
                  {"fiberMs", lumenRes.fiberMs},
                  {"totalMs", lumenRes.totalMs},
                  {"curtainMaeVsPt", lumenVsPtCurtainMae},
                  {"hdriDoubleCountDeltaL", hdriDoubleCountDeltaL},
                  {"hdriDoubleCountDeltaR", hdriDoubleCountDeltaR},
                  {"noLumenHdriBaselineDelta", noLumenHdriDelta}}},
                {"lssPathTrace64spp",
                 {{"leftCurtainRgb", ptL},
                  {"rightCurtainRgb", ptR},
                  {"leftRtoG", ptLeftRG},
                  {"rightGtoR", ptRightGR}}},
            };
            std::ofstream(context.outputDirectory / "GroomLumenCornellCompare.json") << report.dump(2);

            const double lumenRightRG = lumenR[0] / std::max(lumenR[1], 1e-4);
            const double chromaSplitNoLumen = noLumenLeftRG - noLumenRightRG;
            const double chromaSplitLumen = lumenLeftRG - lumenRightRG;
            require(std::abs(chromaSplitNoLumen) < 0.05,
                    "Expected No-Lumen baseline curtains to lack wall color bleeding (split=" +
                        std::to_string(chromaSplitNoLumen) + ")");
            require(lumenLeftRG > noLumenLeftRG + 0.07 && lumenRightGR > 1.01 && chromaSplitLumen > 0.15,
                    "Expected Lumen-Strand red-left / green-right GI color bleeding (leftRG=" +
                        std::to_string(lumenLeftRG) + ", rightGR=" + std::to_string(lumenRightGR) +
                        ", split=" + std::to_string(chromaSplitLumen) + ")");
            require(ptLeftRG > 1.15 && ptRightGR > 1.15,
                    "Expected LSS PT reference to show red-left / green-right color bleeding");
            require(noLumenHdriDelta > 0.15,
                    "Expected bright HDRI probe to strongly light No-Lumen strands (delta=" +
                        std::to_string(noLumenHdriDelta) + ")");
            require(hdriDoubleCountDeltaL < 0.005 && hdriDoubleCountDeltaR < 0.005,
                    "HDRI IBL leaked / double-counted on top of LumenTranslucencyVolume (deltaL=" +
                        std::to_string(hdriDoubleCountDeltaL) + ", deltaR=" + std::to_string(hdriDoubleCountDeltaR) + ")");
            require(lumenVsPtCurtainMae < noLumenVsPtCurtainMae,
                    "Expected Lumen-Strand to move closer to LSS PT ground truth than No-Lumen (" +
                        std::to_string(lumenVsPtCurtainMae) + " vs " + std::to_string(noLumenVsPtCurtainMae) + ")");

            return RHITestResult::pass(
                "CornellBox Phase L1 Lumen-Strand: Left R/G=" + std::to_string(lumenLeftRG) +
                " (PT=" + std::to_string(ptLeftRG) + "), Right G/R=" + std::to_string(lumenRightGR) +
                " (PT=" + std::to_string(ptRightGR) + "), Curtain MAE vs PT: NoLumen=" +
                std::to_string(noLumenVsPtCurtainMae) + " -> Lumen=" + std::to_string(lumenVsPtCurtainMae) +
                ", Volume=" + std::to_string(lumenRes.volumeMs) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomLumenTranslucencyVolumeCornellCompareTest);

class GroomLumenRadianceCacheCornellCompareTest final : public RHITest
{
public:
    GroomLumenRadianceCacheCornellCompareTest()
    {
        name = "groom_lumen_radiance_cache_cornell_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const auto scenePath = root / "Asset/Lumen/CornellBox.metallic_scene.json";
            const auto cornellGraphPath = root / "Pipelines/Samples/lumen_cornell_box.metallic_graph.json";
            if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(cornellGraphPath)) {
                return RHITestResult::skip("Missing CornellBox scene or lumen_cornell_box graph");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainsPath = std::filesystem::absolute(
                context.outputDirectory / "CornellSilverHairCurtainsL2.strands.json");

            scene::StrandAsset curtains;
            curtains.materialRoot = root / "Asset";
            curtains.materials = {"asset://Materials/HairLibrary/SilverWhiteHair.material"};
            constexpr uint32_t kPerSide = 64u;
            constexpr uint32_t kPts = 10u;
            auto addCurtain = [&](float xMin, float xMax, uint32_t baseId) {
                for (uint32_t s = 0; s < kPerSide; ++s) {
                    const float u = float(s) / float(kPerSide - 1u);
                    const float x = xMin + (xMax - xMin) * u;
                    const float zOff = 0.025f * std::sin(u * 22.0f);
                    scene::NativeStrand st;
                    st.id = baseId + s;
                    st.material = 0u;
                    st.opacity = 1.0f;
                    st.normal = {0.0f, 0.0f, 1.0f};
                    for (uint32_t p = 0; p < kPts; ++p) {
                        const float t = float(p) / float(kPts - 1u);
                        const float waveX = 0.012f * std::sin(t * 7.0f + u * 5.0f);
                        const std::array<float, 3> pos{x + waveX, 1.56f - 0.88f * t, 0.55f + zOff};
                        st.points.push_back({pos, pos, 0.0065f});
                    }
                    curtains.segmentCount += (kPts - 1u);
                    curtains.strands.push_back(std::move(st));
                }
            };
            addCurtain(-0.84f, -0.38f, 100u);
            addCurtain(0.38f, 0.84f, 200u);
            std::string error;
            require(scene::saveStrandAsset(curtainsPath, curtains, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load CornellBox.metallic_scene.json");
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "CornellSilverCurtainsL2";
            inst.assetPath = curtainsPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount CornellSilverCurtainsL2 GroomInstance");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for CornellBox Phase L2 RadianceCache test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 512u;
            constexpr uint32_t kHeight = 512u;
            const nlohmann::json cornellCam = {
                {"eye", {0.0f, 1.03f, 3.55f}},
                {"center", {0.0f, 0.98f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 43.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 8.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(cornellCam), "Set CornellBox Phase L2 RenderView camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set CornellBox Phase L2 RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            preview.bindRenderView(&sharedView);

            auto buildRealtimeCornellGraph = [&](bool connectVolume, bool connectRadianceCache, bool markStrandProbes) {
                RenderSampleLoadResult loaded;
                require(loadBuiltInRenderSample("lumen-cornell-box", loaded, error), error);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["camera"] = cornellCam;
                }
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass == "FinalBlit" && edge.dstField == "source") {
                        require(graph.removeEdge(edge.id), "Remove Temporal -> FinalBlit edge");
                        break;
                    }
                }
                for (const char* dbg : {"LumenSceneDebug", "LumenProbeDebug"}) {
                    if (auto* n = graph.findNode(dbg)) {
                        graph.removeNode(n->id);
                    }
                }

                auto* strandsNode = graph.addNode(
                    "StrandVisibilityPass", "Strands",
                    {{"useSceneGrooms", true},
                     {"rasterMode", "compute"},
                     {"capacity", 8},
                     {"exportFrontPosition", markStrandProbes},
                     {"useSceneLights", false},
                     {"castOpaqueShadows", false},
                     {"opaqueDepthMode", "auto"},
                     {"camera", cornellCam}},
                    665.0f, -120.0f);
                auto* fiberNode = graph.addNode(
                    "StrandLightingPass", "Fiber",
                    {{"overflowPolicy", "nearest"},
                     {"shadows", true},
                     {"shadowMode", "deepOpacityMap"},
                     {"useEnvironmentLighting", false},
                     {"envBackground", false},
                     {"useSceneLights", false},
                     {"lightIntensity", 0.0f},
                     {"rimIntensity", 0.0f},
                     {"multiScatter", 0.70f},
                     {"shadowDensity", 1.5f},
                     {"rootAO", 0.0f},
                     {"lumenGiIntensity", 1.0f},
                     {"ambientTop", {0.55f, 0.55f, 0.55f}},
                     {"ambientIntensity", 0.0f},
                     {"ambientBottom", {0.42f, 0.42f, 0.42f}}},
                    1040.0f, -120.0f);
                require(strandsNode && fiberNode, "Add Strands + Fiber nodes to CornellBox Phase L2 graph");
                require(graph.addEdge("VBuffer.depth", "Strands.opaqueDepth") != nullptr, "Wire depth -> Strands");
                require(graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire rasterInfo -> Strands");
                require(graph.addEdge("Temporal.color", "Fiber.opaqueColor") != nullptr, "Wire Temporal.color -> Fiber");
                require(graph.addEdge("VBuffer.depth", "Fiber.opaqueDepth") != nullptr, "Wire depth -> Fiber");
                for (const char* fPort : {"segments", "materials", "frame", "records", "counts", "domDepth", "domOpacity"}) {
                    require(graph.addEdge(std::string("Strands.") + fPort, std::string("Fiber.") + fPort) != nullptr,
                            std::string("Wire Strands -> Fiber.") + fPort);
                }
                require(graph.addEdge("Fiber.color", "FinalBlit.source") != nullptr, "Wire Fiber -> FinalBlit");

                if (connectVolume) {
                    auto* volNode = graph.addNode(
                        "LumenTranslucencyVolumePass", "TranslucencyVolume",
                        {{"gridPixelSize", 16},
                         {"endDistanceMeters", 8.0f},
                         {"spatialFilter", true},
                         {"jitter", false}},
                        665.0f, 340.0f);
                    require(volNode != nullptr, "Add LumenTranslucencyVolumePass");
                    require(graph.addEdge("VBuffer.depth", "TranslucencyVolume.depth") != nullptr, "Wire depth -> Volume");
                    require(graph.addEdge("VBuffer.rasterInfo", "TranslucencyVolume.rasterInfo") != nullptr, "Wire rasterInfo -> Volume");
                    for (const char* gPort : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                        require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                              std::string("TranslucencyVolume.") + gPort) != nullptr,
                                std::string("Wire GDF -> Volume.") + gPort);
                    }
                    require(graph.addEdge("SurfaceCache.cards", "TranslucencyVolume.cards") != nullptr, "Wire cards -> Volume");
                    require(graph.addEdge("SurfaceCache.scene", "TranslucencyVolume.cardScene") != nullptr, "Wire cardScene -> Volume");
                    require(graph.addEdge("SurfaceCache.depth", "TranslucencyVolume.cardDepth") != nullptr, "Wire cardDepth -> Volume");
                    require(graph.addEdge("Radiosity.lighting", "TranslucencyVolume.cardLighting") != nullptr, "Wire Radiosity -> Volume");
                    for (const char* vPort : {"giAmbient", "giDirectional", "giGrid"}) {
                        require(graph.addEdge(std::string("TranslucencyVolume.") + vPort,
                                              std::string("Fiber.") + vPort) != nullptr,
                                std::string("Wire Volume -> Fiber.") + vPort);
                    }
                }
                if (connectRadianceCache) {
                    auto* rcNode = graph.addNode(
                        "LumenRadianceCachePass", "RadianceCache",
                        {{"worldExtent", 5.0f},
                         {"gridResolution", 96},
                         {"clipmapCount", 1},
                         {"probeResolution", 8},
                         {"atlasProbesPerAxis", 64},
                         {"traceBudget", 4096},
                         {"maxTraceDistance", 5.0f}},
                        665.0f, 520.0f);
                    require(rcNode != nullptr, "Add LumenRadianceCachePass");
                    require(graph.addEdge("Deferred.lumenPosition", "RadianceCache.position") != nullptr,
                            "Wire Deferred.lumenPosition -> RadianceCache.position");
                    require(graph.addEdge("Deferred.lumenNormal", "RadianceCache.normal") != nullptr,
                            "Wire Deferred.lumenNormal -> RadianceCache.normal");
                    if (markStrandProbes) {
                        require(graph.addEdge("Strands.frontPosition", "RadianceCache.extraPosition") != nullptr,
                                "Wire Strands.frontPosition -> RadianceCache.extraPosition");
                    }
                    for (const char* gPort : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                        require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                              std::string("RadianceCache.") + gPort) != nullptr,
                                std::string("Wire GDF -> RadianceCache.") + gPort);
                    }
                    require(graph.addEdge("SurfaceCache.cards", "RadianceCache.cards") != nullptr, "Wire cards -> RadianceCache");
                    require(graph.addEdge("SurfaceCache.scene", "RadianceCache.cardScene") != nullptr, "Wire cardScene -> RadianceCache");
                    require(graph.addEdge("SurfaceCache.depth", "RadianceCache.cardDepth") != nullptr, "Wire cardDepth -> RadianceCache");
                    require(graph.addEdge("Radiosity.lighting", "RadianceCache.cardLighting") != nullptr, "Wire Radiosity -> RadianceCache");
                    for (const char* rcPort : {"cacheIndirection", "cacheClipmaps", "cacheRadiance"}) {
                        require(graph.addEdge(std::string("RadianceCache.") + rcPort,
                                              std::string("Fiber.") + rcPort) != nullptr,
                                std::string("Wire RadianceCache -> Fiber.") + rcPort);
                    }
                }
                graph.markDirty();
                return graph;
            };

            struct RunResult {
                std::vector<uint32_t> pixels;
                double volumeMs = 0.0;
                double radianceCacheMs = 0.0;
                double fiberMs = 0.0;
                double totalMs = 0.0;
            };

            auto runGraphFrames = [&](RenderGraph& graph, uint32_t frameCount) -> RunResult {
                std::vector<double> volSamples, rcSamples, fibSamples, totSamples;
                for (uint32_t f = 0; f < frameCount; ++f) {
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", f == frameCount - 1u)),
                            "Render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= 3u) {
                        const auto& st = completed.back();
                        totSamples.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "TranslucencyVolume") { volSamples.push_back(n.gpuMilliseconds); }
                            else if (n.name == "RadianceCache") { rcSamples.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Fiber") { fibSamples.push_back(n.gpuMilliseconds); }
                        }
                    }
                }
                return {preview.pixels(), medianOf(volSamples), medianOf(rcSamples), medianOf(fibSamples), medianOf(totSamples)};
            };

            // 1. No-Lumen baseline
            RenderGraph noLumenGraph = buildRealtimeCornellGraph(false, false, false);
            const RunResult noLumenRes = runGraphFrames(noLumenGraph, 8u);

            // 2. Phase L1: LumenTranslucencyVolume only
            RenderGraph l1Graph = buildRealtimeCornellGraph(true, false, false);
            const RunResult l1Res = runGraphFrames(l1Graph, 8u);

            // 3. Phase L2: LumenRadianceCache (with strand probe marking) + Phase L1 Volume fallback
            RenderGraph l2Graph = buildRealtimeCornellGraph(true, true, true);
            const RunResult l2Res = runGraphFrames(l2Graph, 10u);

            // 4. Uncovered fallback check: RadianceCache + Volume wired, WITHOUT strand probe marking so floating
            //    curtains at cellSize=0.104m fall outside RadianceCache cells and must fall back cleanly to Phase L1 Volume.
            RenderGraph fallbackGraph = buildRealtimeCornellGraph(true, true, false);
            const RunResult fallbackRes = runGraphFrames(fallbackGraph, 8u);

            // 5. Hardware LSS Path Tracing Ground Truth (6 bounces, 128 spp accumulated)
            RenderGraph ptGraph;
            auto* asNode = ptGraph.addNode(
                "SceneAccelerationStructurePass", "SceneAS",
                {{"groomCurveMode", "auto"}, {"AsyncComputePreferred", false}, {"camera", cornellCam}},
                -240.0f, 0.0f);
            auto* ptNode = ptGraph.addNode(
                "ScenePathTracePass", "PathTrace",
                {{"bsdf", "openpbr"},
                 {"samples", 16},
                 {"maxDepth", 6},
                 {"accumulate", true},
                 {"cacheMode", "off"},
                 {"outputLinear", true},
                 {"camera", cornellCam}},
                0.0f, 0.0f);
            auto* blitNode = ptGraph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
            require(asNode && ptNode && blitNode, "Build CornellBox Phase L2 LSS PT reference graph");
            require(ptGraph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                    "Wire Cornell SceneAS -> PathTrace");
            require(ptGraph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                    "Wire Cornell PathTrace -> FinalBlit");
            ptGraph.markDirty();
            const RunResult ptRes = runGraphFrames(ptGraph, 8u);

            constexpr uint32_t kLeftX0 = 100u, kLeftX1 = 152u;
            constexpr uint32_t kRightX0 = 360u, kRightX1 = 412u;
            constexpr uint32_t kCurtainY0 = 165u, kCurtainY1 = 290u;
            auto roiRgb = [&](const std::vector<uint32_t>& px, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum[0] += b[i + 0] / 255.0;
                        sum[1] += b[i + 1] / 255.0;
                        sum[2] += b[i + 2] / 255.0;
                        ++cnt;
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto roiMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            const auto noLumenL = roiRgb(noLumenRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto noLumenR = roiRgb(noLumenRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto l1L = roiRgb(l1Res.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto l1R = roiRgb(l1Res.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto l2L = roiRgb(l2Res.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto l2R = roiRgb(l2Res.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto fbL = roiRgb(fallbackRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto fbR = roiRgb(fallbackRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);
            const auto ptL = roiRgb(ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1);
            const auto ptR = roiRgb(ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1);

            const double l1LeftRG = l1L[0] / std::max(l1L[1], 1e-4);
            const double l1RightGR = l1R[1] / std::max(l1R[0], 1e-4);
            const double l1RightRG = l1R[0] / std::max(l1R[1], 1e-4);
            const double l2LeftRG = l2L[0] / std::max(l2L[1], 1e-4);
            const double l2RightGR = l2R[1] / std::max(l2R[0], 1e-4);
            const double l2RightRG = l2R[0] / std::max(l2R[1], 1e-4);
            const double ptLeftRG = ptL[0] / std::max(ptL[1], 1e-4);
            const double ptRightGR = ptR[1] / std::max(ptR[0], 1e-4);
            const double ptRightRG = ptR[0] / std::max(ptR[1], 1e-4);

            const double l1Split = l1LeftRG - l1RightRG;
            const double l2Split = l2LeftRG - l2RightRG;
            const double ptSplit = ptLeftRG - ptRightRG;

            const double noLumenMae = 0.5 * (
                roiMae(noLumenRes.pixels, ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(noLumenRes.pixels, ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));
            const double l1Mae = 0.5 * (
                roiMae(l1Res.pixels, ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(l1Res.pixels, ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));
            const double l2Mae = 0.5 * (
                roiMae(l2Res.pixels, ptRes.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(l2Res.pixels, ptRes.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));
            const double fallbackVsL1Mae = 0.5 * (
                roiMae(fallbackRes.pixels, l1Res.pixels, kLeftX0, kCurtainY0, kLeftX1, kCurtainY1) +
                roiMae(fallbackRes.pixels, l1Res.pixels, kRightX0, kCurtainY0, kRightX1, kCurtainY1));

            // Save 4-panel comparison PNG (No-Lumen | Phase L1 Volume | Phase L2 RadianceCache | 128-spp LSS PT)
            std::vector<uint8_t> strip(size_t(kWidth * 4u) * kHeight * 4u, 255u);
            const uint8_t* srcs[4]{
                reinterpret_cast<const uint8_t*>(noLumenRes.pixels.data()),
                reinterpret_cast<const uint8_t*>(l1Res.pixels.data()),
                reinterpret_cast<const uint8_t*>(l2Res.pixels.data()),
                reinterpret_cast<const uint8_t*>(ptRes.pixels.data()),
            };
            for (uint32_t y = 0; y < kHeight; ++y) {
                for (uint32_t panel = 0; panel < 4u; ++panel) {
                    std::memcpy(&strip[(size_t(y) * (kWidth * 4u) + panel * kWidth) * 4u],
                                &srcs[panel][size_t(y) * kWidth * 4u],
                                size_t(kWidth) * 4u);
                }
                for (uint32_t div = 1u; div <= 3u; ++div) {
                    const size_t idx = (size_t(y) * (kWidth * 4u) + div * kWidth) * 4u;
                    strip[idx + 0] = 230u; strip[idx + 1] = 230u; strip[idx + 2] = 230u; strip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomLumenPhaseL2_4WayCompare.png",
                                 strip.data(), kWidth * 4u, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"noLumen",
                 {{"leftCurtainRgb", noLumenL},
                  {"rightCurtainRgb", noLumenR},
                  {"fiberMs", noLumenRes.fiberMs},
                  {"totalMs", noLumenRes.totalMs},
                  {"curtainMaeVsPt", noLumenMae}}},
                {"phaseL1Volume",
                 {{"leftCurtainRgb", l1L},
                  {"rightCurtainRgb", l1R},
                  {"leftRtoG", l1LeftRG},
                  {"rightGtoR", l1RightGR},
                  {"chromaSplit", l1Split},
                  {"volumeMs", l1Res.volumeMs},
                  {"fiberMs", l1Res.fiberMs},
                  {"totalMs", l1Res.totalMs},
                  {"curtainMaeVsPt", l1Mae}}},
                {"phaseL2RadianceCache",
                 {{"leftCurtainRgb", l2L},
                  {"rightCurtainRgb", l2R},
                  {"leftRtoG", l2LeftRG},
                  {"rightGtoR", l2RightGR},
                  {"chromaSplit", l2Split},
                  {"volumeMs", l2Res.volumeMs},
                  {"radianceCacheMs", l2Res.radianceCacheMs},
                  {"fiberMs", l2Res.fiberMs},
                  {"totalMs", l2Res.totalMs},
                  {"curtainMaeVsPt", l2Mae}}},
                {"uncoveredFallback",
                 {{"leftCurtainRgb", fbL},
                  {"rightCurtainRgb", fbR},
                  {"maeVsPhaseL1Volume", fallbackVsL1Mae}}},
                {"lssPathTrace128spp",
                 {{"leftCurtainRgb", ptL},
                  {"rightCurtainRgb", ptR},
                  {"leftRtoG", ptLeftRG},
                  {"rightGtoR", ptRightGR},
                  {"chromaSplit", ptSplit}}},
            };
            std::ofstream(context.outputDirectory / "GroomLumenPhaseL2Compare.json") << report.dump(2);

            require(l2LeftRG > l1LeftRG && l2RightGR > l1RightGR && l2Split > l1Split + 0.015,
                    "Expected Phase L2 RadianceCache to sharpen red/green chromaticity split over Phase L1 Volume (L1 split=" +
                        std::to_string(l1Split) + ", L2 split=" + std::to_string(l2Split) +
                        ", L2 leftRG=" + std::to_string(l2LeftRG) + ", L2 rightGR=" + std::to_string(l2RightGR) + ")");
            require(l2Mae < l1Mae - 0.004,
                    "Expected Phase L2 RadianceCache to reduce curtain MAE vs 128-spp LSS PT below Phase L1 Volume (L1=" +
                        std::to_string(l1Mae) + ", L2=" + std::to_string(l2Mae) + ")");
            require(fallbackVsL1Mae < 0.025 && fbL[0] > 0.15 && fbR[1] > 0.15,
                    "Expected uncovered RadianceCache strands to fall back seamlessly to Phase L1 Volume (fallbackVsL1Mae=" +
                        std::to_string(fallbackVsL1Mae) + ")");

            return RHITestResult::pass(
                "CornellBox Phase L2 RadianceCache: Split L1=" + std::to_string(l1Split) + " -> L2=" +
                std::to_string(l2Split) + " (PT=" + std::to_string(ptSplit) + "), Curtain MAE vs PT: NoLumen=" +
                std::to_string(noLumenMae) + " -> L1=" + std::to_string(l1Mae) + " -> L2=" + std::to_string(l2Mae) +
                ", FallbackVsL1=" + std::to_string(fallbackVsL1Mae) + ", RC=" +
                std::to_string(l2Res.radianceCacheMs) + " ms, Fiber=" + std::to_string(l2Res.fiberMs) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomLumenRadianceCacheCornellCompareTest);

class GroomLumenScreenTraceHairBounceCompareTest final : public RHITest
{
public:
    GroomLumenScreenTraceHairBounceCompareTest()
    {
        name = "groom_lumen_screen_trace_hair_bounce_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const auto scenePath = root / "Asset/Lumen/CornellBox.metallic_scene.json";
            const auto cornellGraphPath = root / "Pipelines/Samples/lumen_cornell_box.metallic_graph.json";
            if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(cornellGraphPath)) {
                return RHITestResult::skip("Missing CornellBox scene or lumen_cornell_box graph");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainPath = std::filesystem::absolute(
                context.outputDirectory / "CornellCopperHairCurtainL3.strands.json");

            // Dense warm Copper-Auburn hair curtain centered directly beneath the CornellBox ceiling emitter
            // and hovering just above the neutral-white floor, so screen-space rays from the adjacent floor
            // and blocks receive both warm copper bounce and near-field contact indirect occlusion.
            scene::StrandAsset curtain;
            curtain.materialRoot = root / "Asset";
            curtain.materials = {"asset://Materials/HairLibrary/CopperAuburnRedHair.material"};
            constexpr uint32_t kStrands = 96u;
            constexpr uint32_t kPts = 12u;
            for (uint32_t s = 0; s < kStrands; ++s) {
                const float u = float(s) / float(kStrands - 1u);
                const float x = -0.34f + 0.68f * u;
                const float zOff = 0.022f * std::sin(u * 26.0f);
                scene::NativeStrand st;
                st.id = 300u + s;
                st.material = 0u;
                st.opacity = 1.0f;
                st.normal = {0.0f, 0.0f, 1.0f};
                for (uint32_t p = 0; p < kPts; ++p) {
                    const float t = float(p) / float(kPts - 1u);
                    const float waveX = 0.008f * std::sin(t * 6.5f + u * 5.0f);
                    const std::array<float, 3> pos{x + waveX, 1.62f - 1.46f * t, 0.56f + zOff};
                    st.points.push_back({pos, pos, 0.0075f});
                }
                curtain.segmentCount += (kPts - 1u);
                curtain.strands.push_back(std::move(st));
            }
            std::string error;
            require(scene::saveStrandAsset(curtainPath, curtain, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load CornellBox.metallic_scene.json");
            scene::GroomInstance inst;
            inst.id = 1u;
            inst.name = "CornellCopperCurtainL3";
            inst.assetPath = curtainPath;
            inst.visible = true;
            require(document.setGroomInstance(inst), "Failed to mount CornellCopperCurtainL3 GroomInstance");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize ray-query preview for CornellBox Phase L3 ScreenTrace feedback test");
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 512u;
            constexpr uint32_t kHeight = 512u;
            const nlohmann::json cornellCam = {
                {"eye", {0.0f, 1.03f, 3.55f}},
                {"center", {0.0f, 0.98f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 43.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 8.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(cornellCam), "Set CornellBox Phase L3 RenderView camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set CornellBox Phase L3 RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            preview.bindRenderView(&sharedView);

            auto buildRealtimeGraph = [&](bool enablePhaseL3Feedback) {
                RenderSampleLoadResult loaded;
                require(loadBuiltInRenderSample("lumen-cornell-box", loaded, error), error);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["camera"] = cornellCam;
                }
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass == "FinalBlit" && edge.dstField == "source") {
                        require(graph.removeEdge(edge.id), "Remove Temporal -> FinalBlit edge");
                        break;
                    }
                }
                for (const char* dbg : {"LumenSceneDebug", "LumenProbeDebug"}) {
                    if (auto* n = graph.findNode(dbg)) {
                        graph.removeNode(n->id);
                    }
                }

                if (auto* st = graph.findNode("ScreenTrace")) {
                    st->properties["historySource"] = "composited";
                    st->properties["historyProducer"] = enablePhaseL3Feedback ? "Fiber" : "Temporal";
                }
                if (auto* temp = graph.findNode("Temporal")) {
                    temp->properties["publishScreenTraceHistory"] = !enablePhaseL3Feedback;
                }
                if (enablePhaseL3Feedback) {
                    for (const auto& edge : graph.edges()) {
                        if (edge.dstPass == "Temporal" && edge.dstField == "sceneDepth") {
                            require(graph.removeEdge(edge.id), "Remove VBuffer.depth -> Temporal.sceneDepth edge");
                            break;
                        }
                    }
                }

                auto* strandsNode = graph.addNode(
                    "StrandVisibilityPass", "Strands",
                    {{"useSceneGrooms", true},
                     {"rasterMode", "compute"},
                     {"capacity", 8},
                     {"exportFrontPosition", true},
                     {"exportStrandDepth", enablePhaseL3Feedback},
                     {"strandDepthOpacityThreshold", 0.35f},
                     {"useSceneLights", false},
                     {"castOpaqueShadows", false},
                     {"opaqueDepthMode", "auto"},
                     {"camera", cornellCam}},
                    340.0f, -150.0f);
                auto* volNode = graph.addNode(
                    "LumenTranslucencyVolumePass", "TranslucencyVolume",
                    {{"gridPixelSize", 16},
                     {"endDistanceMeters", 8.0f},
                     {"spatialFilter", true},
                     {"jitter", false}},
                    665.0f, 340.0f);
                auto* rcNode = graph.addNode(
                    "LumenRadianceCachePass", "RadianceCache",
                    {{"worldExtent", 5.0f},
                     {"gridResolution", 96},
                     {"clipmapCount", 1},
                     {"probeResolution", 8},
                     {"atlasProbesPerAxis", 64},
                     {"traceBudget", 4096},
                     {"maxTraceDistance", 5.0f}},
                    665.0f, 520.0f);
                auto* fiberNode = graph.addNode(
                    "StrandLightingPass", "Fiber",
                    {{"overflowPolicy", "nearest"},
                     {"shadows", true},
                     {"shadowMode", "deepOpacityMap"},
                     {"useEnvironmentLighting", false},
                     {"envBackground", false},
                     {"useSceneLights", false},
                     {"lightIntensity", 0.0f},
                     {"rimIntensity", 0.0f},
                     {"multiScatter", 0.70f},
                     {"shadowDensity", 1.5f},
                     {"rootAO", 0.0f},
                     {"lumenGiIntensity", 1.0f},
                     {"publishScreenTraceHistory", enablePhaseL3Feedback},
                     {"strandDepthOpacityThreshold", 0.35f},
                     {"ambientTop", {0.55f, 0.55f, 0.55f}},
                     {"ambientIntensity", 0.0f},
                     {"ambientBottom", {0.42f, 0.42f, 0.42f}}},
                    1120.0f, 140.0f);
                require(strandsNode && volNode && rcNode && fiberNode,
                        "Add Strands/Volume/RadianceCache/Fiber nodes for Phase L3");

                require(graph.addEdge("VBuffer.depth", "Strands.opaqueDepth") != nullptr, "Wire depth -> Strands");
                require(graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire rasterInfo -> Strands");
                if (enablePhaseL3Feedback) {
                    require(graph.addEdge("Strands.strandDepth", "ScreenTrace.extraDepth") != nullptr,
                            "Wire Strands.strandDepth -> ScreenTrace.extraDepth");
                }
                require(graph.addEdge("Temporal.color", "Fiber.opaqueColor") != nullptr, "Wire Temporal.color -> Fiber");
                require(graph.addEdge("VBuffer.depth", "Fiber.opaqueDepth") != nullptr, "Wire depth -> Fiber");
                for (const char* fPort : {"segments", "materials", "frame", "records", "counts", "domDepth", "domOpacity"}) {
                    require(graph.addEdge(std::string("Strands.") + fPort, std::string("Fiber.") + fPort) != nullptr,
                            std::string("Wire Strands -> Fiber.") + fPort);
                }
                require(graph.addEdge("VBuffer.depth", "TranslucencyVolume.depth") != nullptr, "Wire depth -> Volume");
                require(graph.addEdge("VBuffer.rasterInfo", "TranslucencyVolume.rasterInfo") != nullptr, "Wire rasterInfo -> Volume");
                require(graph.addEdge("Deferred.lumenPosition", "RadianceCache.position") != nullptr, "Wire position -> RC");
                require(graph.addEdge("Deferred.lumenNormal", "RadianceCache.normal") != nullptr, "Wire normal -> RC");
                require(graph.addEdge("Strands.frontPosition", "RadianceCache.extraPosition") != nullptr, "Wire frontPosition -> RC");
                for (const char* gPort : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                    require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                          std::string("TranslucencyVolume.") + gPort) != nullptr,
                            std::string("Wire GDF -> Volume.") + gPort);
                    require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                          std::string("RadianceCache.") + gPort) != nullptr,
                            std::string("Wire GDF -> RC.") + gPort);
                }
                require(graph.addEdge("SurfaceCache.cards", "TranslucencyVolume.cards") != nullptr, "Wire cards -> Volume");
                require(graph.addEdge("SurfaceCache.scene", "TranslucencyVolume.cardScene") != nullptr, "Wire cardScene -> Volume");
                require(graph.addEdge("SurfaceCache.depth", "TranslucencyVolume.cardDepth") != nullptr, "Wire cardDepth -> Volume");
                require(graph.addEdge("Radiosity.lighting", "TranslucencyVolume.cardLighting") != nullptr, "Wire Radiosity -> Volume");
                require(graph.addEdge("SurfaceCache.cards", "RadianceCache.cards") != nullptr, "Wire cards -> RC");
                require(graph.addEdge("SurfaceCache.scene", "RadianceCache.cardScene") != nullptr, "Wire cardScene -> RC");
                require(graph.addEdge("SurfaceCache.depth", "RadianceCache.cardDepth") != nullptr, "Wire cardDepth -> RC");
                require(graph.addEdge("Radiosity.lighting", "RadianceCache.cardLighting") != nullptr, "Wire Radiosity -> RC");
                for (const char* vPort : {"giAmbient", "giDirectional", "giGrid"}) {
                    require(graph.addEdge(std::string("TranslucencyVolume.") + vPort,
                                          std::string("Fiber.") + vPort) != nullptr,
                            std::string("Wire Volume -> Fiber.") + vPort);
                }
                for (const char* rcPort : {"cacheIndirection", "cacheClipmaps", "cacheRadiance"}) {
                    require(graph.addEdge(std::string("RadianceCache.") + rcPort,
                                          std::string("Fiber.") + rcPort) != nullptr,
                            std::string("Wire RC -> Fiber.") + rcPort);
                }
                require(graph.addEdge("Fiber.color", "FinalBlit.source") != nullptr, "Wire Fiber -> FinalBlit");
                graph.markDirty();
                return graph;
            };

            struct RunResult {
                std::vector<uint32_t> frame12Pixels;
                std::vector<uint32_t> pixels;
                double screenTraceMs = 0.0;
                double gatherMs = 0.0;
                double fiberMs = 0.0;
                double totalMs = 0.0;
            };

            auto runFrames = [&](RenderGraph& graph, uint32_t frameCount, uint32_t midCaptureFrame) -> RunResult {
                RunResult out{};
                std::vector<double> stSamples, gSamples, fibSamples, totSamples;
                for (uint32_t f = 0; f < frameCount; ++f) {
                    const bool capture = (f == frameCount - 1u) || (midCaptureFrame < frameCount && f == midCaptureFrame);
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", capture)),
                            "Render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    if (midCaptureFrame < frameCount && f == midCaptureFrame) {
                        out.frame12Pixels = preview.pixels();
                    }
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= 4u) {
                        const auto& st = completed.back();
                        totSamples.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "ScreenTrace") { stSamples.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Gather") { gSamples.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Fiber") { fibSamples.push_back(n.gpuMilliseconds); }
                        }
                    }
                }
                out.pixels = preview.pixels();
                out.screenTraceMs = medianOf(stSamples);
                out.gatherMs = medianOf(gSamples);
                out.fiberMs = medianOf(fibSamples);
                out.totalMs = medianOf(totSamples);
                return out;
            };

            // 1. Phase L2 baseline (opaque-only ScreenTrace history from Temporal, no strand HZB)
            RenderGraph l2Graph = buildRealtimeGraph(false);
            const RunResult l2Res = runFrames(l2Graph, 16u, 99u);

            // 2. Phase L3 (Strands.strandDepth -> ScreenTrace.extraDepth, Fiber -> LumenScreenTrace.Fiber history)
            RenderGraph l3Graph = buildRealtimeGraph(true);
            const RunResult l3Res = runFrames(l3Graph, 16u, 11u);

            // 3. Hardware LSS Path Tracing Ground Truth (6 bounces, 128 spp accumulated)
            RenderGraph ptGraph;
            auto* asNode = ptGraph.addNode(
                "SceneAccelerationStructurePass", "SceneAS",
                {{"groomCurveMode", "auto"}, {"AsyncComputePreferred", false}, {"camera", cornellCam}},
                -240.0f, 0.0f);
            auto* ptNode = ptGraph.addNode(
                "ScenePathTracePass", "PathTrace",
                {{"bsdf", "openpbr"},
                 {"samples", 16},
                 {"maxDepth", 6},
                 {"accumulate", true},
                 {"cacheMode", "off"},
                 {"outputLinear", true},
                 {"camera", cornellCam}},
                0.0f, 0.0f);
            auto* blitNode = ptGraph.addNode("FinalBlitPass", "FinalBlit", {}, 240.0f, 0.0f);
            require(asNode && ptNode && blitNode, "Build CornellBox Phase L3 LSS PT reference graph");
            require(ptGraph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                    "Wire Cornell Phase L3 SceneAS -> PathTrace");
            require(ptGraph.addEdge("PathTrace.color", "FinalBlit.source") != nullptr,
                    "Wire Cornell Phase L3 PathTrace -> FinalBlit");
            ptGraph.markDirty();
            const RunResult ptRes = runFrames(ptGraph, 8u, 99u);

            auto roiRgb = [&](const std::vector<uint32_t>& px, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum[0] += b[i + 0] / 255.0;
                        sum[1] += b[i + 1] / 255.0;
                        sum[2] += b[i + 2] / 255.0;
                        ++cnt;
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto roiMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            // Adjacent opaque floor ROI directly beneath & in front of the warm Copper-Auburn curtain
            // (curtain bottom y=0.16 at z=0.56 projects near y_px ~ 438; floor strip y_px in [445, 500], x_px in [176, 336]).
            constexpr uint32_t kFloorX0 = 176u, kFloorX1 = 336u;
            constexpr uint32_t kFloorY0 = 445u, kFloorY1 = 500u;
            // Adjacent neutral-white side surfaces immediately left & right of the curtain
            constexpr uint32_t kLeftSideX0 = 138u, kLeftSideX1 = 172u;
            constexpr uint32_t kRightSideX0 = 340u, kRightSideX1 = 374u;
            constexpr uint32_t kSideY0 = 220u, kSideY1 = 420u;

            const auto l2Floor = roiRgb(l2Res.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto l3Floor = roiRgb(l3Res.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto ptFloor = roiRgb(ptRes.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto l2RightSide = roiRgb(l2Res.pixels, kRightSideX0, kSideY0, kRightSideX1, kSideY1);
            const auto l3RightSide = roiRgb(l3Res.pixels, kRightSideX0, kSideY0, kRightSideX1, kSideY1);
            const auto ptRightSide = roiRgb(ptRes.pixels, kRightSideX0, kSideY0, kRightSideX1, kSideY1);
            const auto l2LeftSide = roiRgb(l2Res.pixels, kLeftSideX0, kSideY0, kLeftSideX1, kSideY1);
            const auto l3LeftSide = roiRgb(l3Res.pixels, kLeftSideX0, kSideY0, kLeftSideX1, kSideY1);
            const auto ptLeftSide = roiRgb(ptRes.pixels, kLeftSideX0, kSideY0, kLeftSideX1, kSideY1);

            const double l2FloorRB = l2Floor[0] / std::max(l2Floor[2], 1e-4);
            const double l3FloorRB = l3Floor[0] / std::max(l3Floor[2], 1e-4);
            const double ptFloorRB = ptFloor[0] / std::max(ptFloor[2], 1e-4);
            const double l2FloorRG = l2Floor[0] / std::max(l2Floor[1], 1e-4);
            const double l3FloorRG = l3Floor[0] / std::max(l3Floor[1], 1e-4);
            const double ptFloorRG = ptFloor[0] / std::max(ptFloor[1], 1e-4);
            const double l2FloorLuma = 0.2126 * l2Floor[0] + 0.7152 * l2Floor[1] + 0.0722 * l2Floor[2];
            const double l3FloorLuma = 0.2126 * l3Floor[0] + 0.7152 * l3Floor[1] + 0.0722 * l3Floor[2];
            const double ptFloorLuma = 0.2126 * ptFloor[0] + 0.7152 * ptFloor[1] + 0.0722 * ptFloor[2];

            const double l2FloorMae = roiMae(l2Res.pixels, ptRes.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const double l3FloorMae = roiMae(l3Res.pixels, ptRes.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const double l2SideMae = 0.5 * (
                roiMae(l2Res.pixels, ptRes.pixels, kLeftSideX0, kSideY0, kLeftSideX1, kSideY1) +
                roiMae(l2Res.pixels, ptRes.pixels, kRightSideX0, kSideY0, kRightSideX1, kSideY1));
            const double l3SideMae = 0.5 * (
                roiMae(l3Res.pixels, ptRes.pixels, kLeftSideX0, kSideY0, kLeftSideX1, kSideY1) +
                roiMae(l3Res.pixels, ptRes.pixels, kRightSideX0, kSideY0, kRightSideX1, kSideY1));
            const double feedbackDeltaMae = roiMae(l2Res.pixels, l3Res.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const double stabilityMae = roiMae(l3Res.frame12Pixels, l3Res.pixels, 0u, 0u, kWidth, kHeight);

            // Save 4-panel comparison PNG: Phase L2 | Phase L3 | 6x Amplified |L3-L2| Diff | 128-spp LSS PT
            std::vector<uint8_t> strip(size_t(kWidth * 4u) * kHeight * 4u, 255u);
            const uint8_t* pL2 = reinterpret_cast<const uint8_t*>(l2Res.pixels.data());
            const uint8_t* pL3 = reinterpret_cast<const uint8_t*>(l3Res.pixels.data());
            const uint8_t* pPT = reinterpret_cast<const uint8_t*>(ptRes.pixels.data());
            for (uint32_t y = 0; y < kHeight; ++y) {
                const size_t rowBase = size_t(y) * (kWidth * 4u) * 4u;
                const size_t srcRow = size_t(y) * kWidth * 4u;
                std::memcpy(&strip[rowBase + 0u * kWidth * 4u], &pL2[srcRow], size_t(kWidth) * 4u);
                std::memcpy(&strip[rowBase + 1u * kWidth * 4u], &pL3[srcRow], size_t(kWidth) * 4u);
                std::memcpy(&strip[rowBase + 3u * kWidth * 4u], &pPT[srcRow], size_t(kWidth) * 4u);
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const size_t s = srcRow + size_t(x) * 4u;
                    const size_t d = rowBase + (2u * kWidth + x) * 4u;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const int delta = std::abs(int(pL3[s + c]) - int(pL2[s + c])) * 6;
                        strip[d + c] = uint8_t(std::min(delta, 255));
                    }
                    strip[d + 3u] = 255u;
                }
                for (uint32_t div = 1u; div <= 3u; ++div) {
                    const size_t idx = rowBase + div * kWidth * 4u;
                    strip[idx + 0] = 230u; strip[idx + 1] = 230u; strip[idx + 2] = 230u; strip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomLumenPhaseL3_BounceCompare.png",
                                 strip.data(), kWidth * 4u, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"phaseL2Baseline",
                 {{"floorRgb", l2Floor},
                  {"floorRtoB", l2FloorRB},
                  {"floorRtoG", l2FloorRG},
                  {"floorLuma", l2FloorLuma},
                  {"leftSideRgb", l2LeftSide},
                  {"rightSideRgb", l2RightSide},
                  {"floorMaeVsPt", l2FloorMae},
                  {"sideMaeVsPt", l2SideMae},
                  {"screenTraceMs", l2Res.screenTraceMs},
                  {"gatherMs", l2Res.gatherMs},
                  {"fiberMs", l2Res.fiberMs},
                  {"totalMs", l2Res.totalMs}}},
                {"phaseL3ScreenTraceFeedback",
                 {{"floorRgb", l3Floor},
                  {"floorRtoB", l3FloorRB},
                  {"floorRtoG", l3FloorRG},
                  {"floorLuma", l3FloorLuma},
                  {"leftSideRgb", l3LeftSide},
                  {"rightSideRgb", l3RightSide},
                  {"floorMaeVsPt", l3FloorMae},
                  {"sideMaeVsPt", l3SideMae},
                  {"floorDeltaVsL2Mae", feedbackDeltaMae},
                  {"stabilityFrame12vs16Mae", stabilityMae},
                  {"screenTraceMs", l3Res.screenTraceMs},
                  {"gatherMs", l3Res.gatherMs},
                  {"fiberMs", l3Res.fiberMs},
                  {"totalMs", l3Res.totalMs}}},
                {"lssPathTrace128spp",
                 {{"floorRgb", ptFloor},
                  {"floorRtoB", ptFloorRB},
                  {"floorRtoG", ptFloorRG},
                  {"floorLuma", ptFloorLuma},
                  {"leftSideRgb", ptLeftSide},
                  {"rightSideRgb", ptRightSide}}},
            };
            std::ofstream(context.outputDirectory / "GroomLumenPhaseL3Compare.json") << report.dump(2);

            require(stabilityMae < 0.01,
                    "Expected Phase L3 ScreenTrace feedback loop to converge stably (frame12_vs_16_MAE=" +
                        std::to_string(stabilityMae) + ")");
            require(feedbackDeltaMae > 0.008,
                    "Expected Phase L3 ScreenTrace hair feedback to measurably change adjacent floor indirect lighting (delta=" +
                        std::to_string(feedbackDeltaMae) + ")");
            require(l3FloorRB > l2FloorRB + 0.01 && l3FloorLuma < l2FloorLuma - 0.005,
                    "Expected Phase L3 warm copper bounce + near-field contact indirect darkening on floor (L2 R/B=" +
                        std::to_string(l2FloorRB) + " luma=" + std::to_string(l2FloorLuma) +
                        " -> L3 R/B=" + std::to_string(l3FloorRB) + " luma=" + std::to_string(l3FloorLuma) + ")");
            require(l3FloorMae < l2FloorMae - 0.004,
                    "Expected Phase L3 to reduce adjacent floor MAE vs 128-spp LSS PT below Phase L2 (L2=" +
                        std::to_string(l2FloorMae) + ", L3=" + std::to_string(l3FloorMae) + ")");

            return RHITestResult::pass(
                "CornellBox Phase L3 ScreenTrace Feedback: Floor R/B " + std::to_string(l2FloorRB) + " -> " +
                std::to_string(l3FloorRB) + " (PT=" + std::to_string(ptFloorRB) + "), Luma " +
                std::to_string(l2FloorLuma) + " -> " + std::to_string(l3FloorLuma) + " (PT=" +
                std::to_string(ptFloorLuma) + "), Floor MAE vs PT: L2=" + std::to_string(l2FloorMae) + " -> L3=" +
                std::to_string(l3FloorMae) + ", Stability=" + std::to_string(stabilityMae) +
                ", ScreenTrace=" + std::to_string(l3Res.screenTraceMs) + " ms, Fiber=" +
                std::to_string(l3Res.fiberMs) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomLumenScreenTraceHairBounceCompareTest);

class GroomMeshShaderLumenL2L3ParityTest final : public RHITest
{
public:
    GroomMeshShaderLumenL2L3ParityTest()
    {
        name = "groom_mesh_shader_lumen_l2_l3_parity";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };
            auto makeTranslation = [](float x, float y, float z) {
                float4x4 m = float4x4::Identity();
                m.SetupByTranslation(float3(x, y, z));
                return m;
            };

            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const auto scenePath = root / "Asset/Lumen/CornellBox.metallic_scene.json";
            const auto cornellGraphPath = root / "Pipelines/Samples/lumen_cornell_box.metallic_graph.json";
            const auto chestnutPath = root / "Asset/LookDev/GroomShowcase/Candidates/ChestnutLob/ChestnutLob.strands.json";
            if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(cornellGraphPath)) {
                return RHITestResult::skip("Missing CornellBox scene or lumen_cornell_box graph");
            }

            std::filesystem::create_directories(context.outputDirectory);
            const auto curtainPath = std::filesystem::absolute(
                context.outputDirectory / "CornellCopperCurtainMeshL3.strands.json");

            scene::StrandAsset curtain;
            curtain.materialRoot = root / "Asset";
            curtain.materials = {"asset://Materials/HairLibrary/CopperAuburnRedHair.material"};
            constexpr uint32_t kStrands = 96u;
            constexpr uint32_t kPts = 12u;
            for (uint32_t s = 0; s < kStrands; ++s) {
                const float u = float(s) / float(kStrands - 1u);
                const float x = -0.34f + 0.68f * u;
                const float zOff = 0.022f * std::sin(u * 26.0f);
                scene::NativeStrand st;
                st.id = 400u + s;
                st.material = 0u;
                st.opacity = 1.0f;
                st.normal = {0.0f, 0.0f, 1.0f};
                for (uint32_t p = 0; p < kPts; ++p) {
                    const float t = float(p) / float(kPts - 1u);
                    const float waveX = 0.008f * std::sin(t * 6.5f + u * 5.0f);
                    const std::array<float, 3> pos{x + waveX, 1.62f - 1.46f * t, 0.56f + zOff};
                    st.points.push_back({pos, pos, 0.0075f});
                }
                curtain.segmentCount += (kPts - 1u);
                curtain.strands.push_back(std::move(st));
            }
            std::string error;
            require(scene::saveStrandAsset(curtainPath, curtain, error), error);

            scene::SceneDocument document;
            require(document.load(scenePath), "Failed to load CornellBox.metallic_scene.json");
            scene::GroomInstance curtainInst;
            curtainInst.id = 1u;
            curtainInst.name = "CornellCopperCurtainMeshL3";
            curtainInst.assetPath = curtainPath;
            curtainInst.visible = true;
            require(document.setGroomInstance(curtainInst), "Failed to mount CornellCopperCurtainMeshL3");

            RenderGraphPreviewRenderer preview;
            std::string log;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize preview for MeshShader Lumen L2/L3 parity test");
            if (preview.device() == nullptr || !preview.device()->capabilities().meshShader) {
                return RHITestResult::skip("GPU does not support Mesh Shaders");
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 512u;
            constexpr uint32_t kHeight = 512u;
            const nlohmann::json cornellCam = {
                {"eye", {0.0f, 1.03f, 3.55f}},
                {"center", {0.0f, 0.98f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 43.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 8.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(cornellCam), "Set MeshShader Lumen RenderView camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set MeshShader Lumen RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            preview.bindRenderView(&sharedView);

            auto buildGraph = [&](const char* rasterMode, bool enableL3Feedback, uint32_t maxSegs, uint32_t ppllBudget) {
                RenderSampleLoadResult loaded;
                require(loadBuiltInRenderSample("lumen-cornell-box", loaded, error), error);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["camera"] = cornellCam;
                }
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass == "FinalBlit" && edge.dstField == "source") {
                        require(graph.removeEdge(edge.id), "Remove Temporal -> FinalBlit edge");
                        break;
                    }
                }
                for (const char* dbg : {"LumenSceneDebug", "LumenProbeDebug"}) {
                    if (auto* n = graph.findNode(dbg)) {
                        graph.removeNode(n->id);
                    }
                }
                if (auto* st = graph.findNode("ScreenTrace")) {
                    st->properties["historySource"] = "composited";
                    st->properties["historyProducer"] = enableL3Feedback ? "Fiber" : "Temporal";
                }
                if (auto* temp = graph.findNode("Temporal")) {
                    temp->properties["publishScreenTraceHistory"] = !enableL3Feedback;
                }
                if (enableL3Feedback) {
                    for (const auto& edge : graph.edges()) {
                        if (edge.dstPass == "Temporal" && edge.dstField == "sceneDepth") {
                            require(graph.removeEdge(edge.id), "Remove VBuffer.depth -> Temporal.sceneDepth edge");
                            break;
                        }
                    }
                }

                auto* strandsNode = graph.addNode(
                    "StrandVisibilityPass", "Strands",
                    {{"useSceneGrooms", true},
                     {"rasterMode", rasterMode},
                     {"maxSegments", int(maxSegs)},
                     {"ppllNodeBudget", int(ppllBudget)},
                     {"capacity", 8},
                     {"exportFrontPosition", true},
                     {"exportStrandDepth", enableL3Feedback},
                     {"strandDepthOpacityThreshold", 0.35f},
                     {"useSceneLights", false},
                     {"castOpaqueShadows", false},
                     {"opaqueDepthMode", "auto"},
                     {"camera", cornellCam}},
                    340.0f, -150.0f);
                auto* volNode = graph.addNode(
                    "LumenTranslucencyVolumePass", "TranslucencyVolume",
                    {{"gridPixelSize", 16},
                     {"endDistanceMeters", 8.0f},
                     {"spatialFilter", true},
                     {"jitter", false}},
                    665.0f, 340.0f);
                auto* rcNode = graph.addNode(
                    "LumenRadianceCachePass", "RadianceCache",
                    {{"worldExtent", 5.0f},
                     {"gridResolution", 96},
                     {"clipmapCount", 1},
                     {"probeResolution", 8},
                     {"atlasProbesPerAxis", 64},
                     {"traceBudget", 4096},
                     {"maxTraceDistance", 5.0f}},
                    665.0f, 520.0f);
                auto* fiberNode = graph.addNode(
                    "StrandLightingPass", "Fiber",
                    {{"overflowPolicy", "nearest"},
                     {"shadows", true},
                     {"shadowMode", "deepOpacityMap"},
                     {"useEnvironmentLighting", false},
                     {"envBackground", false},
                     {"useSceneLights", false},
                     {"lightIntensity", 0.0f},
                     {"rimIntensity", 0.0f},
                     {"multiScatter", 0.70f},
                     {"shadowDensity", 1.5f},
                     {"rootAO", 0.0f},
                     {"lumenGiIntensity", 1.0f},
                     {"publishScreenTraceHistory", enableL3Feedback},
                     {"strandDepthOpacityThreshold", 0.35f},
                     {"ambientTop", {0.55f, 0.55f, 0.55f}},
                     {"ambientIntensity", 0.0f},
                     {"ambientBottom", {0.42f, 0.42f, 0.42f}}},
                    1120.0f, 140.0f);
                require(strandsNode && volNode && rcNode && fiberNode, "Add MeshShader Lumen L2/L3 nodes");

                require(graph.addEdge("VBuffer.depth", "Strands.opaqueDepth") != nullptr, "Wire depth -> Strands");
                require(graph.addEdge("VBuffer.rasterInfo", "Strands.rasterInfo") != nullptr, "Wire rasterInfo -> Strands");
                if (enableL3Feedback) {
                    require(graph.addEdge("Strands.strandDepth", "ScreenTrace.extraDepth") != nullptr,
                            "Wire Strands.strandDepth -> ScreenTrace.extraDepth");
                }
                require(graph.addEdge("Temporal.color", "Fiber.opaqueColor") != nullptr, "Wire Temporal.color -> Fiber");
                require(graph.addEdge("VBuffer.depth", "Fiber.opaqueDepth") != nullptr, "Wire depth -> Fiber");
                for (const char* fPort : {"segments", "materials", "frame", "records", "counts", "domDepth", "domOpacity"}) {
                    require(graph.addEdge(std::string("Strands.") + fPort, std::string("Fiber.") + fPort) != nullptr,
                            std::string("Wire Strands -> Fiber.") + fPort);
                }
                require(graph.addEdge("VBuffer.depth", "TranslucencyVolume.depth") != nullptr, "Wire depth -> Volume");
                require(graph.addEdge("VBuffer.rasterInfo", "TranslucencyVolume.rasterInfo") != nullptr, "Wire rasterInfo -> Volume");
                require(graph.addEdge("Deferred.lumenPosition", "RadianceCache.position") != nullptr, "Wire position -> RC");
                require(graph.addEdge("Deferred.lumenNormal", "RadianceCache.normal") != nullptr, "Wire normal -> RC");
                require(graph.addEdge("Strands.frontPosition", "RadianceCache.extraPosition") != nullptr, "Wire frontPosition -> RC");
                for (const char* gPort : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                    require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                          std::string("TranslucencyVolume.") + gPort) != nullptr,
                            std::string("Wire GDF -> Volume.") + gPort);
                    require(graph.addEdge(std::string("GlobalDistanceFieldPages.") + gPort,
                                          std::string("RadianceCache.") + gPort) != nullptr,
                            std::string("Wire GDF -> RC.") + gPort);
                }
                require(graph.addEdge("SurfaceCache.cards", "TranslucencyVolume.cards") != nullptr, "Wire cards -> Volume");
                require(graph.addEdge("SurfaceCache.scene", "TranslucencyVolume.cardScene") != nullptr, "Wire cardScene -> Volume");
                require(graph.addEdge("SurfaceCache.depth", "TranslucencyVolume.cardDepth") != nullptr, "Wire cardDepth -> Volume");
                require(graph.addEdge("Radiosity.lighting", "TranslucencyVolume.cardLighting") != nullptr, "Wire Radiosity -> Volume");
                require(graph.addEdge("SurfaceCache.cards", "RadianceCache.cards") != nullptr, "Wire cards -> RC");
                require(graph.addEdge("SurfaceCache.scene", "RadianceCache.cardScene") != nullptr, "Wire cardScene -> RC");
                require(graph.addEdge("SurfaceCache.depth", "RadianceCache.cardDepth") != nullptr, "Wire cardDepth -> RC");
                require(graph.addEdge("Radiosity.lighting", "RadianceCache.cardLighting") != nullptr, "Wire Radiosity -> RC");
                for (const char* vPort : {"giAmbient", "giDirectional", "giGrid"}) {
                    require(graph.addEdge(std::string("TranslucencyVolume.") + vPort,
                                          std::string("Fiber.") + vPort) != nullptr,
                            std::string("Wire Volume -> Fiber.") + vPort);
                }
                for (const char* rcPort : {"cacheIndirection", "cacheClipmaps", "cacheRadiance"}) {
                    require(graph.addEdge(std::string("RadianceCache.") + rcPort,
                                          std::string("Fiber.") + rcPort) != nullptr,
                            std::string("Wire RC -> Fiber.") + rcPort);
                }
                require(graph.addEdge("Fiber.color", "FinalBlit.source") != nullptr, "Wire Fiber -> FinalBlit");
                graph.markDirty();
                return graph;
            };

            struct RunOut {
                std::vector<uint32_t> midPixels;
                std::vector<uint32_t> pixels;
                double strandsMs = 0.0;
                double resolvePpllMs = 0.0;
                double rcMs = 0.0;
                double fiberMs = 0.0;
                double totalMs = 0.0;
            };

            auto runFrames = [&](RenderGraph& graph, uint32_t frames, uint32_t midFrame) -> RunOut {
                graph.markDirty();
                RunOut out{};
                std::vector<double> sSamples, rSamples, rcSamples, fSamples, tSamples;
                for (uint32_t f = 0; f < frames; ++f) {
                    const bool capture = (f == frames - 1u) || (midFrame < frames && f == midFrame);
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", capture)),
                            "Render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    if (midFrame < frames && f == midFrame) {
                        out.midPixels = preview.pixels();
                    }
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= 3u) {
                        const auto& st = completed.back();
                        tSamples.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "Strands") {
                                sSamples.push_back(n.gpuMilliseconds);
                                for (const auto& sec : n.sections) {
                                    if (sec.name == "StrandMeshResolvePpll") { rSamples.push_back(sec.gpuMilliseconds); }
                                }
                            } else if (n.name == "RadianceCache") {
                                rcSamples.push_back(n.gpuMilliseconds);
                            } else if (n.name == "Fiber") {
                                fSamples.push_back(n.gpuMilliseconds);
                            }
                        }
                    }
                }
                out.pixels = preview.pixels();
                out.strandsMs = medianOf(sSamples);
                out.resolvePpllMs = medianOf(rSamples);
                out.rcMs = medianOf(rcSamples);
                out.fiberMs = medianOf(fSamples);
                out.totalMs = medianOf(tSamples);
                return out;
            };

            auto roiRgb = [&](const std::vector<uint32_t>& px, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum[0] += b[i + 0] / 255.0;
                        sum[1] += b[i + 1] / 255.0;
                        sum[2] += b[i + 2] / 255.0;
                        ++cnt;
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto roiMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            // Part A: Direct Strands.frontPosition & Strands.strandDepth parity + full Phase L1+L2+L3 parity
            RenderGraph computeL3 = buildGraph("compute", true, 65536u, 2097152u);
            RenderGraph meshL2 = buildGraph("meshShader", false, 65536u, 2097152u);
            RenderGraph meshL3 = buildGraph("meshShader", true, 65536u, 2097152u);

            auto readFloatOutput = [&](RenderGraph& graph, const char* output, uint32_t channels) {
                graph.markDirty();
                preview.setRawReadbackEnabled(true);
                require(bool(preview.render(graph, kWidth, kHeight, output, true)),
                        std::string("Float readback failed for ") + output + ": " + preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kWidth) * kHeight * channels * sizeof(float),
                        std::string("Unexpected float readback byte size for ") + output);
                std::vector<float> vals(size_t(kWidth) * kHeight * channels);
                std::memcpy(vals.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                preview.setRawReadbackEnabled(false);
                for (float v : vals) {
                    require(std::isfinite(v), std::string("Non-finite float in ") + output);
                }
                return vals;
            };

            const auto computeFrontPos = readFloatOutput(computeL3, "Strands.frontPosition", 4u);
            const auto meshFrontPos = readFloatOutput(meshL3, "Strands.frontPosition", 4u);
            const auto computeStrandDepth = readFloatOutput(computeL3, "Strands.strandDepth", 1u);
            const auto meshStrandDepth = readFloatOutput(meshL3, "Strands.strandDepth", 1u);

            uint32_t computePosValid = 0u, meshPosValid = 0u, bothPosValid = 0u;
            double posErrSum = 0.0;
            uint32_t computeDepthValid = 0u, meshDepthValid = 0u, bothDepthValid = 0u;
            double depthErrSum = 0.0;
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                const bool cPos = computeFrontPos[px * 4u + 3u] > 0.5f;
                const bool mPos = meshFrontPos[px * 4u + 3u] > 0.5f;
                if (cPos) { ++computePosValid; }
                if (mPos) { ++meshPosValid; }
                if (cPos && mPos) {
                    ++bothPosValid;
                    const float dx = meshFrontPos[px * 4u + 0u] - computeFrontPos[px * 4u + 0u];
                    const float dy = meshFrontPos[px * 4u + 1u] - computeFrontPos[px * 4u + 1u];
                    const float dz = meshFrontPos[px * 4u + 2u] - computeFrontPos[px * 4u + 2u];
                    posErrSum += std::sqrt(double(dx * dx + dy * dy + dz * dz));
                }
                const bool cDep = computeStrandDepth[px] > 0.0f;
                const bool mDep = meshStrandDepth[px] > 0.0f;
                if (cDep) { ++computeDepthValid; }
                if (mDep) { ++meshDepthValid; }
                if (cDep && mDep) {
                    ++bothDepthValid;
                    depthErrSum += std::abs(double(meshStrandDepth[px]) - double(computeStrandDepth[px]));
                }
            }
            const double posMeanErrM = bothPosValid > 0u ? (posErrSum / double(bothPosValid)) : 1.0;
            const double depthMeanErr = bothDepthValid > 0u ? (depthErrSum / double(bothDepthValid)) : 1.0;
            const double posCoverRatio = computePosValid > 0u ? (double(meshPosValid) / double(computePosValid)) : 0.0;
            const double depthCoverRatio = computeDepthValid > 0u ? (double(meshDepthValid) / double(computeDepthValid)) : 0.0;

            require(computePosValid > 10000u && posCoverRatio >= 0.98 && posCoverRatio <= 1.02 && posMeanErrM < 0.005,
                    "MeshShader exportFrontPosition diverged from Compute (valid=" + std::to_string(meshPosValid) +
                        "/" + std::to_string(computePosValid) + ", meanErrM=" + std::to_string(posMeanErrM) + ")");
            require(computeDepthValid > 10000u && depthCoverRatio >= 0.98 && depthCoverRatio <= 1.02 && depthMeanErr < 0.001,
                    "MeshShader exportStrandDepth diverged from Compute (valid=" + std::to_string(meshDepthValid) +
                        "/" + std::to_string(computeDepthValid) + ", meanErr=" + std::to_string(depthMeanErr) + ")");

            const RunOut resComputeL3 = runFrames(computeL3, 16u, 99u);
            const RunOut resMeshL2 = runFrames(meshL2, 16u, 99u);
            const RunOut resMeshL3 = runFrames(meshL3, 16u, 11u);

            constexpr uint32_t kFloorX0 = 176u, kFloorX1 = 336u, kFloorY0 = 445u, kFloorY1 = 500u;
            const double computeVsMeshFullMae = roiMae(resComputeL3.pixels, resMeshL3.pixels, 0u, 0u, kWidth, kHeight);
            const double computeVsMeshFloorMae = roiMae(resComputeL3.pixels, resMeshL3.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto computeL3Floor = roiRgb(resComputeL3.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto meshL2Floor = roiRgb(resMeshL2.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const auto meshL3Floor = roiRgb(resMeshL3.pixels, kFloorX0, kFloorY0, kFloorX1, kFloorY1);
            const double computeL3Luma = 0.2126 * computeL3Floor[0] + 0.7152 * computeL3Floor[1] + 0.0722 * computeL3Floor[2];
            const double meshL2Luma = 0.2126 * meshL2Floor[0] + 0.7152 * meshL2Floor[1] + 0.0722 * meshL2Floor[2];
            const double meshL3Luma = 0.2126 * meshL3Floor[0] + 0.7152 * meshL3Floor[1] + 0.0722 * meshL3Floor[2];
            const double computeL3RB = computeL3Floor[0] / std::max(computeL3Floor[2], 1e-4);
            const double meshL2RB = meshL2Floor[0] / std::max(meshL2Floor[2], 1e-4);
            const double meshL3RB = meshL3Floor[0] / std::max(meshL3Floor[2], 1e-4);
            const double meshStabilityMae = roiMae(resMeshL3.midPixels, resMeshL3.pixels, 0u, 0u, kWidth, kHeight);

            require(computeVsMeshFullMae < 0.015 &&
                        std::abs(meshL3Luma - computeL3Luma) < 0.02 &&
                        std::abs(meshL3RB - computeL3RB) < 0.02,
                    "MeshShader+PPLL Phase L2/L3 diverged from Compute reference (fullMAE=" +
                        std::to_string(computeVsMeshFullMae) + ", floorMAE=" + std::to_string(computeVsMeshFloorMae) +
                        ", luma C=" + std::to_string(computeL3Luma) + " M=" + std::to_string(meshL3Luma) +
                        ", RB C=" + std::to_string(computeL3RB) + " M=" + std::to_string(meshL3RB) + ")");
            require(meshL3Luma < meshL2Luma - 0.08 && meshL3RB > meshL2RB + 0.02,
                    "Expected MeshShader Phase L3 contact darkening & warm bounce (L2 luma=" +
                        std::to_string(meshL2Luma) + " R/B=" + std::to_string(meshL2RB) + " -> L3 luma=" +
                        std::to_string(meshL3Luma) + " R/B=" + std::to_string(meshL3RB) + ")");
            require(meshStabilityMae < 0.01,
                    "Expected MeshShader Phase L3 feedback loop to converge stably (MAE=" +
                        std::to_string(meshStabilityMae) + ")");

            // Part B: 0-segment empty frame safety on MeshShader + exportFrontPosition + exportStrandDepth
            curtainInst.visible = false;
            require(document.setGroomInstance(curtainInst), "Hide curtain for 0-segment MeshShader check");
            const RunOut resEmptyMesh = runFrames(meshL3, 2u, 99u);
            require(resEmptyMesh.pixels.size() == size_t(kWidth) * kHeight, "Empty MeshShader readback size");

            // Part C: 1.25M segments (5x ChestnutLob.mgrm = 1,245,585 segments) with rasterMode="auto" (-> meshShader)
            //         + Phase L2 RadianceCache (exportFrontPosition) + Phase L3 ScreenTrace (exportStrandDepth + Fiber history)
            uint32_t active1MSegments = 0u;
            double crowdL2Luma = 0.0, crowdL3Luma = 0.0, crowdFloorDelta = 0.0;
            RunOut resCrowdL2{}, resCrowdL3{};
            if (std::filesystem::exists(chestnutPath)) {
                require(document.removeGroomInstance(curtainInst.id), "Remove temporary curtain before 1.25M crowd");
                const std::array<std::array<float, 3>, 5> crowdPos{{
                    {0.00f, 0.56f, 0.42f},
                    {-0.38f, 0.56f, 0.34f},
                    {0.38f, 0.56f, 0.34f},
                    {-0.20f, 0.92f, 0.24f},
                    {0.20f, 0.92f, 0.24f},
                }};
                for (uint32_t i = 0; i < 5u; ++i) {
                    scene::GroomInstance g;
                    g.id = 10u + i;
                    g.name = "CornellChestnut1M_" + std::to_string(i);
                    g.assetPath = chestnutPath;
                    g.localTransform = makeTranslation(crowdPos[i][0], crowdPos[i][1], crowdPos[i][2]);
                    g.visible = true;
                    require(document.setGroomInstance(g), "Mount 1.25M ChestnutLob GroomInstance " + std::to_string(i));
                }

                RenderGraph crowdL2Graph = buildGraph("auto", false, 1310720u, 8388608u);
                resCrowdL2 = runFrames(crowdL2Graph, 8u, 99u);

                RenderGraph crowdL3Graph = buildGraph("auto", true, 1310720u, 8388608u);
                resCrowdL3 = runFrames(crowdL3Graph, 8u, 99u);

                const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
                require(groomSub != nullptr, "Missing GroomSubsystem after 1.25M render");
                active1MSegments = groomSub->snapshot().segmentCount;
                require(active1MSegments > 1000000u,
                        "Expected > 1,000,000 active segments in MeshShader Lumen L2/L3 stress test (got " +
                            std::to_string(active1MSegments) + ")");

                // Floor strip directly beneath the 1.25M hair crowd
                constexpr uint32_t kCrowdFloorX0 = 128u, kCrowdFloorX1 = 384u, kCrowdFloorY0 = 435u, kCrowdFloorY1 = 504u;
                const auto cL2F = roiRgb(resCrowdL2.pixels, kCrowdFloorX0, kCrowdFloorY0, kCrowdFloorX1, kCrowdFloorY1);
                const auto cL3F = roiRgb(resCrowdL3.pixels, kCrowdFloorX0, kCrowdFloorY0, kCrowdFloorX1, kCrowdFloorY1);
                crowdL2Luma = 0.2126 * cL2F[0] + 0.7152 * cL2F[1] + 0.0722 * cL2F[2];
                crowdL3Luma = 0.2126 * cL3F[0] + 0.7152 * cL3F[1] + 0.0722 * cL3F[2];
                crowdFloorDelta = roiMae(resCrowdL2.pixels, resCrowdL3.pixels, kCrowdFloorX0, kCrowdFloorY0, kCrowdFloorX1, kCrowdFloorY1);

                require(crowdFloorDelta > 0.006 && crowdL3Luma < crowdL2Luma - 0.005,
                        "Expected 1.25M MeshShader Phase L3 ScreenTrace feedback on CornellBox floor (L2 luma=" +
                            std::to_string(crowdL2Luma) + " -> L3 luma=" + std::to_string(crowdL3Luma) +
                            ", delta=" + std::to_string(crowdFloorDelta) + ")");

                // Save 3-panel 1.25M comparison PNG: L2 Baseline | L3 MeshShader Feedback | 6x |L3-L2| Diff
                std::vector<uint8_t> strip(size_t(kWidth * 3u) * kHeight * 4u, 255u);
                const uint8_t* p2 = reinterpret_cast<const uint8_t*>(resCrowdL2.pixels.data());
                const uint8_t* p3 = reinterpret_cast<const uint8_t*>(resCrowdL3.pixels.data());
                for (uint32_t y = 0; y < kHeight; ++y) {
                    const size_t rowBase = size_t(y) * (kWidth * 3u) * 4u;
                    const size_t srcRow = size_t(y) * kWidth * 4u;
                    std::memcpy(&strip[rowBase + 0u * kWidth * 4u], &p2[srcRow], size_t(kWidth) * 4u);
                    std::memcpy(&strip[rowBase + 1u * kWidth * 4u], &p3[srcRow], size_t(kWidth) * 4u);
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const size_t s = srcRow + size_t(x) * 4u;
                        const size_t d = rowBase + (2u * kWidth + x) * 4u;
                        for (uint32_t c = 0; c < 3u; ++c) {
                            strip[d + c] = uint8_t(std::min(std::abs(int(p3[s + c]) - int(p2[s + c])) * 6, 255));
                        }
                        strip[d + 3u] = 255u;
                    }
                    for (uint32_t div = 1u; div <= 2u; ++div) {
                        const size_t idx = rowBase + div * kWidth * 4u;
                        strip[idx + 0] = 230u; strip[idx + 1] = 230u; strip[idx + 2] = 230u; strip[idx + 3] = 255u;
                    }
                }
                require(saveRgba8Png(context.outputDirectory / "GroomMeshShader_1M_LumenL2L3.png",
                                     strip.data(), kWidth * 3u, kHeight, log),
                        log);
            }

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"curtainParity",
                 {{"frontPosCoverRatio", posCoverRatio},
                  {"frontPosMeanErrM", posMeanErrM},
                  {"strandDepthCoverRatio", depthCoverRatio},
                  {"strandDepthMeanErr", depthMeanErr},
                  {"computeVsMeshFullMae", computeVsMeshFullMae},
                  {"computeVsMeshFloorMae", computeVsMeshFloorMae},
                  {"computeL3FloorLuma", computeL3Luma},
                  {"computeL3FloorRB", computeL3RB},
                  {"meshL2FloorLuma", meshL2Luma},
                  {"meshL3FloorLuma", meshL3Luma},
                  {"meshL2FloorRB", meshL2RB},
                  {"meshL3FloorRB", meshL3RB},
                  {"meshStabilityMae", meshStabilityMae},
                  {"meshStrandsMs", resMeshL3.strandsMs},
                  {"meshResolvePpllMs", resMeshL3.resolvePpllMs},
                  {"meshFiberMs", resMeshL3.fiberMs},
                  {"meshTotalMs", resMeshL3.totalMs}}},
                {"crowd1M",
                 {{"activeSegments", active1MSegments},
                  {"floorL2Luma", crowdL2Luma},
                  {"floorL3Luma", crowdL3Luma},
                  {"floorDeltaMae", crowdFloorDelta},
                  {"strandsMs", resCrowdL3.strandsMs},
                  {"resolvePpllMs", resCrowdL3.resolvePpllMs},
                  {"radianceCacheMs", resCrowdL3.rcMs},
                  {"fiberMs", resCrowdL3.fiberMs},
                  {"totalMs", resCrowdL3.totalMs}}},
            };
            std::ofstream(context.outputDirectory / "GroomMeshShaderLumenL2L3.json") << report.dump(2);

            return RHITestResult::pass(
                "MeshShader+PPLL Lumen L2/L3 parity: ComputeVsMesh MAE=" + std::to_string(computeVsMeshFullMae) +
                " (Floor " + std::to_string(meshL2Luma) + "->" + std::to_string(meshL3Luma) + ", R/B " +
                std::to_string(meshL2RB) + "->" + std::to_string(meshL3RB) + "), 1.25M (" +
                std::to_string(active1MSegments) + " segs) Floor " + std::to_string(crowdL2Luma) + "->" +
                std::to_string(crowdL3Luma) + " (Strands=" + std::to_string(resCrowdL3.strandsMs) + " ms, Resolve=" +
                std::to_string(resCrowdL3.resolvePpllMs) + " ms, Fiber=" + std::to_string(resCrowdL3.fiberMs) + " ms)");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomMeshShaderLumenL2L3ParityTest);

class GroomPortraitLumenSkinBounceCompareTest final : public RHITest
{
public:
    GroomPortraitLumenSkinBounceCompareTest()
    {
        name = "groom_portrait_lumen_skin_bounce_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            RenderSampleLoadResult lumenSample;
            std::string log;
            require(loadBuiltInRenderSample("groom-realtime-strands-lumen", lumenSample, log),
                    "Failed to load groom-realtime-strands-lumen: " + log);
            require(!lumenSample.desc.scenePath.empty() && std::filesystem::exists(lumenSample.desc.scenePath),
                    "Missing GroomLookDev scene: " + lumenSample.desc.scenePath);

            scene::SceneDocument document;
            require(document.load(lumenSample.desc.scenePath), "Failed to load GroomLookDev.metallic_scene.json");
            require(document.documentWarning().empty(),
                    "Unexpected SceneDocument material warning: " + document.documentWarning());

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize preview for portrait Lumen skin bounce comparison");
            if (preview.device() == nullptr || !preview.device()->capabilities().meshShader) {
                return RHITestResult::skip("GPU does not support Mesh Shaders");
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 960u;
            constexpr uint32_t kHeight = 720u;
            const nlohmann::json portraitCam = {
                {"eye", {0.0f, 0.06f, 2.15f}},
                {"center", {0.0f, 0.02f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 38.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(portraitCam), "Set portrait Lumen RenderView camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set portrait Lumen RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            sharedView.setTemporalJitter(true);
            preview.bindRenderView(&sharedView);

            auto makePortraitGraph = [&](bool enablePhaseL3Feedback) {
                RenderSampleLoadResult loaded;
                std::string err;
                require(loadBuiltInRenderSample("groom-realtime-strands-lumen", loaded, err), err);
                RenderGraph graph = std::move(loaded.graph);
                // Keep static rest pose during A/B comparison so skin ROIs match pixel-for-pixel.
                if (auto* sim = graph.findNode("SimGuides")) {
                    sim->properties["wind"] = {0.0f, 0.0f, 0.0f};
                    sim->properties["windTurbulence"] = 0.0f;
                }
                if (!enablePhaseL3Feedback) {
                    if (auto* st = graph.findNode("ScreenTrace")) {
                        st->properties["historyProducer"] = "Temporal";
                    }
                    if (auto* temp = graph.findNode("Temporal")) {
                        temp->properties["publishScreenTraceHistory"] = true;
                    }
                    if (auto* fiber = graph.findNode("Fiber")) {
                        fiber->properties["publishScreenTraceHistory"] = false;
                    }
                    for (const auto& edge : graph.edges()) {
                        if (edge.dstPass == "ScreenTrace" && edge.dstField == "extraDepth") {
                            require(graph.removeEdge(edge.id), "Remove Strands.strandDepth -> ScreenTrace.extraDepth");
                            break;
                        }
                    }
                    require(graph.addEdge("VBuffer.depth", "Temporal.sceneDepth") != nullptr,
                            "Wire VBuffer.depth -> Temporal.sceneDepth for opaque-only ScreenTrace baseline");
                }
                graph.markDirty();
                return graph;
            };

            struct PortraitRun {
                std::vector<uint32_t> finalPixels;
                std::vector<uint32_t> midFinalPixels;
                std::vector<float> indirectRgb; // 3 floats per pixel (scene-linear Temporal.indirectDiffuse)
                double strandsMs = 0.0;
                double gatherMs = 0.0;
                double rcMs = 0.0;
                double fiberMs = 0.0;
                double totalMs = 0.0;
            };

            auto runPortrait = [&](RenderGraph& graph, uint32_t frames) -> PortraitRun {
                graph.markDirty();
                PortraitRun out{};
                std::vector<double> sV, gV, rcV, fV, tV;
                for (uint32_t f = 0; f < frames; ++f) {
                    const bool cap = (f == frames - 1u) || (f == frames - 5u);
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", cap)),
                            "Portrait FinalBlit render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    if (f == frames - 5u) {
                        out.midFinalPixels = preview.pixels();
                    }
                    std::vector<RenderGraphExecutionStats> completed;
                    if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                        !completed.empty() && f >= 4u) {
                        const auto& st = completed.back();
                        tV.push_back(st.gpuMilliseconds);
                        for (const auto& n : st.nodes) {
                            if (n.name == "Strands") { sV.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Gather") { gV.push_back(n.gpuMilliseconds); }
                            else if (n.name == "RadianceCache") { rcV.push_back(n.gpuMilliseconds); }
                            else if (n.name == "Fiber") { fV.push_back(n.gpuMilliseconds); }
                        }
                    }
                }
                out.finalPixels = preview.pixels();

                // Readback raw Temporal.indirectDiffuse (RGBA16Sfloat or RGBA32Sfloat) on next steady-state frame.
                preview.setRawReadbackEnabled(true);
                require(bool(preview.render(graph, kWidth, kHeight, "Temporal.indirectDiffuse", true)),
                        "Portrait Temporal.indirectDiffuse readback failed: " + preview.lastLog());
                const auto& raw = preview.readbackBytes();
                const Format fmt = preview.readbackFormat();
                out.indirectRgb.resize(size_t(kWidth) * kHeight * 3u, 0.0f);
                if (fmt == Format::RGBA32Sfloat && raw.size() == size_t(kWidth) * kHeight * 16u) {
                    const auto* f4 = reinterpret_cast<const float*>(raw.data());
                    for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                        out.indirectRgb[i * 3u + 0u] = std::max(f4[i * 4u + 0u], 0.0f);
                        out.indirectRgb[i * 3u + 1u] = std::max(f4[i * 4u + 1u], 0.0f);
                        out.indirectRgb[i * 3u + 2u] = std::max(f4[i * 4u + 2u], 0.0f);
                    }
                } else {
                    const auto halfToFloat = [](uint16_t h) -> float {
                        const uint32_t s = uint32_t(h & 0x8000u) << 16u;
                        uint32_t e = (h >> 10u) & 0x1fu;
                        uint32_t m = h & 0x03ffu;
                        uint32_t bits = 0u;
                        if (e == 0u) {
                            if (m != 0u) {
                                float v = float(m) * (1.0f / 16777216.0f);
                                return s != 0u ? -v : v;
                            }
                            bits = s;
                        } else if (e == 31u) {
                            bits = s | 0x7f800000u | (m << 13u);
                        } else {
                            bits = s | ((e + 112u) << 23u) | (m << 13u);
                        }
                        float outF = 0.0f;
                        std::memcpy(&outF, &bits, sizeof(float));
                        return outF;
                    };
                    require(fmt == Format::RGBA16Sfloat && raw.size() == size_t(kWidth) * kHeight * 8u,
                            "Unexpected Temporal.indirectDiffuse format/size");
                    const auto* h4 = reinterpret_cast<const uint16_t*>(raw.data());
                    for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                        out.indirectRgb[i * 3u + 0u] = std::max(halfToFloat(h4[i * 4u + 0u]), 0.0f);
                        out.indirectRgb[i * 3u + 1u] = std::max(halfToFloat(h4[i * 4u + 1u]), 0.0f);
                        out.indirectRgb[i * 3u + 2u] = std::max(halfToFloat(h4[i * 4u + 2u]), 0.0f);
                    }
                }
                preview.setRawReadbackEnabled(false);

                out.strandsMs = medianOf(sV);
                out.gatherMs = medianOf(gV);
                out.rcMs = medianOf(rcV);
                out.fiberMs = medianOf(fV);
                out.totalMs = medianOf(tV);
                return out;
            };

            RenderGraph baselineGraph = makePortraitGraph(false);
            const PortraitRun baseRes = runPortrait(baselineGraph, 20u);

            RenderGraph feedbackGraph = makePortraitGraph(true);
            const PortraitRun l3Res = runPortrait(feedbackGraph, 20u);

            // Measure scene-linear Temporal.indirectDiffuse over anatomical face ROIs (960x720 portrait):
            //  - Forehead hairline (y=115..195 immediately below the chestnut parting)
            //  - Temples & outer cheeks (x=340..405 & 555..620, y=200..360 framed by side locks)
            //  - Lateral neck & collarbone (x=300..425 & 535..660, y=515..620 framed by hanging lob tips)
            auto indirectRoi = [&](const std::vector<float>& rgb,
                                   std::initializer_list<std::array<uint32_t, 4>> boxes) {
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (const auto& box : boxes) {
                    for (uint32_t y = box[1]; y < box[3]; ++y) {
                        for (uint32_t x = box[0]; x < box[2]; ++x) {
                            const size_t i = (size_t(y) * kWidth + x) * 3u;
                            const double lum = 0.2126 * rgb[i + 0] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2];
                            if (lum > 1e-4) {
                                sum[0] += rgb[i + 0];
                                sum[1] += rgb[i + 1];
                                sum[2] += rgb[i + 2];
                                ++cnt;
                            }
                        }
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto lumaOf = [](const std::array<double, 3>& c) {
                return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            };
            auto rbOf = [](const std::array<double, 3>& c) {
                return c[0] / std::max(c[2], 1e-5);
            };
            auto rgOf = [](const std::array<double, 3>& c) {
                return c[0] / std::max(c[1], 1e-5);
            };
            auto pixelMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                                uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            const auto baseForehead = indirectRoi(baseRes.indirectRgb, {{365u, 115u, 595u, 195u}});
            const auto l3Forehead = indirectRoi(l3Res.indirectRgb, {{365u, 115u, 595u, 195u}});
            const auto baseCheeks = indirectRoi(baseRes.indirectRgb, {{340u, 200u, 405u, 360u}, {555u, 200u, 620u, 360u}});
            const auto l3Cheeks = indirectRoi(l3Res.indirectRgb, {{340u, 200u, 405u, 360u}, {555u, 200u, 620u, 360u}});
            const auto baseNeck = indirectRoi(baseRes.indirectRgb, {{300u, 515u, 425u, 620u}, {535u, 515u, 660u, 620u}});
            const auto l3Neck = indirectRoi(l3Res.indirectRgb, {{300u, 515u, 425u, 620u}, {535u, 515u, 660u, 620u}});

            const double stabilityMae = pixelMae(l3Res.midFinalPixels, l3Res.finalPixels, 0u, 0u, kWidth, kHeight);
            const double faceFinalDelta = pixelMae(baseRes.finalPixels, l3Res.finalPixels, 300u, 105u, 660u, 625u);

            std::filesystem::create_directories(context.outputDirectory);
            // 1. Save 3-panel FinalBlit comparison PNG: No-Feedback Baseline | Phase L3 Hair-Skin Feedback | 8x Diff
            std::vector<uint8_t> finalStrip(size_t(kWidth * 3u) * kHeight * 4u, 255u);
            const uint8_t* pBase = reinterpret_cast<const uint8_t*>(baseRes.finalPixels.data());
            const uint8_t* pL3 = reinterpret_cast<const uint8_t*>(l3Res.finalPixels.data());
            for (uint32_t y = 0; y < kHeight; ++y) {
                const size_t rowBase = size_t(y) * (kWidth * 3u) * 4u;
                const size_t srcRow = size_t(y) * kWidth * 4u;
                std::memcpy(&finalStrip[rowBase + 0u * kWidth * 4u], &pBase[srcRow], size_t(kWidth) * 4u);
                std::memcpy(&finalStrip[rowBase + 1u * kWidth * 4u], &pL3[srcRow], size_t(kWidth) * 4u);
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const size_t s = srcRow + size_t(x) * 4u;
                    const size_t d = rowBase + (2u * kWidth + x) * 4u;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        finalStrip[d + c] = uint8_t(std::min(std::abs(int(pL3[s + c]) - int(pBase[s + c])) * 8, 255));
                    }
                    finalStrip[d + 3u] = 255u;
                }
                for (uint32_t div = 1u; div <= 2u; ++div) {
                    const size_t idx = rowBase + div * kWidth * 4u;
                    finalStrip[idx + 0] = 230u; finalStrip[idx + 1] = 230u; finalStrip[idx + 2] = 230u; finalStrip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomPortraitLumen_3WayCompare.png",
                                 finalStrip.data(), kWidth * 3u, kHeight, log),
                    log);

            // 2. Save 3-panel Temporal.indirectDiffuse comparison PNG (sRGB Reinhard display of raw skin indirect GI)
            auto toDisp = [](float v) -> uint8_t {
                const float tm = v / (1.0f + std::max(v, 0.0f));
                const float srgb = std::pow(std::clamp(tm, 0.0f, 1.0f), 1.0f / 2.2f);
                return uint8_t(std::clamp(int(std::lround(srgb * 255.0f)), 0, 255));
            };
            std::vector<uint8_t> indStrip(size_t(kWidth * 3u) * kHeight * 4u, 255u);
            for (uint32_t y = 0; y < kHeight; ++y) {
                const size_t rowBase = size_t(y) * (kWidth * 3u) * 4u;
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const size_t i = (size_t(y) * kWidth + x) * 3u;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        const float b = baseRes.indirectRgb[i + c] * 2.0f;
                        const float l = l3Res.indirectRgb[i + c] * 2.0f;
                        indStrip[rowBase + (0u * kWidth + x) * 4u + c] = toDisp(b);
                        indStrip[rowBase + (1u * kWidth + x) * 4u + c] = toDisp(l);
                        indStrip[rowBase + (2u * kWidth + x) * 4u + c] = toDisp(std::abs(l - b) * 6.0f);
                    }
                    indStrip[rowBase + (0u * kWidth + x) * 4u + 3u] = 255u;
                    indStrip[rowBase + (1u * kWidth + x) * 4u + 3u] = 255u;
                    indStrip[rowBase + (2u * kWidth + x) * 4u + 3u] = 255u;
                }
                for (uint32_t div = 1u; div <= 2u; ++div) {
                    const size_t idx = rowBase + div * kWidth * 4u;
                    indStrip[idx + 0] = 230u; indStrip[idx + 1] = 230u; indStrip[idx + 2] = 230u; indStrip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomPortraitLumen_IndirectDiffuseCompare.png",
                                 indStrip.data(), kWidth * 3u, kHeight, log),
                    log);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"baselineNoHairFeedback",
                 {{"foreheadIndirectRgb", baseForehead},
                  {"foreheadLuma", lumaOf(baseForehead)},
                  {"foreheadRtoB", rbOf(baseForehead)},
                  {"foreheadRtoG", rgOf(baseForehead)},
                  {"cheeksIndirectRgb", baseCheeks},
                  {"cheeksLuma", lumaOf(baseCheeks)},
                  {"cheeksRtoB", rbOf(baseCheeks)},
                  {"cheeksRtoG", rgOf(baseCheeks)},
                  {"neckIndirectRgb", baseNeck},
                  {"neckLuma", lumaOf(baseNeck)},
                  {"neckRtoB", rbOf(baseNeck)},
                  {"strandsMs", baseRes.strandsMs},
                  {"gatherMs", baseRes.gatherMs},
                  {"radianceCacheMs", baseRes.rcMs},
                  {"fiberMs", baseRes.fiberMs},
                  {"totalMs", baseRes.totalMs}}},
                {"phaseL3HairSkinFeedback",
                 {{"foreheadIndirectRgb", l3Forehead},
                  {"foreheadLuma", lumaOf(l3Forehead)},
                  {"foreheadRtoB", rbOf(l3Forehead)},
                  {"foreheadRtoG", rgOf(l3Forehead)},
                  {"cheeksIndirectRgb", l3Cheeks},
                  {"cheeksLuma", lumaOf(l3Cheeks)},
                  {"cheeksRtoB", rbOf(l3Cheeks)},
                  {"cheeksRtoG", rgOf(l3Cheeks)},
                  {"neckIndirectRgb", l3Neck},
                  {"neckLuma", lumaOf(l3Neck)},
                  {"neckRtoB", rbOf(l3Neck)},
                  {"faceFinalDeltaMae", faceFinalDelta},
                  {"stabilityMae", stabilityMae},
                  {"strandsMs", l3Res.strandsMs},
                  {"gatherMs", l3Res.gatherMs},
                  {"radianceCacheMs", l3Res.rcMs},
                  {"fiberMs", l3Res.fiberMs},
                  {"totalMs", l3Res.totalMs}}},
            };
            std::ofstream(context.outputDirectory / "GroomPortraitLumenCompare.json") << report.dump(2);

            require(stabilityMae < 0.015,
                    "Expected portrait Lumen Phase L3 feedback to converge stably (stabilityMae=" +
                        std::to_string(stabilityMae) + ")");
            require(lumaOf(l3Forehead) < lumaOf(baseForehead) * 0.94 &&
                        lumaOf(l3Neck) < lumaOf(baseNeck) * 0.92,
                    "Expected forehead hairline & neck contact indirect occlusion from hair (forehead " +
                        std::to_string(lumaOf(baseForehead)) + "->" + std::to_string(lumaOf(l3Forehead)) +
                        ", neck " + std::to_string(lumaOf(baseNeck)) + "->" + std::to_string(lumaOf(l3Neck)) + ")");
            require(rbOf(l3Cheeks) > rbOf(baseCheeks) + 0.005 || rbOf(l3Forehead) > rbOf(baseForehead) + 0.005,
                    "Expected warm chestnut bounce shift on cheeks/forehead (cheeks R/B " +
                        std::to_string(rbOf(baseCheeks)) + "->" + std::to_string(rbOf(l3Cheeks)) +
                        ", forehead R/B " + std::to_string(rbOf(baseForehead)) + "->" +
                        std::to_string(rbOf(l3Forehead)) + ")");

            return RHITestResult::pass(
                "GroomLookDev Portrait Lumen L1+L2+L3: Forehead Luma " + std::to_string(lumaOf(baseForehead)) + "->" +
                std::to_string(lumaOf(l3Forehead)) + " (R/B " + std::to_string(rbOf(baseForehead)) + "->" +
                std::to_string(rbOf(l3Forehead)) + "), Cheeks R/B " + std::to_string(rbOf(baseCheeks)) + "->" +
                std::to_string(rbOf(l3Cheeks)) + ", Neck Luma " + std::to_string(lumaOf(baseNeck)) + "->" +
                std::to_string(lumaOf(l3Neck)) + ", Total=" + std::to_string(l3Res.totalMs) + " ms");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomPortraitLumenSkinBounceCompareTest);

class GroomPortraitLumenHairTAACompatTest final : public RHITest
{
public:
    GroomPortraitLumenHairTAACompatTest()
    {
        name = "groom_portrait_lumen_hair_taa_compat";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            auto medianOf = [](std::vector<double> values) -> double {
                if (values.empty()) { return 0.0; }
                std::sort(values.begin(), values.end());
                const size_t mid = values.size() / 2;
                return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
            };

            RenderSampleLoadResult lumenSample;
            std::string log;
            require(loadBuiltInRenderSample("groom-realtime-strands-lumen", lumenSample, log),
                    "Failed to load groom-realtime-strands-lumen: " + log);
            require(!lumenSample.desc.scenePath.empty() && std::filesystem::exists(lumenSample.desc.scenePath),
                    "Missing GroomLookDev scene: " + lumenSample.desc.scenePath);

            scene::SceneDocument document;
            require(document.load(lumenSample.desc.scenePath), "Failed to load GroomLookDev.metallic_scene.json");
            require(document.documentWarning().empty(),
                    "Unexpected SceneDocument material warning: " + document.documentWarning());

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize preview for portrait Lumen + Hair-TAA compatibility test");
            if (preview.device() == nullptr || !preview.device()->capabilities().meshShader) {
                return RHITestResult::skip("GPU does not support Mesh Shaders");
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 960u;
            constexpr uint32_t kHeight = 720u;
            const nlohmann::json portraitCam = {
                {"eye", {0.0f, 0.06f, 2.15f}},
                {"center", {0.0f, 0.02f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 38.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };
            RenderView sharedView;
            require(sharedView.setCameraProperties(portraitCam), "Set Hair-TAA + Lumen camera");
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set Hair-TAA + Lumen resolution");
            sharedView.setAdaptiveResolution(false);
            preview.bindRenderView(&sharedView);

            auto buildGraph = [&](bool temporalJitter, bool enableHairTaa, bool enablePhaseL3) {
                RenderSampleLoadResult loaded;
                std::string err;
                require(loadBuiltInRenderSample("groom-realtime-strands-lumen", loaded, err), err);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["temporalJitter"] = temporalJitter;
                }
                if (auto* sim = graph.findNode("SimGuides")) {
                    sim->properties["wind"] = {0.0f, 0.0f, 0.0f};
                    sim->properties["windTurbulence"] = 0.0f;
                }
                if (auto* res = graph.findNode("Resolve")) {
                    res->properties["temporalAA"] = enableHairTaa;
                }
                if (!enablePhaseL3) {
                    if (auto* st = graph.findNode("ScreenTrace")) {
                        st->properties["historyProducer"] = "Temporal";
                    }
                    if (auto* temp = graph.findNode("Temporal")) {
                        temp->properties["publishScreenTraceHistory"] = true;
                    }
                    if (auto* fiber = graph.findNode("Fiber")) {
                        fiber->properties["publishScreenTraceHistory"] = false;
                    }
                    for (const auto& edge : graph.edges()) {
                        if (edge.dstPass == "ScreenTrace" && edge.dstField == "extraDepth") {
                            require(graph.removeEdge(edge.id), "Remove extraDepth edge");
                            break;
                        }
                    }
                    require(graph.addEdge("VBuffer.depth", "Temporal.sceneDepth") != nullptr,
                            "Wire Temporal.sceneDepth");
                }
                graph.markDirty();
                return graph;
            };

            auto roiMae = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                              uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double sum = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(pa[i + 0]) - int(pb[i + 0])) +
                                std::abs(int(pa[i + 1]) - int(pb[i + 1])) +
                                std::abs(int(pa[i + 2]) - int(pb[i + 2]))) / (3.0 * 255.0);
                        ++cnt;
                    }
                }
                return cnt > 0u ? (sum / double(cnt)) : 0.0;
            };

            auto roiPsnr = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                               uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
                const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
                double mse = 0.0;
                size_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        for (uint32_t c = 0; c < 3u; ++c) {
                            const double d = (double(pa[i + c]) - double(pb[i + c])) / 255.0;
                            mse += d * d;
                        }
                        ++cnt;
                    }
                }
                mse /= std::max(size_t(1u), cnt * 3u);
                return mse > 1e-12 ? (10.0 * std::log10(1.0 / mse)) : 99.0;
            };

            // 1. 16x Halton SSAA Reference (jittered, Resolve.temporalAA=false, averaged over 16 converged frames)
            //    Also measure raw jittered frame-to-frame shimmer without Hair-TAA.
            sharedView.setTemporalJitter(true);
            RenderGraph refGraph = buildGraph(true, false, true);
            std::vector<double> refAccum(size_t(kWidth) * kHeight * 3u, 0.0);
            std::vector<uint32_t> prevJitterNoTaa;
            double jitterNoTaaShimmerSum = 0.0;
            uint32_t jitterNoTaaShimmerCount = 0u;
            constexpr uint32_t kRefWarmup = 12u;
            constexpr uint32_t kRefSamples = 16u;
            for (uint32_t f = 0; f < kRefWarmup + kRefSamples; ++f) {
                const bool cap = (f >= kRefWarmup);
                require(bool(preview.render(refGraph, kWidth, kHeight, "FinalBlit.color", cap)),
                        "Hair-TAA SSAA reference render failed: " + preview.lastLog());
                if (cap) {
                    const auto& px = preview.pixels();
                    const auto* b = reinterpret_cast<const uint8_t*>(px.data());
                    for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                        refAccum[i * 3u + 0u] += b[i * 4u + 0u];
                        refAccum[i * 3u + 1u] += b[i * 4u + 1u];
                        refAccum[i * 3u + 2u] += b[i * 4u + 2u];
                    }
                    if (!prevJitterNoTaa.empty()) {
                        // Hair silhouette + hairline + flyaway ROI (covers crown, side locks, and wispy tips)
                        jitterNoTaaShimmerSum += roiMae(prevJitterNoTaa, px, 230u, 20u, 730u, 640u);
                        ++jitterNoTaaShimmerCount;
                    }
                    prevJitterNoTaa = px;
                }
            }
            std::vector<uint32_t> ssaaRefPixels(size_t(kWidth) * kHeight, 0xffffffffu);
            auto* refBytes = reinterpret_cast<uint8_t*>(ssaaRefPixels.data());
            for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                refBytes[i * 4u + 0u] = uint8_t(std::clamp(std::lround(refAccum[i * 3u + 0u] / kRefSamples), 0l, 255l));
                refBytes[i * 4u + 1u] = uint8_t(std::clamp(std::lround(refAccum[i * 3u + 1u] / kRefSamples), 0l, 255l));
                refBytes[i * 4u + 2u] = uint8_t(std::clamp(std::lround(refAccum[i * 3u + 2u] / kRefSamples), 0l, 255l));
                refBytes[i * 4u + 3u] = 255u;
            }
            const double jitterNoTaaShimmer = jitterNoTaaShimmerSum / std::max(1u, jitterNoTaaShimmerCount);

            // 2. No-TAA Unjittered 1-spp baseline (Lumen L1+L2+L3 ON)
            sharedView.setTemporalJitter(false);
            RenderGraph noTaaGraph = buildGraph(false, false, true);
            for (uint32_t f = 0; f < 20u; ++f) {
                require(bool(preview.render(noTaaGraph, kWidth, kHeight, "FinalBlit.color", f == 19u)),
                        "No-TAA render failed: " + preview.lastLog());
            }
            const std::vector<uint32_t> noTaaPixels = preview.pixels();

            // 3. Full Dual-Speed Hair-TAA + Core/Fringe + Lumen Phase L1+L2+L3 (jittered)
            sharedView.setTemporalJitter(true);
            RenderGraph taaL3Graph = buildGraph(true, true, true);
            std::vector<uint32_t> prevTaaPixels;
            double hairTaaShimmerSum = 0.0;
            uint32_t hairTaaShimmerCount = 0u;
            std::vector<double> sV, gV, rcV, fV, rV, tV;
            constexpr uint32_t kTaaFrames = 28u;
            for (uint32_t f = 0; f < kTaaFrames; ++f) {
                const bool cap = (f >= kTaaFrames - 6u);
                require(bool(preview.render(taaL3Graph, kWidth, kHeight, "FinalBlit.color", cap)),
                        "Hair-TAA + Lumen L3 render failed: " + preview.lastLog());
                if (cap) {
                    const auto& px = preview.pixels();
                    if (!prevTaaPixels.empty()) {
                        hairTaaShimmerSum += roiMae(prevTaaPixels, px, 230u, 20u, 730u, 640u);
                        ++hairTaaShimmerCount;
                    }
                    prevTaaPixels = px;
                }
                std::vector<RenderGraphExecutionStats> completed;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                    !completed.empty() && f >= 6u) {
                    const auto& st = completed.back();
                    tV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "Strands") { sV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Gather") { gV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "RadianceCache") { rcV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Fiber") { fV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Resolve") { rV.push_back(n.gpuMilliseconds); }
                    }
                }
            }
            const std::vector<uint32_t> hairTaaPixels = prevTaaPixels;
            const double hairTaaShimmer = hairTaaShimmerSum / std::max(1u, hairTaaShimmerCount);

            // Readback raw Fiber.fringeColor (RGBA16Sfloat) to verify non-empty flyaway Core/Fringe split
            auto readbackHalfRgba = [&](RenderGraph& graph, const char* outputName) -> std::vector<float> {
                preview.setRawReadbackEnabled(true);
                require(bool(preview.render(graph, kWidth, kHeight, outputName, true)),
                        std::string("Raw readback failed for ") + outputName + ": " + preview.lastLog());
                const auto& raw = preview.readbackBytes();
                const Format fmt = preview.readbackFormat();
                std::vector<float> out(size_t(kWidth) * kHeight * 4u, 0.0f);
                if (fmt == Format::RGBA32Sfloat && raw.size() == size_t(kWidth) * kHeight * 16u) {
                    std::memcpy(out.data(), raw.data(), raw.size());
                    preview.setRawReadbackEnabled(false);
                    return out;
                }
                const auto halfToFloat = [](uint16_t h) -> float {
                    const uint32_t s = uint32_t(h & 0x8000u) << 16u;
                    uint32_t e = (h >> 10u) & 0x1fu;
                    uint32_t m = h & 0x03ffu;
                    uint32_t bits = 0u;
                    if (e == 0u) {
                        if (m != 0u) {
                            float v = float(m) * (1.0f / 16777216.0f);
                            return s != 0u ? -v : v;
                        }
                        bits = s;
                    } else if (e == 31u) {
                        bits = s | 0x7f800000u | (m << 13u);
                    } else {
                        bits = s | ((e + 112u) << 23u) | (m << 13u);
                    }
                    float outF = 0.0f;
                    std::memcpy(&outF, &bits, sizeof(float));
                    return outF;
                };
                require(fmt == Format::RGBA16Sfloat && raw.size() == size_t(kWidth) * kHeight * 8u,
                        std::string("Unexpected raw readback format for ") + outputName +
                            " (bytes=" + std::to_string(raw.size()) + ")");
                const auto* h4 = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t i = 0; i < size_t(kWidth) * kHeight * 4u; ++i) {
                    out[i] = halfToFloat(h4[i]);
                }
                preview.setRawReadbackEnabled(false);
                return out;
            };

            const std::vector<float> fringeRgba = readbackHalfRgba(taaL3Graph, "Fiber.fringeColor");
            const std::vector<float> l3Indirect = readbackHalfRgba(taaL3Graph, "Temporal.indirectDiffuse");
            size_t fringePixels = 0u;
            for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                if (fringeRgba[i * 4u + 3u] > 0.02f) { ++fringePixels; }
            }

            // 4. Hair-TAA + Jitter WITHOUT Phase L3 hair-skin feedback (for direct Lumen compatibility A/B)
            RenderGraph taaNoL3Graph = buildGraph(true, true, false);
            for (uint32_t f = 0; f < 20u; ++f) {
                require(bool(preview.render(taaNoL3Graph, kWidth, kHeight, "FinalBlit.color", false)),
                        "Hair-TAA no-L3 baseline render failed: " + preview.lastLog());
            }
            const std::vector<float> noL3Indirect = readbackHalfRgba(taaNoL3Graph, "Temporal.indirectDiffuse");

            auto indirectRoi = [&](const std::vector<float>& rgba,
                                   std::initializer_list<std::array<uint32_t, 4>> boxes) {
                std::array<double, 3> sum{0.0, 0.0, 0.0};
                size_t cnt = 0u;
                for (const auto& box : boxes) {
                    for (uint32_t y = box[1]; y < box[3]; ++y) {
                        for (uint32_t x = box[0]; x < box[2]; ++x) {
                            const size_t i = (size_t(y) * kWidth + x) * 4u;
                            const double r = std::max(double(rgba[i + 0]), 0.0);
                            const double g = std::max(double(rgba[i + 1]), 0.0);
                            const double b = std::max(double(rgba[i + 2]), 0.0);
                            if (0.2126 * r + 0.7152 * g + 0.0722 * b > 1e-4) {
                                sum[0] += r; sum[1] += g; sum[2] += b; ++cnt;
                            }
                        }
                    }
                }
                const double inv = cnt > 0u ? (1.0 / double(cnt)) : 0.0;
                return std::array<double, 3>{sum[0] * inv, sum[1] * inv, sum[2] * inv};
            };
            auto lumaOf = [](const std::array<double, 3>& c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
            auto rbOf = [](const std::array<double, 3>& c) { return c[0] / std::max(c[2], 1e-5); };

            const auto baseForehead = indirectRoi(noL3Indirect, {{365u, 115u, 595u, 195u}});
            const auto l3Forehead = indirectRoi(l3Indirect, {{365u, 115u, 595u, 195u}});
            const auto baseNeck = indirectRoi(noL3Indirect, {{300u, 515u, 425u, 620u}, {535u, 515u, 660u, 620u}});
            const auto l3Neck = indirectRoi(l3Indirect, {{300u, 515u, 425u, 620u}, {535u, 515u, 660u, 620u}});

            // Hair-zone AA metrics vs 16x Halton SSAA reference
            const double noTaaHairMae = roiMae(noTaaPixels, ssaaRefPixels, 230u, 20u, 730u, 640u);
            const double hairTaaHairMae = roiMae(hairTaaPixels, ssaaRefPixels, 230u, 20u, 730u, 640u);
            const double noTaaHairPsnr = roiPsnr(noTaaPixels, ssaaRefPixels, 230u, 20u, 730u, 640u);
            const double hairTaaHairPsnr = roiPsnr(hairTaaPixels, ssaaRefPixels, 230u, 20u, 730u, 640u);
            // Flyaway tip zone (lower-left & lower-right wispy ChestnutLob ends)
            const double noTaaFlyawayMae = 0.5 * (
                roiMae(noTaaPixels, ssaaRefPixels, 240u, 440u, 360u, 620u) +
                roiMae(noTaaPixels, ssaaRefPixels, 600u, 440u, 720u, 620u));
            const double hairTaaFlyawayMae = 0.5 * (
                roiMae(hairTaaPixels, ssaaRefPixels, 240u, 440u, 360u, 620u) +
                roiMae(hairTaaPixels, ssaaRefPixels, 600u, 440u, 720u, 620u));

            // Save 3-panel full comparison + 2x zoomed hairline/flyaway detail strip
            std::filesystem::create_directories(context.outputDirectory);
            auto save3Panel = [&](const std::filesystem::path& outPath,
                                  const std::vector<uint32_t>& p0, const std::vector<uint32_t>& p1,
                                  const std::vector<uint32_t>& p2,
                                  uint32_t cropX, uint32_t cropY, uint32_t cropW, uint32_t cropH, uint32_t scale) {
                const uint32_t panelW = cropW * scale;
                const uint32_t panelH = cropH * scale;
                std::vector<uint8_t> strip(size_t(panelW * 3u) * panelH * 4u, 255u);
                const std::array<const uint8_t*, 3> src{
                    reinterpret_cast<const uint8_t*>(p0.data()),
                    reinterpret_cast<const uint8_t*>(p1.data()),
                    reinterpret_cast<const uint8_t*>(p2.data())};
                for (uint32_t y = 0; y < panelH; ++y) {
                    const uint32_t sy = cropY + y / scale;
                    const size_t dstRow = size_t(y) * (panelW * 3u) * 4u;
                    for (uint32_t p = 0; p < 3u; ++p) {
                        for (uint32_t x = 0; x < panelW; ++x) {
                            const uint32_t sx = cropX + x / scale;
                            const size_t si = (size_t(sy) * kWidth + sx) * 4u;
                            const size_t di = dstRow + size_t(p * panelW + x) * 4u;
                            strip[di + 0] = src[p][si + 0];
                            strip[di + 1] = src[p][si + 1];
                            strip[di + 2] = src[p][si + 2];
                            strip[di + 3] = 255u;
                        }
                    }
                    for (uint32_t div = 1u; div <= 2u; ++div) {
                        const size_t di = dstRow + size_t(div * panelW) * 4u;
                        strip[di + 0] = 230u; strip[di + 1] = 230u; strip[di + 2] = 230u; strip[di + 3] = 255u;
                    }
                }
                require(saveRgba8Png(outPath, strip.data(), panelW * 3u, panelH, log), log);
            };
            save3Panel(context.outputDirectory / "GroomPortraitLumenHairTAA_Compare.png",
                       noTaaPixels, hairTaaPixels, ssaaRefPixels, 0u, 0u, kWidth, kHeight, 1u);
            // 2x zoom crop of forehead hairline + left temple + upper/mid ChestnutLob strands
            save3Panel(context.outputDirectory / "GroomPortraitLumenHairTAA_ZoomCrop.png",
                       noTaaPixels, hairTaaPixels, ssaaRefPixels, 250u, 40u, 320u, 320u, 2u);

            nlohmann::json report{
                {"width", kWidth},
                {"height", kHeight},
                {"fringeActivePixels", fringePixels},
                {"noTaaHairMaeVsSsaa16", noTaaHairMae},
                {"hairTaaHairMaeVsSsaa16", hairTaaHairMae},
                {"noTaaHairPsnrVsSsaa16", noTaaHairPsnr},
                {"hairTaaHairPsnrVsSsaa16", hairTaaHairPsnr},
                {"noTaaFlyawayMaeVsSsaa16", noTaaFlyawayMae},
                {"hairTaaFlyawayMaeVsSsaa16", hairTaaFlyawayMae},
                {"jitterNoTaaShimmerMae", jitterNoTaaShimmer},
                {"hairTaaShimmerMae", hairTaaShimmer},
                {"lumenUnderJitterHairTaa",
                 {{"foreheadLumaBase", lumaOf(baseForehead)},
                  {"foreheadLumaL3", lumaOf(l3Forehead)},
                  {"foreheadRtoBBase", rbOf(baseForehead)},
                  {"foreheadRtoBL3", rbOf(l3Forehead)},
                  {"neckLumaBase", lumaOf(baseNeck)},
                  {"neckLumaL3", lumaOf(l3Neck)},
                  {"neckRtoBBase", rbOf(baseNeck)},
                  {"neckRtoBL3", rbOf(l3Neck)}}},
                {"gpuMs",
                 {{"strands", medianOf(sV)},
                  {"gather", medianOf(gV)},
                  {"radianceCache", medianOf(rcV)},
                  {"fiber", medianOf(fV)},
                  {"resolve", medianOf(rV)},
                  {"total", medianOf(tV)}}},
            };
            std::ofstream(context.outputDirectory / "GroomPortraitLumenHairTAA.json") << report.dump(2);

            require(fringePixels > 10000u,
                    "Expected substantial Core/Fringe flyaway strand coverage (fringePixels=" +
                        std::to_string(fringePixels) + ")");
            require(hairTaaHairMae < noTaaHairMae * 0.80 && hairTaaHairPsnr > noTaaHairPsnr + 1.5,
                    "Expected dual-speed Hair-TAA to significantly improve fine-strand AA vs 16x SSAA (MAE " +
                        std::to_string(noTaaHairMae) + "->" + std::to_string(hairTaaHairMae) + ", PSNR " +
                        std::to_string(noTaaHairPsnr) + "->" + std::to_string(hairTaaHairPsnr) + " dB)");
            require(hairTaaShimmer < jitterNoTaaShimmer * 0.40,
                    "Expected Hair-TAA to suppress fine-strand temporal shimmer (" +
                        std::to_string(jitterNoTaaShimmer) + "->" + std::to_string(hairTaaShimmer) + ")");
            require(lumaOf(l3Forehead) < lumaOf(baseForehead) * 0.90 &&
                        lumaOf(l3Neck) < lumaOf(baseNeck) * 0.93 &&
                        rbOf(l3Forehead) > rbOf(baseForehead) + 0.008 &&
                        rbOf(l3Neck) > rbOf(baseNeck) + 0.010,
                    "Expected Lumen Phase L3 contact occlusion & warm bounce to remain intact under Halton jitter + Hair-TAA");

            return RHITestResult::pass(
                "Portrait Hair-TAA + Lumen L1/L2/L3: Hair PSNR " + std::to_string(noTaaHairPsnr) + "->" +
                std::to_string(hairTaaHairPsnr) + " dB, Shimmer " + std::to_string(jitterNoTaaShimmer) + "->" +
                std::to_string(hairTaaShimmer) + ", FringePx=" + std::to_string(fringePixels) +
                ", Forehead Luma " + std::to_string(lumaOf(baseForehead)) + "->" + std::to_string(lumaOf(l3Forehead)) +
                " (Resolve=" + std::to_string(medianOf(rV)) + " ms, Total=" + std::to_string(medianOf(tV)) + " ms)");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomPortraitLumenHairTAACompatTest);

class GroomPortraitEyeRefractionParallaxTest final : public RHITest
{
public:
    GroomPortraitEyeRefractionParallaxTest()
    {
        name = "groom_portrait_eye_refraction_parallax";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            RenderSampleLoadResult lumenSample;
            std::string log;
            require(loadBuiltInRenderSample("groom-realtime-strands-lumen", lumenSample, log),
                    "Failed to load groom-realtime-strands-lumen: " + log);
            require(!lumenSample.desc.scenePath.empty() && std::filesystem::exists(lumenSample.desc.scenePath),
                    "Missing GroomLookDev scene: " + lumenSample.desc.scenePath);

            scene::SceneDocument document;
            require(document.load(lumenSample.desc.scenePath), "Failed to load GroomLookDev.metallic_scene.json");
            require(document.documentWarning().empty(),
                    "Unexpected SceneDocument material warning: " + document.documentWarning());

            int32_t irisMaterialIdx = -1;
            for (int32_t i = 0; i < static_cast<int32_t>(document.materials().size()); ++i) {
                const auto& m = document.materials()[size_t(i)];
                if (m.name.find("Hazel") != std::string::npos || m.name.find("Iris") != std::string::npos) {
                    irisMaterialIdx = i;
                    break;
                }
            }
            require(irisMaterialIdx >= 0, "Could not locate BisquePortraitIris material in GroomLookDev scene");
            const scene::RenderMaterial physicalIrisMat = document.materials()[size_t(irisMaterialIdx)];

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize preview for eye refraction parallax verification");
            if (preview.device() == nullptr || !preview.device()->capabilities().meshShader) {
                return RHITestResult::skip("GPU does not support Mesh Shaders");
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());

            constexpr uint32_t kWidth = 640u;
            constexpr uint32_t kHeight = 480u;
            const nlohmann::json frontCam = {
                {"eye", {0.0f, 0.135f, 1.05f}},
                {"center", {0.0f, 0.13f, 0.05f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 22.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };
            const nlohmann::json obliqueCam = {
                {"eye", {0.72f, 0.145f, 0.78f}},
                {"center", {0.06f, 0.13f, 0.15f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 20.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 100.0f},
            };

            RenderView sharedView;
            require(sharedView.setRenderResolution(kWidth, kHeight), "Set eye macro RenderView resolution");
            sharedView.setAdaptiveResolution(false);
            sharedView.setTemporalJitter(true);
            preview.bindRenderView(&sharedView);

            auto makeGraph = [&]() {
                RenderSampleLoadResult loaded;
                std::string err;
                require(loadBuiltInRenderSample("groom-realtime-strands-lumen", loaded, err), err);
                RenderGraph graph = std::move(loaded.graph);
                if (auto* sim = graph.findNode("SimGuides")) {
                    sim->properties["wind"] = {0.0f, 0.0f, 0.0f};
                    sim->properties["windTurbulence"] = 0.0f;
                }
                graph.markDirty();
                return graph;
            };

            auto renderShot = [&](const nlohmann::json& cam, uint32_t frames) {
                require(sharedView.setCameraProperties(cam), "Set eye macro camera");
                RenderGraph graph = makeGraph();
                for (uint32_t f = 0; f < frames; ++f) {
                    const bool cap = (f + 1u == frames);
                    require(bool(preview.render(graph, kWidth, kHeight, "FinalBlit.color", cap)),
                            "Eye macro render failed on frame " + std::to_string(f) + ": " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }
                return preview.pixels();
            };

            // 1. Front 0-deg close-up with full physical cornea refraction + separate smooth coatNormal & concave iris
            const auto frontPhysical = renderShot(frontCam, 12u);

            // 2. Oblique ~40-deg side close-up with full physical cornea refraction + concave iris + smooth cornea coat
            const auto obliquePhysical = renderShot(obliqueCam, 12u);

            // 3. Oblique ~40-deg side close-up with Flat Eye baseline (chamberDepth = 0.0, irisConcavity = 0.0)
            scene::RenderMaterial flatIrisMat = physicalIrisMat;
            for (size_t k = 0; k < 4u; ++k) {
                flatIrisMat.valueParameters[2u * 4u + k] = 0.0f; // Cornea Chamber Depth = 0
                flatIrisMat.valueParameters[3u * 4u + k] = 0.0f; // Iris Concavity = 0
            }
            require(document.setMaterialProperties(irisMaterialIdx, flatIrisMat),
                    "Set flat iris baseline parameters (idx=" + std::to_string(irisMaterialIdx) +
                    ", name=" + physicalIrisMat.name +
                    ", p2=" + std::to_string(physicalIrisMat.valueParameters[8]) +
                    ", p3=" + std::to_string(physicalIrisMat.valueParameters[12]) +
                    ", vpLen=" + std::to_string(physicalIrisMat.valueProgram.size()) +
                    ", warning=" + document.documentWarning() + ")");
            const auto obliqueFlat = renderShot(obliqueCam, 12u);

            // Restore original material parameters cleanly
            require(document.setMaterialProperties(irisMaterialIdx, physicalIrisMat), "Restore physical iris parameters");

            // Measure oblique eye-band visual difference & peak cornea catchlight preservation
            double diffSum = 0.0;
            uint32_t changedEyePixels = 0u;
            double maxPhysLuma = 0.0;
            double maxFlatLuma = 0.0;
            const auto* pPhys = reinterpret_cast<const uint8_t*>(obliquePhysical.data());
            const auto* pFlat = reinterpret_cast<const uint8_t*>(obliqueFlat.data());
            for (uint32_t y = 80u; y < 400u; ++y) {
                for (uint32_t x = 80u; x < 560u; ++x) {
                    const size_t i = (size_t(y) * kWidth + x) * 4u;
                    const double d = (std::abs(int(pPhys[i + 0]) - int(pFlat[i + 0])) +
                                      std::abs(int(pPhys[i + 1]) - int(pFlat[i + 1])) +
                                      std::abs(int(pPhys[i + 2]) - int(pFlat[i + 2]))) / (3.0 * 255.0);
                    diffSum += d;
                    if (d > 0.03) { ++changedEyePixels; }
                    const double lP = (0.2126 * pPhys[i + 0] + 0.7152 * pPhys[i + 1] + 0.0722 * pPhys[i + 2]) / 255.0;
                    const double lF = (0.2126 * pFlat[i + 0] + 0.7152 * pFlat[i + 1] + 0.0722 * pFlat[i + 2]) / 255.0;
                    if (lP > maxPhysLuma) { maxPhysLuma = lP; }
                    if (lF > maxFlatLuma) { maxFlatLuma = lF; }
                }
            }
            const double roiMae = diffSum / double((400u - 80u) * (560u - 80u));

            // Save 4-panel comparison PNG: Front Physical | Oblique Flat | Oblique Physical (IOR 1.376) | 6x Diff
            std::filesystem::create_directories(context.outputDirectory);
            std::vector<uint8_t> strip(size_t(kWidth * 4u) * kHeight * 4u, 255u);
            const auto* pFront = reinterpret_cast<const uint8_t*>(frontPhysical.data());
            for (uint32_t y = 0; y < kHeight; ++y) {
                const size_t dstRow = size_t(y) * (kWidth * 4u) * 4u;
                const size_t srcRow = size_t(y) * kWidth * 4u;
                std::memcpy(&strip[dstRow + 0u * kWidth * 4u], &pFront[srcRow], size_t(kWidth) * 4u);
                std::memcpy(&strip[dstRow + 1u * kWidth * 4u], &pFlat[srcRow], size_t(kWidth) * 4u);
                std::memcpy(&strip[dstRow + 2u * kWidth * 4u], &pPhys[srcRow], size_t(kWidth) * 4u);
                for (uint32_t x = 0; x < kWidth; ++x) {
                    const size_t s = srcRow + size_t(x) * 4u;
                    const size_t d = dstRow + (3u * kWidth + x) * 4u;
                    for (uint32_t c = 0; c < 3u; ++c) {
                        strip[d + c] = uint8_t(std::min(std::abs(int(pPhys[s + c]) - int(pFlat[s + c])) * 6, 255));
                    }
                    strip[d + 3u] = 255u;
                }
                for (uint32_t div = 1u; div <= 3u; ++div) {
                    const size_t idx = dstRow + div * kWidth * 4u;
                    strip[idx + 0] = 235u; strip[idx + 1] = 235u; strip[idx + 2] = 235u; strip[idx + 3] = 255u;
                }
            }
            require(saveRgba8Png(context.outputDirectory / "GroomPortraitEyeRefraction_4Panel.png",
                                 strip.data(), kWidth * 4u, kHeight, log),
                    log);

            const nlohmann::json report = {
                {"width", kWidth},
                {"height", kHeight},
                {"obliqueRoiMae", roiMae},
                {"changedEyePixelsGt003", changedEyePixels},
                {"maxObliquePhysicalLuma", maxPhysLuma},
                {"maxObliqueFlatLuma", maxFlatLuma},
            };
            std::ofstream(context.outputDirectory / "GroomPortraitEyeRefraction.json") << report.dump(2);

            require(changedEyePixels > 200u,
                    "Expected clear oblique cornea refraction parallax & concave iris shift (changedEyePixels=" +
                        std::to_string(changedEyePixels) + ", roiMae=" + std::to_string(roiMae) + ")");
            require(maxPhysLuma >= maxFlatLuma * 0.90,
                    "Expected independent smooth coatNormalTS to preserve bright cornea catchlight (phys=" +
                        std::to_string(maxPhysLuma) + ", flat=" + std::to_string(maxFlatLuma) + ")");

            return RHITestResult::pass(
                "Eye Cornea Refraction (IOR 1.376) + Separate Coat/Iris Normals: Oblique changedPx=" +
                std::to_string(changedEyePixels) + ", ROI MAE=" + std::to_string(roiMae) +
                ", Catchlight Peak=" + std::to_string(maxPhysLuma) + " vs Flat=" + std::to_string(maxFlatLuma));
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomPortraitEyeRefractionParallaxTest);

class GroomRtCurveHitEdgeCasesTest final : public RHITest
{
public:
    GroomRtCurveHitEdgeCasesTest()
    {
        name = "groom_rt_curve_hit_edge_cases";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            using Float4 = std::array<float, 4>;

            std::atomic_uint validationErrors{0};
            bench::TestDevice device;
            require(bool(bench::createTestDevice(context, {
                .applicationName = "Groom RT curve edge cases",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableRayTracingAccelerationStructure = true,
                .enableRayQuery = true,
                .validationSink = {[](void* target, const ValidationMessage& message) noexcept {
                    if (message.severity == ValidationSeverity::Error &&
                        hasFlag(message.type, ValidationCategory::Validation)) {
                        ++*static_cast<std::atomic_uint*>(target);
                    }
                }, &validationErrors}}).transform([&](auto value) { device = std::move(value); })),
                "Initialize RT device for Groom curve hit edge cases");

            ResourceRegistry registry;
            require(bool(registry.initialize(*device)), "Initialize ResourceRegistry");

            const auto rtPropsRes = device->queryRayTracingAccelerationStructureProperties();
            require(bool(rtPropsRes), "Query RT AS properties");
            const auto rtProps = *rtPropsRes;

            // Construct 8 targeted StrandSegmentHot entries exercising:
            //   [0..3]: 4 connected unequal-length adjacent segments (root-to-tip u in [0,0.1,0.3,0.6,1.0])
            //   [4]:    vertical segment for hemispherical root/tip cap & outside-cap miss tests
            //   [5]:    Z-aligned segment for head-on axial cap orthonormal frame test
            //   [6]:    sub-pixel 50um radius strand (hit, +0.5r grazing hit, +3r near-miss)
            //   [7]:    front-side, external rear-side, and internal back-face exit tests
            auto makeSeg = [](std::array<float, 3> a, float ra, std::array<float, 3> b, float rb,
                              float u0, float u1, uint32_t strandId, uint32_t segLocal) {
                StrandSegmentHot s{};
                s.a[0] = a[0]; s.a[1] = a[1]; s.a[2] = a[2]; s.a[3] = ra;
                s.b[0] = b[0]; s.b[1] = b[1]; s.b[2] = b[2]; s.b[3] = rb;
                s.params[0] = u0; s.params[1] = u1; s.params[2] = 1.0f; s.params[3] = 0.0f;
                s.identity[0] = strandId; s.identity[1] = segLocal; s.identity[2] = 0u; s.identity[3] = 0u;
                return s;
            };
            const std::vector<StrandSegmentHot> segments{
                makeSeg({-0.35f, -0.40f, 0.0f}, 0.025f, {-0.35f, -0.30f, 0.0f}, 0.025f, 0.00f, 0.10f, 1u, 0u),
                makeSeg({-0.35f, -0.30f, 0.0f}, 0.025f, {-0.35f, -0.10f, 0.0f}, 0.020f, 0.10f, 0.30f, 1u, 1u),
                makeSeg({-0.35f, -0.10f, 0.0f}, 0.020f, {-0.35f,  0.20f, 0.0f}, 0.015f, 0.30f, 0.60f, 1u, 2u),
                makeSeg({-0.35f,  0.20f, 0.0f}, 0.015f, {-0.35f,  0.60f, 0.0f}, 0.010f, 0.60f, 1.00f, 1u, 3u),
                makeSeg({ 0.00f, -0.20f, 0.0f}, 0.040f, { 0.00f,  0.20f, 0.0f}, 0.040f, 0.00f, 1.00f, 2u, 0u),
                makeSeg({ 0.25f,  0.00f,-0.20f}, 0.040f,{ 0.25f,  0.00f, 0.20f}, 0.040f, 0.00f, 1.00f, 3u, 0u),
                makeSeg({ 0.45f, -0.20f, 0.0f}, 5e-5f,  { 0.45f,  0.20f, 0.0f}, 5e-5f,  0.00f, 1.00f, 4u, 0u),
                makeSeg({-0.15f, -0.20f, 0.0f}, 0.040f, {-0.15f,  0.20f, 0.0f}, 0.040f, 0.00f, 1.00f, 5u, 0u),
            };
            const uint32_t segCount = uint32_t(segments.size());

            // Build 17 analytical probe rays (2 float4s each: origin.xyz+tMin, dir.xyz+tMax).
            std::vector<Float4> rayData;
            auto addRay = [&](std::array<float, 3> o, float tMin, std::array<float, 3> d, float tMax) {
                rayData.push_back({o[0], o[1], o[2], tMin});
                rayData.push_back({d[0], d[1], d[2], tMax});
            };
            // [0..2] Adjacent segment joints (y = -0.30, -0.10, +0.20)
            addRay({-0.35f, -0.30f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.35f, -0.10f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.35f,  0.20f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            // [3..6] Unequal segment midpoints (root-to-tip u = 0.05, 0.20, 0.45, 0.80)
            addRay({-0.35f, -0.35f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.35f, -0.20f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.35f,  0.05f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.35f,  0.40f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            // [7..9] Segment root cap, tip cap, and past-cap miss on Seg 4
            addRay({ 0.00f, -0.22f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({ 0.00f,  0.22f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({ 0.00f,  0.26f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            // [10] Head-on Z-axis cap hit on Seg 5 (exercises orthonormal normal fallback)
            addRay({ 0.25f,  0.00f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            // [11..13] Sub-pixel 50um radius strand (center hit, +0.5r grazing hit, +3r near-miss)
            addRay({ 0.45f,         0.00f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({ 0.45f + 2.5e-5f, 0.00f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({ 0.45f + 1.5e-4f, 0.00f, 1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            // [14..16] Front-side, external rear-side, and internal back-face exit on Seg 7
            addRay({-0.15f,  0.00f,  1.0f}, 1e-4f, {0.0f, 0.0f, -1.0f}, 10.0f);
            addRay({-0.15f,  0.00f, -1.0f}, 1e-4f, {0.0f, 0.0f,  1.0f}, 10.0f);
            addRay({-0.15f,  0.00f,  0.0f}, 1e-4f, {0.0f, 0.0f,  1.0f}, 10.0f);
            const uint32_t rayCount = uint32_t(rayData.size() / 2u);

            std::unique_ptr<Buffer> segBuf, matBuf, rayBuf, outBuf;
            require(bool(device->createBuffer({.size = segments.size() * sizeof(StrandSegmentHot),
                .structureStride = sizeof(StrandSegmentHot), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto b) { segBuf = std::move(b); })), "segBuf");
            {
                void* p = segBuf->map();
                require(p != nullptr, "map segBuf");
                std::memcpy(p, segments.data(), segments.size() * sizeof(StrandSegmentHot));
                segBuf->flush();
                segBuf->unmap();
            }
            SceneMaterialData fiberMat{};
            fiberMat.textureParams[2] = float(MaterialProgramId::RTXCRChiang);
            fiberMat.rtxcrHairBaseColor[3] = 1.0f;
            require(bool(device->createBuffer({.size = sizeof(SceneMaterialData),
                .structureStride = sizeof(SceneMaterialData), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto b) { matBuf = std::move(b); })), "matBuf");
            {
                void* p = matBuf->map();
                require(p != nullptr, "map matBuf");
                std::memcpy(p, &fiberMat, sizeof(fiberMat));
                matBuf->flush();
                matBuf->unmap();
            }
            require(bool(device->createBuffer({.size = rayData.size() * sizeof(Float4),
                .structureStride = sizeof(Float4), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto b) { rayBuf = std::move(b); })), "rayBuf");
            {
                void* p = rayBuf->map();
                require(p != nullptr, "map rayBuf");
                std::memcpy(p, rayData.data(), rayData.size() * sizeof(Float4));
                rayBuf->flush();
                rayBuf->unmap();
            }
            require(bool(device->createBuffer({.size = size_t(rayCount) * 4u * sizeof(Float4),
                .structureStride = sizeof(Float4), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto b) { outBuf = std::move(b); })), "outBuf");

            std::string log;
            auto blasInputShader = compileSlangShaderToSpirv({
                .moduleName = "Features/Strands/GroomCurveBLAS",
                .entryPointName = "groomBuildCurveBlasInputMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, {.enableDiskCache = false}, log);
            require(bool(blasInputShader), "Compile GroomCurveBLAS: " + log);
            ComputeKernel blasInputKernel;
            require(bool(blasInputKernel.initialize(*device, {
                .spirv = blasInputShader->spirv,
                .parameters = parameterAbi<GroomCurveBLASParams>(kGroomCurveBlasABI)}, log)), log);

            const SlangMacroDefine groomDefine{"METALLIC_GROOM_RAY_TRACING", "1"};
            auto probeShader = compileSlangShaderToSpirv({
                .moduleName = "GroomRayHitProbe",
                .entryPointName = "groomRayHitProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .macroDefines = {&groomDefine, 1}}, {.enableDiskCache = false}, log);
            require(bool(probeShader), "Compile GroomRayHitProbe: " + log);

            const std::array probeLayout{
                ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
                    .kind = ComputeResourceBindingKind::AccelerationStructure},
                ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights),
                    .kind = ComputeResourceBindingKind::StorageBuffer},
                ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, probeOutput),
                    .kind = ComputeResourceBindingKind::StorageBuffer},
                ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments),
                    .kind = ComputeResourceBindingKind::StorageBuffer},
                ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials),
                    .kind = ComputeResourceBindingKind::StorageBuffer},
            };
            ComputeProgram probeProgram;
            require(bool(probeProgram.initialize(*device, {
                .spirv = probeShader->spirv,
                .bindings = probeLayout,
                .requiresRayQuery = true,
                .resourceParameterSize = sizeof(SceneGroomResourceParameters)}, log)), log);

            auto runMode = [&](bool useLss, nlohmann::json& outJson) {
                const char* modeName = useLss ? "lss" : "aabb";
                const auto blasSizes = device->queryRayTracingAccelerationStructureBuildSizes({
                    .type = RayTracingAccelerationStructureType::BottomLevel,
                    .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .bottomLevelGeometryKind = useLss
                        ? RayTracingBottomLevelGeometryKind::LinearSweptSpheres
                        : RayTracingBottomLevelGeometryKind::Aabbs,
                    .primitiveCount = segCount,
                    .lssChainedEndCaps = false,
                });
                require(bool(blasSizes), std::string("BLAS sizes failed for ") + modeName);

                const uint64_t rawInBytes = useLss ? (uint64_t(segCount) * 32ull) : (uint64_t(segCount) * 24ull);
                const uint64_t inBytes = (rawInBytes + 15ull) & ~15ull;
                std::unique_ptr<Buffer> blasInputBuf, blasScratchBuf, tlasInstBuf, tlasScratchBuf;
                require(bool(device->createBuffer({.size = inBytes,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::AccelerationStructureBuildInput |
                             BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device}).transform([&](auto b) { blasInputBuf = std::move(b); })), "blasInputBuf");
                require(bool(device->createBuffer({.size = blasSizes->buildScratchSize + rtProps.scratchAlignment,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device}).transform([&](auto b) { blasScratchBuf = std::move(b); })), "blasScratchBuf");

                std::unique_ptr<RayTracingAccelerationStructure> blas, tlas;
                require(bool(device->createRayTracingAccelerationStructure({
                    .type = RayTracingAccelerationStructureType::BottomLevel,
                    .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .size = blasSizes->accelerationStructureSize,
                    .topLevelBackend = RayTracingTopLevelBackend::Standard})
                    .transform([&](auto a) { blas = std::move(a); })), "create BLAS");

                const auto tlasSizes = device->queryRayTracingAccelerationStructureBuildSizes({
                    .type = RayTracingAccelerationStructureType::TopLevel,
                    .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .instanceCount = 1u,
                });
                require(bool(tlasSizes), "TLAS sizes failed");
                require(bool(device->createBuffer({.size = sizeof(RayTracingGPUInstance),
                    .structureStride = sizeof(RayTracingGPUInstance),
                    .usage = BufferUsageBits::AccelerationStructureBuildInput | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto b) { tlasInstBuf = std::move(b); })), "tlasInstBuf");
                {
                    RayTracingGPUInstance inst{};
                    inst.transform[0][0] = 1.0f;
                    inst.transform[1][1] = 1.0f;
                    inst.transform[2][2] = 1.0f;
                    inst.customIndexAndMask = (kGroomRayInstanceIdBit & 0x00ffffffu) | (0xffu << 24u);
                    const uint32_t flags = 0x1u | (useLss ? 0x4u : 0x8u);
                    inst.shaderBindingTableRecordOffsetAndFlags = flags << 24u;
                    inst.accelerationStructureReference = blas->deviceAddress();
                    void* p = tlasInstBuf->map();
                    require(p != nullptr, "map tlasInstBuf");
                    std::memcpy(p, &inst, sizeof(inst));
                    tlasInstBuf->flush();
                    tlasInstBuf->unmap();
                }
                require(bool(device->createBuffer({.size = tlasSizes->buildScratchSize + rtProps.scratchAlignment,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device}).transform([&](auto b) { tlasScratchBuf = std::move(b); })), "tlasScratchBuf");
                require(bool(device->createRayTracingAccelerationStructure({
                    .type = RayTracingAccelerationStructureType::TopLevel,
                    .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .size = tlasSizes->accelerationStructureSize,
                    .topLevelBackend = RayTracingTopLevelBackend::Standard})
                    .transform([&](auto a) { tlas = std::move(a); })), "create TLAS");

                ParameterWriter writer(*device, registry);
                GroomCurveBLASParams bp{};
                bp.segmentsHot = writer.bufferSpan<StrandSegmentHot>(segBuf.get());
                bp.outLssVertices = writer.bufferSpan<float[4]>(blasInputBuf.get());
                bp.outAabbs = writer.bufferSpan<float>(blasInputBuf.get());
                bp.segmentCount = segCount;
                bp.buildLss = useLss ? 1u : 0u;
                auto encodedBlas = writer.encode(bp, kGroomCurveBlasABI);
                require(bool(encodedBlas), "Encode GroomCurveBLASParams");

                bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                require(bool(gpu.initialize(*device)), "Init GPUCommands");
                gpu.commands->hostWriteBarrier();
                require(bool(blasInputKernel.dispatch(*gpu.commands, *encodedBlas, 1u, 1u, 1u)), "Dispatch GroomCurveBLAS");
                const MemoryBarrierDesc csToAs{
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::AccelerationStructureBuild, AccessBits::ShaderRead | AccessBits::AccelerationStructureRead},
                };
                require(bool(gpu.commands->synchronize({.memory = {&csToAs, 1}})), "Sync CS->AS");

                auto inSlice = blasInputBuf->slice();
                auto blasScratchSlice = blasScratchBuf->slice();
                require(bool(inSlice) && bool(blasScratchSlice), "BLAS slices");
                require(bool(gpu.commands->buildRayTracingAccelerationStructure({
                    .destination = blas.get(),
                    .mode = RayTracingAccelerationStructureBuildMode::Build,
                    .bottomLevelGeometryKind = useLss
                        ? RayTracingBottomLevelGeometryKind::LinearSweptSpheres
                        : RayTracingBottomLevelGeometryKind::Aabbs,
                    .primitiveCount = segCount,
                    .aabbBuffer = useLss ? BufferSlice{} : *inSlice,
                    .aabbStride = 24u,
                    .lssVertexBuffer = useLss ? *inSlice : BufferSlice{},
                    .lssVertexStride = 16u,
                    .lssRadiusOffset = 12u,
                    .lssChainedEndCaps = false,
                    .geometryOpaque = useLss,
                    .scratchBuffer = *blasScratchSlice,
                })), "Build Groom BLAS");

                const MemoryBarrierDesc blasToTlas{
                    .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                    .after = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureRead},
                };
                require(bool(gpu.commands->synchronize({.memory = {&blasToTlas, 1}})), "Sync BLAS->TLAS");

                auto instSlice = tlasInstBuf->slice();
                auto tlasScratchSlice = tlasScratchBuf->slice();
                require(bool(instSlice) && bool(tlasScratchSlice), "TLAS slices");
                require(bool(gpu.commands->buildRayTracingAccelerationStructure({
                    .destination = tlas.get(),
                    .mode = RayTracingAccelerationStructureBuildMode::Build,
                    .instanceBuffer = *instSlice,
                    .instanceCount = 1u,
                    .scratchBuffer = *tlasScratchSlice,
                })), "Build Groom TLAS");

                const MemoryBarrierDesc asToCs{
                    .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::AccelerationStructureRead | AccessBits::ShaderRead},
                };
                require(bool(gpu.commands->synchronize({.memory = {&asToCs, 1}})), "Sync AS->CS");

                ComputeDispatchBinding sceneBind{};
                sceneBind.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene);
                sceneBind.accelerationStructure = tlas.get();
                const std::array bindings{
                    sceneBind,
                    ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .buffer = rayBuf.get()},
                    ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, probeOutput), .buffer = outBuf.get()},
                    ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments), .buffer = segBuf.get()},
                    ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials), .buffer = matBuf.get()},
                };
                require(bool(probeProgram.dispatch({.commandBuffer = gpu.commands.get(), .bindings = bindings})), "Dispatch GroomRayHitProbe");
                require(bool(gpu.submitAndWait()), "Submit GroomRayHitProbe");

                outBuf->invalidate();
                const auto* mapped = static_cast<const Float4*>(outBuf->map());
                require(mapped != nullptr, "Map outBuf");
                std::vector<Float4> hits(mapped, mapped + size_t(rayCount) * 4u);
                outBuf->unmap();

                auto checkOrthonormal = [&](uint32_t idx, const char* label) {
                    const Float4& h2 = hits[idx * 4u + 2u];
                    const Float4& h3 = hits[idx * 4u + 3u];
                    const float nLen = std::sqrt(h2[0] * h2[0] + h2[1] * h2[1] + h2[2] * h2[2]);
                    const float tLen = std::sqrt(h3[0] * h3[0] + h3[1] * h3[1] + h3[2] * h3[2]);
                    const float bLen = h3[3];
                    const float nDotT = std::abs(h2[3]);
                    require(std::isfinite(nLen) && std::abs(nLen - 1.0f) < 1e-3f &&
                            std::isfinite(tLen) && std::abs(tLen - 1.0f) < 1e-3f &&
                            std::isfinite(bLen) && std::abs(bLen - 1.0f) < 1e-3f &&
                            std::isfinite(nDotT) && nDotT < 1e-3f,
                            std::string(modeName) + " " + label + " non-orthonormal frame: |N|=" +
                            std::to_string(nLen) + " |T|=" + std::to_string(tLen) +
                            " |B|=" + std::to_string(bLen) + " |N.T|=" + std::to_string(nDotT));
                };

                // 1. Adjacent segment joints (no seam drop, continuous u)
                const std::array<float, 3> jointU{0.10f, 0.30f, 0.60f};
                for (uint32_t j = 0; j < 3u; ++j) {
                    const Float4& h0 = hits[j * 4u + 0u];
                    require(h0[0] > 0.5f, std::string(modeName) + " dropped adjacent segment joint " + std::to_string(j));
                    require(std::abs(h0[2] - jointU[j]) < 0.025f,
                            std::string(modeName) + " joint " + std::to_string(j) + " u=" + std::to_string(h0[2]) +
                            " expected=" + std::to_string(jointU[j]));
                    checkOrthonormal(j, "adjacentJoint");
                }

                // 2. Unequal segment midpoints: root-to-tip u monotonicity & accuracy
                const std::array<float, 4> midU{0.05f, 0.20f, 0.45f, 0.80f};
                float prevU = -1.0f;
                for (uint32_t m = 0; m < 4u; ++m) {
                    const uint32_t idx = 3u + m;
                    const Float4& h0 = hits[idx * 4u + 0u];
                    require(h0[0] > 0.5f, std::string(modeName) + " missed segment midpoint " + std::to_string(m));
                    require(std::abs(h0[2] - midU[m]) < 0.015f && h0[2] > prevU,
                            std::string(modeName) + " midpoint " + std::to_string(m) + " u=" + std::to_string(h0[2]) +
                            " expected=" + std::to_string(midU[m]));
                    prevU = h0[2];
                    checkOrthonormal(idx, "rootToTipMidpoint");
                }

                // 3. Segment caps (root cap, tip cap, past-cap miss, head-on Z-axis cap)
                const float capExpectedT = 1.0f - std::sqrt(0.04f * 0.04f - 0.02f * 0.02f);
                require(hits[7u * 4u][0] > 0.5f && std::abs(hits[7u * 4u][1] - capExpectedT) < 2e-3f &&
                        hits[7u * 4u][2] < 0.01f,
                        std::string(modeName) + " root cap mismatch: found=" + std::to_string(hits[7u * 4u][0]) +
                        " t=" + std::to_string(hits[7u * 4u][1]) + " u=" + std::to_string(hits[7u * 4u][2]));
                checkOrthonormal(7u, "rootCap");
                require(hits[8u * 4u][0] > 0.5f && std::abs(hits[8u * 4u][1] - capExpectedT) < 2e-3f &&
                        hits[8u * 4u][2] > 0.99f,
                        std::string(modeName) + " tip cap mismatch: found=" + std::to_string(hits[8u * 4u][0]) +
                        " t=" + std::to_string(hits[8u * 4u][1]) + " u=" + std::to_string(hits[8u * 4u][2]));
                checkOrthonormal(8u, "tipCap");
                require(hits[9u * 4u][0] < 0.5f, std::string(modeName) + " false hit past tip cap");
                require(hits[10u * 4u][0] > 0.5f && std::abs(hits[10u * 4u][1] - 0.76f) < 2e-3f &&
                        hits[10u * 4u][2] > 0.99f,
                        std::string(modeName) + " head-on Z cap mismatch: found=" + std::to_string(hits[10u * 4u][0]) +
                        " t=" + std::to_string(hits[10u * 4u][1]) + " u=" + std::to_string(hits[10u * 4u][2]));
                checkOrthonormal(10u, "headOnZCap");

                // 4. Sub-pixel 50um radius strand (center hit, +0.5r hit, +3r miss)
                require(hits[11u * 4u][0] > 0.5f && std::abs(hits[11u * 4u][1] - (1.0f - 5e-5f)) < 5e-4f &&
                        std::abs(hits[11u * 4u][2] - 0.5f) < 0.01f,
                        std::string(modeName) + " missed sub-pixel 50um center ray");
                checkOrthonormal(11u, "subpixelCenter");
                require(hits[12u * 4u][0] > 0.5f && hits[12u * 4u + 2u][0] > 0.3f,
                        std::string(modeName) + " sub-pixel +0.5r grazing ray missed or had wrong +X normal: nx=" +
                        std::to_string(hits[12u * 4u + 2u][0]));
                checkOrthonormal(12u, "subpixelGrazing");
                require(hits[13u * 4u][0] < 0.5f, std::string(modeName) + " sub-pixel +3r ray falsely hit");

                // 5. Front-side, external rear-side, and internal back-face exit
                require(hits[14u * 4u][0] > 0.5f && std::abs(hits[14u * 4u][1] - 0.96f) < 2e-3f &&
                        hits[14u * 4u + 2u][2] > 0.99f && hits[14u * 4u][3] > 0.5f,
                        std::string(modeName) + " external front-side hit failed");
                checkOrthonormal(14u, "frontSide");
                require(hits[15u * 4u][0] > 0.5f && std::abs(hits[15u * 4u][1] - 0.96f) < 2e-3f &&
                        hits[15u * 4u + 2u][2] < -0.99f && hits[15u * 4u][3] > 0.5f,
                        std::string(modeName) + " external rear-side hit failed");
                checkOrthonormal(15u, "rearSide");

                const bool internalHit = hits[16u * 4u][0] > 0.5f;
                if (!useLss) {
                    require(internalHit && std::abs(hits[16u * 4u][1] - 0.04f) < 2e-3f &&
                            hits[16u * 4u + 2u][2] > 0.99f && hits[16u * 4u][3] < 0.5f,
                            "aabb internal back-face exit hit failed: found=" + std::to_string(hits[16u * 4u][0]) +
                            " t=" + std::to_string(hits[16u * 4u][1]) + " frontFace=" + std::to_string(hits[16u * 4u][3]));
                    checkOrthonormal(16u, "internalBackface");
                } else if (internalHit) {
                    require(std::abs(hits[16u * 4u][1] - 0.04f) < 2e-3f &&
                            hits[16u * 4u + 2u][2] > 0.99f && hits[16u * 4u][3] < 0.5f,
                            "lss internal back-face exit hit returned invalid t/frontFace");
                    checkOrthonormal(16u, "lssInternalBackface");
                }

                outJson = {
                    {"jointU", {hits[0][2], hits[4][2], hits[8][2]}},
                    {"midpointU", {hits[12][2], hits[16][2], hits[20][2], hits[24][2]}},
                    {"rootCapT", hits[7u * 4u][1]},
                    {"tipCapT", hits[8u * 4u][1]},
                    {"headOnZCapT", hits[10u * 4u][1]},
                    {"headOnZCapNdotT", hits[10u * 4u + 2u][3]},
                    {"subpixel50umHitT", hits[11u * 4u][1]},
                    {"subpixelGrazingNx", hits[12u * 4u + 2u][0]},
                    {"rearSideNz", hits[15u * 4u + 2u][2]},
                    {"internalBackfaceHit", internalHit},
                    {"internalBackfaceFrontFace", hits[16u * 4u][3]},
                };
            };

            nlohmann::json report;
            runMode(false, report["aabb"]);
            const bool hasLss = device->capabilities().rayTracingLinearSweptSpheres;
            report["lssSupported"] = hasLss;
            if (hasLss) {
                runMode(true, report["lss"]);
            }
            require(validationErrors == 0u, "Vulkan validation errors during Groom RT edge-case probe");
            std::filesystem::create_directories(context.outputDirectory);
            std::ofstream(context.outputDirectory / "GroomRtCurveHitEdgeCases.json") << report.dump(2);

            return RHITestResult::pass(
                std::string("Groom RT curve hit edge cases passed (adjacent joints, root/tip/head-on caps, 50um sub-pixel, rear & back-face, root-to-tip u; modes=aabb") +
                (hasLss ? "+lss)" : ")"));
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomRtCurveHitEdgeCasesTest);

class GroomVisibilityVsRtParityAndReflectionTest final : public RHITest
{
public:
    GroomVisibilityVsRtParityAndReflectionTest()
    {
        name = "groom_visibility_vs_rt_parity_and_reflection";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            std::string log;
            const auto workDir = std::filesystem::absolute(context.outputDirectory / "vis_vs_rt");
            std::filesystem::create_directories(workDir);

            auto writeQuadGltf = [&](const std::filesystem::path& gltfPath, const std::string& binName,
                                     float z, float halfExtent, float metallic, float roughness,
                                     std::array<double, 4> baseColor) {
                const auto binPath = gltfPath.parent_path() / binName;
                const std::array<float, 12> pos{
                    -halfExtent, -halfExtent, z,
                     halfExtent, -halfExtent, z,
                     halfExtent,  halfExtent, z,
                    -halfExtent,  halfExtent, z,
                };
                const std::array<float, 12> nrm{
                    0.0f, 0.0f, 1.0f,
                    0.0f, 0.0f, 1.0f,
                    0.0f, 0.0f, 1.0f,
                    0.0f, 0.0f, 1.0f,
                };
                const std::array<uint16_t, 6> idx{0, 1, 2, 0, 2, 3};
                std::ofstream bin(binPath, std::ios::binary);
                bin.write(reinterpret_cast<const char*>(pos.data()), sizeof(pos));
                bin.write(reinterpret_cast<const char*>(nrm.data()), sizeof(nrm));
                bin.write(reinterpret_cast<const char*>(idx.data()), sizeof(idx));
                nlohmann::json gltf{
                    {"asset", {{"version", "2.0"}}},
                    {"scene", 0},
                    {"scenes", {{{"nodes", {0}}}}},
                    {"nodes", {{{"mesh", 0}}}},
                    {"materials", {{{"name", "QuadMat"}, {"pbrMetallicRoughness", {
                        {"baseColorFactor", baseColor},
                        {"metallicFactor", metallic},
                        {"roughnessFactor", roughness}}}}}},
                    {"meshes", {{{"primitives", {{
                        {"attributes", {{"POSITION", 0}, {"NORMAL", 1}}},
                        {"indices", 2},
                        {"material", 0}}}}}}},
                    {"buffers", {{{"uri", binName}, {"byteLength", 108}}}},
                    {"bufferViews", {
                        {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}, {"target", 34962}},
                        {{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 48}, {"target", 34962}},
                        {{"buffer", 0}, {"byteOffset", 96}, {"byteLength", 12}, {"target", 34963}}}},
                    {"accessors", {
                        {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"},
                         {"min", {-halfExtent, -halfExtent, z}}, {"max", {halfExtent, halfExtent, z}}},
                        {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                        {{"bufferView", 2}, {"componentType", 5123}, {"count", 6}, {"type", "SCALAR"}}}},
                };
                std::ofstream(gltfPath) << gltf.dump(2);
            };

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                "Initialize RT preview for visibility-vs-RT test");
            preview.setRawReadbackEnabled(true);
            const bool hasLss = preview.device() != nullptr &&
                preview.device()->capabilities().rayTracingLinearSweptSpheres;

            constexpr uint32_t kW = 160u, kH = 120u;
            const nlohmann::json sharedCam = {
                {"eye", {0.0f, 0.0f, 1.55f}},
                {"center", {0.0f, 0.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 40.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 50.0f},
            };

            // ------------------------------------------------------------------
            // Part A: Primary-view composite parity (Screen-visibility vs RT curves)
            // ------------------------------------------------------------------
            const auto primaryStrandsPath = workDir / "PrimaryCurtain.strands.json";
            {
                scene::StrandAsset curtain;
                curtain.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
                curtain.materials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
                constexpr uint32_t kStrands = 24u;
                for (uint32_t s = 0; s < kStrands; ++s) {
                    const float x = -0.32f + 0.64f * float(s) / float(kStrands - 1u);
                    scene::NativeStrand st;
                    st.id = 100u + s;
                    st.material = 0u;
                    st.opacity = 1.0f;
                    st.normal = {0.0f, 0.0f, 1.0f};
                    for (uint32_t p = 0; p < 5u; ++p) {
                        const float u = float(p) / 4.0f;
                        const std::array<float, 3> pos{x, 0.30f - 0.60f * u, 0.0f};
                        st.points.push_back({pos, pos, 0.0085f});
                    }
                    curtain.segmentCount += 4u;
                    curtain.strands.push_back(std::move(st));
                }
                require(scene::saveStrandAsset(primaryStrandsPath, curtain, log), log);
            }
            // Place the dummy scene quad behind the camera with zero-reflectance black metal so
            // SceneAccelerationStructurePass has a non-empty scene TLAS to merge the Groom BLAS
            // against without reflecting dielectric specular onto background primary rays.
            const auto backdropGltf = workDir / "BlackBackdrop.gltf";
            writeQuadGltf(backdropGltf, "BlackBackdrop.bin", 8.0f, 0.25f, 1.0f, 1.0f, {0.0, 0.0, 0.0, 1.0});

            scene::LightingSettings primaryLighting{};
            scene::PunctualLight primaryLight{};
            primaryLight.name = "PrimaryKey";
            primaryLight.properties.type = "point";
            primaryLight.position = {0.0f, 0.15f, 1.85f};
            primaryLight.properties.color = {1.0f, 1.0f, 1.0f};
            primaryLight.properties.intensity = 30.0;
            primaryLight.properties.range = 25.0;
            primaryLight.enabled = true;
            primaryLighting.lights = {primaryLight};

            // A1: Screen-visibility-only render
            RenderSampleLoadResult visSample;
            require(loadBuiltInRenderSample("native-strands", visSample, log), log);
            auto& vp = visSample.graph.findNode("Strands")->properties;
            auto& fp = visSample.graph.findNode("Fiber")->properties;
            vp["path"] = primaryStrandsPath.string();
            vp["capacity"] = 8;
            vp["camera"] = sharedCam;
            vp["useSceneLights"] = true;
            fp["bcsdfMode"] = "chiang";
            fp["useSceneLights"] = true;
            fp["shadows"] = false;
            fp["lightIntensity"] = 0.0;
            fp["rimIntensity"] = 0.0;
            fp["ambientIntensity"] = 0.0;
            fp["multiScatter"] = 0.0;
            fp["rootAO"] = 0.0;
            fp["strandVariation"] = 0.0;
            fp["background"] = {0.0, 0.0, 0.0};
            visSample.graph.markDirty();

            preview.bindRuntimeScene(nullptr);
            preview.setEnvironment({.enabled = false});
            preview.setLighting(primaryLighting);
            require(bool(preview.render(visSample.graph, kW, kH, "Fiber.color")), preview.lastLog());
            require(preview.readbackBytes().size() == size_t(kW) * kH * 16u, "Visibility HDR readback size");
            std::vector<float> visHdr(size_t(kW) * kH * 4u);
            std::memcpy(visHdr.data(), preview.readbackBytes().data(), preview.readbackBytes().size());

            // A2: RT-curve-intersection render on the exact same groom, lighting, and camera
            scene::SceneDocument primaryDoc;
            require(primaryDoc.load(backdropGltf), primaryDoc.lastLoadResult().error);
            scene::GroomInstance primaryGroom;
            primaryGroom.id = 1u;
            primaryGroom.name = "PrimaryCurtain";
            primaryGroom.assetPath = primaryStrandsPath;
            primaryGroom.visible = true;
            require(primaryDoc.setGroomInstance(primaryGroom), "Mount primary groom");
            preview.bindRuntimeScene(&primaryDoc);
            preview.setEnvironment({.enabled = false});
            preview.setLighting(primaryLighting);

            auto renderPt = [&](const char* curveMode, const nlohmann::json& cam, int maxDepth) {
                RenderGraph graph;
                auto* asNode = graph.addNode("SceneAccelerationStructurePass", "SceneAS",
                    {{"groomCurveMode", curveMode}, {"AsyncComputePreferred", false}, {"camera", cam}}, -200.0f, 0.0f);
                auto* ptNode = graph.addNode("ScenePathTracePass", "PathTrace",
                    {{"bsdf", "openpbr"}, {"samples", 16}, {"maxDepth", maxDepth},
                     {"accumulate", false}, {"cacheMode", "off"}, {"outputLinear", true}, {"camera", cam}}, 0.0f, 0.0f);
                require(asNode != nullptr && ptNode != nullptr, "Construct PT graph");
                require(graph.addEdge("SceneAS.accelerationStructure", "PathTrace.accelerationStructure") != nullptr,
                    "Wire SceneAS -> PathTrace");
                require(graph.markOutput("PathTrace.color"), "Mark PathTrace.color output");
                graph.markDirty();
                require(bool(preview.render(graph, kW, kH, "PathTrace.color", false)), preview.lastLog());
                require(bool(preview.render(graph, kW, kH, "PathTrace.color", true)), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kW) * kH * 16u, "PT HDR readback size");
                std::vector<float> out(size_t(kW) * kH * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) { require(std::isfinite(v), "Non-finite PT pixel"); }
                return out;
            };

            const auto rtPrimaryAabb = renderPt("aabb", sharedCam, 1);
            std::vector<float> rtPrimaryLss;
            if (hasLss) { rtPrimaryLss = renderPt("lss", sharedCam, 1); }
            const auto& rtPrimary = hasLss ? rtPrimaryLss : rtPrimaryAabb;

            // Compare primary-view silhouette overlap and tone-mapped composite color within declared tolerance.
            auto reinhard = [](float v) { const float c = std::max(v, 0.0f); return c / (1.0f + c); };
            uint32_t visCov = 0u, rtCov = 0u, bothCov = 0u, unionCov = 0u;
            double visLumSum = 0.0, rtLumSum = 0.0, tmAbsSum = 0.0, fullTmAbsSum = 0.0;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                const float vr = visHdr[i * 4 + 0], vg = visHdr[i * 4 + 1], vb = visHdr[i * 4 + 2];
                const float rr = rtPrimary[i * 4 + 0], rg = rtPrimary[i * 4 + 1], rb = rtPrimary[i * 4 + 2];
                const double vLum = 0.2126 * vr + 0.7152 * vg + 0.0722 * vb;
                const double rLum = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
                const bool vOn = vLum > 1e-4;
                const bool rOn = rLum > 1e-4;
                if (vOn) { ++visCov; visLumSum += vLum; }
                if (rOn) { ++rtCov; rtLumSum += rLum; }
                if (vOn && rOn) {
                    ++bothCov;
                    tmAbsSum += (std::abs(reinhard(vr) - reinhard(rr)) +
                                 std::abs(reinhard(vg) - reinhard(rg)) +
                                 std::abs(reinhard(vb) - reinhard(rb))) / 3.0;
                }
                if (vOn || rOn) { ++unionCov; }
                fullTmAbsSum += (std::abs(reinhard(vr) - reinhard(rr)) +
                                 std::abs(reinhard(vg) - reinhard(rg)) +
                                 std::abs(reinhard(vb) - reinhard(rb))) / 3.0;
            }
            const double coverageIoU = unionCov > 0u ? double(bothCov) / double(unionCov) : 0.0;
            const double visMeanLum = visCov > 0u ? visLumSum / double(visCov) : 0.0;
            const double rtMeanLum = rtCov > 0u ? rtLumSum / double(rtCov) : 0.0;
            const double lumRatio = visMeanLum > 1e-6 ? rtMeanLum / visMeanLum : 0.0;
            const double overlapTmMae = bothCov > 0u ? tmAbsSum / double(bothCov) : 1.0;
            const double fullTmMae = fullTmAbsSum / double(size_t(kW) * kH);

            require(visCov > 500u && rtCov > 500u && coverageIoU > 0.75,
                "Primary visibility vs RT silhouette overlap too low (IoU=" + std::to_string(coverageIoU) +
                ", visCov=" + std::to_string(visCov) + ", rtCov=" + std::to_string(rtCov) +
                ", bothCov=" + std::to_string(bothCov) + ", unionCov=" + std::to_string(unionCov) + ")");
            require(overlapTmMae < 0.12 && fullTmMae < 0.05 && lumRatio > 0.65 && lumRatio < 1.55,
                "Primary visibility vs RT composite color diverged (overlapTmMae=" + std::to_string(overlapTmMae) +
                ", fullTmMae=" + std::to_string(fullTmMae) + ", lumRatio=" + std::to_string(lumRatio) +
                ", visMeanLum=" + std::to_string(visMeanLum) + ", rtMeanLum=" + std::to_string(rtMeanLum) + ")");

            // ------------------------------------------------------------------
            // Part B: Reflection / secondary-hit scene (groom strictly BEHIND camera)
            // ------------------------------------------------------------------
            const auto mirrorGltf = workDir / "PlanarMirror.gltf";
            writeQuadGltf(mirrorGltf, "PlanarMirror.bin", 0.0f, 1.5f, 1.0f, 0.01f, {0.96, 0.96, 0.96, 1.0});

            const auto behindStrandsPath = workDir / "BehindCameraGroom.strands.json";
            {
                scene::StrandAsset behind;
                behind.materialRoot = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset";
                behind.materials = {"asset://Materials/HairLibrary/GoldenBlondeHair.material"};
                constexpr uint32_t kStrands = 28u;
                for (uint32_t s = 0; s < kStrands; ++s) {
                    const float x = -0.45f + 0.90f * float(s) / float(kStrands - 1u);
                    scene::NativeStrand st;
                    st.id = 500u + s;
                    st.material = 0u;
                    st.opacity = 1.0f;
                    st.normal = {0.0f, 0.0f, -1.0f};
                    for (uint32_t p = 0; p < 5u; ++p) {
                        const float u = float(p) / 4.0f;
                        const std::array<float, 3> pos{x, 0.45f - 0.90f * u, 2.60f};
                        st.points.push_back({pos, pos, 0.016f});
                    }
                    behind.segmentCount += 4u;
                    behind.strands.push_back(std::move(st));
                }
                require(scene::saveStrandAsset(behindStrandsPath, behind, log), log);
            }

            scene::SceneDocument mirrorDoc;
            require(mirrorDoc.load(mirrorGltf), mirrorDoc.lastLoadResult().error);
            scene::GroomInstance behindGroom;
            behindGroom.id = 2u;
            behindGroom.name = "OffCameraGroom";
            behindGroom.assetPath = behindStrandsPath;
            behindGroom.visible = true;
            require(mirrorDoc.setGroomInstance(behindGroom), "Mount off-camera groom");

            scene::LightingSettings mirrorLighting{};
            scene::PunctualLight reflLight{};
            reflLight.name = "GroomBackLight";
            reflLight.properties.type = "point";
            // Place the light off-axis so its direct specular glint on the planar mirror
            // misses the central reflected-groom ROI while strongly illuminating the off-camera groom.
            reflLight.position = {1.80f, 1.20f, 2.20f};
            reflLight.properties.color = {1.0f, 1.0f, 1.0f};
            reflLight.properties.intensity = 120.0;
            reflLight.properties.range = 25.0;
            reflLight.enabled = true;
            mirrorLighting.lights = {reflLight};

            const nlohmann::json mirrorCam = {
                {"eye", {0.0f, 0.0f, 1.80f}},
                {"center", {0.0f, 0.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
                {"fovDegrees", 42.0f},
                {"projection", "perspective"},
                {"znear", 0.05f},
                {"zfar", 50.0f},
            };
            preview.bindRuntimeScene(&mirrorDoc);
            preview.setEnvironment({.enabled = false});
            preview.setLighting(mirrorLighting);

            const auto mirrorOff = renderPt("off", mirrorCam, 4);
            const auto mirrorAabb = renderPt("aabb", mirrorCam, 4);
            std::vector<float> mirrorLss;
            if (hasLss) { mirrorLss = renderPt("lss", mirrorCam, 4); }

            // Measure reflected groom contribution relative to the groomCurveMode="off" mirror baseline
            // inside the central mirror region where the off-camera groom reflects.
            auto measureReflectedDelta = [&](const std::vector<float>& img, const std::vector<float>& base,
                                             double& outMaxDelta, uint32_t& outDeltaPx) {
                double lumSum = 0.0;
                outMaxDelta = 0.0;
                outDeltaPx = 0u;
                for (uint32_t y = kH / 6u; y < (kH * 5u) / 6u; ++y) {
                    for (uint32_t x = kW / 6u; x < (kW * 5u) / 6u; ++x) {
                        const size_t i = size_t(y) * kW + x;
                        const double dr = std::max(0.0, double(img[i * 4 + 0]) - double(base[i * 4 + 0]));
                        const double dg = std::max(0.0, double(img[i * 4 + 1]) - double(base[i * 4 + 1]));
                        const double db = std::max(0.0, double(img[i * 4 + 2]) - double(base[i * 4 + 2]));
                        const double dLum = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
                        outMaxDelta = std::max(outMaxDelta, std::max({dr, dg, db}));
                        lumSum += dLum;
                        if (dLum > 2e-3) { ++outDeltaPx; }
                    }
                }
                const double roiCount = double((kW * 4u / 6u) * (kH * 4u / 6u));
                return lumSum / std::max(roiCount, 1.0);
            };
            double offCenterMax = 0.0, aabbMax = 0.0, lssMax = 0.0;
            uint32_t offCenterLit = 0u, aabbLit = 0u, lssLit = 0u;
            double offMeanLum = 0.0;
            for (uint32_t y = kH / 4u; y < (kH * 3u) / 4u; ++y) {
                for (uint32_t x = kW / 4u; x < (kW * 3u) / 4u; ++x) {
                    const size_t i = size_t(y) * kW + x;
                    const double r = mirrorOff[i * 4 + 0], g = mirrorOff[i * 4 + 1], b = mirrorOff[i * 4 + 2];
                    const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    offCenterMax = std::max(offCenterMax, std::max({r, g, b}));
                    offMeanLum += lum;
                    if (lum > 5e-3) { ++offCenterLit; }
                }
            }
            offMeanLum /= double((kW / 2u) * (kH / 2u));
            const double aabbMeanLum = measureReflectedDelta(mirrorAabb, mirrorOff, aabbMax, aabbLit);
            double lssMeanLum = 0.0;
            if (hasLss) { lssMeanLum = measureReflectedDelta(mirrorLss, mirrorOff, lssMax, lssLit); }

            require(offCenterMax < 5e-3 && offCenterLit == 0u,
                "Disabled RT groom mode showed unexpected central mirror reflection (offCenterMax=" +
                std::to_string(offCenterMax) + ", offCenterLit=" + std::to_string(offCenterLit) + ")");
            require(aabbLit > 150u && aabbMeanLum > 0.002 && aabbMax > 0.03,
                "AABB RT mode produced insufficient indirect groom reflection (lit=" +
                std::to_string(aabbLit) + ", meanLum=" + std::to_string(aabbMeanLum) + ", max=" + std::to_string(aabbMax) + ")");
            if (hasLss) {
                require(lssLit > 150u && lssMeanLum > 0.002 && lssMax > 0.03,
                    "LSS RT mode produced insufficient indirect groom reflection (lit=" +
                    std::to_string(lssLit) + ", meanLum=" + std::to_string(lssMeanLum) + ", max=" + std::to_string(lssMax) + ")");
            }

            nlohmann::json report{
                {"primaryParity", {
                    {"visibilityCoveredPx", visCov},
                    {"rtCoveredPx", rtCov},
                    {"coverageIoU", coverageIoU},
                    {"visibilityMeanLum", visMeanLum},
                    {"rtMeanLum", rtMeanLum},
                    {"lumRatio", lumRatio},
                    {"overlapTonemappedMae", overlapTmMae},
                    {"fullFrameTonemappedMae", fullTmMae},
                }},
                {"reflectionIndirect", {
                    {"offCenterMeanLum", offMeanLum}, {"offCenterMaxChannel", offCenterMax}, {"offCenterLitPixels", offCenterLit},
                    {"aabbDeltaMeanLum", aabbMeanLum}, {"aabbDeltaMaxChannel", aabbMax}, {"aabbDeltaLitPixels", aabbLit},
                    {"lssSupported", hasLss},
                    {"lssDeltaMeanLum", lssMeanLum}, {"lssDeltaMaxChannel", lssMax}, {"lssDeltaLitPixels", lssLit},
                }},
            };
            std::ofstream(context.outputDirectory / "GroomVisibilityVsRtMetrics.json") << report.dump(2);

            return RHITestResult::pass(
                "Primary Vis-vs-RT IoU=" + std::to_string(coverageIoU) +
                " overlapTmMAE=" + std::to_string(overlapTmMae) +
                " lumRatio=" + std::to_string(lumRatio) +
                "; Mirror reflection offCenterMax=" + std::to_string(offCenterMax) +
                " aabbDeltaLit=" + std::to_string(aabbLit) +
                (hasLss ? (" lssDeltaLit=" + std::to_string(lssLit)) : ""));
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomVisibilityVsRtParityAndReflectionTest);

class GroomShadowAnalyticVsDomCompareTest final : public RHITest
{
public:
    GroomShadowAnalyticVsDomCompareTest()
    {
        name = "groom_shadow_analytic_vs_dom_compare";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            std::string log;
            std::filesystem::create_directories(context.outputDirectory);

            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto& vp = sample.graph.findNode("Strands")->properties;
            auto& fp = sample.graph.findNode("Fiber")->properties;
            vp["path"] = PROJECT_SOURCE_DIR "/Asset/Strands/NativeGroom.strands.json";
            vp["capacity"] = 8;
            vp["lightDirection"] = {0.45, 0.60, 0.65};
            fp["lightDirection"] = {0.45, 0.60, 0.65};
            fp["lightIntensity"] = 4.0;
            fp["rimIntensity"] = 0.0;
            fp["ambientIntensity"] = 0.05;
            fp["multiScatter"] = 0.0;
            fp["shadowDensity"] = 1.75;
            fp["bcsdfMode"] = "adaptive";
            fp["shadows"] = true;
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                "Initialize strand shadow comparison renderer");
            constexpr uint32_t kW = 384u, kH = 384u;

            auto setRuntime = [&](const char* node, const char* key, nlohmann::json value) {
                require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(value)),
                    std::string("Set runtime ") + node + "." + key);
            };
            auto capturePair = [&](bool shadows, const char* mode,
                                   std::vector<float>& outHdr, std::vector<uint32_t>& outSrgb) {
                setRuntime("Fiber", "shadows", shadows);
                setRuntime("Fiber", "shadowMode", mode);
                preview.setRawReadbackEnabled(true);
                require(bool(preview.render(sample.graph, kW, kH, "Fiber.color")), preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kW) * kH * 16u, "HDR readback size");
                outHdr.resize(size_t(kW) * kH * 4u);
                std::memcpy(outHdr.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                preview.setRawReadbackEnabled(false);
                require(bool(preview.render(sample.graph, kW, kH, "FinalBlit.color")), preview.lastLog());
                outSrgb = preview.pixels();
                require(outSrgb.size() == size_t(kW) * kH, "FinalBlit pixel count");
            };

            std::vector<float> unshadowedHdr, analyticHdr, domHdr, autoHdr;
            std::vector<uint32_t> unshadowedSrgb, analyticSrgb, domSrgb, autoSrgb;
            capturePair(false, "analytic", unshadowedHdr, unshadowedSrgb);
            capturePair(true, "analytic", analyticHdr, analyticSrgb);
            capturePair(true, "deepOpacityMap", domHdr, domSrgb);
            capturePair(true, "auto", autoHdr, autoSrgb);

            // Verify auto selects deepOpacityMap on the 576-segment (>64) NativeGroom.
            double autoVsDomMaxDiff = 0.0;
            for (size_t i = 0; i < domHdr.size(); ++i) {
                autoVsDomMaxDiff = std::max(autoVsDomMaxDiff, std::abs(double(autoHdr[i]) - double(domHdr[i])));
            }
            require(autoVsDomMaxDiff < 1e-6,
                "Expected shadowMode='auto' to match 'deepOpacityMap' on 576-segment groom (maxDiff=" +
                std::to_string(autoVsDomMaxDiff) + ")");

            const auto* aB = reinterpret_cast<const uint8_t*>(analyticSrgb.data());
            const auto* dB = reinterpret_cast<const uint8_t*>(domSrgb.data());
            std::vector<uint8_t> diffRgba(size_t(kW) * kH * 4u, 255u);
            uint32_t coveredPx = 0u;
            double unshadLum = 0.0, analyticLum = 0.0, domLum = 0.0;
            double hdrAbsSum = 0.0, hdrSqSum = 0.0, srgbAbsSum = 0.0, srgbSqSum = 0.0;
            for (size_t px = 0; px < size_t(kW) * kH; ++px) {
                const size_t o = px * 4u;
                for (int c = 0; c < 3; ++c) {
                    const double sd = std::abs(double(dB[o + c]) - double(aB[o + c])) / 255.0;
                    diffRgba[o + c] = uint8_t(std::clamp(std::round(sd * 4.0 * 255.0), 0.0, 255.0));
                }
                if (unshadowedHdr[o + 3] > 0.1f) {
                    ++coveredPx;
                    unshadLum += 0.2126 * unshadowedHdr[o + 0] + 0.7152 * unshadowedHdr[o + 1] + 0.0722 * unshadowedHdr[o + 2];
                    analyticLum += 0.2126 * analyticHdr[o + 0] + 0.7152 * analyticHdr[o + 1] + 0.0722 * analyticHdr[o + 2];
                    domLum += 0.2126 * domHdr[o + 0] + 0.7152 * domHdr[o + 1] + 0.0722 * domHdr[o + 2];
                    for (int c = 0; c < 3; ++c) {
                        const double hd = double(domHdr[o + c]) - double(analyticHdr[o + c]);
                        const double sd = (double(dB[o + c]) - double(aB[o + c])) / 255.0;
                        hdrAbsSum += std::abs(hd);
                        hdrSqSum += hd * hd;
                        srgbAbsSum += std::abs(sd);
                        srgbSqSum += sd * sd;
                    }
                }
            }
            require(coveredPx > 1000u, "Insufficient covered groom pixels");
            const double invCov = 1.0 / double(coveredPx);
            const double invCov3 = 1.0 / (double(coveredPx) * 3.0);
            const double meanUnshad = unshadLum * invCov;
            const double meanAnalytic = analyticLum * invCov;
            const double meanDom = domLum * invCov;
            const double attenAnalytic = meanUnshad > 1e-6 ? 1.0 - meanAnalytic / meanUnshad : 0.0;
            const double attenDom = meanUnshad > 1e-6 ? 1.0 - meanDom / meanUnshad : 0.0;
            const double hdrMae = hdrAbsSum * invCov3;
            const double hdrRmse = std::sqrt(hdrSqSum * invCov3);
            const double srgbMae = srgbAbsSum * invCov3;
            const double srgbRmse = std::sqrt(srgbSqSum * invCov3);

            require(saveRgba8Png(context.outputDirectory / "GroomShadow_Unshadowed.png",
                reinterpret_cast<const uint8_t*>(unshadowedSrgb.data()), kW, kH, log), log);
            require(saveRgba8Png(context.outputDirectory / "GroomShadow_Analytic.png", aB, kW, kH, log), log);
            require(saveRgba8Png(context.outputDirectory / "GroomShadow_DOM.png", dB, kW, kH, log), log);
            require(saveRgba8Png(context.outputDirectory / "GroomShadow_AnalyticVsDom_Diff4x.png",
                diffRgba.data(), kW, kH, log), log);

            nlohmann::json report{
                {"groom", "Asset/Strands/NativeGroom.strands.json"},
                {"width", kW}, {"height", kH}, {"coveredPixels", coveredPx},
                {"meanLumUnshadowed", meanUnshad},
                {"meanLumAnalytic", meanAnalytic},
                {"meanLumDom", meanDom},
                {"attenuationAnalytic", attenAnalytic},
                {"attenuationDom", attenDom},
                {"coveredHdrMae", hdrMae},
                {"coveredHdrRmse", hdrRmse},
                {"coveredSrgbMae", srgbMae},
                {"coveredSrgbRmse", srgbRmse},
                {"autoVsDomMaxDiff", autoVsDomMaxDiff},
                {"adoptedDefaultPolicy", "auto (deepOpacityMap for >64 segments, analytic for <=64 segments)"},
            };
            std::ofstream(context.outputDirectory / "GroomShadowAnalyticVsDom.json") << report.dump(2);

            require(attenAnalytic > 0.05 && attenDom > 0.05,
                "Expected measurable self-shadow attenuation for both modes (analytic=" +
                std::to_string(attenAnalytic) + ", dom=" + std::to_string(attenDom) + ")");
            require(srgbMae < 0.12 && srgbRmse < 0.18,
                "Analytic vs DOM self-shadow diverged excessively (srgbMae=" +
                std::to_string(srgbMae) + ", srgbRmse=" + std::to_string(srgbRmse) + ")");

            return RHITestResult::pass(
                "Shadow Analytic vs DOM (576 segs): attenAnalytic=" + std::to_string(attenAnalytic) +
                " attenDom=" + std::to_string(attenDom) + " coveredSrgbMAE=" + std::to_string(srgbMae) +
                " coveredSrgbRMSE=" + std::to_string(srgbRmse) + " auto==DOM");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomShadowAnalyticVsDomCompareTest);

class GroomTemporalMotionIdentityReprojectionTest final : public RHITest
{
public:
    GroomTemporalMotionIdentityReprojectionTest()
    {
        name = "groom_temporal_motion_identity_reprojection";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto require = [](bool cond, const std::string& msg) {
                if (!cond) { throw std::runtime_error(msg); }
            };
            std::string log;
            std::filesystem::create_directories(context.outputDirectory);

            // Build a crossing-strand motion scene:
            //  - Material 0 (GoldenBlondeHair): horizontal static-Y background strands at z = -0.04
            //  - Material 1 (JetBlackHair): vertical foreground strands at z = +0.04 that swing
            //    horizontally across the golden strands and bright backdrop as phase advances,
            //    producing continuous motion plus per-frame strand occlusion/disocclusion transitions.
            const auto strandPath = std::filesystem::absolute(context.outputDirectory / "MotionIdentityCrossing.strands.json");
            nlohmann::json strandAsset{
                {"version", 1},
                {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                {"materials", {
                    "asset://Materials/HairLibrary/GoldenBlondeHair.material",
                    "asset://Materials/HairLibrary/JetBlackHair.material"}},
                {"strands", nlohmann::json::array()},
            };
            uint32_t nextId = 100u;
            for (int row = 0; row < 10; ++row) {
                const float y = -0.36f + (0.72f * float(row)) / 9.0f;
                strandAsset["strands"].push_back({
                    {"id", nextId++},
                    {"material", 0},
                    {"opacity", 0.95},
                    {"points", {
                        {{"position", {-0.55f, y, -0.04f}}, {"radius", 0.022f}},
                        {{"position", { 0.55f, y, -0.04f}}, {"radius", 0.022f}},
                    }},
                });
            }
            for (int col = 0; col < 10; ++col) {
                const float x = -0.36f + (0.72f * float(col)) / 9.0f;
                strandAsset["strands"].push_back({
                    {"id", 5000u + uint32_t(col)},
                    {"material", 1},
                    {"opacity", 0.95},
                    {"points", {
                        {{"position", {x, -0.42f, 0.04f}}, {"radius", 0.020f}},
                        {{"position", {x,  0.42f, 0.04f}}, {"radius", 0.020f}},
                    }},
                });
            }
            std::ofstream(strandPath) << strandAsset.dump(2);

            constexpr uint32_t kW = 192u, kH = 128u;
            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                "Initialize motion+identity temporal renderer");
            preview.setRawReadbackEnabled(true);

            auto buildGraph = [&](bool wireIdentity) {
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("native-strands", sample, log), log);
                auto* strands = sample.graph.findNode("Strands");
                auto* fiber = sample.graph.findNode("Fiber");
                require(strands != nullptr && fiber != nullptr, "Missing Strands/Fiber");
                strands->properties["path"] = strandPath.string();
                strands->properties["capacity"] = 8;
                strands->properties["temporalJitter"] = true;
                strands->properties["amplitude"] = 0.35;
                strands->properties["phase"] = 0.0;
                strands->properties["camera"] = {
                    {"eye", {0.0, 0.0, 1.85}},
                    {"center", {0.0, 0.0, 0.0}},
                    {"up", {0.0, 1.0, 0.0}},
                    {"fovDegrees", 45.0},
                    {"znear", 0.05},
                    {"zfar", 100.0},
                };
                fiber->properties["shadows"] = false;
                fiber->properties["lightDirection"] = {0.25, 0.45, 1.0};
                fiber->properties["lightIntensity"] = 4.5;
                fiber->properties["ambientIntensity"] = 0.30;
                fiber->properties["background"] = {0.75, 0.78, 0.85};
                fiber->properties["exportTemporalLayers"] = true;
                fiber->properties["coreOpacityThreshold"] = 0.50;
                fiber->properties["coreTransitionBand"] = 0.08;

                auto* resolve = sample.graph.addNode("StrandTemporalResolvePass", "Resolve",
                    {{"temporalAA", true}, {"blendAlpha", 0.12}, {"varianceGamma", 1.25}, {"motionWeight", 0.35}},
                    520.0f, 0.0f);
                require(resolve != nullptr, "Add Resolve");
                require(sample.graph.addEdge("Fiber.baseColor", "Resolve.baseColor") != nullptr, "baseColor");
                require(sample.graph.addEdge("Fiber.fringeColor", "Resolve.fringeColor") != nullptr, "fringeColor");
                require(sample.graph.addEdge("Fiber.depth", "Resolve.depth") != nullptr, "depth");
                require(sample.graph.addEdge("Fiber.motionVectors", "Resolve.motionVectors") != nullptr, "motionVectors");
                require(sample.graph.addEdge("Fiber.motion", "Resolve.strandMotion") != nullptr, "strandMotion");
                if (wireIdentity) {
                    require(sample.graph.addEdge("Fiber.identity", "Resolve.strandIdentity") != nullptr, "strandIdentity");
                }
                sample.graph.markDirty();
                return sample;
            };

            auto captureRgba32f = [&](RenderGraph& g, const char* output) {
                require(bool(preview.render(g, kW, kH, output)), preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kW) * kH * 16u, std::string("RGBA32F size ") + output);
                std::vector<float> out(size_t(kW) * kH * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                for (float v : out) { require(std::isfinite(v), std::string("Non-finite output ") + output); }
                return out;
            };
            auto captureRgba32u = [&](RenderGraph& g, const char* output) {
                require(bool(preview.render(g, kW, kH, output)), preview.lastLog());
                require(preview.readbackBytes().size() == size_t(kW) * kH * 16u, std::string("RGBA32U size ") + output);
                std::vector<uint32_t> out(size_t(kW) * kH * 4u);
                std::memcpy(out.data(), preview.readbackBytes().data(), preview.readbackBytes().size());
                return out;
            };

            constexpr int kSteps = 8;
            constexpr double kPhaseStep = 0.12;
            auto runSequence = [&](bool wireIdentity, int resetBase, std::vector<float>& outResolved) {
                auto sample = buildGraph(wireIdentity);
                auto setRt = [&](const char* node, const char* key, nlohmann::json val) {
                    require(sample.graph.setNodeRuntimeProperty(sample.graph.findNode(node)->id, key, std::move(val)),
                        std::string("Set runtime ") + node + "." + key);
                };
                setRt("Resolve", "resetSerial", resetBase);
                for (int step = 0; step < kSteps; ++step) {
                    setRt("Strands", "phase", double(step) * kPhaseStep);
                    outResolved = captureRgba32f(sample.graph, "Resolve.color");
                }
            };

            std::vector<float> resolvedNoId, resolvedWithId;
            runSequence(false, 100, resolvedNoId);
            runSequence(true, 200, resolvedWithId);

            // Clean unjittered 2-frame capture for exact Fiber.motion + Fiber.identity reprojection
            // measurement and instantaneous ground truth at final step (kSteps - 1).
            // Keep the rendered output name constant across consecutive prime->probe frames so
            // RenderGraphPreviewRenderer preserves StrandVisibilityPass history_ instead of recompiling.
            const double prevPhase = double(kSteps - 2) * kPhaseStep;
            const double currPhase = double(kSteps - 1) * kPhaseStep;
            auto probeSample = buildGraph(true);
            auto setProbeRt = [&](const char* node, const char* key, nlohmann::json val) {
                require(probeSample.graph.setNodeRuntimeProperty(probeSample.graph.findNode(node)->id, key, std::move(val)),
                    std::string("Set probe runtime ") + node + "." + key);
            };
            setProbeRt("Strands", "temporalJitter", false);
            setProbeRt("Strands", "phase", prevPhase);
            (void)captureRgba32f(probeSample.graph, "Fiber.motion"); // prime history_ at prevPhase
            setProbeRt("Strands", "phase", currPhase);
            const auto currMotion = captureRgba32f(probeSample.graph, "Fiber.motion");

            setProbeRt("Strands", "phase", prevPhase);
            const auto prevId = captureRgba32u(probeSample.graph, "Fiber.identity");
            setProbeRt("Strands", "phase", currPhase);
            const auto currId = captureRgba32u(probeSample.graph, "Fiber.identity");
            const auto truth = captureRgba32f(probeSample.graph, "Fiber.color");

            // Measure:
            // 1. Strand-ID reprojection match rate using Fiber.motion pixel delta + Fiber.identity.
            // 2. Occlusion/disocclusion error on pixels where front strandId changed between frames.
            uint32_t movingFgPx = 0u, matchedFgPx = 0u, transitionPx = 0u;
            double reprojUErrorSum = 0.0;
            double noIdAllSq = 0.0, withIdAllSq = 0.0;
            double noIdTransAbs = 0.0, withIdTransAbs = 0.0;
            for (uint32_t y = 4; y < kH - 4; ++y) {
                for (uint32_t x = 4; x < kW - 4; ++x) {
                    const size_t i = size_t(y) * kW + x;
                    const uint32_t cid = currId[i * 4u + 0u];
                    const uint32_t pidSamePx = prevId[i * 4u + 0u];
                    const float dx = currMotion[i * 4u + 0u];
                    const float dy = currMotion[i * 4u + 1u];
                    const float currU = currMotion[i * 4u + 2u];

                    for (int c = 0; c < 3; ++c) {
                        const double dNo = double(resolvedNoId[i * 4u + c]) - double(truth[i * 4u + c]);
                        const double dId = double(resolvedWithId[i * 4u + c]) - double(truth[i * 4u + c]);
                        noIdAllSq += dNo * dNo;
                        withIdAllSq += dId * dId;
                    }

                    if (cid >= 5000u && cid < 5010u && (std::abs(dx) + std::abs(dy)) > 0.25f) {
                        ++movingFgPx;
                        const int pxPrev = std::clamp(int(std::floor(float(x) + 0.5f + dx)), 0, int(kW) - 1);
                        const int pyPrev = std::clamp(int(std::floor(float(y) + 0.5f + dy)), 0, int(kH) - 1);
                        bool matched = false;
                        float bestUDiff = 1.0f;
                        for (int oy = -1; oy <= 1; ++oy) {
                            for (int ox = -1; ox <= 1; ++ox) {
                                const int sx = std::clamp(pxPrev + ox, 0, int(kW) - 1);
                                const int sy = std::clamp(pyPrev + oy, 0, int(kH) - 1);
                                const size_t si = size_t(sy) * kW + size_t(sx);
                                if (prevId[si * 4u + 0u] == cid) {
                                    matched = true;
                                    float prevU = 0.0f;
                                    std::memcpy(&prevU, &prevId[si * 4u + 2u], sizeof(float));
                                    bestUDiff = std::min(bestUDiff, std::abs(prevU - currU));
                                }
                            }
                        }
                        if (matched) {
                            ++matchedFgPx;
                            reprojUErrorSum += bestUDiff;
                        }
                    }

                    // Occlusion/disocclusion transition pixel (front strand changed or vacated)
                    if (cid != pidSamePx) {
                        ++transitionPx;
                        for (int c = 0; c < 3; ++c) {
                            noIdTransAbs += std::abs(double(resolvedNoId[i * 4u + c]) - double(truth[i * 4u + c]));
                            withIdTransAbs += std::abs(double(resolvedWithId[i * 4u + c]) - double(truth[i * 4u + c]));
                        }
                    }
                }
            }
            const double innerN = double(size_t(kW - 8u) * (kH - 8u) * 3u);
            const double noIdRmse = std::sqrt(noIdAllSq / innerN);
            const double withIdRmse = std::sqrt(withIdAllSq / innerN);
            const double matchRate = movingFgPx > 0u ? double(matchedFgPx) / double(movingFgPx) : 0.0;
            const double meanReprojUErr = matchedFgPx > 0u ? reprojUErrorSum / double(matchedFgPx) : 1.0;
            const double noIdTransMae = transitionPx > 0u ? noIdTransAbs / (double(transitionPx) * 3.0) : 0.0;
            const double withIdTransMae = transitionPx > 0u ? withIdTransAbs / (double(transitionPx) * 3.0) : 0.0;

            nlohmann::json report{
                {"width", kW}, {"height", kH},
                {"movingForegroundPixels", movingFgPx},
                {"reprojectedIdentityMatchedPixels", matchedFgPx},
                {"reprojectionIdentityMatchRate", matchRate},
                {"meanReprojectedUError", meanReprojUErr},
                {"occlusionTransitionPixels", transitionPx},
                {"motionFrameRmseNoIdentity", noIdRmse},
                {"motionFrameRmseWithIdentity", withIdRmse},
                {"transitionMaeNoIdentity", noIdTransMae},
                {"transitionMaeWithIdentity", withIdTransMae},
            };
            std::ofstream(context.outputDirectory / "GroomTemporalMotionIdentityMetrics.json") << report.dump(2);

            require(movingFgPx > 150u && matchRate > 0.70 && meanReprojUErr < 0.05,
                "Fiber.motion + Fiber.identity reprojection accuracy failed (movingPx=" +
                std::to_string(movingFgPx) + ", matchRate=" + std::to_string(matchRate) +
                ", meanUError=" + std::to_string(meanReprojUErr) + ")");
            require(transitionPx > 200u, "Insufficient occlusion/disocclusion transition pixels");
            require(withIdRmse < 0.16 && withIdTransMae <= noIdTransMae + 1e-3,
                "Identity-aware temporal resolve degraded occlusion/motion accuracy (noIdTransMae=" +
                std::to_string(noIdTransMae) + ", withIdTransMae=" + std::to_string(withIdTransMae) +
                ", withIdRmse=" + std::to_string(withIdRmse) + ")");

            return RHITestResult::pass(
                "Fiber.motion+Fiber.identity temporal resolve: matchRate=" + std::to_string(matchRate) +
                " meanUError=" + std::to_string(meanReprojUErr) +
                " transitionMAE=" + std::to_string(noIdTransMae) + "->" + std::to_string(withIdTransMae) +
                " frameRMSE=" + std::to_string(withIdRmse));
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(GroomTemporalMotionIdentityReprojectionTest);
} // namespace
} // namespace metallic::tests
