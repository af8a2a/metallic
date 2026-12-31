#include "StrandRenderingTestsInternal.h"
#include "Runtime/Render/HairNeuralResources.h"

namespace metallic::tests {
namespace {
namespace strand_rendering_core_tests {
using namespace render;
using namespace strand_rendering_detail;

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

class StrandNeuralMultipleScatteringTest final : public RHITest
{
public:
    StrandNeuralMultipleScatteringTest()
    {
        name = "native_strand_neural_multiple_scattering";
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

            // 1. Validate all 3 shipped .nmmlp.bin assets load cleanly with exact metadata & FP16 bounds.
            for (const auto& [profile, expectedDim, expectedLayers] : std::array<std::tuple<HairNeuralProfile, uint32_t, uint32_t>, 3>{
                     std::tuple{HairNeuralProfile::Performance, 16u, 2u},
                     std::tuple{HairNeuralProfile::Balanced, 32u, 2u},
                     std::tuple{HairNeuralProfile::Quality, 64u, 4u},
                 }) {
                const auto path = defaultHairNeuralMlpPath(profile);
                auto loaded = loadHairNeuralMlpFile(path, log);
                require(bool(loaded), "Failed to load hair neural MLP at " + path.string() + ": " + log);
                require(loaded->spec.inputDim == 16u && loaded->spec.outputDim == 8u &&
                        loaded->spec.hiddenDim == expectedDim &&
                        loaded->spec.hiddenLayerCount == expectedLayers &&
                        loaded->metadata.featureSchemaVersion == kHairNeuralFeatureSchemaV4 &&
                        (loaded->metadata.flags & kHairNeuralFlagFullGamut) != 0u &&
                        loaded->metadata.outputMode == kHairNeuralOutputModeExp3,
                        "Hair neural MLP spec/metadata mismatch for " + path.string());
            }

            // 1b. Verify saveHairNeuralMlpFile roundtrip preserves both Schema v4 and legacy Schema v2 assets.
            {
                auto baseBal = loadHairNeuralMlpFile(defaultHairNeuralMlpPath(HairNeuralProfile::Balanced), log);
                require(bool(baseBal), "Reload balanced MLP for roundtrip: " + log);
                const auto v4Out = std::filesystem::absolute(context.outputDirectory / "RoundtripV4.nmmlp.bin");
                require(bool(saveHairNeuralMlpFile(v4Out, *baseBal, log)), "Save v4 MLP: " + log);
                auto reloadedV4 = loadHairNeuralMlpFile(v4Out, log);
                require(bool(reloadedV4) && reloadedV4->metadata.featureSchemaVersion == kHairNeuralFeatureSchemaV4 &&
                        reloadedV4->layers.size() == baseBal->layers.size() &&
                        reloadedV4->layers[0].weights == baseBal->layers[0].weights,
                        "Roundtrip v4 MLP mismatch");

                HairNeuralMlpData legacyV2 = *baseBal;
                legacyV2.metadata.featureSchemaVersion = kHairNeuralFeatureSchemaV2;
                const auto v2Out = std::filesystem::absolute(context.outputDirectory / "RoundtripV2.nmmlp.bin");
                require(bool(saveHairNeuralMlpFile(v2Out, legacyV2, log)), "Save v2 MLP: " + log);
                auto reloadedV2 = loadHairNeuralMlpFile(v2Out, log);
                require(bool(reloadedV2) && reloadedV2->metadata.featureSchemaVersion == kHairNeuralFeatureSchemaV2 &&
                        reloadedV2->spec.featureSchemaVersion == kHairNeuralFeatureSchemaV2,
                        "Backward-compat Schema v2 reload failed");
            }

            // 2. Build a dense 128-strand multi-layer hair curtain fixture with DOM + 48^3 optical context.
            const auto fixture = std::filesystem::absolute(context.outputDirectory / "NeuralHairCurtain.strands.json");
            nlohmann::json asset{
                {"version", 1},
                {"materialRoot", PROJECT_SOURCE_DIR "/Asset"},
                {"materials", {"asset://Materials/Examples/ChestnutFiber.material"}},
                {"strands", nlohmann::json::array()},
            };
            constexpr uint32_t kCols = 32u;
            constexpr uint32_t kLayers = 4u;
            uint32_t strandId = 1u;
            for (uint32_t lz = 0u; lz < kLayers; ++lz) {
                const float z = -0.06f + 0.04f * float(lz);
                for (uint32_t ix = 0u; ix < kCols; ++ix) {
                    const float x = -0.35f + 0.70f * float(ix) / float(kCols - 1u);
                    nlohmann::json pts = nlohmann::json::array();
                    for (uint32_t k = 0u; k < 6u; ++k) {
                        const float t = float(k) / 5.0f;
                        const float y = 0.40f - 0.80f * t;
                        const float wave = 0.02f * std::sin(t * 6.283185f + float(lz) * 0.7f);
                        pts.push_back({{"position", {x + wave, y, z}}, {"radius", 0.010f}});
                    }
                    asset["strands"].push_back({
                        {"id", strandId++},
                        {"material", 0},
                        {"opacity", 0.9f},
                        {"points", std::move(pts)},
                    });
                }
            }
            std::ofstream(fixture) << asset.dump();

            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("native-strands", sample, log), log);
            auto* strandsNode = sample.graph.findNode("Strands");
            auto* fiberNode = sample.graph.findNode("Fiber");
            require(strandsNode != nullptr && fiberNode != nullptr, "native-strands missing Strands/Fiber nodes");
            strandsNode->properties["path"] = fixture.string();
            strandsNode->properties["capacity"] = 8;
            fiberNode->properties["shadows"] = true;
            fiberNode->properties["shadowMode"] = "deepOpacityMap";
            fiberNode->properties["lightDirection"] = nlohmann::json::array({0.45, 0.55, 0.70});
            fiberNode->properties["lightIntensity"] = 4.0;
            fiberNode->properties["multiScatter"] = 1.0;
            fiberNode->properties["shadowDensity"] = 1.5;
            fiberNode->properties["overflowPolicy"] = "nearest";
            sample.graph.markDirty();

            RenderGraphPreviewRenderer preview;
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                    "Initialize preview for StrandNeuralMultipleScatteringTest");
            preview.setRawReadbackEnabled(true);

            constexpr uint32_t kW = 160u;
            constexpr uint32_t kH = 120u;
            auto renderFloats = [&]() {
                require(bool(preview.render(sample.graph, kW, kH, "Fiber.color")), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 16u, "Unexpected Fiber.color readback size");
                std::vector<float> out(bytes.size() / 4u);
                std::memcpy(out.data(), bytes.data(), bytes.size());
                for (float v : out) {
                    require(std::isfinite(v) && v >= -1e-5f, "Non-finite or negative neural hair radiance");
                }
                return out;
            };

            const auto setFiber = [&](const char* key, nlohmann::json val) {
                require(sample.graph.setNodeRuntimeProperty(fiberNode->id, key, std::move(val)),
                        std::string("Set Fiber runtime property ") + key);
            };

            // Dual-Scattering baseline
            setFiber("multiScatterMode", "dualScattering");
            setFiber("neuralDebugView", "none");
            const auto dualImg = renderFloats();

            // Verify GPU 48^3 optical context LUT produces non-zero tauAvg on hair pixels
            setFiber("multiScatterMode", "neural");
            setFiber("neuralProfile", "balanced");
            setFiber("neuralBackend", "portable");
            setFiber("neuralDebugView", "tauAvg");
            const auto tauAvgImg = renderFloats();
            double tauAvgHairSum = 0.0;
            uint32_t hairPixels = 0u;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (dualImg[i * 4u + 3u] > 0.25f) {
                    ++hairPixels;
                    tauAvgHairSum += double(tauAvgImg[i * 4u + 0u] + tauAvgImg[i * 4u + 1u] + tauAvgImg[i * 4u + 2u]);
                }
            }
            require(hairPixels > 1000u && tauAvgHairSum > 50.0,
                    "48^3 optical context LUT produced zero tauAvg on hair curtain");

            // Render Neural MS Portable across all 3 profiles + SplitCompare + DiffHeatmap
            setFiber("neuralDebugView", "none");
            setFiber("neuralProfile", "perf");
            const auto perfPortable = renderFloats();
            setFiber("neuralProfile", "balanced");
            const auto balPortable = renderFloats();
            setFiber("neuralProfile", "quality");
            const auto qualPortable = renderFloats();

            // Verify SplitCompare matches Dual on left half and Neural on right half (excluding 2-px divider).
            setFiber("multiScatterMode", "splitCompare");
            setFiber("neuralSplitPos", 0.5);
            const auto splitImg = renderFloats();
            double splitLeftMaxErr = 0.0;
            double splitRightMaxErr = 0.0;
            for (uint32_t y = 0u; y < kH; ++y) {
                for (uint32_t x = 0u; x < kW; ++x) {
                    if (std::abs(int(x) - int(kW / 2u)) <= 2) { continue; }
                    const size_t idx = (size_t(y) * kW + x) * 4u;
                    for (int c = 0; c < 3; ++c) {
                        if (x < kW / 2u) {
                            splitLeftMaxErr = std::max(splitLeftMaxErr, double(std::abs(splitImg[idx + c] - dualImg[idx + c])));
                        } else {
                            splitRightMaxErr = std::max(splitRightMaxErr, double(std::abs(splitImg[idx + c] - qualPortable[idx + c])));
                        }
                    }
                }
            }
            require(splitLeftMaxErr < 1e-4 && splitRightMaxErr < 1e-4,
                    "SplitCompare mismatch (left=" + std::to_string(splitLeftMaxErr) +
                    ", right=" + std::to_string(splitRightMaxErr) + ")");

            // Verify DiffHeatmap, signedBack debug view, and warp-uniform 2nd Rim MLP pass
            setFiber("multiScatterMode", "neural");
            setFiber("neuralDebugView", "diffHeatmap");
            const auto diffImg = renderFloats();
            double diffSum = 0.0;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (dualImg[i * 4u + 3u] > 0.25f) {
                    diffSum += double(diffImg[i * 4u + 0u] + diffImg[i * 4u + 1u] + diffImg[i * 4u + 2u]);
                }
            }
            require(diffSum > 10.0, "DiffHeatmap unexpectedly zero");

            setFiber("neuralDebugView", "signedBack");
            const auto signedBackImg = renderFloats();
            double signedBackSum = 0.0;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (dualImg[i * 4u + 3u] > 0.25f) {
                    signedBackSum += double(signedBackImg[i * 4u + 0u] + signedBackImg[i * 4u + 1u] + signedBackImg[i * 4u + 2u]);
                }
            }
            require(signedBackSum > 10.0, "signedBack debug view unexpectedly zero");

            setFiber("neuralDebugView", "none");
            setFiber("rimIntensity", 2.5);
            setFiber("neuralRimMs", false);
            const auto rimOffImg = renderFloats();
            setFiber("neuralRimMs", true);
            const auto rimOnImg = renderFloats();
            double rimDelta = 0.0;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (dualImg[i * 4u + 3u] > 0.25f) {
                    for (int c = 0; c < 3; ++c) {
                        rimDelta += std::abs(double(rimOnImg[i * 4u + c]) - double(rimOffImg[i * 4u + c]));
                    }
                }
            }
            require(rimDelta > 1.0, "Warp-uniform Rim Neural MS pass had no effect");
            setFiber("rimIntensity", 0.0);
            setFiber("neuralRimMs", false);

            // CoopVec vs Portable parity check (> 65 dB) when hardware VK_NV_cooperative_vector is supported.
            std::string paritySummary = "coopVec=unsupported";
            if (preview.device() != nullptr && preview.device()->capabilities().cooperativeVector) {
                setFiber("neuralDebugView", "none");
                setFiber("neuralBackend", "coopVec");
                auto computeHdrPsnr = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
                    double mse = 0.0;
                    double peak = 1e-4;
                    const size_t pxCount = a.size() / 4u;
                    for (size_t i = 0; i < pxCount; ++i) {
                        for (int c = 0; c < 3; ++c) {
                            const double va = std::min(double(a[i * 4u + c]), 4.0);
                            const double vb = std::min(double(b[i * 4u + c]), 4.0);
                            peak = std::max(peak, std::max(va, vb));
                            const double d = va - vb;
                            mse += d * d;
                        }
                    }
                    mse /= double(pxCount * 3u);
                    return mse <= 1e-16 ? 120.0 : (10.0 * std::log10((peak * peak) / mse));
                };

                setFiber("neuralProfile", "perf");
                const double psnrPerf = computeHdrPsnr(renderFloats(), perfPortable);
                setFiber("neuralProfile", "balanced");
                const double psnrBal = computeHdrPsnr(renderFloats(), balPortable);
                setFiber("neuralProfile", "quality");
                const double psnrQual = computeHdrPsnr(renderFloats(), qualPortable);

                require(psnrPerf > 65.0 && psnrBal > 65.0 && psnrQual > 65.0,
                        "CoopVec vs Portable parity below 65 dB (perf=" + std::to_string(psnrPerf) +
                        ", balanced=" + std::to_string(psnrBal) + ", quality=" + std::to_string(psnrQual) + ")");
                paritySummary = "coopVecParityDb(perf=" + std::to_string(psnrPerf) +
                    ",bal=" + std::to_string(psnrBal) + ",qual=" + std::to_string(psnrQual) + ")";
            }

            const std::string passMsg =
                "Neural Hair MS verified (hairPx=" + std::to_string(hairPixels) +
                ", splitErr=" + std::to_string(std::max(splitLeftMaxErr, splitRightMaxErr)) +
                ", " + paritySummary + ")";
            spdlog::info("[StrandNeuralTest] {}", passMsg);
            return RHITestResult::pass(passMsg);
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StrandNeuralMultipleScatteringTest);

class StrandLssSoftShadowTest final : public RHITest
{
public:
    StrandLssSoftShadowTest()
    {
        name = "native_strand_lss_soft_shadows";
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
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands-neural-lss", sample, log), log);
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Load GroomLookDev scene: " + sample.desc.scenePath);

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize RayQuery preview for StrandLssSoftShadowTest");
            if (preview.device() == nullptr || !preview.device()->capabilities().rayQuery) {
                return RHITestResult::skip("Unvalidated: Vulkan RayQuery not supported on active GPU");
            }
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());
            preview.setRawReadbackEnabled(true);

            if (auto* vb = sample.graph.findNode("VBuffer")) { vb->properties["temporalJitter"] = false; }
            if (auto* st = sample.graph.findNode("Strands")) { st->properties["temporalJitter"] = false; }
            if (auto* sim = sample.graph.findNode("SimGuides")) {
                sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["windTurbulence"] = 0.0;
                sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
            }
            if (auto* res = sample.graph.findNode("Resolve")) { res->properties["temporalAA"] = false; }
            auto* fiberNode = sample.graph.findNode("Fiber");
            require(fiberNode != nullptr, "Missing Fiber node");
            sample.graph.markDirty();

            constexpr uint32_t kW = 256u;
            constexpr uint32_t kH = 192u;
            const auto setFiber = [&](const char* key, nlohmann::json val) {
                require(sample.graph.setNodeRuntimeProperty(fiberNode->id, key, std::move(val)),
                        std::string("Set Fiber runtime ") + key);
            };
            auto renderFloats = [&]() {
                require(bool(preview.render(sample.graph, kW, kH, "Fiber.color")), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 16u, "Unexpected Fiber.color readback size");
                std::vector<float> out(bytes.size() / 4u);
                std::memcpy(out.data(), bytes.data(), bytes.size());
                for (float v : out) {
                    require(std::isfinite(v) && v >= -1e-4f, "Non-finite or negative LSS hair radiance");
                }
                return out;
            };

            // 1. Spatio-temporal LSS soft shadows over 3 consecutive static frames (exercises history ping-pong)
            setFiber("multiScatterMode", "neural");
            setFiber("neuralProfile", "balanced");
            setFiber("shadowMode", "lssRayQuery");
            setFiber("lssFilterMode", "spatiotemporal");
            setFiber("neuralRimMs", true);
            setFiber("neuralDebugView", "none");
            std::vector<float> stImg;
            for (int f = 0; f < 3; ++f) {
                stImg = renderFloats();
            }

            // 2. Verify lssShadow debug view produces non-zero coverage on hair pixels
            setFiber("neuralDebugView", "lssShadow");
            const auto lssDbg = renderFloats();
            double dbgSum = 0.0;
            uint32_t hairPx = 0u;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (stImg[i * 4u + 3u] > 0.25f) {
                    ++hairPx;
                    dbgSum += double(lssDbg[i * 4u + 0u] + lssDbg[i * 4u + 1u] + lssDbg[i * 4u + 2u]);
                }
            }
            require(hairPx > 800u && dbgSum > 20.0,
                    "LSS shadow debug view produced insufficient signal (hairPx=" +
                    std::to_string(hairPx) + ", sum=" + std::to_string(dbgSum) + ")");

            // 3. Exercise off / temporal filter modes and DualScattering + LSS consumption
            setFiber("neuralDebugView", "none");
            setFiber("lssFilterMode", "off");
            const auto rawLssImg = renderFloats();
            setFiber("lssFilterMode", "temporal");
            (void)renderFloats();
            setFiber("lssFilterMode", "spatiotemporal");
            setFiber("multiScatterMode", "dualScattering");
            const auto dualLssImg = renderFloats();

            double dualVsNeuralDiff = 0.0;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (stImg[i * 4u + 3u] > 0.25f) {
                    for (int c = 0; c < 3; ++c) {
                        dualVsNeuralDiff += std::abs(double(dualLssImg[i * 4u + c]) - double(stImg[i * 4u + c]));
                    }
                }
            }
            require(dualVsNeuralDiff > 1.0 && !rawLssImg.empty(), "Dual vs Neural LSS images unexpectedly identical");

            // 4. Camera move anti-ghosting pass (dynamic history disocclusion)
            setFiber("multiScatterMode", "neural");
            RenderView view;
            require(view.setRenderResolution(kW, kH), "Set LSS view resolution");
            ViewCamera cam;
            cam.eye = {0.0f, 0.06f, 2.15f};
            cam.center = {0.0f, 0.02f, 0.0f};
            cam.fovDegrees = 38.0f;
            require(view.setCamera(cam), "Set LSS cam 0");
            preview.bindRenderView(&view);
            (void)renderFloats();
            cam.eye[0] = 0.22f;
            require(view.setCamera(cam), "Set LSS cam 1");
            (void)renderFloats();
            preview.bindRenderView(nullptr);

            const bool hwLss = preview.device()->capabilities().rayTracingLinearSweptSpheres;
            return RHITestResult::pass(
                "LSS soft-sun shadows + ST filter verified (hwLss=" + std::string(hwLss ? "true" : "false") +
                ", hairPx=" + std::to_string(hairPx) + ")");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StrandLssSoftShadowTest);

class StrandNeuralOnlineFineTuneTest final : public RHITest
{
public:
    StrandNeuralOnlineFineTuneTest()
    {
        name = "native_strand_neural_online_finetune";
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
            RenderSampleLoadResult sample;
            require(loadBuiltInRenderSample("groom-realtime-strands-neural-lss", sample, log), log);
            scene::SceneDocument document;
            require(document.load(sample.desc.scenePath), "Load GroomLookDev scene: " + sample.desc.scenePath);

            RenderGraphPreviewRenderer preview;
            require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 15000}, log),
                    log);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)),
                    "Initialize RayQuery preview for StrandNeuralOnlineFineTuneTest");
            if (preview.device() == nullptr ||
                !preview.device()->capabilities().cooperativeVector ||
                !preview.device()->capabilities().cooperativeVectorTraining ||
                !preview.device()->capabilities().rayQuery) {
                return RHITestResult::skip(
                    "Unvalidated: VK_NV_cooperative_vector training + RayQuery required on active GPU");
            }

            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());
            preview.setRawReadbackEnabled(true);

            if (auto* vb = sample.graph.findNode("VBuffer")) { vb->properties["temporalJitter"] = false; }
            if (auto* st = sample.graph.findNode("Strands")) { st->properties["temporalJitter"] = false; }
            if (auto* sim = sample.graph.findNode("SimGuides")) {
                sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["windTurbulence"] = 0.0;
                sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
            }
            if (auto* res = sample.graph.findNode("Resolve")) { res->properties["temporalAA"] = false; }
            auto* fiberNode = sample.graph.findNode("Fiber");
            require(fiberNode != nullptr, "Missing Fiber node");
            sample.graph.markDirty();

            constexpr uint32_t kW = 256u;
            constexpr uint32_t kH = 192u;
            const auto setFiber = [&](const char* key, nlohmann::json val) {
                require(sample.graph.setNodeRuntimeProperty(fiberNode->id, key, std::move(val)),
                        std::string("Set Fiber runtime ") + key);
            };
            auto renderFloats = [&]() {
                require(bool(preview.render(sample.graph, kW, kH, "Fiber.color")), preview.lastLog());
                require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                const auto& bytes = preview.readbackBytes();
                require(bytes.size() == size_t(kW) * kH * 16u, "Unexpected Fiber.color readback size");
                std::vector<float> out(bytes.size() / 4u);
                std::memcpy(out.data(), bytes.data(), bytes.size());
                for (float v : out) {
                    require(std::isfinite(v) && v >= -1e-4f, "Non-finite or negative adapted hair radiance");
                }
                return out;
            };

            // 1. Capture baseline (online training off -> 0 MB trainer VRAM)
            setFiber("multiScatterMode", "neural");
            setFiber("neuralProfile", "balanced");
            setFiber("neuralBackend", "coopVec");
            setFiber("shadowMode", "lssRayQuery");
            setFiber("lssFilterMode", "spatiotemporal");
            setFiber("neuralOnlineTrain", false);
            (void)renderFloats();
            const auto baseImg = renderFloats();

            // 2. Run 8 full-GPU zero-readback online CoopVec training steps
            setFiber("neuralOnlineTrain", true);
            setFiber("neuralOnlinePaused", false);
            setFiber("neuralOnlineUseAdapted", true);
            setFiber("neuralOnlineSamples", 1024);
            setFiber("neuralOnlineMaxBounces", 12);
            setFiber("neuralOnlineSteps", 8);
            setFiber("neuralOnlineLearningRate", 1e-3);
            setFiber("neuralOnlineAnchorLambda", 1e-3);
            std::vector<float> adaptedImg;
            for (int step = 0; step < 8; ++step) {
                adaptedImg = renderFloats();
            }

            // 3. Toggle UseAdapted OFF vs ON while paused to verify hot weight swap
            setFiber("neuralOnlinePaused", true);
            setFiber("neuralOnlineUseAdapted", false);
            const auto toggledBaseImg = renderFloats();
            setFiber("neuralOnlineUseAdapted", true);
            const auto toggledAdaptedImg = renderFloats();

            double baseVsAdaptedHairAbs = 0.0;
            uint32_t hairPx = 0u;
            for (size_t i = 0; i < size_t(kW) * kH; ++i) {
                if (baseImg[i * 4u + 3u] > 0.25f) {
                    ++hairPx;
                    for (int c = 0; c < 3; ++c) {
                        baseVsAdaptedHairAbs += std::abs(double(toggledAdaptedImg[i * 4u + c]) - double(toggledBaseImg[i * 4u + c]));
                    }
                }
            }
            const double hairMae = hairPx > 0u ? (baseVsAdaptedHairAbs / double(hairPx * 3u)) : 0.0;
            require(hairPx > 800u && hairMae > 1e-4 && hairMae < 1.0,
                    "Online CoopVec fine-tuning adapted radiance delta out of expected bounds (hairPx=" +
                    std::to_string(hairPx) + ", mae=" + std::to_string(hairMae) + ")");

            // 4. Export adapted .nmmlp.bin and verify valid Schema v4 file with updated weights
            const auto exportPath = std::filesystem::absolute(context.outputDirectory / "OnlineAdaptedBalanced.nmmlp.bin");
            std::error_code rmEc;
            std::filesystem::remove(exportPath, rmEc);
            setFiber("neuralOnlineExportPath", exportPath.string());
            (void)renderFloats();

            require(std::filesystem::is_regular_file(exportPath), "Online fine-tuning did not write exported .nmmlp.bin");
            auto exported = loadHairNeuralMlpFile(exportPath, log);
            require(bool(exported), "Reload exported adapted .nmmlp.bin failed: " + log);
            auto baseWeights = loadHairNeuralMlpFile(defaultHairNeuralMlpPath(HairNeuralProfile::Balanced), log);
            require(bool(baseWeights), "Reload base balanced .nmmlp.bin failed: " + log);
            require(exported->metadata.featureSchemaVersion == kHairNeuralFeatureSchemaV4 &&
                    exported->layers.size() == baseWeights->layers.size(),
                    "Exported adapted .nmmlp.bin metadata/layer mismatch");
            double maxWeightDelta = 0.0;
            for (size_t li = 0; li < exported->layers.size(); ++li) {
                require(exported->layers[li].weights.size() == baseWeights->layers[li].weights.size(),
                        "Exported layer weight count mismatch");
                for (size_t wi = 0; wi < exported->layers[li].weights.size(); ++wi) {
                    maxWeightDelta = std::max(
                        maxWeightDelta,
                        std::abs(double(exported->layers[li].weights[wi]) - double(baseWeights->layers[li].weights[wi])));
                }
            }
            require(maxWeightDelta > 1e-5,
                    "Exported adapted weights did not diverge from base weights (maxDelta=" +
                    std::to_string(maxWeightDelta) + ")");

            return RHITestResult::pass(
                "CoopVec online fine-tuning verified (hairPx=" + std::to_string(hairPx) +
                ", adaptedHairMAE=" + std::to_string(hairMae) +
                ", maxWeightDelta=" + std::to_string(maxWeightDelta) + ")");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StrandNeuralOnlineFineTuneTest);

} // namespace strand_rendering_core_tests
} // namespace
} // namespace metallic::tests
