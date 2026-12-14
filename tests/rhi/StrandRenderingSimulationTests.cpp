#include "StrandRenderingTestsInternal.h"

namespace metallic::tests {
namespace {
namespace strand_rendering_simulation_tests {
using namespace render;
using namespace strand_rendering_detail;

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


} // namespace strand_rendering_simulation_tests
} // namespace
} // namespace metallic::tests
