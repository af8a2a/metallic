#include "StrandRenderingTestsInternal.h"

namespace metallic::tests {
namespace {
namespace strand_rendering_lumen_portrait_tests {
using namespace render;
using namespace strand_rendering_detail;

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

} // namespace strand_rendering_lumen_portrait_tests
} // namespace
} // namespace metallic::tests
