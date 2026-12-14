#include "StrandRenderingTestsInternal.h"
#include "harness/Fixtures.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomRayTracingParameters.h"
#include "Runtime/Render/Core/NamedResourceParameters.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include <atomic>

namespace metallic::tests {
namespace {
namespace strand_rendering_pathtrace_tests {
using namespace render;
using namespace strand_rendering_detail;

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

} // namespace strand_rendering_pathtrace_tests
} // namespace
} // namespace metallic::tests
