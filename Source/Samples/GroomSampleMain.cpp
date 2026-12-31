#include "Runtime/Render/Core/StrandMeshRasterParameters.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/StrandAsset.h"
#include "Runtime/Task/TaskSystem.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr const char* kDefaultGroomSampleId = "groom-realtime-strands";
constexpr const char* kNeuralLssGroomSampleId = "groom-realtime-strands-neural-lss";
constexpr const char* kDlssGroomSampleId = "groom-realtime-strands-dlss";
constexpr const char* kLumenGroomSampleId = "groom-realtime-strands-lumen";
constexpr const char* kLumenDlssGroomSampleId = "groom-realtime-strands-lumen-dlss";
constexpr const char* kLumenDlssNrGroomSampleId = "groom-realtime-strands-lumen-dlss-nr";
constexpr const char* kPathTracingLssSampleId = "groom-pathtracing-lss";
constexpr const char* kPathTracingLssDlssRrSampleId = "groom-pathtracing-lss-dlss-rr";
constexpr const char* kGalleryGroomSampleId = "groom-hair-library";
constexpr const char* kFurLibrarySampleId = "groom-fur-library";
constexpr const char* kOrangeTabbyNeuralSampleId = "groom-orange-tabby-neural";
constexpr const char* kOrangeTabbyNeuralLumenSampleId = "groom-orange-tabby-neural-lumen";

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "MetallicGroomSample options:\n"
        "  Default: BisquePortrait sculpted head + 15K-strand ChestnutLob real-time Groom hair (Hair-TAA)\n"
        "  --dlss                       Launch with NVIDIA Streamline DLSS-SR/DLAA + Post-Fringe composite\n"
        "  --neural-lss                 Launch Schema v4.2 Neural Hair MS + Blackwell LSS Soft Shadows + Online Train\n"
        "  --lumen                      Launch with Lumen Phase L1/L2/L3 Bidirectional GI + SkinSSS + Hair-TAA\n"
        "  --lumen-dlss                 Launch flagship Lumen GI + SkinSSS + DLSS-DLAA + Post-Fringe pipeline\n"
        "  --lumen-dlss-nr              Launch flagship Lumen GI + SkinSSS + DLSS-DLAA + DLSS-NR pipeline\n"
        "  --gallery                    Launch the 3x2 6-archetype Chiang Hair Library showcase\n"
        "  --fur-gallery                Launch the 3x2 6-coat Animal Fur Library showcase (Neural MS)\n"
        "  --fur-tabby                  Launch the 327K-strand Orange Tabby Neural Fur showcase\n"
        "  --fur-tabby-lumen            Launch the 327K-strand Orange Tabby Neural Fur + HWRT Lumen GI showcase\n"
        "  --capture-fur <dir>          Capture 1080p Dual vs Neural Fur showcase images (Fur Library + Orange Tabby if installed)\n"
        "  --fur-debug                  Also dump neural optical-context/radiance debug views during --capture-fur\n"
        "  --scene <path>               Override the lookdev scene (.metallic_scene.json or .glb)\n"
        "  --hdri <path>                Override the studio HDRI environment (.exr or .hdr)\n"
        "  --benchmark <dir>            Run 1080p Compute vs Mesh+PPLL + 1.25M crowd benchmark & save captures\n"
        "  --benchmark-p1 <dir>         Run 1080p P1 DLSS-DLAA Post-Fringe & GPU scalpBindings deformation benchmark\n"
        "  --benchmark-p2 <dir>         Run 1080p P2 anatomical head/cheek/neck collider stress test (Wind + Deform)\n"
        "  --capture-portrait <dir>     Capture 1080p Front, 3/4, and Face Close-up portrait skin/eye lookdev views\n"
        "  --compare-flagship <dir>     Run 1080p Strands-DLAA / Lumen-TAA / Lumen-DLAA vs LSS Path Tracing portrait benchmark\n"
        "  --benchmark-neural <dir>     Run 1080p Dual-Scattering vs Neural Hair MS (Perf/Balanced/Quality, CoopVec/Portable) benchmark\n"
        "  --compare-neural-pt <dir>    Compare 1080p Dual-Scattering & Neural Hair MS (Balanced/Quality) vs LSS Path Tracing reference\n"
        "  --test-neural-online <dir>   Run 1080p Schema v4.2 LSS Soft Shadows + CoopVec Online Fine-Tuning verification & timing\n"
        "  --compare-fur-pt <dir>       Compare 1080p OrangeTabby IBL & HWRT Lumen GI (Dual / Neural MS) vs 128-spp Hardware LSS PT\n"
        "  --test-dlss-nr <dir>         Run 1080p Groom Flagship DLSS-NR OFF vs ON verification & save captures\n"
        "  --validation                 Enable Vulkan validation layers during --benchmark / --benchmark-p1 / --benchmark-p2\n"
        "  --smoke-test                 Render one frame and exit\n"
        "  --debug-control              Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization");
}

bool writeRgba8Ppm(const std::filesystem::path& path, const std::vector<uint32_t>& rgba, uint32_t width, uint32_t height)
{
    if (rgba.size() < size_t(width) * size_t(height)) {
        return false;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) {
        return false;
    }
    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    out.write(header.data(), std::streamsize(header.size()));
    std::vector<uint8_t> rgb(size_t(width) * size_t(height) * 3u);
    const auto* src = reinterpret_cast<const uint8_t*>(rgba.data());
    for (size_t i = 0; i < size_t(width) * size_t(height); ++i) {
        rgb[i * 3u + 0u] = src[i * 4u + 0u];
        rgb[i * 3u + 1u] = src[i * 4u + 1u];
        rgb[i * 3u + 2u] = src[i * 4u + 2u];
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    return out.good();
}

int runGroomBenchmark(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult compute15k, mesh15k, mesh1M;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, compute15k, log) ||
        !loadBuiltInRenderSample(kDefaultGroomSampleId, mesh15k, log) ||
        !loadBuiltInRenderSample(kDefaultGroomSampleId, mesh1M, log)) {
        spdlog::error("Failed to load groom sample: {}", log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(compute15k.desc.scenePath)) {
        spdlog::error("Failed to load GroomLookDev scene: {}", compute15k.desc.scenePath);
        return 1;
    }
    if (document.groomInstances().empty()) {
        spdlog::error("GroomLookDev scene has no world.grooms entries");
        return 1;
    }

    scene::StrandAsset v2Asset;
    std::string assetErr;
    if (!scene::loadStrandAsset(document.groomInstances().front().assetPath, v2Asset, assetErr)) {
        spdlog::error("Failed to load ChestnutLob .mgrm v2 asset: {}", assetErr);
        return 1;
    }
    spdlog::info(
        "[GroomBenchmark] Verified .mgrm v{}: strands={} segments={} guides={} guideSegs={} scalpBindings={} guideScalpBindings={}",
        v2Asset.binaryVersion,
        v2Asset.strands.size(),
        v2Asset.segmentCount,
        v2Asset.guides.size(),
        v2Asset.guideSegmentCount,
        v2Asset.scalpBindings.size(),
        v2Asset.guideScalpBindings.size());

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("TaskSystem initialization failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("SDL_Init(SDL_INIT_VIDEO) failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false)) {
        spdlog::error("Initialize RenderGraphPreviewRenderer failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 4u : 16u;
    const uint32_t kSamples = enableValidation ? 4u : 32u;

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    struct BenchResult {
        double vbufferMs = 0.0;
        double deferredMs = 0.0;
        double simGuidesMs = 0.0;
        double interpStrandsMs = 0.0;
        double strandsMs = 0.0;
        double fiberMs = 0.0;
        double resolveMs = 0.0;
        double totalMs = 0.0;
        nlohmann::json sections = nlohmann::json::object();
        std::vector<uint32_t> pixels;
    };

    auto runBench = [&](RenderGraph& graph, const char* label) -> std::optional<BenchResult> {
        std::vector<double> vbV, defV, simV, interpV, strandsV, fiberV, resolveV, totalV;
        std::map<std::string, std::vector<double>> secMap;
        for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
            const bool readback = (i == kWarmup + kSamples - 1u);
            if (!preview.render(graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[GroomBenchmark] {} render failed: {}", label, preview.lastLog());
                return std::nullopt;
            }
            std::vector<RenderGraphExecutionStats> completed;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                !completed.empty() && i >= kWarmup) {
                const auto& st = completed.back();
                totalV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    if (n.name == "VBuffer") { vbV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Deferred") { defV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "SimGuides") { simV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "InterpStrands") { interpV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Strands") {
                        strandsV.push_back(n.gpuMilliseconds);
                        for (const auto& s : n.sections) {
                            secMap[s.name].push_back(s.gpuMilliseconds);
                        }
                    }
                    else if (n.name == "Fiber") { fiberV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Resolve") { resolveV.push_back(n.gpuMilliseconds); }
                }
            }
        }
        BenchResult out;
        out.vbufferMs = medianOf(vbV);
        out.deferredMs = medianOf(defV);
        out.simGuidesMs = medianOf(simV);
        out.interpStrandsMs = medianOf(interpV);
        out.strandsMs = medianOf(strandsV);
        out.fiberMs = medianOf(fiberV);
        out.resolveMs = medianOf(resolveV);
        out.totalMs = medianOf(totalV);
        for (const auto& [k, v] : secMap) {
            out.sections[k] = medianOf(v);
        }
        out.pixels = preview.pixels();
        return out;
    };

    auto readCountsStats = [&](RenderGraph& graph, nlohmann::json& sections) {
        preview.setRawReadbackEnabled(true);
        if (preview.render(graph, kWidth, kHeight, "Strands.counts", true)) {
            const auto& bytes = preview.readbackBytes();
            if (bytes.size() >= size_t(kWidth) * kHeight * 16u) {
                uint64_t covered = 0, overflowPx = 0, totalCand = 0, gt32 = 0, gt64 = 0, gt128 = 0;
                uint32_t maxCand = 0;
                for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                    uint32_t c[4]{};
                    std::memcpy(c, bytes.data() + px * 16u, 16u);
                    if (c[0] > 0u) {
                        ++covered;
                        if (c[1] > 0u) { ++overflowPx; }
                        totalCand += c[2];
                        maxCand = std::max(maxCand, c[2]);
                        if (c[2] > 32u) { ++gt32; }
                        if (c[2] > 64u) { ++gt64; }
                        if (c[2] >= 128u) { ++gt128; }
                    }
                }
                sections["_coveredPixels"] = covered;
                sections["_overflowPixels"] = overflowPx;
                sections["_totalPpllCandidates"] = totalCand;
                sections["_avgCandidatesPerHairPx"] = covered ? (double(totalCand) / double(covered)) : 0.0;
                sections["_maxCandidates"] = maxCand;
                sections["_pxGt32"] = gt32;
                sections["_pxGt64"] = gt64;
                sections["_pxGe128"] = gt128;
            }
        }
        preview.setRawReadbackEnabled(false);
    };

    // 1. 15K ChestnutLob Full P0 - Compute 8x8 Hi-Z
    compute15k.graph.findNode("Strands")->properties["rasterMode"] = "compute";
    compute15k.graph.markDirty();
    auto resCompute15k = runBench(compute15k.graph, "15k_Compute");
    if (!resCompute15k) { return 1; }

    // 2. 15K ChestnutLob Full P0 - Task+Mesh Shader + PPLL (exact same Halton frame cadence as Compute)
    mesh15k.graph.findNode("Strands")->properties["rasterMode"] = "meshShader";
    mesh15k.graph.findNode("Strands")->properties["ppllNodeBudget"] = int(kStrandDefaultPpllNodes);
    mesh15k.graph.markDirty();
    auto resMesh15k = runBench(mesh15k.graph, "15k_MeshPpll");
    if (!resMesh15k) { return 1; }
    readCountsStats(mesh15k.graph, resMesh15k->sections);
    readCountsStats(compute15k.graph, resCompute15k->sections);

    // Pixel MAE & max diff between Compute and Mesh+PPLL
    double portraitMae = 0.0;
    double hairRegionMae = 0.0;
    uint64_t diffPixelsGe4 = 0;
    {
        const auto* a = reinterpret_cast<const uint8_t*>(resCompute15k->pixels.data());
        const auto* b = reinterpret_cast<const uint8_t*>(resMesh15k->pixels.data());
        uint64_t hairPx = 0;
        for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
            double pxDiff = 0.0;
            int maxCh = 0;
            for (int c = 0; c < 3; ++c) {
                const int d = std::abs(int(b[px * 4u + c]) - int(a[px * 4u + c]));
                pxDiff += double(d) / 255.0;
                maxCh = std::max(maxCh, d);
            }
            portraitMae += pxDiff / 3.0;
            if (maxCh >= 4) { ++diffPixelsGe4; }
            if (a[px * 4u + 0] < 175 || b[px * 4u + 0] < 175) {
                hairRegionMae += pxDiff / 3.0;
                ++hairPx;
            }
        }
        portraitMae /= double(size_t(kWidth) * kHeight);
        if (hairPx > 0) { hairRegionMae /= double(hairPx); }
    }

    // 3. 1.25M Crowd (5x ChestnutLob) - Full P0 XPBD + Mesh+PPLL + Hair-TAA
    const auto chestnutPath = document.groomInstances().front().assetPath;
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
        inst.localTransform = float4x4(
            float4(1, 0, 0, 0),
            float4(0, 1, 0, 0),
            float4(0, 0, 1, 0),
            float4(offsets[i][0], offsets[i][1], offsets[i][2], 1));
        inst.visible = true;
        if (!document.setGroomInstance(inst)) {
            spdlog::error("Failed adding crowd GroomInstance {}", i);
            return 1;
        }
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
    m1Props["ppllNodeBudget"] = int(kStrandMaxPpllNodes);
    const nlohmann::json crowdCam = {
        {"eye", {0.0f, 0.12f, 2.95f}},
        {"center", {0.0f, 0.06f, -0.10f}},
        {"up", {0.0f, 1.0f, 0.0f}},
        {"fovDegrees", 40.0f},
        {"projection", "perspective"},
        {"znear", 0.05f},
        {"zfar", 100.0f},
    };
    m1Props["camera"] = crowdCam;
    mesh1M.graph.findNode("VBuffer")->properties["camera"] = crowdCam;
    mesh1M.graph.markDirty();
    auto resMesh1M = runBench(mesh1M.graph, "1_25M_MeshPpll");
    if (!resMesh1M) { return 1; }
    readCountsStats(mesh1M.graph, resMesh1M->sections);

    const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    std::filesystem::create_directories(outDir);
    writeRgba8Ppm(outDir / "GroomP0_15k_Compute.ppm", resCompute15k->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP0_15k_MeshPpll.ppm", resMesh15k->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP0_1_25M_Crowd.ppm", resMesh1M->pixels, kWidth, kHeight);

    auto packResult = [](const BenchResult& r) -> nlohmann::json {
        return {
            {"vbufferMs", r.vbufferMs},
            {"deferredMs", r.deferredMs},
            {"simGuidesMs", r.simGuidesMs},
            {"interpStrandsMs", r.interpStrandsMs},
            {"strandsMs", r.strandsMs},
            {"fiberMs", r.fiberMs},
            {"resolveMs", r.resolveMs},
            {"totalMs", r.totalMs},
            {"fps", r.totalMs > 1e-4 ? (1000.0 / r.totalMs) : 0.0},
            {"sections", r.sections},
        };
    };

    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"mgrmV2",
         {{"binaryVersion", v2Asset.binaryVersion},
          {"strands", v2Asset.strands.size()},
          {"segments", v2Asset.segmentCount},
          {"guides", v2Asset.guides.size()},
          {"guideSegments", v2Asset.guideSegmentCount},
          {"scalpBindings", v2Asset.scalpBindings.size()},
          {"guideScalpBindings", v2Asset.guideScalpBindings.size()}}},
        {"portrait15kMaeComputeVsMesh", portraitMae},
        {"hairRegionMaeComputeVsMesh", hairRegionMae},
        {"diffPixelsGe4", diffPixelsGe4},
        {"compute15k", packResult(*resCompute15k)},
        {"meshPpll15k", packResult(*resMesh15k)},
        {"meshPpll1_25M",
         {{"instances", groomSub ? groomSub->snapshot().visibleInstanceCount : 5u},
          {"segments", groomSub ? groomSub->snapshot().segmentCount : 0u},
          {"guides", groomSub ? groomSub->snapshot().guideCount : 0u},
          {"timings", packResult(*resMesh1M)}}},
    };
    std::ofstream(outDir / "GroomP0Benchmark.json") << report.dump(2);
    spdlog::info("[GroomBenchmark] Complete:\n{}", report.dump(2));
    return 0;
}

int runGroomP1Benchmark(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult taaSample, dlssSample, deformSample;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, taaSample, log) ||
        !loadBuiltInRenderSample(kDlssGroomSampleId, dlssSample, log) ||
        !loadBuiltInRenderSample(kDlssGroomSampleId, deformSample, log)) {
        spdlog::error("Failed to load P1 groom samples: {}", log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(taaSample.desc.scenePath)) {
        spdlog::error("Failed to load GroomLookDev scene: {}", taaSample.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("TaskSystem initialization failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("SDL_Init(SDL_INIT_VIDEO) failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false, false, {}, true)) {
        spdlog::error("Initialize Streamline P1 RenderGraphPreviewRenderer failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 4u : 16u;
    const uint32_t kSamples = enableValidation ? 4u : 32u;

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    struct P1BenchResult {
        double deformScalpMs = 0.0;
        double simGuidesMs = 0.0;
        double interpStrandsMs = 0.0;
        double strandsMs = 0.0;
        double fiberMs = 0.0;
        double resolveMs = 0.0;
        double dlssMs = 0.0;
        double fringeCompMs = 0.0;
        double totalMs = 0.0;
        std::vector<uint32_t> pixels;
    };

    auto runPass = [&](RenderGraph& graph, const char* label) -> std::optional<P1BenchResult> {
        std::vector<double> defV, simV, interpV, strandsV, fiberV, resV, dlssV, fringeV, totalV;
        for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
            const bool readback = (i == kWarmup + kSamples - 1u);
            if (!preview.render(graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[GroomP1] {} render failed: {}", label, preview.lastLog());
                return std::nullopt;
            }
            std::vector<RenderGraphExecutionStats> completed;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                !completed.empty() && i >= kWarmup) {
                const auto& st = completed.back();
                totalV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    if (n.name == "DeformScalp") { defV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "SimGuides") { simV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "InterpStrands") { interpV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Strands") { strandsV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Fiber") { fiberV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Resolve") { resV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "DLSSSR") { dlssV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "FringeComposite") { fringeV.push_back(n.gpuMilliseconds); }
                }
            }
        }
        P1BenchResult out;
        out.deformScalpMs = medianOf(defV);
        out.simGuidesMs = medianOf(simV);
        out.interpStrandsMs = medianOf(interpV);
        out.strandsMs = medianOf(strandsV);
        out.fiberMs = medianOf(fiberV);
        out.resolveMs = medianOf(resV);
        out.dlssMs = medianOf(dlssV);
        out.fringeCompMs = medianOf(fringeV);
        out.totalMs = medianOf(totalV);
        out.pixels = preview.pixels();
        return out;
    };

    // 1. Hair-TAA baseline (Mesh+PPLL 16B/64-shard/Early-Z)
    taaSample.graph.markDirty();
    const auto resTaa = runPass(taaSample.graph, "HairTAA");
    if (!resTaa) { return 1; }

    // 2. NVIDIA Streamline DLSS-DLAA + Post-Fringe Composite
    dlssSample.graph.markDirty();
    const auto resDlss = runPass(dlssSample.graph, "DLAA_PostFringe");
    if (!resDlss) { return 1; }

    // 3. GPU .mgrm v2 scalpBindings Real-Time Deformation (head yaw + pitch + non-rigid bulge) + DLAA
    if (auto* deformNode = deformSample.graph.findNode("DeformScalp")) {
        deformNode->properties["deformEnabled"] = true;
        deformNode->properties["headYawDeg"] = 18.0f;
        deformNode->properties["headPitchDeg"] = -6.0f;
        deformNode->properties["yawAmplitudeDeg"] = 8.0f;
        deformNode->properties["scalpBulge"] = 0.012f;
        deformNode->properties["motionSpeed"] = 2.0f;
    }
    deformSample.graph.markDirty();
    const auto resDeform = runPass(deformSample.graph, "ScalpDeform_DLAA");
    if (!resDeform) { return 1; }

    // Audit GPU scalp deformation visually & via Fiber.motion texture readback.
    const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    const uint32_t scalpVerts = groomSub ? groomSub->snapshot().scalpVertexCount : 0u;
    const uint32_t strandScalpBinds = groomSub ? groomSub->snapshot().strandScalpBindingCount : 0u;
    const uint32_t guideCount = groomSub ? groomSub->snapshot().guideCount : 0u;

    uint64_t deformChangedPx = 0;
    double deformMaeVsRest = 0.0;
    {
        const auto* a = reinterpret_cast<const uint8_t*>(resDlss->pixels.data());
        const auto* b = reinterpret_cast<const uint8_t*>(resDeform->pixels.data());
        for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
            int maxCh = 0;
            for (int c = 0; c < 3; ++c) {
                const int d = std::abs(int(b[px * 4u + c]) - int(a[px * 4u + c]));
                deformMaeVsRest += double(d) / 255.0;
                maxCh = std::max(maxCh, d);
            }
            if (maxCh >= 8) { ++deformChangedPx; }
        }
        deformMaeVsRest /= double(size_t(kWidth) * kHeight * 3u);
    }

    uint64_t nonZeroMotionPx = 0;
    uint32_t nonFiniteMotionPx = 0;
    double meanMotionPx = 0.0;
    preview.setRawReadbackEnabled(true);
    if (preview.render(deformSample.graph, kWidth, kHeight, "Fiber.motion", true)) {
        const auto& bytes = preview.readbackBytes();
        if (bytes.size() >= size_t(kWidth) * kHeight * 16u) {
            const auto* f4 = reinterpret_cast<const float*>(bytes.data());
            for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
                const float mx = f4[px * 4u + 0u];
                const float my = f4[px * 4u + 1u];
                if (!std::isfinite(mx) || !std::isfinite(my)) {
                    ++nonFiniteMotionPx;
                } else {
                    const double mag = std::sqrt(double(mx) * mx + double(my) * my);
                    if (mag > 1e-4) {
                        ++nonZeroMotionPx;
                        meanMotionPx += mag;
                    }
                }
            }
            if (nonZeroMotionPx > 0u) { meanMotionPx /= double(nonZeroMotionPx); }
        }
    }
    preview.setRawReadbackEnabled(false);

    // Pixel MAE between Hair-TAA and DLSS-DLAA + Post-Fringe
    double taaVsDlaaMae = 0.0;
    {
        const auto* a = reinterpret_cast<const uint8_t*>(resTaa->pixels.data());
        const auto* b = reinterpret_cast<const uint8_t*>(resDlss->pixels.data());
        for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
            for (int c = 0; c < 3; ++c) {
                taaVsDlaaMae += std::abs(double(b[px * 4u + c]) - double(a[px * 4u + c])) / 255.0;
            }
        }
        taaVsDlaaMae /= double(size_t(kWidth) * kHeight * 3u);
    }

    std::filesystem::create_directories(outDir);
    writeRgba8Ppm(outDir / "GroomP1_15k_HairTAA.ppm", resTaa->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP1_15k_DLAA_PostFringe.ppm", resDlss->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP1_15k_ScalpDeform_DLAA.ppm", resDeform->pixels, kWidth, kHeight);

    auto pack = [](const P1BenchResult& r) -> nlohmann::json {
        return {
            {"deformScalpMs", r.deformScalpMs},
            {"simGuidesMs", r.simGuidesMs},
            {"interpStrandsMs", r.interpStrandsMs},
            {"strandsMs", r.strandsMs},
            {"fiberMs", r.fiberMs},
            {"resolveMs", r.resolveMs},
            {"dlssMs", r.dlssMs},
            {"fringeCompositeMs", r.fringeCompMs},
            {"totalMs", r.totalMs},
            {"fps", r.totalMs > 1e-4 ? (1000.0 / r.totalMs) : 0.0},
        };
    };

    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"taaVsDlaaMae", taaVsDlaaMae},
        {"hairTaa15k", pack(*resTaa)},
        {"dlssDlaaPostFringe15k", pack(*resDlss)},
        {"scalpDeformDlaa15k", pack(*resDeform)},
        {"scalpDeformAudit",
         {{"scalpVertexCount", scalpVerts},
          {"guideScalpBindings", guideCount},
          {"strandScalpBindings", strandScalpBinds},
          {"deformChangedPixelsGe8", deformChangedPx},
          {"deformMaeVsRest", deformMaeVsRest},
          {"nonZeroMotionPixels", nonZeroMotionPx},
          {"nonFiniteMotionPixels", nonFiniteMotionPx},
          {"meanHairMotionPx", meanMotionPx}}},
    };
    std::ofstream(outDir / "GroomP1Benchmark.json") << report.dump(2);
    spdlog::info("[GroomP1] Complete:\n{}", report.dump(2));
    return (nonFiniteMotionPx == 0u && deformChangedPx > 10000u && nonZeroMotionPx > 10000u && resDlss->dlssMs > 0.0) ? 0 : 1;
}

int runGroomP2Benchmark(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;
    constexpr uint32_t kWidth = 1920;
    constexpr uint32_t kHeight = 1080;
    const uint32_t kSimFrames = enableValidation ? 12u : 36u;
    const uint32_t kSampleWindow = enableValidation ? 4u : 10u;

    std::string log;
    RenderSampleLoadResult baseSample;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, baseSample, log)) {
        spdlog::error("[GroomP2] Failed to load sample '{}': {}", kDefaultGroomSampleId, log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(baseSample.desc.scenePath)) {
        spdlog::error("[GroomP2] Failed to load scene: {}", baseSample.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[GroomP2] TaskSystem initialization failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[GroomP2] SDL_Init(SDL_INIT_VIDEO) failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[GroomP2] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false, false, {}, false)) {
        spdlog::error("[GroomP2] Initialize RenderGraphPreviewRenderer failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    struct P2ScenarioResult
    {
        double simGuidesMs = 0.0;
        double interpStrandsMs = 0.0;
        double strandsMs = 0.0;
        double fiberMs = 0.0;
        double totalMs = 0.0;
        std::vector<uint32_t> pixels;
    };

    auto runScenario = [&](const char* label,
                           bool enableColliders,
                           std::array<float, 3> wind,
                           float windTurb,
                           float rootStiff,
                           bool enableDeform,
                           float yawDeg,
                           float pitchDeg,
                           int resetSerial,
                           uint32_t frames) -> std::optional<P2ScenarioResult> {
        RenderGraph graph = baseSample.graph;
        if (auto* def = graph.findNode("DeformScalp")) {
            def->properties["deformEnabled"] = enableDeform;
            def->properties["headYawDeg"] = yawDeg;
            def->properties["headPitchDeg"] = pitchDeg;
            def->properties["yawAmplitudeDeg"] = enableDeform ? 6.0f : 0.0f;
            def->properties["scalpBulge"] = 0.0f;
            def->properties["resetSerial"] = resetSerial;
        }
        if (auto* sim = graph.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({wind[0], wind[1], wind[2]});
            sim->properties["windTurbulence"] = windTurb;
            sim->properties["rootStiffness"] = rootStiff;
            sim->properties["autoHeadColliders"] = enableColliders;
            sim->properties["collisionMargin"] = 0.008f;
            sim->properties["friction"] = 0.45f;
            sim->properties["resetSerial"] = resetSerial;
        }
        if (auto* interp = graph.findNode("InterpStrands")) {
            interp->properties["autoHeadColliders"] = enableColliders;
            interp->properties["collisionMargin"] = 0.006f;
        }
        if (auto* resolve = graph.findNode("Resolve")) {
            resolve->properties["resetSerial"] = resetSerial;
            if (frames == 1u) {
                resolve->properties["temporalAA"] = false;
            }
        }
        if (frames == 1u) {
            if (auto* vbuf = graph.findNode("VBuffer")) {
                vbuf->properties["temporalJitter"] = false;
            }
            if (auto* strands = graph.findNode("Strands")) {
                strands->properties["temporalJitter"] = false;
            }
        }
        graph.markDirty();

        std::vector<double> simV, interpV, strandsV, fiberV, totalV;
        for (uint32_t i = 0; i < frames; ++i) {
            const bool readback = (i == frames - 1u);
            if (!preview.render(graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[GroomP2] {} render failed: {}", label, preview.lastLog());
                return std::nullopt;
            }
            std::vector<RenderGraphExecutionStats> completed;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                !completed.empty() && i + kSampleWindow >= frames) {
                const auto& st = completed.back();
                totalV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    if (n.name == "SimGuides") { simV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "InterpStrands") { interpV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Strands") { strandsV.push_back(n.gpuMilliseconds); }
                    else if (n.name == "Fiber") { fiberV.push_back(n.gpuMilliseconds); }
                }
            }
        }
        P2ScenarioResult out;
        out.simGuidesMs = medianOf(simV);
        out.interpStrandsMs = medianOf(interpV);
        out.strandsMs = medianOf(strandsV);
        out.fiberMs = medianOf(fiberV);
        out.totalMs = medianOf(totalV);
        out.pixels = preview.pixels();
        return out;
    };

    auto pixelDiffStats = [&](const std::vector<uint32_t>& aPx, const std::vector<uint32_t>& bPx, uint64_t& outChangedGe8) {
        const auto* a = reinterpret_cast<const uint8_t*>(aPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(bPx.data());
        double sum = 0.0;
        outChangedGe8 = 0;
        for (size_t px = 0; px < size_t(kWidth) * kHeight; ++px) {
            int maxCh = 0;
            for (int c = 0; c < 3; ++c) {
                const int d = std::abs(int(b[px * 4u + c]) - int(a[px * 4u + c]));
                sum += double(d) / 255.0;
                maxCh = std::max(maxCh, d);
            }
            if (maxCh >= 8) { ++outChangedGe8; }
        }
        return sum / double(size_t(kWidth) * kHeight * 3u);
    };

    // 1. Rest-pose zero-pop check (frame 0 reset: Colliders OFF vs ON -> eyebrows/eyelashes/roots must not pop!)
    const auto restOff = runScenario("Rest_NoCol", false, {0.0f, 0.0f, 0.0f}, 0.0f, 16.0f, false, 0.0f, 0.0f, 1, 1);
    const auto restOn = runScenario("Rest_WithCol", true, {0.0f, 0.0f, 0.0f}, 0.0f, 16.0f, false, 0.0f, 0.0f, 2, 1);
    if (!restOff || !restOn) { return 1; }
    uint64_t restChangedPx = 0;
    const double restZeroPopMae = pixelDiffStats(restOff->pixels, restOn->pixels, restChangedPx);

    // 2. Strong inward crosswind stress test (blowing hair across cheeks, face, jawline & neck!)
    const auto windOff = runScenario("Wind_NoCol", false, {-10.0f, -1.5f, 6.5f}, 0.55f, 6.0f, false, 0.0f, 0.0f, 3, kSimFrames);
    const auto windOn = runScenario("Wind_WithCol", true, {-10.0f, -1.5f, 6.5f}, 0.55f, 6.0f, false, 0.0f, 0.0f, 4, kSimFrames);
    if (!windOff || !windOn) { return 1; }
    uint64_t windDiffPx = 0;
    const double windColEffectMae = pixelDiffStats(windOff->pixels, windOn->pixels, windDiffPx);

    // 3. Scalp deformation + crosswind stress test (head yaw + pitch + wind)
    const auto defOff = runScenario("DeformWind_NoCol", false, {-6.5f, -0.5f, 4.5f}, 0.45f, 8.0f, true, 18.0f, -6.0f, 5, kSimFrames);
    const auto defOn = runScenario("DeformWind_WithCol", true, {-6.5f, -0.5f, 4.5f}, 0.45f, 8.0f, true, 18.0f, -6.0f, 6, kSimFrames);
    if (!defOff || !defOn) { return 1; }
    uint64_t defDiffPx = 0;
    const double deformColEffectMae = pixelDiffStats(defOff->pixels, defOn->pixels, defDiffPx);

    const auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    const uint32_t autoColCount = groomSub ? groomSub->snapshot().autoColliderCount : 0u;

    std::filesystem::create_directories(outDir);
    writeRgba8Ppm(outDir / "GroomP2_Wind_NoColliders.ppm", windOff->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP2_Wind_WithColliders.ppm", windOn->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP2_DeformWind_NoColliders.ppm", defOff->pixels, kWidth, kHeight);
    writeRgba8Ppm(outDir / "GroomP2_DeformWind_WithColliders.ppm", defOn->pixels, kWidth, kHeight);

    auto pack = [](const P2ScenarioResult& r) -> nlohmann::json {
        return {
            {"simGuidesMs", r.simGuidesMs},
            {"interpStrandsMs", r.interpStrandsMs},
            {"strandsMs", r.strandsMs},
            {"fiberMs", r.fiberMs},
            {"totalMs", r.totalMs},
            {"fps", r.totalMs > 1e-4 ? (1000.0 / r.totalMs) : 0.0},
        };
    };

    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"autoColliderCount", autoColCount},
        {"restPoseZeroPopMae", restZeroPopMae},
        {"restPoseChangedPxGe8", restChangedPx},
        {"windColliderEffectMae", windColEffectMae},
        {"windColliderChangedPxGe8", windDiffPx},
        {"deformWindColliderEffectMae", deformColEffectMae},
        {"deformWindColliderChangedPxGe8", defDiffPx},
        {"windNoColliders", pack(*windOff)},
        {"windWithColliders", pack(*windOn)},
        {"deformWindWithColliders", pack(*defOn)},
    };
    std::ofstream(outDir / "GroomP2Benchmark.json") << report.dump(2);
    spdlog::info("[GroomP2] Complete:\n{}", report.dump(2));
    return (autoColCount >= 6u && restZeroPopMae < 0.002 && windDiffPx > 5000u) ? 0 : 1;
}

int runCloseupTest(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;
    constexpr uint32_t kWidth = 1920;
    constexpr uint32_t kHeight = 1080;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, sample, log)) { return 1; }
    scene::SceneDocument document;
    if (!document.load(sample.desc.scenePath)) { return 1; }
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    preview.subsystemHost()->configure<EnvironmentLightingSubsystem>({.initialDecodeTimeoutMilliseconds = 15000}, log);
    if (!preview.initialize(enableValidation, false, false, false, {}, false)) { return 1; }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    const float3 baseEye{0.097923f, 0.241845f, -1.903639f};
    const float3 baseCenter{0.032814f, -0.042516f, 0.515949f};
    const float3 fwd = normalize(baseCenter - baseEye);
    const std::array<float, 4> offsets{0.0f, 0.50f, 0.85f, 1.10f};

    std::filesystem::create_directories(outDir);
    nlohmann::json report = nlohmann::json::array();
    bool allPassed = true;

    for (size_t idx = 0; idx < offsets.size(); ++idx) {
        const float dist = offsets[idx];
        const float3 eye = baseEye + fwd * dist;
        const float3 ctr = baseCenter + fwd * dist;
        nlohmann::json cam{
            {"eye", {eye.x, eye.y, eye.z}},
            {"center", {ctr.x, ctr.y, ctr.z}},
            {"up", {-0.003139, 0.993170, 0.116637}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.001009},
            {"zfar", 100.948441},
        };

        auto renderMode = [&](const char* mode, int serial, double& outStrandsMs, uint64_t& outCovered, uint64_t& outCand) {
            RenderGraph g = sample.graph;
            if (auto* vb = g.findNode("VBuffer")) {
                vb->properties["camera"] = cam;
                vb->properties["temporalJitter"] = false;
            }
            if (auto* st = g.findNode("Strands")) {
                st->properties["camera"] = cam;
                st->properties["rasterMode"] = mode;
                st->properties["temporalJitter"] = false;
            }
            if (auto* sim = g.findNode("SimGuides")) {
                sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["resetSerial"] = serial;
            }
            if (auto* res = g.findNode("Resolve")) {
                res->properties["temporalAA"] = false;
                res->properties["resetSerial"] = serial;
            }
            g.markDirty();
            preview.render(g, kWidth, kHeight, "FinalBlit.color", true);
            std::vector<uint32_t> px = preview.pixels();
            std::vector<RenderGraphExecutionStats> stats;
            outStrandsMs = 0.0;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                for (const auto& n : stats.back().nodes) {
                    if (n.name == "Strands") { outStrandsMs = n.gpuMilliseconds; }
                }
            }
            outCovered = 0;
            outCand = 0;
            preview.setRawReadbackEnabled(true);
            if (preview.render(g, kWidth, kHeight, "Strands.counts", true)) {
                const auto& b = preview.readbackBytes();
                if (b.size() >= size_t(kWidth) * kHeight * 16u) {
                    for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
                        uint32_t c[4]{};
                        std::memcpy(c, b.data() + i * 16u, 16u);
                        if (c[0] > 0u) { ++outCovered; outCand += c[2]; }
                    }
                }
            }
            preview.setRawReadbackEnabled(false);
            return px;
        };

        double meshMs = 0.0, compMs = 0.0;
        uint64_t meshCov = 0, meshCand = 0, compCov = 0, compCand = 0;
        auto meshPx = renderMode("meshShader", int(idx * 2 + 1), meshMs, meshCov, meshCand);
        auto compPx = renderMode("compute", int(idx * 2 + 2), compMs, compCov, compCand);

        const auto* a = reinterpret_cast<const uint8_t*>(meshPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(compPx.data());
        double mae = 0.0;
        uint64_t diffGe16 = 0;
        for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
            int m = 0;
            for (int c = 0; c < 3; ++c) {
                int d = std::abs(int(a[i * 4 + c]) - int(b[i * 4 + c]));
                mae += double(d) / 255.0;
                m = std::max(m, d);
            }
            if (m >= 16) { ++diffGe16; }
        }
        mae /= double(size_t(kWidth) * kHeight * 3u);
        if (mae > 0.005 || diffGe16 > 15000u) { allPassed = false; }

        writeRgba8Ppm(outDir / ("Closeup_" + std::to_string(idx) + "_Mesh.ppm"), meshPx, kWidth, kHeight);
        writeRgba8Ppm(outDir / ("Closeup_" + std::to_string(idx) + "_Compute.ppm"), compPx, kWidth, kHeight);
        report.push_back({
            {"step", idx},
            {"forwardOffsetM", dist},
            {"eyeZ", eye.z},
            {"meshStrandsMs", meshMs},
            {"computeStrandsMs", compMs},
            {"meshCoveredPx", meshCov},
            {"computeCoveredPx", compCov},
            {"meshPpllCandidates", meshCand},
            {"computeCandidates", compCand},
            {"meshVsComputeMae", mae},
            {"diffPixelsGe16", diffGe16},
        });
    }
    std::ofstream(outDir / "CloseupReport.json") << report.dump(2);
    spdlog::info("[CloseupTest] Complete:\n{}", report.dump(2));
    return allPassed ? 0 : 1;
}

int runPortraitLookDevCapture(
    const std::filesystem::path& outDir,
    bool enableValidation,
    const std::string& sceneOverride = {})
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, sample, log)) {
        spdlog::error("[PortraitCapture] Failed to load sample: {}", log);
        return 1;
    }

    const std::filesystem::path targetScenePath =
        sceneOverride.empty() ? sample.desc.scenePath : std::filesystem::path(sceneOverride);
    scene::SceneDocument document;
    if (!document.load(targetScenePath)) {
        spdlog::error("[PortraitCapture] Failed to load scene: {}", targetScenePath.string());
        return 1;
    }
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    constexpr uint32_t kTaaFrames = 8u;

    RenderGraphPreviewRenderer preview;
    preview.subsystemHost()->configure<EnvironmentLightingSubsystem>({.initialDecodeTimeoutMilliseconds = 15000}, log);
    if (!preview.initialize(enableValidation, false, false, false, {}, true)) {
        spdlog::error("[PortraitCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    struct PortraitShot {
        const char* name;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
    };
    const std::array<PortraitShot, 4> shots{{
        {"FrontPortrait", {0.0, 0.08, 1.55}, {0.0, 0.06, 0.0}, 36.0},
        {"ThreeQuarterPortrait", {-0.88, 0.14, 1.16}, {0.0, 0.07, 0.06}, 36.0},
        {"FaceCloseup", {0.16, 0.12, 0.94}, {0.0, 0.10, 0.28}, 32.0},
        {"BacklitProfile", {-1.05, 0.10, 0.62}, {0.0, 0.08, 0.04}, 34.0},
    }};

    std::filesystem::create_directories(outDir);
    nlohmann::json report = nlohmann::json::array();

    for (size_t idx = 0; idx < shots.size(); ++idx) {
        const auto& shot = shots[idx];
        nlohmann::json cam{
            {"eye", shot.eye},
            {"center", shot.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", shot.fovDeg},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph g = sample.graph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.45, 0.0, 0.15});
            sim->properties["windTurbulence"] = 0.15;
            sim->properties["resetSerial"] = int(idx + 1);
        }
        if (auto* res = g.findNode("Resolve")) {
            res->properties["temporalAA"] = true;
            res->properties["resetSerial"] = int(idx + 1);
        }
        g.markDirty();

        double lastDeferredMs = 0.0;
        double lastSkinSssMs = 0.0;
        double lastVBufferMs = 0.0;
        double lastStrandsMs = 0.0;
        double lastFiberMs = 0.0;
        double lastTotalMs = 0.0;
        nlohmann::json sssSections = nlohmann::json::object();
        for (uint32_t f = 0; f < kTaaFrames; ++f) {
            const bool readback = (f == kTaaFrames - 1u);
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[PortraitCapture] {} render failed: {}", shot.name, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                const auto& st = stats.back();
                lastTotalMs = st.gpuMilliseconds;
                for (const auto& n : st.nodes) {
                    if (n.name == "VBuffer") { lastVBufferMs = n.gpuMilliseconds; }
                    else if (n.name == "Deferred") { lastDeferredMs = n.gpuMilliseconds; }
                    else if (n.name == "SkinSSS") {
                        lastSkinSssMs = n.gpuMilliseconds;
                        for (const auto& s : n.sections) { sssSections[s.name] = s.gpuMilliseconds; }
                    }
                    else if (n.name == "Strands") { lastStrandsMs = n.gpuMilliseconds; }
                    else if (n.name == "Fiber") { lastFiberMs = n.gpuMilliseconds; }
                }
            }
        }
        writeRgba8Ppm(outDir / (std::string(shot.name) + ".ppm"), preview.pixels(), kWidth, kHeight);
        report.push_back({
            {"shot", shot.name},
            {"vbufferMs", lastVBufferMs},
            {"deferredMs", lastDeferredMs},
            {"skinSssMs", lastSkinSssMs},
            {"skinSssSections", sssSections},
            {"strandsMs", lastStrandsMs},
            {"fiberMs", lastFiberMs},
            {"totalMs", lastTotalMs},
        });
    }

    // Also verify DLSS-DLAA + Post-Fringe + SkinSSS graph compatibility on RTX hardware
    RenderSampleLoadResult dlssSample;
    if (loadBuiltInRenderSample(kDlssGroomSampleId, dlssSample, log)) {
        for (const size_t shotIdx : {size_t(0), size_t(2)}) {
            const auto& shot = shots[shotIdx];
            nlohmann::json cam{
                {"eye", shot.eye},
                {"center", shot.center},
                {"up", {0.0, 1.0, 0.0}},
                {"fovDegrees", shot.fovDeg},
                {"projection", "perspective"},
                {"znear", 0.05},
                {"zfar", 100.0},
            };
            RenderGraph dg = dlssSample.graph;
            if (auto* vb = dg.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
            if (auto* st = dg.findNode("Strands")) { st->properties["camera"] = cam; st->properties["rasterMode"] = "meshShader"; st->properties["temporalJitter"] = true; }
            if (auto* sim = dg.findNode("SimGuides")) {
                sim->properties["wind"] = nlohmann::json::array({0.45, 0.0, 0.15});
                sim->properties["windTurbulence"] = 0.15;
                sim->properties["resetSerial"] = int(10 + shotIdx);
            }
            dg.markDirty();
            double dlssDeferredMs = 0.0, dlssSkinSssMs = 0.0, dlssSrMs = 0.0, dlssTotalMs = 0.0;
            bool ok = true;
            for (uint32_t f = 0; f < kTaaFrames; ++f) {
                if (!preview.render(dg, kWidth, kHeight, "FinalBlit.color", f == kTaaFrames - 1u)) {
                    spdlog::error("[PortraitCapture] DLSS-DLAA {} render failed: {}", shot.name, preview.lastLog());
                    ok = false;
                    break;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
                    const auto& st = stats.back();
                    dlssTotalMs = st.gpuMilliseconds;
                    for (const auto& n : st.nodes) {
                        if (n.name == "Deferred") { dlssDeferredMs = n.gpuMilliseconds; }
                        else if (n.name == "SkinSSS") { dlssSkinSssMs = n.gpuMilliseconds; }
                        else if (n.name == "DLSSSR") { dlssSrMs = n.gpuMilliseconds; }
                    }
                }
            }
            if (!ok) { return 1; }
            writeRgba8Ppm(outDir / (std::string(shot.name) + "_DLAA.ppm"), preview.pixels(), kWidth, kHeight);
            report.push_back({
                {"shot", std::string(shot.name) + "_DLAA"},
                {"deferredMs", dlssDeferredMs},
                {"skinSssMs", dlssSkinSssMs},
                {"dlssSrMs", dlssSrMs},
                {"totalMs", dlssTotalMs},
            });
        }
    }
    std::ofstream(outDir / "PortraitReport.json") << report.dump(2);
    spdlog::info("[PortraitCapture] Complete:\n{}", report.dump(2));
    return 0;
}

int runFlagshipLumenVsPtCompare(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult dlssSample;
    RenderSampleLoadResult lumenTaaSample;
    RenderSampleLoadResult lumenDlssSample;
    RenderSampleLoadResult ptDlssRrSample;
    RenderSampleLoadResult ptSample;
    if (!loadBuiltInRenderSample(kDlssGroomSampleId, dlssSample, log) ||
        !loadBuiltInRenderSample(kLumenGroomSampleId, lumenTaaSample, log) ||
        !loadBuiltInRenderSample(kLumenDlssGroomSampleId, lumenDlssSample, log) ||
        !loadBuiltInRenderSample(kPathTracingLssDlssRrSampleId, ptDlssRrSample, log) ||
        !loadBuiltInRenderSample(kPathTracingLssSampleId, ptSample, log)) {
        spdlog::error("[FlagshipCompare] Failed to load built-in groom samples: {}", log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(lumenDlssSample.desc.scenePath)) {
        spdlog::error("[FlagshipCompare] Failed to load scene: {}", lumenDlssSample.desc.scenePath);
        return 1;
    }
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kPtRefSamples = enableValidation ? 8u : 64u;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[FlagshipCompare] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, true, false, false, {}, true)) {
        spdlog::error("[FlagshipCompare] Preview init (RayQuery + Streamline) failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    auto computeMetrics = [&](const std::vector<uint32_t>& testPx,
                              const std::vector<uint32_t>& refPx,
                              uint32_t x0,
                              uint32_t y0,
                              uint32_t x1,
                              uint32_t y1) -> nlohmann::json {
        const auto* a = reinterpret_cast<const uint8_t*>(testPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(refPx.data());
        double sumAbs = 0.0;
        double sumSq = 0.0;
        double meanTestLuma = 0.0;
        double meanRefLuma = 0.0;
        size_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const size_t i = (size_t(y) * kWidth + x) * 4u;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const double d = (double(a[i + c]) - double(b[i + c])) / 255.0;
                    sumAbs += std::abs(d);
                    sumSq += d * d;
                }
                meanTestLuma += (0.2126 * a[i + 0] + 0.7152 * a[i + 1] + 0.0722 * a[i + 2]) / 255.0;
                meanRefLuma += (0.2126 * b[i + 0] + 0.7152 * b[i + 1] + 0.0722 * b[i + 2]) / 255.0;
                ++count;
            }
        }
        const double mae = count > 0u ? (sumAbs / double(count * 3u)) : 0.0;
        const double mse = count > 0u ? (sumSq / double(count * 3u)) : 0.0;
        const double psnr = mse > 1e-12 ? (10.0 * std::log10(1.0 / mse)) : 99.0;
        return {
            {"mae", mae},
            {"psnrDb", psnr},
            {"meanLuma", count > 0u ? (meanTestLuma / double(count)) : 0.0},
            {"refMeanLuma", count > 0u ? (meanRefLuma / double(count)) : 0.0},
        };
    };

    struct ShotSpec {
        const char* name;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
        std::array<uint32_t, 4> faceRoi; // x0, y0, x1, y1
    };
    const std::array<ShotSpec, 2> shots{{
        {"FrontPortrait", {0.0, 0.08, 1.55}, {0.0, 0.06, 0.0}, 36.0, {680u, 220u, 1240u, 860u}},
        {"FaceCloseup", {0.16, 0.12, 0.94}, {0.0, 0.10, 0.28}, 32.0, {560u, 140u, 1360u, 940u}},
    }};

    struct PipelineRun {
        double totalMs = 0.0;
        std::map<std::string, double> passMs;
        std::vector<uint32_t> pixels;
    };

    auto runPipeline = [&](const RenderGraph& baseGraph,
                           const nlohmann::json& cam,
                           int serial,
                           uint32_t warmupFrames,
                           uint32_t timedFrames,
                           bool isPathTrace,
                           const char* label) -> std::optional<PipelineRun> {
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) {
            spdlog::error("[FlagshipCompare] Failed to configure RenderView for {}", label);
            return std::nullopt;
        }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        RenderGraph g = baseGraph;
        if (auto* vb = g.findNode("VBuffer")) {
            vb->properties["camera"] = cam;
            vb->properties["temporalJitter"] = true;
        }
        if (auto* st = g.findNode("Strands")) {
            st->properties["camera"] = cam;
            st->properties["rasterMode"] = "meshShader";
            st->properties["temporalJitter"] = true;
        }
        if (auto* as = g.findNode("SceneAS")) {
            as->properties["camera"] = cam;
        }
        if (auto* pt = g.findNode("PathTrace")) {
            pt->properties["camera"] = cam;
            pt->properties["samples"] = 1;
            pt->properties["maxDepth"] = 6;
            pt->properties["accumulate"] = false;
        }
        if (auto* rr = g.findNode("DLSSRR")) {
            rr->properties["camera"] = cam;
            rr->properties["mode"] = "DLAA";
            rr->properties["resetSerial"] = serial;
        }
        if (auto* sim = g.findNode("SimGuides")) {
            sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["windTurbulence"] = 0.0;
            sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
            sim->properties["resetSerial"] = serial;
        }
        if (auto* res = g.findNode("Resolve")) {
            res->properties["resetSerial"] = serial;
        }
        if (auto* fc = g.findNode("FringeComposite")) {
            fc->properties["resetSerial"] = serial;
        }
        g.markDirty();

        const uint32_t totalFrames = isPathTrace ? (warmupFrames + timedFrames) : (warmupFrames + timedFrames);
        const uint32_t timingStart = warmupFrames;
        std::vector<double> totalV;
        std::map<std::string, std::vector<double>> nodeV;
        for (uint32_t f = 0u; f < totalFrames; ++f) {
            const bool isLast = (f == totalFrames - 1u);
            const bool readback = !isPathTrace && isLast;
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[FlagshipCompare] {} render failed at frame {}: {}", label, f, preview.lastLog());
                return std::nullopt;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                !stats.empty() && f >= timingStart) {
                const auto& st = stats.back();
                totalV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    nodeV[n.name].push_back(n.gpuMilliseconds);
                }
            }
        }
        if (isPathTrace) {
            if (auto* pt = g.findNode("PathTrace")) {
                pt->runtimeProperties["samples"] = int(kPtRefSamples);
            }
            if (!preview.render(g, kWidth, kHeight, "FinalBlit.color", true)) {
                spdlog::error("[FlagshipCompare] {} {}spp reference render failed: {}", label, kPtRefSamples, preview.lastLog());
                return std::nullopt;
            }
        }
        PipelineRun out;
        out.totalMs = medianOf(totalV);
        for (const auto& [name, vals] : nodeV) {
            out.passMs[name] = medianOf(vals);
        }
        out.pixels = preview.pixels();
        return out;
    };

    auto packTimings = [](const PipelineRun& r) -> nlohmann::json {
        double lumenSumMs = 0.0;
        nlohmann::json passes = nlohmann::json::object();
        for (const auto& [name, ms] : r.passMs) {
            passes[name] = ms;
            if (name == "GlobalDistanceFieldPages" || name == "SurfaceCache" || name == "Radiosity" ||
                name == "TranslucencyVolume" || name == "RadianceCache" || name == "ScreenTrace" ||
                name == "Gather" || name == "ShortRangeAO" || name == "Temporal") {
                lumenSumMs += ms;
            }
        }
        return {
            {"totalMs", r.totalMs},
            {"fps", r.totalMs > 1e-4 ? (1000.0 / r.totalMs) : 0.0},
            {"lumenTotalMs", lumenSumMs},
            {"passes", passes},
        };
    };

    std::filesystem::create_directories(outDir);
    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"ptRefSamples", kPtRefSamples},
        {"shots", nlohmann::json::array()},
    };

    int serial = 1;
    for (const auto& shot : shots) {
        const nlohmann::json cam{
            {"eye", shot.eye},
            {"center", shot.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", shot.fovDeg},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        const uint32_t rtWarmup = enableValidation ? 4u : 16u;
        const uint32_t lumenWarmup = enableValidation ? 6u : 24u;
        const uint32_t ptWarmup = enableValidation ? 2u : 8u;
        const uint32_t timed = enableValidation ? 4u : 16u;

        const auto resStrandsDlaa = runPipeline(dlssSample.graph, cam, serial++, rtWarmup, timed, false, "Strands_DLAA");
        const auto resLumenTaa = runPipeline(lumenTaaSample.graph, cam, serial++, lumenWarmup, timed, false, "Lumen_HairTAA");
        const auto resLumenDlaa = runPipeline(lumenDlssSample.graph, cam, serial++, lumenWarmup, timed, false, "Lumen_DLAA");
        const auto resPtDlssRr = runPipeline(ptDlssRrSample.graph, cam, serial++, rtWarmup, timed, false, "PathTrace_LSS_DLSS_RR");
        const auto resPtRef = runPipeline(ptSample.graph, cam, serial++, ptWarmup, timed, true, "PathTrace_LSS_Ref");
        if (!resStrandsDlaa || !resLumenTaa || !resLumenDlaa || !resPtDlssRr || !resPtRef) {
            return 1;
        }

        const std::string prefix(shot.name);
        writeRgba8Ppm(outDir / (prefix + "_Strands_DLAA.ppm"), resStrandsDlaa->pixels, kWidth, kHeight);
        writeRgba8Ppm(outDir / (prefix + "_Lumen_HairTAA.ppm"), resLumenTaa->pixels, kWidth, kHeight);
        writeRgba8Ppm(outDir / (prefix + "_Lumen_DLAA.ppm"), resLumenDlaa->pixels, kWidth, kHeight);
        writeRgba8Ppm(outDir / (prefix + "_PathTrace_LSS_DLSS_RR.ppm"), resPtDlssRr->pixels, kWidth, kHeight);
        writeRgba8Ppm(outDir / (prefix + "_PathTrace_LSS_Ref.ppm"), resPtRef->pixels, kWidth, kHeight);

        const auto& roi = shot.faceRoi;
        report["shots"].push_back({
            {"shot", shot.name},
            {"timings",
             {{"Strands_DLAA", packTimings(*resStrandsDlaa)},
              {"Lumen_HairTAA", packTimings(*resLumenTaa)},
              {"Lumen_DLAA", packTimings(*resLumenDlaa)},
              {"PathTrace_LSS_DLSS_RR", packTimings(*resPtDlssRr)},
              {"PathTrace_LSS_1spp", packTimings(*resPtRef)}}},
            {"vsPathTraceFull",
             {{"Strands_DLAA", computeMetrics(resStrandsDlaa->pixels, resPtRef->pixels, 0u, 0u, kWidth, kHeight)},
              {"Lumen_HairTAA", computeMetrics(resLumenTaa->pixels, resPtRef->pixels, 0u, 0u, kWidth, kHeight)},
              {"Lumen_DLAA", computeMetrics(resLumenDlaa->pixels, resPtRef->pixels, 0u, 0u, kWidth, kHeight)},
              {"PathTrace_LSS_DLSS_RR", computeMetrics(resPtDlssRr->pixels, resPtRef->pixels, 0u, 0u, kWidth, kHeight)}}},
            {"vsPathTracePortraitRoi",
             {{"Strands_DLAA", computeMetrics(resStrandsDlaa->pixels, resPtRef->pixels, roi[0], roi[1], roi[2], roi[3])},
              {"Lumen_HairTAA", computeMetrics(resLumenTaa->pixels, resPtRef->pixels, roi[0], roi[1], roi[2], roi[3])},
              {"Lumen_DLAA", computeMetrics(resLumenDlaa->pixels, resPtRef->pixels, roi[0], roi[1], roi[2], roi[3])},
              {"PathTrace_LSS_DLSS_RR", computeMetrics(resPtDlssRr->pixels, resPtRef->pixels, roi[0], roi[1], roi[2], roi[3])}}},
            {"lumenDlaaVsLumenTaaPortraitRoi",
             computeMetrics(resLumenDlaa->pixels, resLumenTaa->pixels, roi[0], roi[1], roi[2], roi[3])},
        });
    }

    // Also evaluate Matched-Lighting Physical Parity (HDRI + punctual lights only, clearing rectLights which
    // ScenePathTracePass does not currently sample) so Lumen_DLAA vs 64 spp LSS Path Tracing measures pure BSDF/SSS/GI parity.
    {
        scene::LightingSettings matchedLighting = document.lighting();
        matchedLighting.rectLights.clear();
        preview.setLighting(matchedLighting);

        nlohmann::json matchedShots = nlohmann::json::array();
        for (const auto& shot : shots) {
            const nlohmann::json cam{
                {"eye", shot.eye},
                {"center", shot.center},
                {"up", {0.0, 1.0, 0.0}},
                {"fovDegrees", shot.fovDeg},
                {"projection", "perspective"},
                {"znear", 0.05},
                {"zfar", 100.0},
            };
            const uint32_t rtWarmup = enableValidation ? 4u : 16u;
            const uint32_t lumenWarmup = enableValidation ? 6u : 24u;
            const uint32_t ptWarmup = enableValidation ? 2u : 8u;
            const uint32_t timed = enableValidation ? 2u : 8u;

            const auto mStrandsDlaa = runPipeline(dlssSample.graph, cam, serial++, rtWarmup, timed, false, "Matched_Strands_DLAA");
            const auto mLumenDlaa = runPipeline(lumenDlssSample.graph, cam, serial++, lumenWarmup, timed, false, "Matched_Lumen_DLAA");
            const auto mPtRef = runPipeline(ptSample.graph, cam, serial++, ptWarmup, timed, true, "Matched_PathTrace_Ref");
            if (!mStrandsDlaa || !mLumenDlaa || !mPtRef) {
                return 1;
            }
            const std::string prefix = std::string(shot.name) + "_Matched";
            writeRgba8Ppm(outDir / (prefix + "_Strands_DLAA.ppm"), mStrandsDlaa->pixels, kWidth, kHeight);
            writeRgba8Ppm(outDir / (prefix + "_Lumen_DLAA.ppm"), mLumenDlaa->pixels, kWidth, kHeight);
            writeRgba8Ppm(outDir / (prefix + "_PathTrace_LSS_Ref.ppm"), mPtRef->pixels, kWidth, kHeight);

            const auto& roi = shot.faceRoi;
            matchedShots.push_back({
                {"shot", shot.name},
                {"vsPathTraceFull",
                 {{"Strands_DLAA", computeMetrics(mStrandsDlaa->pixels, mPtRef->pixels, 0u, 0u, kWidth, kHeight)},
                  {"Lumen_DLAA", computeMetrics(mLumenDlaa->pixels, mPtRef->pixels, 0u, 0u, kWidth, kHeight)}}},
                {"vsPathTracePortraitRoi",
                 {{"Strands_DLAA", computeMetrics(mStrandsDlaa->pixels, mPtRef->pixels, roi[0], roi[1], roi[2], roi[3])},
                  {"Lumen_DLAA", computeMetrics(mLumenDlaa->pixels, mPtRef->pixels, roi[0], roi[1], roi[2], roi[3])}}},
            });
        }
        report["matchedLightingShots"] = std::move(matchedShots);
        preview.setLighting(document.lighting());
    }

    preview.bindRenderView(nullptr);
    std::ofstream(outDir / "FlagshipReport.json") << report.dump(2);
    spdlog::info("[FlagshipCompare] Complete:\n{}", report.dump(2));
    return 0;
}

int runDlssNrVerification(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult nrSample;
    if (!loadBuiltInRenderSample(kLumenDlssNrGroomSampleId, nrSample, log)) {
        spdlog::error("[GroomDLSSNR] Failed to load '{}': {}", kLumenDlssNrGroomSampleId, log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(nrSample.desc.scenePath)) {
        spdlog::error("[GroomDLSSNR] Failed to load scene: {}", nrSample.desc.scenePath);
        return 1;
    }
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[GroomDLSSNR] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false, false, {}, true)) {
        spdlog::error("[GroomDLSSNR] Preview init (Streamline) failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 6u : 24u;
    const uint32_t kTimed = enableValidation ? 4u : 12u;

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    struct ShotSpec {
        const char* name;
        std::array<double, 3> eye;
        std::array<double, 3> center;
        double fovDeg;
    };
    const std::array<ShotSpec, 2> shots{{
        {"FrontPortrait", {0.0, 0.08, 1.55}, {0.0, 0.06, 0.0}, 36.0},
        {"FaceCloseup", {0.16, 0.12, 0.94}, {0.0, 0.10, 0.28}, 32.0},
    }};

    std::filesystem::create_directories(outDir);
    nlohmann::json report{
        {"sampleId", kLumenDlssNrGroomSampleId},
        {"previewOutput", nrSample.desc.previewOutput},
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"shots", nlohmann::json::array()},
    };

    int serial = 1;
    for (const auto& shot : shots) {
        const nlohmann::json cam{
            {"eye", shot.eye},
            {"center", shot.center},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", shot.fovDeg},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderView view;
        if (!view.setCameraProperties(cam) || !view.setRenderResolution(kWidth, kHeight)) { return 1; }
        view.setAdaptiveResolution(false);
        preview.bindRenderView(&view);

        auto runMode = [&](bool enableNr, double& outNrMs, double& outTotalMs, std::vector<uint32_t>& outPx) -> bool {
            RenderGraph g = nrSample.graph;
            if (auto* vb = g.findNode("VBuffer")) { vb->properties["camera"] = cam; vb->properties["temporalJitter"] = true; }
            if (auto* st = g.findNode("Strands")) { st->properties["camera"] = cam; st->properties["temporalJitter"] = true; }
            if (auto* sim = g.findNode("SimGuides")) {
                sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["windTurbulence"] = 0.0;
                sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
                sim->properties["resetSerial"] = serial;
            }
            if (auto* fc = g.findNode("FringeComposite")) { fc->properties["resetSerial"] = serial; }
            if (auto* nr = g.findNode("DLSSNR")) {
                nr->properties["enabled"] = enableNr;
                nr->properties["fallbackToInput"] = true;
                nr->properties["resetSerial"] = serial;
            }
            ++serial;
            g.markDirty();

            std::vector<double> nrV, totV;
            for (uint32_t f = 0u; f < kWarmup + kTimed; ++f) {
                const bool readback = (f == kWarmup + kTimed - 1u);
                if (!preview.render(g, kWidth, kHeight, nrSample.desc.previewOutput, readback)) {
                    spdlog::error("[GroomDLSSNR] {} (nr={}) failed: {}", shot.name, enableNr, preview.lastLog());
                    return false;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                    !stats.empty() && f >= kWarmup) {
                    const auto& st = stats.back();
                    totV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "DLSSNR") { nrV.push_back(n.gpuMilliseconds); }
                    }
                }
            }
            outNrMs = medianOf(nrV);
            outTotalMs = medianOf(totV);
            outPx = preview.pixels();
            return true;
        };

        double offNrMs = 0.0, offTotalMs = 0.0, onNrMs = 0.0, onTotalMs = 0.0;
        std::vector<uint32_t> offPx, onPx;
        if (!runMode(false, offNrMs, offTotalMs, offPx) || !runMode(true, onNrMs, onTotalMs, onPx)) {
            return 1;
        }

        double mae = 0.0;
        uint64_t diffGe4 = 0u;
        const auto* a = reinterpret_cast<const uint8_t*>(offPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(onPx.data());
        for (size_t px = 0u; px < size_t(kWidth) * kHeight; ++px) {
            int maxCh = 0;
            for (int c = 0; c < 3; ++c) {
                const int d = std::abs(int(b[px * 4u + c]) - int(a[px * 4u + c]));
                mae += double(d) / 255.0;
                maxCh = std::max(maxCh, d);
            }
            if (maxCh >= 4) { ++diffGe4; }
        }
        mae /= double(size_t(kWidth) * kHeight * 3u);

        const std::string prefix(shot.name);
        writeRgba8Ppm(outDir / (prefix + "_NR_Off.ppm"), offPx, kWidth, kHeight);
        writeRgba8Ppm(outDir / (prefix + "_NR_On.ppm"), onPx, kWidth, kHeight);

        report["shots"].push_back({
            {"shot", shot.name},
            {"nrOff", {{"dlssNrMs", offNrMs}, {"totalMs", offTotalMs}, {"fps", offTotalMs > 1e-4 ? (1000.0 / offTotalMs) : 0.0}}},
            {"nrOn", {{"dlssNrMs", onNrMs}, {"totalMs", onTotalMs}, {"fps", onTotalMs > 1e-4 ? (1000.0 / onTotalMs) : 0.0}}},
            {"nrOnVsOffMae", mae},
            {"nrChangedPixelsGe4", diffGe4},
        });
    }

    preview.bindRenderView(nullptr);
    std::ofstream(outDir / "DlssNrReport.json") << report.dump(2);
    spdlog::info("[GroomDLSSNR] Complete:\n{}", report.dump(2));
    return 0;
}

int runNeuralHairBenchmark(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::filesystem::create_directories(outDir);
    std::string log;
    RenderSampleLoadResult loaded;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, loaded, log)) {
        spdlog::error("[NeuralHairBench] Failed to load sample: {}", log);
        return 1;
    }
    scene::SceneDocument document;
    if (!document.load(loaded.desc.scenePath)) {
        spdlog::error("[NeuralHairBench] Failed to load scene: {}", loaded.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[NeuralHairBench] TaskSystem init failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[NeuralHairBench] SDL_Init failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[NeuralHairBench] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false)) {
        spdlog::error("[NeuralHairBench] Initialize preview failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    // Freeze simulation, camera Halton jitter, and TAA for deterministic A/B parity & timing comparison across modes.
    if (auto* vb = loaded.graph.findNode("VBuffer")) {
        vb->properties["temporalJitter"] = false;
    }
    if (auto* st = loaded.graph.findNode("Strands")) {
        st->properties["temporalJitter"] = false;
    }
    if (auto* sim = loaded.graph.findNode("SimGuides")) {
        sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
        sim->properties["windTurbulence"] = 0.0;
        sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
    }
    if (auto* res = loaded.graph.findNode("Resolve")) {
        res->properties["temporalAA"] = false;
    }

    auto* fiber = loaded.graph.findNode("Fiber");
    if (!fiber) {
        spdlog::error("[NeuralHairBench] Fiber node missing in graph");
        return 1;
    }

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 3u : 12u;
    const uint32_t kSamples = enableValidation ? 3u : 24u;

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    auto computePsnr8 = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, int& outMaxDiff) -> double {
        const size_t n = std::min(a.size(), b.size());
        if (n == 0u) { return 0.0; }
        const auto* pa = reinterpret_cast<const uint8_t*>(a.data());
        const auto* pb = reinterpret_cast<const uint8_t*>(b.data());
        double mse = 0.0;
        outMaxDiff = 0;
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 3; ++c) {
                const int d = std::abs(int(pa[i * 4u + c]) - int(pb[i * 4u + c]));
                outMaxDiff = std::max(outMaxDiff, d);
                mse += double(d * d);
            }
        }
        mse /= double(n * 3u);
        if (mse <= 1e-12) { return 99.99; }
        return 10.0 * std::log10((255.0 * 255.0) / mse);
    };

    const bool hasCoopVec = preview.device() != nullptr && preview.device()->capabilities().cooperativeVector;
    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"cooperativeVectorSupported", hasCoopVec},
        {"runs", nlohmann::json::array()},
        {"parity", nlohmann::json::array()},
    };

    struct RunSpec {
        const char* tag;
        const char* mode;
        const char* profile;
        const char* backend;
        const char* debugView;
        GroomHairDyePreset dyePreset;
    };
    std::vector<RunSpec> runs{
        {"blonde_dual", "dualScattering", "balanced", "portable", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_split_quality", "splitCompare", "quality", hasCoopVec ? "coopVec" : "portable", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_perf_portable", "neural", "perf", "portable", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_perf_coopvec", "neural", "perf", "coopVec", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_balanced_portable", "neural", "balanced", "portable", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_balanced_coopvec", "neural", "balanced", "coopVec", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_quality_portable", "neural", "quality", "portable", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_quality_coopvec", "neural", "quality", "coopVec", "none", GroomHairDyePreset::HoneyBlonde},
        {"blonde_debug_tauLight", "neural", "balanced", "portable", "tauLight", GroomHairDyePreset::HoneyBlonde},
        {"blonde_debug_tauAvg", "neural", "balanced", "portable", "tauAvg", GroomHairDyePreset::HoneyBlonde},
        {"blonde_debug_diff", "neural", "quality", hasCoopVec ? "coopVec" : "portable", "diffHeatmap", GroomHairDyePreset::HoneyBlonde},
        {"silver_split_quality", "splitCompare", "quality", hasCoopVec ? "coopVec" : "portable", "none", GroomHairDyePreset::PlatinumSilver},
        {"sakura_split_quality", "splitCompare", "quality", hasCoopVec ? "coopVec" : "portable", "none", GroomHairDyePreset::SakuraRose},
        {"midnight_split_quality", "splitCompare", "quality", hasCoopVec ? "coopVec" : "portable", "none", GroomHairDyePreset::MidnightBlue},
    };
    if (!hasCoopVec) {
        std::erase_if(runs, [](const RunSpec& r) { return std::string_view(r.backend) == "coopVec"; });
    }

    // Compile the graph once up-front so GroomSubsystem is registered before applying hair dye overrides.
    if (!preview.render(loaded.graph, kWidth, kHeight, "FinalBlit.color", false)) {
        spdlog::error("[NeuralHairBench] Initial graph compile failed: {}", preview.lastLog());
        return 1;
    }

    std::map<std::string, std::vector<uint32_t>> captures;
    auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    if (!groomSub) {
        spdlog::error("[NeuralHairBench] GroomSubsystem was not registered after graph compile");
        return 1;
    }

    for (const RunSpec& run : runs) {
        groomSub->setHairAppearanceOverride(makeGroomHairDyeOverride(run.dyePreset));
        loaded.graph.setNodeRuntimeProperty(fiber->id, "multiScatterMode", run.mode);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralProfile", run.profile);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralBackend", run.backend);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralDebugView", run.debugView);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralLayerStrategy", "cached");

        std::vector<double> fiberMsV, optBakeMsV, activeLightMsV, totalMsV;
        for (uint32_t i = 0; i < kWarmup + kSamples; ++i) {
            const bool readback = (i + 1u == kWarmup + kSamples);
            if (!preview.render(loaded.graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[NeuralHairBench] '{}' render failed: {}", run.tag, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> completed;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { completed = std::move(v); }) &&
                !completed.empty() && i >= kWarmup) {
                const auto& st = completed.back();
                totalMsV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    if (n.name == "Fiber") {
                        fiberMsV.push_back(n.gpuMilliseconds);
                        for (const auto& s : n.sections) {
                            if (s.name == "StrandOpticalContextBake") { optBakeMsV.push_back(s.gpuMilliseconds); }
                            else if (s.name == "StrandLightingActive") { activeLightMsV.push_back(s.gpuMilliseconds); }
                        }
                    }
                }
            }
        }
        captures[run.tag] = preview.pixels();
        writeRgba8Ppm(outDir / (std::string(run.tag) + ".ppm"), captures[run.tag], kWidth, kHeight);
        report["runs"].push_back({
            {"tag", run.tag},
            {"mode", run.mode},
            {"profile", run.profile},
            {"backend", run.backend},
            {"debugView", run.debugView},
            {"fiberMs", medianOf(fiberMsV)},
            {"opticalContextBakeMs", medianOf(optBakeMsV)},
            {"strandLightingActiveMs", medianOf(activeLightMsV)},
            {"totalMs", medianOf(totalMsV)},
        });
    }

    if (hasCoopVec) {
        for (const auto& [name, aKey, bKey] : std::vector<std::tuple<const char*, const char*, const char*>>{
                 {"Perf (2x16)", "blonde_perf_coopvec", "blonde_perf_portable"},
                 {"Balanced (2x32)", "blonde_balanced_coopvec", "blonde_balanced_portable"},
                 {"Quality (4x64)", "blonde_quality_coopvec", "blonde_quality_portable"},
             }) {
            int maxDiff = 0;
            const double psnr = computePsnr8(captures[aKey], captures[bKey], maxDiff);
            report["parity"].push_back({
                {"profile", name},
                {"psnrDb", psnr},
                {"maxChannelDiff8", maxDiff},
            });
        }
    }

    std::ofstream(outDir / "NeuralHairBenchmarkReport.json") << report.dump(2);
    spdlog::info("[NeuralHairBench] Complete:\n{}", report.dump(2));
    return 0;
}

int runNeuralHairVsLssPtCompare(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::filesystem::create_directories(outDir);
    std::string log;
    RenderSampleLoadResult rtSample;
    RenderSampleLoadResult ptSample;
    if (!loadBuiltInRenderSample(kDefaultGroomSampleId, rtSample, log) ||
        !loadBuiltInRenderSample(kPathTracingLssSampleId, ptSample, log)) {
        spdlog::error("[NeuralVsLssPt] Failed to load built-in samples: {}", log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(rtSample.desc.scenePath)) {
        spdlog::error("[NeuralVsLssPt] Failed to load scene: {}", rtSample.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[NeuralVsLssPt] TaskSystem init failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[NeuralVsLssPt] SDL_Init failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[NeuralVsLssPt] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    // Enable RayQuery/RT for hardware LSS Path Tracing without requiring Streamline.
    if (!preview.initialize(enableValidation, true, false)) {
        spdlog::error("[NeuralVsLssPt] Initialize preview (RayQuery) failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    // Hardware LSS Path Tracing (non-realtime ScenePathTracePass) evaluates punctual + celestial +
    // environment lights, whereas Deferred/Strands also evaluates LTC rectLights. Convert scene
    // rectLights into photometrically equivalent wide softbox spot lights (I = luminance * area)
    // so RT Strands and Hardware LSS PT share 100% identical direct illumination on hair & skin.
    scene::LightingSettings matchedLighting = document.lighting();
    uint64_t nextSpotId = 90001u;
    for (const scene::RectLight& rl : matchedLighting.rectLights) {
        if (!rl.enabled || rl.luminance <= 0.0f) { continue; }
        const float area = std::max(rl.width * rl.height, 1e-4f);
        scene::PunctualLight sp{};
        sp.stableId = nextSpotId++;
        sp.name = rl.name.empty() ? "MatchedSoftboxSpot" : (rl.name + " (MatchedSpot)");
        sp.enabled = true;
        sp.position = rl.position;
        sp.direction = rl.direction;
        sp.properties.type = "spot";
        sp.properties.color = rl.color;
        sp.properties.intensity = rl.luminance * area;
        sp.properties.intensityUnit = scene::LightUnit::Candela;
        sp.properties.range = rl.range;
        sp.properties.innerConeAngle = 0.65f;
        sp.properties.outerConeAngle = 1.25f;
        matchedLighting.lights.push_back(sp);
    }
    matchedLighting.rectLights.clear();
    preview.setLighting(matchedLighting);

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kRtWarmup = enableValidation ? 2u : 8u;
    const uint32_t kRtTimed = enableValidation ? 2u : 16u;
    const uint32_t kPtDepth = enableValidation ? 8u : 24u;
    const uint32_t kPtSppPerFrame = enableValidation ? 2u : 4u;
    const uint32_t kPtAccumFrames = enableValidation ? 4u : 32u; // 128 spp total in release

    // Keep RT strands strictly at rest pose (zero wind/gravity/collider push) and strip dynamic
    // sim nodes from PT so both graphs trace identical static rest-pose strands AND PathTrace
    // performs true multi-frame linear FP32 accumulation (128 spp, 24 bounces).
    if (auto* sim = rtSample.graph.findNode("SimGuides")) {
        sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
        sim->properties["windTurbulence"] = 0.0;
        sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
        sim->properties["autoHeadColliders"] = false;
    }
    if (auto* interp = rtSample.graph.findNode("InterpStrands")) {
        interp->properties["autoHeadColliders"] = false;
        interp->properties["clumpScale"] = 0.0;
    }
    for (const char* name : {"DeformScalp", "SimGuides", "InterpStrands"}) {
        if (const auto* n = ptSample.graph.findNode(name)) {
            ptSample.graph.removeNode(n->id);
        }
    }

    if (auto* vb = rtSample.graph.findNode("VBuffer")) {
        vb->properties["temporalJitter"] = false;
    }
    if (auto* st = rtSample.graph.findNode("Strands")) {
        st->properties["temporalJitter"] = false;
    }
    if (auto* res = rtSample.graph.findNode("Resolve")) {
        res->properties["temporalAA"] = false;
    }
    auto* fiberNode = rtSample.graph.findNode("Fiber");
    auto* ptNode = ptSample.graph.findNode("PathTrace");
    if (!fiberNode || !ptNode) {
        spdlog::error("[NeuralVsLssPt] Required Fiber or PathTrace node missing");
        return 1;
    }
    ptNode->properties["maxDepth"] = int(kPtDepth);
    ptNode->properties["samples"] = int(kPtSppPerFrame);
    ptNode->properties["accumulate"] = true;
    rtSample.graph.markDirty();
    ptSample.graph.markDirty();

    // Compile RT graph once and read back exact hair-covered pixel mask from Strands.counts.
    std::vector<uint8_t> hairMask(size_t(kWidth) * size_t(kHeight), 0u);
    size_t hairPixelCount = 0u;
    preview.setRawReadbackEnabled(true);
    if (!preview.render(rtSample.graph, kWidth, kHeight, "Strands.counts", true)) {
        spdlog::error("[NeuralVsLssPt] Failed to capture Strands.counts hair mask: {}", preview.lastLog());
        return 1;
    }
    {
        const auto& bytes = preview.readbackBytes();
        if (bytes.size() >= size_t(kWidth) * size_t(kHeight) * 16u) {
            for (size_t px = 0u; px < size_t(kWidth) * size_t(kHeight); ++px) {
                uint32_t count = 0u;
                std::memcpy(&count, bytes.data() + px * 16u, sizeof(uint32_t));
                if (count > 0u) {
                    hairMask[px] = 255u;
                    ++hairPixelCount;
                }
            }
        }
        std::ofstream maskOut(outDir / "hair_mask.pgm", std::ios::binary | std::ios::trunc);
        const std::string hdr = "P5\n" + std::to_string(kWidth) + " " + std::to_string(kHeight) + "\n255\n";
        maskOut.write(hdr.data(), std::streamsize(hdr.size()));
        maskOut.write(reinterpret_cast<const char*>(hairMask.data()), std::streamsize(hairMask.size()));
    }
    preview.setRawReadbackEnabled(false);

    auto* groomSub = preview.subsystemHost()->get<GroomSubsystem>();
    if (!groomSub) {
        spdlog::error("[NeuralVsLssPt] GroomSubsystem not registered");
        return 1;
    }

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    auto computeMaskedMetrics = [&](const std::vector<uint32_t>& testPx,
                                    const std::vector<uint32_t>& refPx,
                                    bool onlyHair) -> nlohmann::json {
        const auto* a = reinterpret_cast<const uint8_t*>(testPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(refPx.data());
        double sumAbs = 0.0;
        double sumSq = 0.0;
        std::array<double, 3> meanTest{0.0, 0.0, 0.0};
        std::array<double, 3> meanRef{0.0, 0.0, 0.0};
        size_t count = 0u;
        const uint32_t x0 = onlyHair ? 0u : 620u;
        const uint32_t x1 = onlyHair ? kWidth : 1300u;
        const uint32_t y0 = onlyHair ? 0u : 40u;
        const uint32_t y1 = onlyHair ? kHeight : 960u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const size_t px = size_t(y) * kWidth + x;
                if (onlyHair && hairMask[px] == 0u) { continue; }
                const size_t i = px * 4u;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const double va = double(a[i + c]) / 255.0;
                    const double vb = double(b[i + c]) / 255.0;
                    const double d = va - vb;
                    sumAbs += std::abs(d);
                    sumSq += d * d;
                    meanTest[c] += va;
                    meanRef[c] += vb;
                }
                ++count;
            }
        }
        const double inv = count > 0u ? (1.0 / double(count)) : 0.0;
        const double mae = count > 0u ? (sumAbs / double(count * 3u)) : 0.0;
        const double mse = count > 0u ? (sumSq / double(count * 3u)) : 0.0;
        const double psnr = mse > 1e-12 ? (10.0 * std::log10(1.0 / mse)) : 99.0;
        for (uint32_t c = 0u; c < 3u; ++c) {
            meanTest[c] *= inv;
            meanRef[c] *= inv;
        }
        return {
            {"pixelCount", count},
            {"psnrDb", psnr},
            {"mae", mae},
            {"rmse", std::sqrt(mse)},
            {"meanRgb", meanTest},
            {"refMeanRgb", meanRef},
        };
    };

    const bool hasCoopVec = preview.device() != nullptr && preview.device()->capabilities().cooperativeVector;
    const bool hasLss = preview.device() != nullptr && preview.device()->capabilities().rayTracingLinearSweptSpheres;
    const char* activeBackend = hasCoopVec ? "coopVec" : "portable";

    struct PresetSpec {
        const char* id;
        const char* label;
        GroomHairDyePreset preset;
    };
    const std::array<PresetSpec, 4> presets{{
        {"blonde", "HoneyBlonde", GroomHairDyePreset::HoneyBlonde},
        {"silver", "PlatinumSilver", GroomHairDyePreset::PlatinumSilver},
        {"sakura", "SakuraRose", GroomHairDyePreset::SakuraRose},
        {"midnight", "MidnightBlue", GroomHairDyePreset::MidnightBlue},
    }};

    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"cooperativeVectorSupported", hasCoopVec},
        {"hardwareLssSupported", hasLss},
        {"neuralBackend", activeBackend},
        {"hairPixelCount", hairPixelCount},
        {"ptMaxDepth", kPtDepth},
        {"ptTotalSpp", kPtSppPerFrame * kPtAccumFrames},
        {"presets", nlohmann::json::array()},
    };

    struct RtModeSpec {
        const char* id;
        const char* mode;
        const char* profile;
    };
    const std::array<RtModeSpec, 3> rtModes{{
        {"dual", "dualScattering", "balanced"},
        {"neural_balanced", "neural", "balanced"},
        {"neural_quality", "neural", "quality"},
    }};

    // Phase A: Render all 4 presets across Dual / Neural Balanced / Neural Quality on the RT graph first.
    std::map<std::string, std::map<std::string, std::vector<uint32_t>>> allRtPixels;
    std::map<std::string, std::map<std::string, nlohmann::json>> allRtTimings;
    rtSample.graph.markDirty();
    for (const PresetSpec& ps : presets) {
        groomSub->setHairAppearanceOverride(makeGroomHairDyeOverride(ps.preset));
        for (const RtModeSpec& rm : rtModes) {
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "multiScatterMode", rm.mode);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralProfile", rm.profile);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralBackend", activeBackend);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralDebugView", "none");
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralLayerStrategy", "cached");

            std::vector<double> totalV, fiberV, activeV, optBakeV;
            for (uint32_t f = 0u; f < kRtWarmup + kRtTimed; ++f) {
                const bool readback = (f + 1u == kRtWarmup + kRtTimed);
                if (!preview.render(rtSample.graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                    spdlog::error("[NeuralVsLssPt] {}_{} failed: {}", ps.id, rm.id, preview.lastLog());
                    return 1;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                    !stats.empty() && f >= kRtWarmup) {
                    const auto& st = stats.back();
                    totalV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "Fiber") {
                            fiberV.push_back(n.gpuMilliseconds);
                            for (const auto& s : n.sections) {
                                if (s.name == "StrandLightingActive") { activeV.push_back(s.gpuMilliseconds); }
                                else if (s.name == "StrandOpticalContextBake") { optBakeV.push_back(s.gpuMilliseconds); }
                            }
                        }
                    }
                }
            }
            allRtPixels[ps.id][rm.id] = preview.pixels();
            writeRgba8Ppm(outDir / (std::string(ps.id) + "_" + rm.id + ".ppm"), allRtPixels[ps.id][rm.id], kWidth, kHeight);
            allRtTimings[ps.id][rm.id] = {
                {"totalMs", medianOf(totalV)},
                {"fiberMs", medianOf(fiberV)},
                {"strandLightingActiveMs", medianOf(activeV)},
                {"opticalContextBakeMs", medianOf(optBakeV)},
            };
        }
    }

    // Phase B: Switch cleanly once to the Hardware LSS Path Tracing graph and accumulate 128 spp per preset.
    ptSample.graph.markDirty();
    for (const PresetSpec& ps : presets) {
        groomSub->setHairAppearanceOverride(makeGroomHairDyeOverride(ps.preset));

        // Reset accumulation buffer cleanly for this hair preset.
        ptSample.graph.setNodeRuntimeProperty(ptNode->id, "accumulate", false);
        ptSample.graph.setNodeRuntimeProperty(ptNode->id, "samples", 1);
        ptSample.graph.setNodeRuntimeProperty(ptNode->id, "maxDepth", int(kPtDepth));
        if (!preview.render(ptSample.graph, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[NeuralVsLssPt] {} LSS PT reset frame failed: {}", ps.id, preview.lastLog());
            return 1;
        }

        ptSample.graph.setNodeRuntimeProperty(ptNode->id, "accumulate", true);
        ptSample.graph.setNodeRuntimeProperty(ptNode->id, "samples", int(kPtSppPerFrame));
        std::vector<double> ptFrameMs;
        double ptTotalGpuMs = 0.0;
        for (uint32_t f = 0u; f < kPtAccumFrames; ++f) {
            const bool isLast = (f + 1u == kPtAccumFrames);
            if (!preview.render(ptSample.graph, kWidth, kHeight, "FinalBlit.color", isLast)) {
                spdlog::error("[NeuralVsLssPt] {} LSS PT frame {} failed: {}", ps.id, f, preview.lastLog());
                return 1;
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                !stats.empty()) {
                ptFrameMs.push_back(stats.back().gpuMilliseconds);
                ptTotalGpuMs += stats.back().gpuMilliseconds;
            }
        }
        const std::vector<uint32_t> ptRefPixels = preview.pixels();
        writeRgba8Ppm(outDir / (std::string(ps.id) + "_lss_pt_ref.ppm"), ptRefPixels, kWidth, kHeight);

        nlohmann::json entry{
            {"id", ps.id},
            {"label", ps.label},
            {"lssPtRef", {
                {"medianFrameMs", medianOf(ptFrameMs)},
                {"totalAccumGpuMs", ptTotalGpuMs},
                {"sppPerFrame", kPtSppPerFrame},
                {"accumFrames", kPtAccumFrames},
                {"totalSpp", kPtSppPerFrame * kPtAccumFrames},
                {"maxDepth", kPtDepth},
            }},
            {"modes", nlohmann::json::object()},
        };
        for (const RtModeSpec& rm : rtModes) {
            entry["modes"][rm.id] = {
                {"timings", allRtTimings[ps.id][rm.id]},
                {"hairOnly", computeMaskedMetrics(allRtPixels[ps.id][rm.id], ptRefPixels, true)},
                {"portraitRoi", computeMaskedMetrics(allRtPixels[ps.id][rm.id], ptRefPixels, false)},
            };
        }
        report["presets"].push_back(std::move(entry));
    }

    std::ofstream(outDir / "NeuralVsLssPtReport.json") << report.dump(2);
    spdlog::info("[NeuralVsLssPt] Complete:\n{}", report.dump(2));
    return 0;
}

int runFurShowcaseCapture(const std::filesystem::path& outDir, bool enableValidation, bool captureDebugViews = false)
{
    using namespace metallic;
    using namespace metallic::render;

    std::filesystem::create_directories(outDir);
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[FurShowcase] TaskSystem init failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[FurShowcase] SDL_Init failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    std::string log;
    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[FurShowcase] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, false, false)) {
        spdlog::error("[FurShowcase] Initialize preview failed: {}", preview.lastLog());
        return 1;
    }

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 2u : 6u;
    const uint32_t kTimed = enableValidation ? 2u : 12u;
    const bool hasCoopVec = preview.device() != nullptr && preview.device()->capabilities().cooperativeVector;
    const char* backend = hasCoopVec ? "coopVec" : "portable";

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"neuralBackend", backend},
        {"showcases", nlohmann::json::object()},
    };

    auto captureSample = [&](const char* sampleKey, const char* id, bool required) -> bool {
        RenderSampleLoadResult loaded;
        if (!loadBuiltInRenderSample(id, loaded, log)) {
            if (!required) {
                spdlog::info("[FurShowcase] Skipping optional '{}': {}", id, log);
                report["showcases"][sampleKey] = {{"skipped", true}, {"reason", log}};
                return true;
            }
            spdlog::error("[FurShowcase] Failed to load '{}': {}", id, log);
            return false;
        }
        scene::SceneDocument doc;
        if (!doc.load(loaded.desc.scenePath)) {
            spdlog::error("[FurShowcase] Failed to load scene: {}", loaded.desc.scenePath);
            return false;
        }
        preview.bindRuntimeScene(&doc);
        preview.setEnvironment(doc.environment());
        preview.setLighting(doc.lighting());

        auto* fiberNode = loaded.graph.findNode("Fiber");
        if (!fiberNode) {
            spdlog::error("[FurShowcase] Missing Fiber node in '{}'", id);
            return false;
        }
        if (auto* vb = loaded.graph.findNode("VBuffer")) { vb->properties["temporalJitter"] = false; }
        if (auto* st = loaded.graph.findNode("Strands")) { st->properties["temporalJitter"] = false; }
        if (auto* res = loaded.graph.findNode("Resolve")) { res->properties["temporalAA"] = false; }
        loaded.graph.markDirty();

        struct ModeSpec { const char* tag; const char* mode; const char* profile; };
        const std::array<ModeSpec, 4> modes{{
            {"dual", "dualScattering", "balanced"},
            {"neural_balanced", "neural", "balanced"},
            {"neural_quality", "neural", "quality"},
            {"split_balanced", "splitCompare", "balanced"},
        }};

        nlohmann::json sampleReport = nlohmann::json::object();
        for (const ModeSpec& m : modes) {
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "multiScatterMode", m.mode);
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralProfile", m.profile);
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralBackend", backend);
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralLayerStrategy", "cached");
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralSplitPos", 0.50);
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralDebugView", "none");

            std::vector<double> totalV, fiberV, activeV, lutV;
            for (uint32_t f = 0u; f < kWarmup + kTimed; ++f) {
                const bool readback = (f + 1u == kWarmup + kTimed);
                if (!preview.render(loaded.graph, kWidth, kHeight, loaded.desc.previewOutput, readback)) {
                    spdlog::error("[FurShowcase] {}_{} render failed: {}", sampleKey, m.tag, preview.lastLog());
                    return false;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                    !stats.empty() && f >= kWarmup) {
                    const auto& st = stats.back();
                    totalV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "Fiber") {
                            fiberV.push_back(n.gpuMilliseconds);
                            for (const auto& sc : n.sections) {
                                if (sc.name == "StrandLightingActive") { activeV.push_back(sc.gpuMilliseconds); }
                                else if (sc.name == "StrandOpticalContextBake") { lutV.push_back(sc.gpuMilliseconds); }
                            }
                        }
                    }
                }
            }
            const std::string outName = std::string(sampleKey) + "_" + m.tag + ".ppm";
            writeRgba8Ppm(outDir / outName, preview.pixels(), kWidth, kHeight);
            sampleReport[m.tag] = {
                {"totalMs", medianOf(totalV)},
                {"fiberMs", medianOf(fiberV)},
                {"strandLightingActiveMs", medianOf(activeV)},
                {"opticalContextBakeMs", medianOf(lutV)},
            };
        }
        if (captureDebugViews) {
            constexpr std::array<const char*, 6> kDebugViews{{
                "tauLight", "tauNear", "tauAvg", "phiMs", "psiEnv", "diffHeatmap"
            }};
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "multiScatterMode", "neural");
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralProfile", "balanced");
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralBackend", backend);
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralLayerStrategy", "cached");
            for (const char* dbg : kDebugViews) {
                loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralDebugView", dbg);
                if (!preview.render(loaded.graph, kWidth, kHeight, loaded.desc.previewOutput, false) ||
                    !preview.render(loaded.graph, kWidth, kHeight, loaded.desc.previewOutput, true)) {
                    spdlog::error("[FurShowcase] {}_{} debug render failed: {}", sampleKey, dbg, preview.lastLog());
                    return false;
                }
                writeRgba8Ppm(outDir / (std::string(sampleKey) + "_debug_" + dbg + ".ppm"),
                              preview.pixels(), kWidth, kHeight);
            }
            loaded.graph.setNodeRuntimeProperty(fiberNode->id, "neuralDebugView", "none");
        }
        report["showcases"][sampleKey] = std::move(sampleReport);
        return true;
    };

    if (!captureSample("fur_library", kFurLibrarySampleId, true)) { return 1; }
    if (!captureSample("orange_tabby", kOrangeTabbyNeuralSampleId, false)) { return 1; }

    std::ofstream(outDir / "FurShowcaseReport.json") << report.dump(2);
    spdlog::info("[FurShowcase] Complete:\n{}", report.dump(2));
    return 0;
}

int runOrangeTabbyVsLssPtCompare(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::filesystem::create_directories(outDir);
    std::string log;
    RenderSampleLoadResult rtSample;
    RenderSampleLoadResult lumenSample;
    RenderSampleLoadResult ptSample;
    if (!loadBuiltInRenderSample(kOrangeTabbyNeuralSampleId, rtSample, log) ||
        !loadBuiltInRenderSample(kOrangeTabbyNeuralLumenSampleId, lumenSample, log) ||
        !loadBuiltInRenderSample(kPathTracingLssSampleId, ptSample, log)) {
        spdlog::error("[FurVsLssPt] Failed to load built-in samples: {}", log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(rtSample.desc.scenePath)) {
        spdlog::error("[FurVsLssPt] Failed to load scene: {}", rtSample.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[FurVsLssPt] TaskSystem init failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[FurVsLssPt] SDL_Init failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[FurVsLssPt] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, true, false)) {
        spdlog::error("[FurVsLssPt] Initialize preview (RayQuery) failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());

    // SceneFiberPath evaluates punctual + celestial + environment lights (not LTC rectLights).
    // Convert OrangeTabby's 3 studio rectLights (North window, Bounce, Study window) into
    // photometrically equivalent wide softbox spot lights (I = luminance * area) so RT Strands
    // and Hardware LSS PT share 100% identical direct illumination on both cat fur and Bogu shelf.
    scene::LightingSettings matchedLighting = document.lighting();
    uint64_t nextSpotId = 91001u;
    for (const scene::RectLight& rl : matchedLighting.rectLights) {
        if (!rl.enabled || rl.luminance <= 0.0f) { continue; }
        const float area = std::max(rl.width * rl.height, 1e-4f);
        scene::PunctualLight sp{};
        sp.stableId = nextSpotId++;
        sp.name = rl.name.empty() ? "MatchedSoftboxSpot" : (rl.name + " (MatchedSpot)");
        sp.enabled = true;
        sp.position = rl.position;
        sp.direction = rl.direction;
        sp.properties.type = "spot";
        sp.properties.color = rl.color;
        sp.properties.intensity = rl.luminance * area;
        sp.properties.intensityUnit = scene::LightUnit::Candela;
        sp.properties.range = rl.range;
        sp.properties.innerConeAngle = 0.65f;
        sp.properties.outerConeAngle = 1.25f;
        matchedLighting.lights.push_back(sp);
    }
    matchedLighting.rectLights.clear();
    preview.setLighting(matchedLighting);

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kRtWarmup = enableValidation ? 2u : 6u;
    const uint32_t kRtTimed = enableValidation ? 2u : 12u;
    const uint32_t kLumenWarmup = enableValidation ? 4u : 24u;
    const uint32_t kLumenTimed = enableValidation ? 2u : 12u;
    const uint32_t kPtDepth = enableValidation ? 8u : 24u;
    const uint32_t kPtSppPerFrame = enableValidation ? 2u : 4u;
    const uint32_t kPtAccumFrames = enableValidation ? 4u : 32u; // 128 spp total in release

    // Strip dynamic sim nodes from PT so SceneAS & PathTrace trace static rest-pose 327K strands
    // with linear FP32 accumulation, matching OrangeTabby's rest-pose RT graph.
    for (const char* name : {"DeformScalp", "SimGuides", "InterpStrands"}) {
        if (const auto* n = ptSample.graph.findNode(name)) {
            ptSample.graph.removeNode(n->id);
        }
    }

    auto* vbNode = rtSample.graph.findNode("VBuffer");
    auto* stNode = rtSample.graph.findNode("Strands");
    auto* resNode = rtSample.graph.findNode("Resolve");
    auto* fiberNode = rtSample.graph.findNode("Fiber");
    auto* lumenVbNode = lumenSample.graph.findNode("VBuffer");
    auto* lumenStNode = lumenSample.graph.findNode("Strands");
    auto* lumenResNode = lumenSample.graph.findNode("Resolve");
    auto* lumenSssNode = lumenSample.graph.findNode("SkinSSS");
    auto* lumenFiberNode = lumenSample.graph.findNode("Fiber");
    auto* sceneAsNode = ptSample.graph.findNode("SceneAS");
    auto* ptNode = ptSample.graph.findNode("PathTrace");
    if (!vbNode || !stNode || !fiberNode || !lumenVbNode || !lumenStNode || !lumenFiberNode || !sceneAsNode || !ptNode) {
        spdlog::error("[FurVsLssPt] Required pass node missing");
        return 1;
    }

    vbNode->properties["temporalJitter"] = false;
    stNode->properties["temporalJitter"] = false;
    if (resNode) { resNode->properties["temporalAA"] = false; }

    lumenVbNode->properties["temporalJitter"] = false;
    lumenStNode->properties["temporalJitter"] = false;
    if (lumenResNode) { lumenResNode->properties["temporalAA"] = false; }
    if (!lumenSample.graph.viewProperties().empty()) {
        RenderGraphProperties lumenView = lumenSample.graph.viewProperties();
        lumenView["temporalJitter"] = false;
        lumenSample.graph.setViewProperties(std::move(lumenView));
    }

    sceneAsNode->properties["path"] = rtSample.desc.scenePath;
    ptNode->properties["path"] = rtSample.desc.scenePath;
    if (vbNode->properties.contains("camera")) {
        sceneAsNode->properties["camera"] = vbNode->properties["camera"];
        ptNode->properties["camera"] = vbNode->properties["camera"];
    }
    ptNode->properties["maxDepth"] = int(kPtDepth);
    ptNode->properties["samples"] = int(kPtSppPerFrame);
    ptNode->properties["accumulate"] = true;
    rtSample.graph.markDirty();
    lumenSample.graph.markDirty();
    ptSample.graph.markDirty();

    // Capture pixel-exact fur mask from Strands.counts.
    std::vector<uint8_t> furMask(size_t(kWidth) * size_t(kHeight), 0u);
    size_t furPixelCount = 0u;
    preview.setRawReadbackEnabled(true);
    if (!preview.render(rtSample.graph, kWidth, kHeight, "Strands.counts", true)) {
        spdlog::error("[FurVsLssPt] Failed to capture Strands.counts fur mask: {}", preview.lastLog());
        return 1;
    }
    {
        const auto& bytes = preview.readbackBytes();
        if (bytes.size() >= size_t(kWidth) * size_t(kHeight) * 16u) {
            for (size_t px = 0u; px < size_t(kWidth) * size_t(kHeight); ++px) {
                uint32_t count = 0u;
                std::memcpy(&count, bytes.data() + px * 16u, sizeof(uint32_t));
                if (count > 0u) {
                    furMask[px] = 255u;
                    ++furPixelCount;
                }
            }
        }
        std::ofstream maskOut(outDir / "fur_mask.pgm", std::ios::binary | std::ios::trunc);
        const std::string hdr = "P5\n" + std::to_string(kWidth) + " " + std::to_string(kHeight) + "\n255\n";
        maskOut.write(hdr.data(), std::streamsize(hdr.size()));
        maskOut.write(reinterpret_cast<const char*>(furMask.data()), std::streamsize(furMask.size()));
    }
    preview.setRawReadbackEnabled(false);

    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    auto computeRegionMetrics = [&](const std::vector<uint32_t>& testPx,
                                    const std::vector<uint32_t>& refPx,
                                    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                    bool onlyFur) -> nlohmann::json {
        const auto* a = reinterpret_cast<const uint8_t*>(testPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(refPx.data());
        double sumAbs = 0.0;
        double sumSq = 0.0;
        std::array<double, 3> meanTest{0.0, 0.0, 0.0};
        std::array<double, 3> meanRef{0.0, 0.0, 0.0};
        size_t count = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const size_t px = size_t(y) * kWidth + x;
                if (onlyFur && furMask[px] == 0u) { continue; }
                const size_t i = px * 4u;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const double va = double(a[i + c]) / 255.0;
                    const double vb = double(b[i + c]) / 255.0;
                    const double d = va - vb;
                    sumAbs += std::abs(d);
                    sumSq += d * d;
                    meanTest[c] += va;
                    meanRef[c] += vb;
                }
                ++count;
            }
        }
        const double inv = count > 0u ? (1.0 / double(count)) : 0.0;
        const double mae = count > 0u ? (sumAbs / double(count * 3u)) : 0.0;
        const double mse = count > 0u ? (sumSq / double(count * 3u)) : 0.0;
        const double psnr = mse > 1e-12 ? (10.0 * std::log10(1.0 / mse)) : 99.0;
        for (uint32_t c = 0u; c < 3u; ++c) {
            meanTest[c] *= inv;
            meanRef[c] *= inv;
        }
        return {
            {"pixelCount", count},
            {"psnrDb", psnr},
            {"mae", mae},
            {"rmse", std::sqrt(mse)},
            {"meanRgb", meanTest},
            {"refMeanRgb", meanRef},
        };
    };

    const bool hasCoopVec = preview.device() != nullptr && preview.device()->capabilities().cooperativeVector;
    const bool hasLss = preview.device() != nullptr && preview.device()->capabilities().rayTracingLinearSweptSpheres;
    const char* activeBackend = hasCoopVec ? "coopVec" : "portable";

    struct ConfigSpec {
        const char* id;
        double envIntensity;
        double envSpecularScale;
        double envMultiScatterScale;
        double sceneLightScale;
        double strandVariation;
    };
    const std::array<ConfigSpec, 2> configs{{
        {"photometric", 1.0, 1.0, 1.0, 1.0, 0.0},
        {"authored", 0.70, 0.72, 0.79, 0.98, 0.24},
    }};

    struct RtModeSpec {
        const char* id;
        const char* mode;
        const char* profile;
        bool useLumen;
    };
    const std::array<RtModeSpec, 6> rtModes{{
        {"dual", "dualScattering", "balanced", false},
        {"neural_balanced", "neural", "balanced", false},
        {"neural_quality", "neural", "quality", false},
        {"lumen_dual", "dualScattering", "balanced", true},
        {"lumen_neural_balanced", "neural", "balanced", true},
        {"lumen_neural_quality", "neural", "quality", true},
    }};

    // Phase A1: Capture IBL-only RT modes under both strict photometric-match and authored settings.
    std::map<std::string, std::map<std::string, std::vector<uint32_t>>> allRtPixels;
    std::map<std::string, std::map<std::string, nlohmann::json>> allRtTimings;
    rtSample.graph.markDirty();
    for (const ConfigSpec& cfg : configs) {
        rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "envIntensity", cfg.envIntensity);
        rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "envSpecularScale", cfg.envSpecularScale);
        rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "envMultiScatterScale", cfg.envMultiScatterScale);
        rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "sceneLightScale", cfg.sceneLightScale);
        rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "strandVariation", cfg.strandVariation);

        for (const RtModeSpec& rm : rtModes) {
            if (rm.useLumen) { continue; }
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "multiScatterMode", rm.mode);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralProfile", rm.profile);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralBackend", activeBackend);
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralDebugView", "none");
            rtSample.graph.setNodeRuntimeProperty(fiberNode->id, "neuralLayerStrategy", "cached");

            std::vector<double> totalV, fiberV, activeV, optBakeV;
            for (uint32_t f = 0u; f < kRtWarmup + kRtTimed; ++f) {
                const bool readback = (f + 1u == kRtWarmup + kRtTimed);
                if (!preview.render(rtSample.graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                    spdlog::error("[FurVsLssPt] {}_{} failed: {}", cfg.id, rm.id, preview.lastLog());
                    return 1;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                    !stats.empty() && f >= kRtWarmup) {
                    const auto& st = stats.back();
                    totalV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "Fiber") {
                            fiberV.push_back(n.gpuMilliseconds);
                            for (const auto& s : n.sections) {
                                if (s.name == "StrandLightingActive") { activeV.push_back(s.gpuMilliseconds); }
                                else if (s.name == "StrandOpticalContextBake") { optBakeV.push_back(s.gpuMilliseconds); }
                            }
                        }
                    }
                }
            }
            allRtPixels[cfg.id][rm.id] = preview.pixels();
            writeRgba8Ppm(outDir / (std::string("tabby_") + cfg.id + "_" + rm.id + ".ppm"),
                          allRtPixels[cfg.id][rm.id], kWidth, kHeight);
            allRtTimings[cfg.id][rm.id] = {
                {"totalMs", medianOf(totalV)},
                {"fiberMs", medianOf(fiberV)},
                {"strandLightingActiveMs", medianOf(activeV)},
                {"opticalContextBakeMs", medianOf(optBakeV)},
            };
        }
    }

    // Phase A2: Switch once to HWRT Lumen GI graph (auto SurfaceCache + multi-bounce Radiosity +
    // World Radiance Cache + TranslucencyVolume + ReSTIR opaque GI + VSM) and capture all 3 modes.
    lumenSample.graph.markDirty();
    bool lumenWarmedUp = false;
    for (const ConfigSpec& cfg : configs) {
        const bool isPhotometric = std::string_view(cfg.id) == "photometric";
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "envIntensity", isPhotometric ? 1.0 : cfg.envIntensity);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "envSpecularScale", isPhotometric ? 1.0 : cfg.envSpecularScale);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "envTransmissionScale", 1.0);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "envMultiScatterScale", isPhotometric ? 1.0 : cfg.envMultiScatterScale);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "sceneLightScale", isPhotometric ? 1.0 : cfg.sceneLightScale);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "strandVariation", cfg.strandVariation);
        lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "lumenGiIntensity", 1.0);
        if (lumenSssNode) {
            lumenSample.graph.setNodeRuntimeProperty(lumenSssNode->id, "lumenIndirectScale", 1.0);
            lumenSample.graph.setNodeRuntimeProperty(lumenSssNode->id, "contactShadowStrength", isPhotometric ? 0.0 : 0.26);
        }

        for (const RtModeSpec& rm : rtModes) {
            if (!rm.useLumen) { continue; }
            lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "multiScatterMode", rm.mode);
            lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "neuralProfile", rm.profile);
            lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "neuralBackend", activeBackend);
            lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "neuralDebugView", "none");
            lumenSample.graph.setNodeRuntimeProperty(lumenFiberNode->id, "neuralLayerStrategy", "cached");

            // Converge Radiosity + WRC + ReSTIR Temporal history thoroughly on the first Lumen pass;
            // subsequent Fiber-only mode switches preserve the exact converged Lumen GI state.
            const uint32_t warmupFrames = lumenWarmedUp ? kRtWarmup : kLumenWarmup;
            std::vector<double> totalV, fiberV, activeV, optBakeV;
            std::vector<double> surfCacheV, radiosityV, rcV, tvV, gatherV, temporalV, shadowsV;
            for (uint32_t f = 0u; f < warmupFrames + kLumenTimed; ++f) {
                const bool readback = (f + 1u == warmupFrames + kLumenTimed);
                if (!preview.render(lumenSample.graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                    spdlog::error("[FurVsLssPt] {}_{} failed: {}", cfg.id, rm.id, preview.lastLog());
                    return 1;
                }
                std::vector<RenderGraphExecutionStats> stats;
                if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                    !stats.empty() && f >= warmupFrames) {
                    const auto& st = stats.back();
                    totalV.push_back(st.gpuMilliseconds);
                    for (const auto& n : st.nodes) {
                        if (n.name == "Fiber") {
                            fiberV.push_back(n.gpuMilliseconds);
                            for (const auto& s : n.sections) {
                                if (s.name == "StrandLightingActive") { activeV.push_back(s.gpuMilliseconds); }
                                else if (s.name == "StrandOpticalContextBake") { optBakeV.push_back(s.gpuMilliseconds); }
                            }
                        } else if (n.name == "SurfaceCache") { surfCacheV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Radiosity") { radiosityV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "RadianceCache") { rcV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "TranslucencyVolume") { tvV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Gather") { gatherV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Temporal") { temporalV.push_back(n.gpuMilliseconds); }
                        else if (n.name == "Shadows") { shadowsV.push_back(n.gpuMilliseconds); }
                    }
                }
            }
            lumenWarmedUp = true;
            allRtPixels[cfg.id][rm.id] = preview.pixels();
            writeRgba8Ppm(outDir / (std::string("tabby_") + cfg.id + "_" + rm.id + ".ppm"),
                          allRtPixels[cfg.id][rm.id], kWidth, kHeight);
            allRtTimings[cfg.id][rm.id] = {
                {"totalMs", medianOf(totalV)},
                {"fiberMs", medianOf(fiberV)},
                {"strandLightingActiveMs", medianOf(activeV)},
                {"opticalContextBakeMs", medianOf(optBakeV)},
                {"surfaceCacheMs", medianOf(surfCacheV)},
                {"radiosityMs", medianOf(radiosityV)},
                {"radianceCacheMs", medianOf(rcV)},
                {"translucencyVolumeMs", medianOf(tvV)},
                {"gatherMs", medianOf(gatherV)},
                {"temporalMs", medianOf(temporalV)},
                {"shadowsMs", medianOf(shadowsV)},
            };
        }
    }

    // Phase B: Switch once to Hardware LSS Path Tracing and accumulate 128 spp (24 bounces).
    ptSample.graph.markDirty();
    ptSample.graph.setNodeRuntimeProperty(ptNode->id, "accumulate", false);
    ptSample.graph.setNodeRuntimeProperty(ptNode->id, "samples", 1);
    ptSample.graph.setNodeRuntimeProperty(ptNode->id, "maxDepth", int(kPtDepth));
    if (!preview.render(ptSample.graph, kWidth, kHeight, "FinalBlit.color", false)) {
        spdlog::error("[FurVsLssPt] LSS PT reset frame failed: {}", preview.lastLog());
        return 1;
    }

    ptSample.graph.setNodeRuntimeProperty(ptNode->id, "accumulate", true);
    ptSample.graph.setNodeRuntimeProperty(ptNode->id, "samples", int(kPtSppPerFrame));
    std::vector<double> ptFrameMs;
    double ptTotalGpuMs = 0.0;
    for (uint32_t f = 0u; f < kPtAccumFrames; ++f) {
        const bool isLast = (f + 1u == kPtAccumFrames);
        if (!preview.render(ptSample.graph, kWidth, kHeight, "FinalBlit.color", isLast)) {
            spdlog::error("[FurVsLssPt] LSS PT frame {} failed: {}", f, preview.lastLog());
            return 1;
        }
        std::vector<RenderGraphExecutionStats> stats;
        if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
            !stats.empty()) {
            ptFrameMs.push_back(stats.back().gpuMilliseconds);
            ptTotalGpuMs += stats.back().gpuMilliseconds;
        }
    }
    const std::vector<uint32_t> ptRefPixels = preview.pixels();
    writeRgba8Ppm(outDir / "tabby_lss_pt_ref.ppm", ptRefPixels, kWidth, kHeight);

    nlohmann::json report{
        {"scene", rtSample.desc.scenePath},
        {"width", kWidth},
        {"height", kHeight},
        {"validation", enableValidation},
        {"cooperativeVectorSupported", hasCoopVec},
        {"hardwareLssSupported", hasLss},
        {"neuralBackend", activeBackend},
        {"furPixelCount", furPixelCount},
        {"lssPtRef", {
            {"medianFrameMs", medianOf(ptFrameMs)},
            {"totalAccumGpuMs", ptTotalGpuMs},
            {"sppPerFrame", kPtSppPerFrame},
            {"accumFrames", kPtAccumFrames},
            {"totalSpp", kPtSppPerFrame * kPtAccumFrames},
            {"maxDepth", kPtDepth},
        }},
        {"configs", nlohmann::json::object()},
    };

    for (const ConfigSpec& cfg : configs) {
        nlohmann::json cfgModes = nlohmann::json::object();
        for (const RtModeSpec& rm : rtModes) {
            const auto& px = allRtPixels[cfg.id][rm.id];
            cfgModes[rm.id] = {
                {"timings", allRtTimings[cfg.id][rm.id]},
                {"furOnly", computeRegionMetrics(px, ptRefPixels, 0u, 0u, kWidth, kHeight, true)},
                {"catRoi", computeRegionMetrics(px, ptRefPixels, 740u, 160u, 1380u, 980u, false)},
                {"faceCheeksFur", computeRegionMetrics(px, ptRefPixels, 780u, 180u, 1080u, 360u, true)},
                {"bodyChestTailFur", computeRegionMetrics(px, ptRefPixels, 740u, 360u, 1380u, 980u, true)},
            };
        }
        report["configs"][cfg.id] = std::move(cfgModes);
    }

    std::ofstream(outDir / "OrangeTabbyVsLssPtReport.json") << report.dump(2);
    spdlog::info("[FurVsLssPt] Complete:\n{}", report.dump(2));
    return 0;
}

int runNeuralOnlineAndLssVerification(const std::filesystem::path& outDir, bool enableValidation)
{
    using namespace metallic;
    using namespace metallic::render;

    std::filesystem::create_directories(outDir);
    std::string log;
    RenderSampleLoadResult loaded;
    if (!loadBuiltInRenderSample(kNeuralLssGroomSampleId, loaded, log)) {
        spdlog::error("[NeuralV4Lss] Failed to load sample '{}': {}", kNeuralLssGroomSampleId, log);
        return 1;
    }

    scene::SceneDocument document;
    if (!document.load(loaded.desc.scenePath)) {
        spdlog::error("[NeuralV4Lss] Failed to load scene: {}", loaded.desc.scenePath);
        return 1;
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) {
        spdlog::error("[NeuralV4Lss] TaskSystem init failed: {}", taskInit.error().message);
        return 1;
    }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[NeuralV4Lss] SDL_Init failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[NeuralV4Lss] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(enableValidation, true, false)) {
        spdlog::error("[NeuralV4Lss] Initialize preview (RayQuery) failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    if (auto* vb = loaded.graph.findNode("VBuffer")) { vb->properties["temporalJitter"] = false; }
    if (auto* st = loaded.graph.findNode("Strands")) { st->properties["temporalJitter"] = false; }
    if (auto* sim = loaded.graph.findNode("SimGuides")) {
        sim->properties["wind"] = nlohmann::json::array({0.0, 0.0, 0.0});
        sim->properties["windTurbulence"] = 0.0;
        sim->properties["gravity"] = nlohmann::json::array({0.0, 0.0, 0.0});
    }
    if (auto* res = loaded.graph.findNode("Resolve")) { res->properties["temporalAA"] = false; }
    auto* fiber = loaded.graph.findNode("Fiber");
    if (!fiber) {
        spdlog::error("[NeuralV4Lss] Missing Fiber node");
        return 1;
    }
    loaded.graph.markDirty();

    constexpr uint32_t kWidth = 1920u;
    constexpr uint32_t kHeight = 1080u;
    const uint32_t kWarmup = enableValidation ? 2u : 8u;
    const uint32_t kTimed = enableValidation ? 2u : 16u;

    const auto& caps = preview.device()->capabilities();
    auto medianOf = [](std::vector<double> values) -> double {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2u;
        return (values.size() & 1u) ? values[mid] : 0.5 * (values[mid - 1u] + values[mid]);
    };

    auto runTimed = [&](const char* tag, auto&& setup, uint32_t frames) -> nlohmann::json {
        setup();
        std::vector<double> totalV, fiberV, lssV, trainV, activeV, optBakeV;
        for (uint32_t f = 0u; f < frames; ++f) {
            const bool readback = (f + 1u == frames);
            if (!preview.render(loaded.graph, kWidth, kHeight, "FinalBlit.color", readback)) {
                spdlog::error("[NeuralV4Lss] '{}' frame {} failed: {}", tag, f, preview.lastLog());
                return nlohmann::json{{"error", preview.lastLog()}};
            }
            std::vector<RenderGraphExecutionStats> stats;
            if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) &&
                !stats.empty() && f + kTimed >= frames) {
                const auto& st = stats.back();
                totalV.push_back(st.gpuMilliseconds);
                for (const auto& n : st.nodes) {
                    if (n.name == "Fiber") {
                        fiberV.push_back(n.gpuMilliseconds);
                        for (const auto& s : n.sections) {
                            if (s.name == "StrandLssShadows") { lssV.push_back(s.gpuMilliseconds); }
                            else if (s.name == "StrandNeuralOnlineTrain") { trainV.push_back(s.gpuMilliseconds); }
                            else if (s.name == "StrandLightingActive") { activeV.push_back(s.gpuMilliseconds); }
                            else if (s.name == "StrandOpticalContextBake") { optBakeV.push_back(s.gpuMilliseconds); }
                        }
                    }
                }
            }
        }
        writeRgba8Ppm(outDir / (std::string(tag) + ".ppm"), preview.pixels(), kWidth, kHeight);
        return {
            {"totalMs", medianOf(totalV)},
            {"fiberMs", medianOf(fiberV)},
            {"lssShadowsMs", medianOf(lssV)},
            {"onlineTrainMs", medianOf(trainV)},
            {"strandLightingActiveMs", medianOf(activeV)},
            {"opticalContextBakeMs", medianOf(optBakeV)},
        };
    };

    const char* backend = caps.cooperativeVector ? "coopVec" : "portable";
    nlohmann::json report{
        {"width", kWidth},
        {"height", kHeight},
        {"cooperativeVector", caps.cooperativeVector},
        {"cooperativeVectorTraining", caps.cooperativeVectorTraining},
        {"rayTracingLinearSweptSpheres", caps.rayTracingLinearSweptSpheres},
        {"runs", nlohmann::json::object()},
    };

    report["runs"]["neural_dom_balanced"] = runTimed("neural_dom_balanced", [&] {
        loaded.graph.setNodeRuntimeProperty(fiber->id, "multiScatterMode", "neural");
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralProfile", "balanced");
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralBackend", backend);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "shadowMode", "deepOpacityMap");
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineTrain", false);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralDebugView", "none");
    }, kWarmup + kTimed);

    report["runs"]["neural_lss_st_balanced"] = runTimed("neural_lss_st_balanced", [&] {
        loaded.graph.setNodeRuntimeProperty(fiber->id, "shadowMode", "lssRayQuery");
        loaded.graph.setNodeRuntimeProperty(fiber->id, "lssFilterMode", "spatiotemporal");
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralRimMs", true);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineTrain", false);
    }, kWarmup + kTimed);

    const std::vector<uint32_t> baseLssPx = preview.pixels();

    report["runs"]["debug_lssShadow"] = runTimed("debug_lssShadow", [&] {
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralDebugView", "lssShadow");
    }, 3u);
    report["runs"]["debug_signedBack"] = runTimed("debug_signedBack", [&] {
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralDebugView", "signedBack");
    }, 3u);
    loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralDebugView", "none");

    if (caps.cooperativeVector && caps.cooperativeVectorTraining && caps.rayQuery) {
        const std::filesystem::path exportFile = outDir / "HairMs_Balanced_OnlineAdapted.nmmlp.bin";
        const uint32_t trainSteps = enableValidation ? 6u : 24u;
        report["runs"]["neural_lss_online_train"] = runTimed("neural_lss_online_train", [&] {
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineTrain", true);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlinePaused", false);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineUseAdapted", true);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineSamples", 4096);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineMaxBounces", 16);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineSteps", int(trainSteps));
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineLearningRate", 5e-4);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineAnchorLambda", 1e-3);
            loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineExportPath", "");
        }, trainSteps);
        const std::vector<uint32_t> adaptedPx = preview.pixels();

        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlinePaused", true);
        loaded.graph.setNodeRuntimeProperty(fiber->id, "neuralOnlineExportPath", exportFile.string());
        if (!preview.render(loaded.graph, kWidth, kHeight, "FinalBlit.color", false)) {
            spdlog::error("[NeuralV4Lss] Online export frame failed: {}", preview.lastLog());
            return 1;
        }
        double maeDiff = 0.0;
        const size_t nPx = std::min(baseLssPx.size(), adaptedPx.size());
        const auto* a = reinterpret_cast<const uint8_t*>(baseLssPx.data());
        const auto* b = reinterpret_cast<const uint8_t*>(adaptedPx.data());
        for (size_t i = 0; i < nPx; ++i) {
            for (int c = 0; c < 3; ++c) {
                maeDiff += std::abs(double(b[i * 4u + c]) - double(a[i * 4u + c])) / 255.0;
            }
        }
        if (nPx > 0u) { maeDiff /= double(nPx * 3u); }
        report["onlineTrainSummary"] = {
            {"steps", trainSteps},
            {"baseVsAdaptedMae8", maeDiff},
            {"exportedPath", exportFile.string()},
            {"exportedExists", std::filesystem::is_regular_file(exportFile)},
        };
    }

    std::ofstream(outDir / "NeuralV4LssOnlineReport.json") << report.dump(2);
    spdlog::info("[NeuralV4Lss] Complete:\n{}", report.dump(2));
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;
    const char* sampleId = kDefaultGroomSampleId;
    std::string scenePath;
    std::string hdriPath;
    std::filesystem::path benchmarkOutDir;
    std::filesystem::path benchmarkP1OutDir;
    std::filesystem::path benchmarkP2OutDir;
    std::filesystem::path testCloseupOutDir;
    std::filesystem::path capturePortraitOutDir;
    std::filesystem::path compareFlagshipOutDir;
    std::filesystem::path benchmarkNeuralOutDir;
    std::filesystem::path compareNeuralPtOutDir;
    std::filesystem::path testNeuralOnlineOutDir;
    std::filesystem::path compareFurPtOutDir;
    std::filesystem::path captureFurOutDir;
    bool captureFurDebug = false;
    std::filesystem::path testDlssNrOutDir;
    bool benchmarkValidation = false;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;

    for (int index = 1; index < argc; ++index) {
        if (warmupOptions.consume(argv[index])) { continue; }
        const int nsightArgument = nsightOptions.consume(argc, argv, index);
        if (nsightArgument < 0) { return 1; }
        if (nsightArgument > 0) { continue; }
        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
        if (argument == "--dlss") {
            sampleId = kDlssGroomSampleId;
            continue;
        }
        if (argument == "--neural-lss") {
            sampleId = kNeuralLssGroomSampleId;
            continue;
        }
        if (argument == "--lumen") {
            sampleId = kLumenGroomSampleId;
            continue;
        }
        if (argument == "--lumen-dlss") {
            sampleId = kLumenDlssGroomSampleId;
            continue;
        }
        if (argument == "--lumen-dlss-nr") {
            sampleId = kLumenDlssNrGroomSampleId;
            continue;
        }
        if (argument == "--gallery") {
            sampleId = kGalleryGroomSampleId;
            continue;
        }
        if (argument == "--fur-gallery") {
            sampleId = kFurLibrarySampleId;
            continue;
        }
        if (argument == "--fur-tabby") {
            sampleId = kOrangeTabbyNeuralSampleId;
            continue;
        }
        if (argument == "--fur-tabby-lumen") {
            sampleId = kOrangeTabbyNeuralLumenSampleId;
            continue;
        }
        if (argument == "--scene") {
            if (index + 1 >= argc) {
                spdlog::error("Missing path after --scene");
                printUsage();
                return 1;
            }
            scenePath = argv[++index];
            continue;
        }
        if (argument == "--hdri") {
            if (index + 1 >= argc) {
                spdlog::error("Missing path after --hdri");
                printUsage();
                return 1;
            }
            hdriPath = argv[++index];
            continue;
        }
        if (argument == "--benchmark") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --benchmark");
                printUsage();
                return 1;
            }
            benchmarkOutDir = argv[++index];
            continue;
        }
        if (argument == "--benchmark-p1") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --benchmark-p1");
                printUsage();
                return 1;
            }
            benchmarkP1OutDir = argv[++index];
            continue;
        }
        if (argument == "--benchmark-p2") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --benchmark-p2");
                printUsage();
                return 1;
            }
            benchmarkP2OutDir = argv[++index];
            continue;
        }
        if (argument == "--test-closeup") {
            if (index + 1 >= argc) { return 1; }
            testCloseupOutDir = argv[++index];
            continue;
        }
        if (argument == "--capture-portrait") {
            if (index + 1 >= argc) { return 1; }
            capturePortraitOutDir = argv[++index];
            continue;
        }
        if (argument == "--compare-flagship") {
            if (index + 1 >= argc) { return 1; }
            compareFlagshipOutDir = argv[++index];
            continue;
        }
        if (argument == "--benchmark-neural") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --benchmark-neural");
                printUsage();
                return 1;
            }
            benchmarkNeuralOutDir = argv[++index];
            continue;
        }
        if (argument == "--compare-neural-pt") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --compare-neural-pt");
                printUsage();
                return 1;
            }
            compareNeuralPtOutDir = argv[++index];
            continue;
        }
        if (argument == "--test-neural-online") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --test-neural-online");
                printUsage();
                return 1;
            }
            testNeuralOnlineOutDir = argv[++index];
            continue;
        }
        if (argument == "--compare-fur-pt") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --compare-fur-pt");
                printUsage();
                return 1;
            }
            compareFurPtOutDir = argv[++index];
            continue;
        }
        if (argument == "--capture-fur") {
            if (index + 1 >= argc) {
                spdlog::error("Missing output directory after --capture-fur");
                printUsage();
                return 1;
            }
            captureFurOutDir = argv[++index];
            continue;
        }
        if (argument == "--fur-debug") {
            captureFurDebug = true;
            continue;
        }
        if (argument == "--test-dlss-nr") {
            if (index + 1 >= argc) { return 1; }
            testDlssNrOutDir = argv[++index];
            continue;
        }
        if (argument == "--validation") {
            benchmarkValidation = true;
            continue;
        }
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }

        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    if (!benchmarkOutDir.empty()) {
        return runGroomBenchmark(benchmarkOutDir, benchmarkValidation);
    }
    if (!benchmarkP1OutDir.empty()) {
        return runGroomP1Benchmark(benchmarkP1OutDir, benchmarkValidation);
    }
    if (!benchmarkP2OutDir.empty()) {
        return runGroomP2Benchmark(benchmarkP2OutDir, benchmarkValidation);
    }
    if (!testCloseupOutDir.empty()) {
        return runCloseupTest(testCloseupOutDir, benchmarkValidation);
    }
    if (!capturePortraitOutDir.empty()) {
        return runPortraitLookDevCapture(capturePortraitOutDir, benchmarkValidation, scenePath);
    }
    if (!compareFlagshipOutDir.empty()) {
        return runFlagshipLumenVsPtCompare(compareFlagshipOutDir, benchmarkValidation);
    }
    if (!benchmarkNeuralOutDir.empty()) {
        return runNeuralHairBenchmark(benchmarkNeuralOutDir, benchmarkValidation);
    }
    if (!compareNeuralPtOutDir.empty()) {
        return runNeuralHairVsLssPtCompare(compareNeuralPtOutDir, benchmarkValidation);
    }
    if (!testNeuralOnlineOutDir.empty()) {
        return runNeuralOnlineAndLssVerification(testNeuralOnlineOutDir, benchmarkValidation);
    }
    if (!compareFurPtOutDir.empty()) {
        return runOrangeTabbyVsLssPtCompare(compareFurPtOutDir, benchmarkValidation);
    }
    if (!captureFurOutDir.empty()) {
        return runFurShowcaseCapture(captureFurOutDir, benchmarkValidation, captureFurDebug);
    }
    if (!testDlssNrOutDir.empty()) {
        return runDlssNrVerification(testDlssNrOutDir, benchmarkValidation);
    }

    metallic::EditorApplication app;
    return app.run(
        smokeTest,
        waitForGraphicsDebugger,
        sampleId,
        scenePath.empty() ? nullptr : scenePath.c_str(),
        nullptr,
        nsightOptions.mode,
        false,
        debugControl,
        false,
        warmupOptions.skip,
        metallic::render::LookDevRenderPath::Comparison,
        nullptr,
        false,
        warmupOptions.skipSample,
        hdriPath.empty() ? nullptr : hdriPath.c_str());
}
