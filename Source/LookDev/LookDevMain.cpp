#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Task/TaskSystem.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Runtime/Render/RenderSample.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#ifndef METALLIC_LOOKDEV_DEFAULT_SAMPLE
#define METALLIC_LOOKDEV_DEFAULT_SAMPLE "lookdev-substance-library"
#endif

namespace {

constexpr const char* kDefaultLookDevSampleId = METALLIC_LOOKDEV_DEFAULT_SAMPLE;

std::filesystem::path resolveProjectPath(std::string_view path)
{
    std::filesystem::path resolved(path);
    if (resolved.is_relative()) {
        const std::filesystem::path srcCandidate = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
        std::error_code ec;
        if (std::filesystem::exists(srcCandidate, ec)) {
            return srcCandidate;
        }
    }
    return resolved;
}

bool writeRgba8Ppm(const std::filesystem::path& path, const std::vector<uint32_t>& rgba, uint32_t width, uint32_t height)
{
    if (rgba.size() < size_t(width) * size_t(height)) { return false; }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.good()) { return false; }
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

struct CameraOverride {
    bool active = false;
    std::array<double, 3> eye{0.0, 1.0, 3.0};
    std::array<double, 3> center{0.0, 1.0, 0.0};
    double fovDeg = 45.0;
};

bool parseCameraOverride(const std::string& text, CameraOverride& out)
{
    std::vector<double> vals;
    std::stringstream ss(text);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        try {
            vals.push_back(std::stod(tok));
        } catch (...) {
            return false;
        }
    }
    if (vals.size() != 6u && vals.size() != 7u) {
        return false;
    }
    out.active = true;
    out.eye = {vals[0], vals[1], vals[2]};
    out.center = {vals[3], vals[4], vals[5]};
    out.fovDeg = (vals.size() == 7u) ? std::clamp(vals[6], 5.0, 150.0) : 45.0;
    return true;
}

int runOffscreenCapture(
    const std::string& sampleId,
    const std::string& sceneOverride,
    const std::string& hdriOverride,
    metallic::render::LookDevRenderPath renderPath,
    bool explicitRenderPath,
    const std::filesystem::path& outPpmPath,
    uint32_t width,
    uint32_t height,
    uint32_t frames,
    const CameraOverride& camOverride)
{
    using namespace metallic;
    using namespace metallic::render;

    std::string log;
    RenderSampleLoadResult sample;
    if (!loadBuiltInRenderSample(sampleId, sample, log)) {
        spdlog::error("[LookDevCapture] Failed to load sample '{}': {}", sampleId, log);
        return 1;
    }
    if (!sceneOverride.empty() && !setRenderSampleScenePath(sample, sceneOverride, log)) {
        spdlog::error("[LookDevCapture] Failed to override scene '{}': {}", sceneOverride, log);
        return 1;
    }
    if (explicitRenderPath && supportsLookDevRenderPaths(sample.graph)) {
        if (!makeLookDevRenderGraph(sample.graph, renderPath, sample.graph, log)) {
            spdlog::error("[LookDevCapture] Failed to derive render path: {}", log);
            return 1;
        }
    }

    scene::SceneDocument document;
    if (!sample.desc.scenePath.empty()) {
        const std::filesystem::path resolvedScene = resolveProjectPath(sample.desc.scenePath);
        if (!document.load(resolvedScene)) {
            spdlog::error("[LookDevCapture] Failed to load scene: {}", resolvedScene.string());
            return 1;
        }
    }
    if (!hdriOverride.empty()) {
        auto env = document.environment();
        env.path = resolveProjectPath(hdriOverride);
        env.enabled = true;
        document.setEnvironment(env);
    } else if (sample.desc.environment.has_value() && document.environment().path.empty()) {
        auto env = document.environment();
        env.enabled = sample.desc.environment->enabled;
        env.path = resolveProjectPath(sample.desc.environment->path);
        env.intensity = sample.desc.environment->intensity;
        env.rotationDegrees = sample.desc.environment->rotationDegrees;
        env.visible = sample.desc.environment->visible;
        document.setEnvironment(env);
    }

    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) { return 1; }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    RenderGraphPreviewRenderer preview;
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[LookDevCapture] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    if (!preview.initialize(false, true, false, false, {}, sample.desc.requiresStreamline)) {
        spdlog::error("[LookDevCapture] Preview init failed: {}", preview.lastLog());
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    preview.setLighting(document.lighting());

    // Build camera from explicit override or scene's authored primary camera
    constexpr double kPi = 3.14159265358979323846;
    nlohmann::json cam{
        {"eye", {0.0, 1.0, 3.0}},
        {"center", {0.0, 1.0, 0.0}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 45.0},
        {"projection", "perspective"},
        {"znear", 0.05},
        {"zfar", 500.0},
    };
    const double sceneRadius = std::max(static_cast<double>(document.bounds().radius()), 1.0);
    if (camOverride.active) {
        cam["eye"] = camOverride.eye;
        cam["center"] = camOverride.center;
        cam["fovDegrees"] = camOverride.fovDeg;
        cam["znear"] = std::max(0.01, sceneRadius * 0.0005);
        cam["zfar"] = std::max(100.0, sceneRadius * 120.0);
    } else if (!document.cameras().empty()) {
        const scene::RenderCamera* selected = nullptr;
        for (const auto& c : document.cameras()) {
            if (!c.fallback && c.visible) { selected = &c; break; }
        }
        if (!selected) { selected = &document.cameras().front(); }
        const double yfov = selected->yfov > 0.0 ? selected->yfov : 0.7853981633974483;
        const double znear = std::max(static_cast<double>(selected->znear), sceneRadius * 0.001);
        const double zfar = selected->zfar > znear ? static_cast<double>(selected->zfar) : std::max(znear + 1.0, sceneRadius * 100.0);
        cam["eye"] = {selected->eye.x, selected->eye.y, selected->eye.z};
        cam["center"] = {selected->center.x, selected->center.y, selected->center.z};
        cam["up"] = {selected->up.x, selected->up.y, selected->up.z};
        cam["fovDegrees"] = std::clamp(yfov * 180.0 / kPi, 1.0, 179.0);
        cam["znear"] = znear;
        cam["zfar"] = zfar;
        cam["projection"] = selected->type == scene::CameraType::Orthographic ? "orthographic" : "perspective";
    }

    RenderView view;
    if (!view.setCameraProperties(cam) || !view.setRenderResolution(width, height)) {
        spdlog::error("[LookDevCapture] Failed to configure RenderView");
        return 1;
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);

    RenderGraph g = sample.graph;
    for (const auto& node : g.nodes()) {
        if (node.properties.contains("camera")) {
            if (auto* mutNode = g.findNode(node.id)) {
                mutNode->properties["camera"] = cam;
            }
        }
    }
    g.markDirty();

    const std::string outputRef = sample.desc.previewOutput.empty() ? "FinalBlit.color" : sample.desc.previewOutput;
    double lastGpuMs = 0.0;
    const uint32_t totalFrames = std::max(frames, 1u);
    for (uint32_t f = 0u; f < totalFrames; ++f) {
        const bool readback = (f == totalFrames - 1u);
        if (!preview.render(g, width, height, outputRef, readback)) {
            spdlog::error("[LookDevCapture] Render failed on frame {}: {}", f, preview.lastLog());
            return 1;
        }
        std::vector<RenderGraphExecutionStats> stats;
        if (preview.collectCompletedGpuExecutionStats().transform([&](auto v) { stats = std::move(v); }) && !stats.empty()) {
            lastGpuMs = stats.back().gpuMilliseconds;
        }
    }

    if (!writeRgba8Ppm(outPpmPath, preview.pixels(), width, height)) {
        spdlog::error("[LookDevCapture] Failed to write {}", outPpmPath.string());
        return 1;
    }
    preview.bindRenderView(nullptr);
    spdlog::info("[LookDevCapture] Saved '{}' ({}x{}, {} frames, lastGpu={:.2f} ms, output={})",
        outPpmPath.string(), width, height, totalFrames, lastGpuMs, outputRef);
    return 0;
}

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "LookDev options:\n"
        "  --sample <id>               Load a built-in sample (default: {})\n"
        "  --list-samples              List available sample IDs and exit\n"
        "  --scene <path>              Override the selected sample's scene\n"
        "  --hdri <path>               Override the environment HDRI (.exr or .hdr)\n"
        "  --render-path <mode>        comparison | pathtrace | deferred\n"
        "  --capture <out.ppm>         Render headless borderless frame to <out.ppm> and exit\n"
        "  --frames <N>                Number of convergence/streaming frames for --capture (default: 32)\n"
        "  --width <W> --height <H>    Resolution for --capture (default: 1920x1080)\n"
        "  --camera <ex,ey,ez,cx,cy,cz[,fov]> Override camera for --capture\n"
        "  --smoke-test                Render one frame and exit\n"
        "  --debug-control             Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization",
        kDefaultLookDevSampleId);
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;
    bool listSamples = false;
    std::string sampleId = kDefaultLookDevSampleId;
    std::string scenePath;
    std::string hdriPath;
    std::string captureOutPath;
    uint32_t captureWidth = 1920u;
    uint32_t captureHeight = 1080u;
    uint32_t captureFrames = 32u;
    CameraOverride camOverride{};
    bool explicitSample = false;
    bool explicitRenderPath = false;
    auto renderPath = metallic::render::LookDevRenderPath::Comparison;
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
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--list-samples") {
            listSamples = true;
            continue;
        }
        if (argument == "--render-path") {
            if (++index >= argc) { spdlog::error("--render-path requires a mode"); return 1; }
            const std::string_view mode(argv[index]);
            if (mode == "comparison") { renderPath = metallic::render::LookDevRenderPath::Comparison; }
            else if (mode == "pathtrace") { renderPath = metallic::render::LookDevRenderPath::PathTraceOnly; }
            else if (mode == "deferred") { renderPath = metallic::render::LookDevRenderPath::DeferredOnly; }
            else { spdlog::error("Unknown render path: {}", mode); return 1; }
            explicitRenderPath = true;
            continue;
        }
        if (argument == "--sample" || argument == "--scene" || argument == "--hdri" ||
            argument == "--capture" || argument == "--frames" ||
            argument == "--width" || argument == "--height" || argument == "--camera") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).empty() ||
                (argument != "--camera" && std::string_view(argv[index + 1]).starts_with("--"))) {
                spdlog::error("{} requires a value", argument);
                return 1;
            }
            const std::string val = argv[++index];
            if (argument == "--sample") {
                sampleId = val;
                explicitSample = true;
            } else if (argument == "--scene") {
                scenePath = val;
            } else if (argument == "--hdri") {
                hdriPath = val;
            } else if (argument == "--capture") {
                captureOutPath = val;
            } else if (argument == "--frames") {
                captureFrames = static_cast<uint32_t>(std::max(1, std::stoi(val)));
            } else if (argument == "--width") {
                captureWidth = static_cast<uint32_t>(std::clamp(std::stoi(val), 64, 7680));
            } else if (argument == "--height") {
                captureHeight = static_cast<uint32_t>(std::clamp(std::stoi(val), 64, 4320));
            } else if (argument == "--camera") {
                if (!parseCameraOverride(val, camOverride)) {
                    spdlog::error("Invalid --camera '{}'; expected ex,ey,ez,cx,cy,cz[,fov]", val);
                    return 1;
                }
            }
            continue;
        }
        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    if (explicitRenderPath && !explicitSample) {
        metallic::render::RenderSampleLoadResult defaultSample;
        std::string defaultMessage;
        if (!metallic::render::loadBuiltInRenderSample(sampleId, defaultSample, defaultMessage) ||
            !metallic::render::supportsLookDevRenderPaths(defaultSample.graph)) {
            sampleId = "lookdev-vbuffer";
        }
    }
    const auto samples = metallic::render::listBuiltInRenderSamples();
    if (listSamples) {
        for (const auto& sample : samples) {
            spdlog::info("{} [{}] {}", sample.id, sample.category, sample.name);
        }
        return 0;
    }
    if (std::none_of(samples.begin(), samples.end(), [&](const auto& sample) { return sample.id == sampleId; })) {
        spdlog::error("Unknown sample '{}'. Use --list-samples to see available IDs.", sampleId);
        return 1;
    }

    if (explicitRenderPath) {
        metallic::render::RenderSampleLoadResult sample;
        std::string message;
        if (!metallic::render::loadBuiltInRenderSample(sampleId, sample, message) ||
            !metallic::render::supportsLookDevRenderPaths(sample.graph)) {
            spdlog::error("--render-path requires a PT/Deferred comparison sample: {} ({})", sampleId, message);
            return 1;
        }
    }
    if (!captureOutPath.empty()) {
        return runOffscreenCapture(
            sampleId,
            scenePath,
            hdriPath,
            renderPath,
            explicitRenderPath,
            captureOutPath,
            captureWidth,
            captureHeight,
            captureFrames,
            camOverride);
    }
    metallic::EditorApplication app;
    return app.run(
        smokeTest,
        waitForGraphicsDebugger,
        sampleId.c_str(),
        scenePath.empty() ? nullptr : scenePath.c_str(),
        nullptr,
        nsightOptions.mode,
        false,
        debugControl, false, warmupOptions.skip, renderPath, nullptr, false, warmupOptions.skipSample,
        hdriPath.empty() ? nullptr : hdriPath.c_str());
}
