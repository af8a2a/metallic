#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Task/TaskSystem.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Runtime/Render/RenderSample.h"
#include "FrameRecorder.h"
#include "DebugSession.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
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

bool parseCount(std::string_view text, uint32_t minimum, uint32_t maximum, uint32_t& value)
{
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size() &&
        value >= minimum && value <= maximum;
}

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
            size_t consumed = 0;
            const double value = std::stod(tok, &consumed);
            if (consumed != tok.size() || !std::isfinite(value)) { return false; }
            vals.push_back(value);
        } catch (...) {
            return false;
        }
    }
    if ((vals.size() != 6u && vals.size() != 7u) || text.ends_with(',') ||
        (vals.size() == 7u && (vals[6] < 5.0 || vals[6] > 150.0))) {
        return false;
    }
    out.active = true;
    out.eye = {vals[0], vals[1], vals[2]};
    out.center = {vals[3], vals[4], vals[5]};
    out.fovDeg = (vals.size() == 7u) ? vals[6] : 45.0;
    return true;
}

int runOffscreenCapture(
    const std::string& sampleId,
    const std::string& sceneOverride,
    const std::string& hdriOverride,
    metallic::render::LookDevRenderPath renderPath,
    bool explicitRenderPath,
    const std::filesystem::path& outputPath,
    uint32_t width,
    uint32_t height,
    uint32_t frames,
    const CameraOverride& camOverride,
    const metallic::lookdev::RecordOptions* record,
    metallic::lookdev::DebugCase& plan,
    bool debugControl)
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
    if (plan.enabled() && explicitRenderPath && !supportsLookDevRenderPaths(sample.graph)) {
        throw debug::DebugError{"Unsupported", "This sample does not support render path selection"};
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

    if (plan.enabled()) {
        plan.input("graph", sample.graphFilePath);
        if (!sample.desc.scenePath.empty()) { plan.input("scene", resolveProjectPath(sample.desc.scenePath)); }
        const auto& environment = document.environment();
        if (environment.enabled && !environment.path.empty()) { plan.input("hdri", environment.path); }
        if (!plan.replay.empty() && plan.replayInputs != plan.inputs) {
            throw debug::DebugError{"InputChanged", "Graph, scene or environment changed since recording"};
        }
    }
    const auto taskInit = task::initializeTaskSystem({});
    if (!taskInit) { return 1; }
    struct TaskGuard { ~TaskGuard() { task::shutdownTaskSystem(); } } taskGuard;
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        spdlog::error("[LookDevCapture] SDL initialization failed: {}", SDL_GetError());
        return 1;
    }
    struct SDLGuard { ~SDLGuard() { SDL_Quit(); } } sdlGuard;

    const bool recording = record && !outputPath.empty();
    lookdev::FrameRecorder recorder;
    RenderView view;
    std::optional<RenderGraphPreviewRenderer> standalone;
    std::optional<lookdev::DebugBundle> bundle;
    auto& preview = plan.enabled() ? bundle.emplace(plan).preview() : standalone.emplace();
    if (recording && !recorder.start(*record, outputPath, width, height)) { return 1; }
    if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 15000}, log)) {
        spdlog::error("[LookDevCapture] Configure EnvironmentLightingSubsystem failed: {}", log);
        return 1;
    }
    const auto initialized = preview.initialize(plan.validation, true, false, plan.validation,
        bundle ? bundle->validationSink() : ValidationSink{}, sample.desc.requiresStreamline);
    if (!initialized) {
        spdlog::error("[LookDevCapture] Preview init failed ({}): {}{}", resultToString(initialized), preview.lastLog(),
            plan.validation ? " The case requires Vulkan synchronization validation and a debug messenger." : "");
        return 1;
    }
    preview.bindRuntimeScene(&document);
    preview.setEnvironment(document.environment());
    if (!preview.setLighting(document.lighting())) {
        spdlog::error("[LookDevCapture] Invalid scene lighting");
        return 1;
    }
    if (record && plan.fixedStep) { preview.subsystemHost()->setFixedEnvironmentStepSeconds(1.0 / record->fps); }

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

    if (!view.setCameraProperties(cam) || !view.setRenderResolution(width, height)) {
        spdlog::error("[LookDevCapture] Failed to configure RenderView");
        return 1;
    }
    if (bundle) {
        plan.prepareCamera(view);
        cam = view.cameraProperties();
    }
    view.setAdaptiveResolution(false);
    preview.bindRenderView(&view);
    const ViewCamera initialCamera = view.camera();

    RenderGraph g = sample.graph;
    if (bundle) { plan.prepareGraph(g); }
    for (const auto& node : g.nodes()) {
        if (node.properties.contains("camera")) { g.findNode(node.id)->properties["camera"] = cam; }
        if (record && plan.fixedStep && node.type == "AutoExposurePass") {
            g.findNode(node.id)->properties["adaptationDeltaSeconds"] = 1.0 / record->fps;
        }
    }
    g.markDirty();
    std::optional<lookdev::DebugSession> session;
    if (bundle) { session.emplace(plan, *bundle, g, view, preview, document, debugControl); }

    const std::string outputRef = sample.desc.previewOutput.empty() ? "FinalBlit.color" : sample.desc.previewOutput;
    double lastGpuMs = 0.0;
    const uint32_t warmup = record ? record->warmup : frames - 1u;
    const uint32_t outputFrames = bundle ? plan.count : record ? frames : 1u;
    const uint64_t totalFrames = uint64_t(warmup) + outputFrames;
    for (uint64_t f = 0; f < totalFrames; ++f) {
        const auto index = f >= warmup ? std::optional<uint32_t>(uint32_t(f - warmup)) : std::nullopt;
        const bool readback = index && !plan.benchmark;
        nlohmann::json changes = nlohmann::json::array();
        if (bundle) {
            bundle->prepare(index);
            if (index) {
                const auto previousCut = view.cutSerial();
                plan.animate(view, *index);
                if (previousCut != view.cutSerial()) { g.markDirty(); }
            }
        }
        if (record && f > warmup && record->orbitDegrees != 0.0) {
            // Sample [0, arc) from the initial pose so 360-degree loops have no duplicate endpoint.
            const double angle = record->orbitDegrees * (kPi / 180.0) * double(f - warmup) / frames;
            auto camera = initialCamera;
            const double x = initialCamera.eye[0] - initialCamera.center[0];
            const double z = initialCamera.eye[2] - initialCamera.center[2];
            camera.eye[0] = float(camera.center[0] + x * std::cos(angle) + z * std::sin(angle));
            camera.eye[2] = float(camera.center[2] + z * std::cos(angle) - x * std::sin(angle));
            if (!view.setCamera(camera)) {
                spdlog::error("[LookDevRecord] Invalid orbit camera at frame {}", f - warmup);
                return 1;
            }
        }
        if (session && index) { session->beforeRender(*index, changes); }
        const auto startRender = std::chrono::steady_clock::now();
        if (auto result = preview.render(g, width, height, outputRef, readback); !result) {
            spdlog::error("[LookDevCapture] Render failed on frame {} ({}): {}", f, resultToString(result), preview.lastLog());
            return 1;
        }
        const auto renderMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startRender).count();
        if (record && readback) {
            if (preview.width() != width || preview.height() != height) {
                spdlog::error("[LookDevRecord] Output {} is {}x{}, expected {}x{}", outputRef,
                    preview.width(), preview.height(), width, height);
                return 1;
            }
            if (recording && !recorder.write(preview.pixels())) { return 1; }
        }
        auto stats = preview.collectCompletedGpuExecutionStats();
        if (!stats) {
            spdlog::error("[LookDevCapture] Cannot collect GPU stats: {}", resultToString(stats));
            return 1;
        }
        if (!stats->empty()) { lastGpuMs = stats->back().gpuMilliseconds; }
        if (bundle) { bundle->complete(index, f, view, *stats, changes, renderMs); }
        if (session && index) { session->rendered(); }
    }

    if (record) {
        if (recording && !recorder.finish()) { return 1; }
        if (bundle) {
            session.reset();
            bundle->finish(sample, outputRef, outputPath);
        }
        if (!recording) { return 0; }
        const nlohmann::json receipt{
            {"event", "LookDevRecord"}, {"file", lookdev::utf8Path(outputPath)}, {"sample", sampleId},
            {"graph", g.name()}, {"format", record->gif ? "gif" : "mp4"},
            {"output", outputRef}, {"width", width}, {"height", height}, {"frames", outputFrames},
            {"warmup", warmup}, {"fps", record->fps}, {"orbitDegrees", record->orbitDegrees},
            {"camera", cam}};
        std::puts(receipt.dump().c_str());
        return 0;
    }
    if (!writeRgba8Ppm(outputPath, preview.pixels(), width, height)) {
        spdlog::error("[LookDevCapture] Failed to write {}", outputPath.string());
        return 1;
    }
    spdlog::info("[LookDevCapture] Saved '{}' ({}x{}, {} frames, lastGpu={:.2f} ms, output={})",
        outputPath.string(), width, height, totalFrames, lastGpuMs, outputRef);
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
        "  --record <out.mp4|out.gif>  Render an offline clip to a new file via FFmpeg\n"
        "  --debug-bundle <new-dir>    Write indexed frames, graph, timings and requested GPU captures\n"
        "  --case <case.json>          Run a version 1 debug case with --debug-bundle or --record\n"
        "  --start-paused              Wait before output frame 0 with --debug-bundle --debug-control\n"
        "  --replay <bundle>           Replay its verified case into a new --debug-bundle\n"
        "  --until-frame <N>           End after zero-based output frame N and save that frame\n"
        "  --frames <N>                Total renders for --capture (32), output frames for --record (3 seconds)\n"
        "  --warmup <N>                Unrecorded frames before --record (default: 32)\n"
        "  --fps <N>                   MP4: 1-240 (30), GIF: 1-50 (20)\n"
        "  --orbit-degrees <angle>     Orbit around the camera target on world Y while recording\n"
        "  --ffmpeg <executable>       Encoder for --record (default: ffmpeg on PATH)\n"
        "  --width <W> --height <H>    64-7680 x 64-4320 (1920x1080, even dimensions for MP4)\n"
        "  --camera <ex,ey,ez,cx,cy,cz[,fov]> Override camera for --capture or --record\n"
        "  --smoke-test                Render one frame and exit\n"
        "  --debug-control             Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization",
        kDefaultLookDevSampleId);
}

} // namespace

int runLookDev(int argc, char** argv)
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
    std::string recordOutPath;
    metallic::lookdev::RecordOptions record;
    metallic::lookdev::DebugCase plan;
    std::filesystem::path casePath;
    bool caseOverrides = false;
    bool hasRecordOptions = false;
    bool explicitEncoder = false;
    uint32_t captureWidth = 1920u;
    uint32_t captureHeight = 1080u;
    uint32_t captureFrames = 0;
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
        if (argument == "--start-paused") { plan.startPaused = true; continue; }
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
        if (argument == "--case" || argument == "--debug-bundle" || argument == "--replay" || argument == "--until-frame") {
            if (++index >= argc || !argv[index][0] || std::string_view(argv[index]).starts_with("--")) {
                spdlog::error("{} requires a value", argument);
                return 1;
            }
            if (argument == "--debug-bundle") { plan.directory = argv[index]; }
            if (argument == "--case") { casePath = argv[index]; }
            if (argument == "--replay") { plan.replay = argv[index]; }
            if (argument == "--until-frame") {
                uint32_t frame;
                if (!parseCount(argv[index], 0, UINT32_MAX, frame)) {
                    spdlog::error("Invalid --until-frame");
                    return 1;
                }
                plan.until = frame;
            }
            continue;
        }
        if (argument == "--sample" || argument == "--scene" || argument == "--hdri" ||
            argument == "--capture" || argument == "--frames" || argument == "--record" ||
            argument == "--warmup" || argument == "--fps" || argument == "--orbit-degrees" || argument == "--ffmpeg" ||
            argument == "--width" || argument == "--height" || argument == "--camera") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).empty() ||
                (argument != "--camera" && std::string_view(argv[index + 1]).starts_with("--"))) {
                spdlog::error("{} requires a value", argument);
                return 1;
            }
            const std::string val = argv[++index];
            if (argument != "--record" && argument != "--ffmpeg") { caseOverrides = true; }
            if (argument == "--sample") {
                sampleId = val;
                explicitSample = true;
            } else if (argument == "--scene") {
                scenePath = val;
            } else if (argument == "--hdri") {
                hdriPath = val;
            } else if (argument == "--capture") {
                captureOutPath = val;
            } else if (argument == "--record") {
                recordOutPath = val;
            } else if (argument == "--camera") {
                if (!parseCameraOverride(val, camOverride)) {
                    spdlog::error("Invalid --camera '{}'; expected ex,ey,ez,cx,cy,cz[,fov] with FOV 5-150", val);
                    return 1;
                }
            } else if (argument == "--ffmpeg") {
                hasRecordOptions = true;
                explicitEncoder = true;
                record.ffmpeg = val;
            } else if (argument == "--orbit-degrees") {
                hasRecordOptions = true;
                const auto end = val.data() + val.size();
                const auto result = std::from_chars(val.data(), end, record.orbitDegrees);
                if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(record.orbitDegrees)) {
                    spdlog::error("Invalid --orbit-degrees '{}'", val);
                    return 1;
                }
            } else {
                if (argument == "--warmup" || argument == "--fps") { hasRecordOptions = true; }
                if ((argument == "--frames" && !parseCount(val, 1, UINT32_MAX, captureFrames)) ||
                    (argument == "--width" && !parseCount(val, 64, 7680, captureWidth)) ||
                    (argument == "--height" && !parseCount(val, 64, 4320, captureHeight)) ||
                    (argument == "--fps" && !parseCount(val, 1, 240, record.fps)) ||
                    (argument == "--warmup" && !parseCount(val, 0, UINT32_MAX, record.warmup))) {
                    spdlog::error("Invalid {} '{}'", argument, val);
                    return 1;
                }
            }
            continue;
        }
        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    const bool recording = !recordOutPath.empty();
    if (explicitEncoder && !recording) {
        spdlog::error("--ffmpeg requires --record");
        return 1;
    }
    const bool fromCase = !casePath.empty() || !plan.replay.empty();
    if (fromCase && !plan.enabled() && recording) { plan.directory = recordOutPath + ".debug"; }
    if (plan.startPaused && (!debugControl || !plan.enabled())) {
        spdlog::error("--start-paused requires --debug-bundle and --debug-control");
        return 1;
    }
    if ((fromCase || plan.until) && !plan.enabled()) {
        spdlog::error("--case, --replay and --until-frame require --debug-bundle");
        return 1;
    }
    if (fromCase) {
        if (caseOverrides || explicitRenderPath) {
            spdlog::error("Case inputs cannot be overridden. Edit a copy of the case to create a variant.");
            return 1;
        }
        plan.load(casePath);
        explicitSample = true;
        sampleId = plan.spec.at("sample");
        scenePath = plan.spec.value("scene", "");
        hdriPath = plan.spec.value("hdri", "");
        explicitRenderPath = plan.spec.contains("renderPath");
        if (explicitRenderPath) {
            const auto mode = plan.spec.at("renderPath");
            if (mode == "deferred") { renderPath = metallic::render::LookDevRenderPath::DeferredOnly; }
            else if (mode == "pathtrace") { renderPath = metallic::render::LookDevRenderPath::PathTraceOnly; }
            else if (mode != "comparison") { spdlog::error("Invalid case renderPath"); return 1; }
        }
    }
    if (recording || plan.enabled()) {
        if (!captureOutPath.empty() || listSamples || smokeTest || (debugControl && !plan.enabled()) || waitForGraphicsDebugger) {
            spdlog::error("--record cannot be combined with --capture, --list-samples, --smoke-test or interactive debugging");
            return 1;
        }
        const auto extension = std::filesystem::path(recordOutPath).extension().string();
        record.gif = SDL_strcasecmp(extension.c_str(), ".gif") == 0;
        if (recording && !record.gif && SDL_strcasecmp(extension.c_str(), ".mp4") != 0) {
            spdlog::error("--record expects a .mp4 or .gif file");
            return 1;
        }
        if (plan.enabled()) {
            plan.configure(captureWidth, captureHeight, captureFrames, record, recording);
            if (debugControl && plan.benchmark) { spdlog::error("Benchmark mode excludes --debug-control"); return 1; }
        }
        if (recording && !record.gif && (captureWidth % 2 || captureHeight % 2)) {
            spdlog::error("MP4 requires even --width and --height for YUV 4:2:0");
            return 1;
        }
        if (record.gif && record.fps > 50) {
            spdlog::error("GIF requires --fps between 1 and 50");
            return 1;
        }
        if (!record.fps) { record.fps = record.gif ? 20u : 30u; }
        if (!captureFrames) { captureFrames = 3u * record.fps; }
    } else if (hasRecordOptions) {
        spdlog::error("--warmup, --fps, --orbit-degrees and --ffmpeg require --record");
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
    if (plan.enabled() && !fromCase) {
        plan.spec["sample"] = sampleId;
        if (!scenePath.empty()) { plan.spec["scene"] = scenePath; }
        if (!hdriPath.empty()) { plan.spec["hdri"] = hdriPath; }
        if (explicitRenderPath) {
            using Path = metallic::render::LookDevRenderPath;
            plan.spec["renderPath"] = renderPath == Path::Comparison ? "comparison" :
                renderPath == Path::DeferredOnly ? "deferred" : "pathtrace";
        }
    }
    if (recording || plan.enabled() || !captureOutPath.empty()) {
        return runOffscreenCapture(
            sampleId,
            scenePath,
            hdriPath,
            renderPath,
            explicitRenderPath,
            recording ? recordOutPath : captureOutPath,
            captureWidth,
            captureHeight,
            captureFrames ? captureFrames : 32u,
            camOverride,
            recording || plan.enabled() ? &record : nullptr, plan, debugControl);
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

int main(int argc, char** argv)
{
    try {
        return runLookDev(argc, argv);
    } catch (const metallic::debug::DebugError& error) {
        spdlog::error("[LookDev] {}: {}", error.code, error.message);
    } catch (const std::exception& error) {
        spdlog::error("[LookDev] {}", error.what());
    }
    return 1;
}
