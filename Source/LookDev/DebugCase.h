#pragma once

#include "FrameRecorder.h"
#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Debug/DebugProbe.h"
#include "Runtime/Debug/DebugTypes.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Debug/DebugArguments.h"
#include "Runtime/Render/RenderSample.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>

namespace metallic::lookdev {

using Json = debug::DebugValue;
namespace fs = std::filesystem;

using render::control::requireCase;
using render::control::checkFields;
using render::control::caseCount;
using render::control::caseNumber;
using render::control::caseString;
using render::control::caseCamera;

inline debug::DebugResult<std::string> readCaseFile(const fs::path& path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = stream.tellg();
    if (size <= 0 || size > (4 << 20)) {
        return std::unexpected(debug::DebugError{"InvalidFile", "Expected a readable 1 byte to 4 MiB file: " + utf8Path(path)});
    }
    std::string bytes(static_cast<size_t>(size), '\0');
    if (!stream.seekg(0).read(bytes.data(), size)) {
        return std::unexpected(debug::DebugError{"ReadFailed", "Cannot read " + utf8Path(path)});
    }
    return bytes;
}

inline Json parseCaseFile(const fs::path& path, std::string_view expectedHash = {})
{
    const auto bytes = readCaseFile(path);
    if (!bytes) { throw bytes.error(); }
    requireCase(expectedHash.empty() || debug::debugSha256(*bytes) == expectedHash, "Case digest mismatch");
    std::vector<std::set<std::string>> keys;
    return Json::parse(*bytes, [&](int depth, Json::parse_event_t event, Json& value) {
        requireCase(depth <= 48, "Excessive JSON nesting");
        if (event == Json::parse_event_t::object_start) { keys.emplace_back(); }
        if (event == Json::parse_event_t::key) {
            requireCase(keys.back().insert(value.get<std::string>()).second, "Duplicate JSON key: " + value.get<std::string>());
        }
        if (event == Json::parse_event_t::object_end) { keys.pop_back(); }
        return true;
    });
}

// Camera keys use output frame numbers, with warmup at the initial pose.

struct CameraKey {
    uint32_t frame;
    render::ViewCamera camera;
    bool cut;
};

struct DebugCase {
    fs::path directory;
    fs::path replay;
    Json spec = Json::object();
    Json requests = Json::array();
    Json inputs = Json::object();
    Json replayInputs;
    std::string replayCaseHash;
    std::optional<uint32_t> until;
    std::vector<CameraKey> keys;
    std::set<uint32_t> saveFrames;
    bool saveAll = false;
    bool startPaused = false;
    bool benchmark = false;
    bool validation = false;
    bool fixedStep = true;
    uint32_t budgetMiB = 512;
    uint32_t count = 0;
    bool enabled() const { return !directory.empty(); }

    void load(const fs::path& path)
    {
        if (!replay.empty()) {
            requireCase(path.empty(), "--case and --replay are mutually exclusive");
            const Json manifest = parseCaseFile(replay / "manifest.json");
            requireCase(manifest.at("schema") == "metallic.debug-bundle.v1" && manifest.at("status") == "complete",
                "Cannot replay an incomplete or incompatible bundle");
            replayCaseHash = caseString(manifest.at("caseSha256"), "caseSha256");
            replayInputs = manifest.at("inputs");
            spec = parseCaseFile(replay / "case.json", replayCaseHash);
            const auto recorded = caseCount(manifest.at("frames"), 1, 1000000, "manifest.frames");
            requireCase(!until || *until < recorded, "Target frame was not in the recorded range");
            if (!until && recorded < spec.at("frames")) { until = recorded - 1; }
        } else {
            spec = parseCaseFile(path);
        }
        checkFields(spec, {"version", "sample", "scene", "hdri", "renderPath", "resolution", "frames", "warmup",
            "fps", "clock", "camera", "cameraKeys", "orbitDegrees", "settings", "events", "saveFrames", "captures",
            "trigger", "mode", "budgetMiB", "validation", "seed", "pathTrace"}, "case");
        caseCount(spec.at("version"), 1, 1, "version");
        caseString(spec.at("sample"), "sample");
        for (const char* key : {"scene", "hdri", "renderPath"}) {
            if (spec.contains(key)) { caseString(spec.at(key), key); }
        }
    }

    void configure(uint32_t& width, uint32_t& height, uint32_t& frames, RecordOptions& options, bool recording)
    {
        if (spec.contains("resolution")) {
            const auto& extent = spec.at("resolution");
            requireCase(extent.is_array() && extent.size() == 2, "resolution must be [width, height]");
            width = caseCount(extent[0], 64, 7680, "width");
            height = caseCount(extent[1], 64, 4320, "height");
        }
        if (spec.contains("fps")) { options.fps = caseCount(spec.at("fps"), 1, 240, "fps"); }
        if (spec.contains("warmup")) { options.warmup = caseCount(spec.at("warmup"), 0, 1000000, "warmup"); }
        if (spec.contains("frames")) { frames = caseCount(spec.at("frames"), 1, 1000000, "frames"); }
        if (spec.contains("orbitDegrees")) { options.orbitDegrees = caseNumber(spec.at("orbitDegrees"), "orbitDegrees"); }
        if (!options.fps) { options.fps = options.gif ? 20u : 30u; }
        if (!frames) { frames = 3 * options.fps; }
        requireCase(frames <= 1000000 && options.warmup <= 1000000, "A debug case supports up to one million output and warmup frames each");
        requireCase(!until || *until < frames, "--until-frame must name an output frame, starting at zero");
        count = until ? *until + 1 : frames;
        const auto mode = spec.value("mode", "diagnostic");
        const auto clock = spec.value("clock", "fixed");
        requireCase(mode == "diagnostic" || mode == "benchmark", "mode must be diagnostic or benchmark");
        requireCase(clock == "fixed" || clock == "realtime", "clock must be fixed or realtime");
        benchmark = mode == "benchmark";
        fixedStep = clock == "fixed";
        validation = spec.value("validation", false);
        budgetMiB = caseCount(spec.value("budgetMiB", Json(512)), 1, 65536, "budgetMiB");
        const auto save = spec.value("saveFrames", Json("none"));
        saveAll = save == "all";
        requireCase(saveAll || save == "none" || save.is_array(), "saveFrames must be all, none or an array of indices");
        if (save.is_array()) {
            for (const auto& index : save) { saveFrames.insert(caseCount(index, 0, frames - 1, "saveFrames")); }
        }
        if (until && !benchmark) { saveFrames.insert(*until); }
        if (spec.contains("settings")) { requireCase(spec.at("settings").is_object(), "settings must be an object"); }
        for (const char* key : {"events", "cameraKeys", "captures"}) {
            if (!spec.contains(key)) { continue; }
            requireCase(spec.at(key).is_array(), std::string(key) + " must be an array");
            for (const auto& item : spec.at(key)) {
                if (std::string_view(key) == "captures") {
                    checkFields(item, {"frame", "pass", "checkpoint", "resources", "probes"}, "capture");
                    caseString(item.at("pass"), "pass");
                    if (item.contains("checkpoint")) { caseString(item.at("checkpoint"), "checkpoint"); }
                    if (item.contains("probes")) {
                        auto valid = debug::validateProbeSpecification(item);
                        if (!valid) { throw valid.error(); }
                    }
                    if (item.contains("resources")) {
                        const auto& resources = item.at("resources");
                        requireCase(resources.is_array() && !resources.empty() && resources.size() <= 64, "Expected 1..64 resources");
                        for (const auto& resource : resources) {
                            checkFields(resource, {"id", "roi", "slice", "sliceCount", "layout", "layoutHash", "allocation",
                                "count", "offset"}, "resource");
                            caseString(resource.at("id"), "resource id");
                            if (resource.contains("layout")) { caseString(resource.at("layout"), "layout"); }
                            if (resource.contains("slice")) { caseCount(resource.at("slice"), 0, INT32_MAX, "slice"); }
                            if (resource.contains("sliceCount")) { caseCount(resource.at("sliceCount"), 1, INT32_MAX, "sliceCount"); }
                            for (const char* name : {"offset", "count", "allocation"}) {
                                if (resource.contains(name)) {
                                    const auto value = debug::debugUnsigned(resource.at(name));
                                    requireCase(std::string_view(name) != "count" || value != 0, "count must be positive");
                                }
                            }
                            requireCase(!(resource.contains("count") || resource.contains("offset")) ||
                                !(resource.contains("slice") || resource.contains("sliceCount") || resource.contains("roi")),
                                "A resource must use either an element range or a texture region");
                            if (resource.contains("roi")) {
                                const auto& roi = resource.at("roi");
                                checkFields(roi, {"x", "y", "width", "height"}, "roi");
                                caseCount(roi.at("x"), 0, INT32_MAX, "x");
                                caseCount(roi.at("y"), 0, INT32_MAX, "y");
                                caseCount(roi.at("width"), 1, INT32_MAX, "width");
                                caseCount(roi.at("height"), 1, INT32_MAX, "height");
                            }
                        }
                    }
                    requireCase(item.contains("resources") || item.contains("probes"), "Expected resources or probes");
                    requests.push_back(item);
                    if (item.at("frame") == "all") { continue; }
                }
                caseCount(item.at("frame"), 0, frames - 1, "frame");
            }
        }
        if (benchmark) {
            requireCase(!recording && !validation && !spec.contains("trigger") && !spec.contains("captures") &&
                !spec.contains("pathTrace") && !saveAll && saveFrames.empty(),
                "Benchmark mode excludes recording, validation, triggers and readbacks");
        }
        spec.update({{"version", 1}, {"resolution", {width, height}}, {"frames", frames}, {"warmup", options.warmup},
            {"fps", options.fps}, {"clock", clock}, {"mode", mode}, {"orbitDegrees", options.orbitDegrees}});
    }

    void input(const char* role, const fs::path& path)
    {
        auto digest = debug::debugFileSha256(path);
        if (!digest) { throw debug::DebugError{digest.error().code, digest.error().message + ": " + utf8Path(path)}; }
        inputs[role] = {{"name", utf8Path(path.filename())}, {"sha256", *digest}};
    }

    void prepareGraph(render::RenderGraph& graph)
    {
        if (spec.contains("seed")) {
            const uint32_t seed = caseCount(spec.at("seed"), 0, UINT32_MAX, "seed");
            bool applied = false;
            for (const auto& node : graph.nodes()) {
                if (node.type == "ScenePathTracePass" || node.type == "VisibilityBufferDeferredPass" ||
                    node.type == "SceneRealtimeLightingPass" || node.type == "ScreenSpaceShadowPass") {
                    graph.findNode(node.id)->properties["diagnosticSampleOffset"] = seed;
                    applied = true;
                }
            }
            requireCase(applied, "No pass consuming the diagnostic sample seed in this graph");
        }
        if (!spec.contains("pathTrace")) { return; }
        const auto& trace = spec.at("pathTrace");
        checkFields(trace, {"pass", "pixels", "frame"}, "pathTrace");
        const auto pass = caseString(trace.at("pass"), "pathTrace.pass");
        auto* node = graph.findNode(pass);
        requireCase(node && node->type == "ScenePathTracePass", "pathTrace requires a ScenePathTracePass");
        if (trace.at("frame") != "all") {
            caseCount(trace.at("frame"), 0, spec.at("frames").get<uint32_t>() - 1, "pathTrace.frame");
        }
        const auto& pixels = trace.at("pixels");
        const auto& extent = spec.at("resolution");
        requireCase(pixels.is_array() && !pixels.empty() && pixels.size() <= 8 && extent[0] >= 104 &&
            extent[1] >= 16 * pixels.size(), "pathTrace requires 1..8 pixels and a 104 x (16 * pixel count) trace area");
        for (const auto& pixel : pixels) {
            requireCase(pixel.is_array() && pixel.size() == 2, "Expected a pathTrace [x,y] pair");
            caseCount(pixel[0], 0, extent[0].get<uint32_t>() - 1, "pathTrace.x");
            caseCount(pixel[1], 0, extent[1].get<uint32_t>() - 1, "pathTrace.y");
        }
        node->properties["diagnosticPixels"] = pixels;
        const Json region{{"x", 0}, {"y", 0}, {"width", 104}, {"height", 16 * pixels.size()}};
        requests.push_back({{"frame", trace.at("frame")}, {"pass", pass},
            {"resources", Json::array({Json{{"id", pass + ".pathDiagnostics"}, {"roi", region}}})}});
    }

    void prepareCamera(render::RenderView& view)
    {
        if (spec.contains("camera")) {
            requireCase(view.setCamera(caseCamera(spec.at("camera"), view.camera())), "Invalid initial camera");
        }
        spec["camera"] = view.cameraProperties();
        if (!spec.contains("cameraKeys")) { return; }
        requireCase(spec.at("orbitDegrees") == 0, "Use cameraKeys or orbitDegrees, not both");
        for (const auto& key : spec.at("cameraKeys")) {
            checkFields(key, {"frame", "camera", "cut"}, "camera key");
            const uint32_t frame = key.at("frame");
            requireCase(keys.empty() ? frame == 0 : frame > keys.back().frame, "cameraKeys must increase strictly from frame 0");
            const auto& base = keys.empty() ? view.camera() : keys.back().camera;
            auto camera = caseCamera(key.at("camera"), base);
            const bool cut = key.value("cut", false);
            requireCase(cut || (camera.orthographic == base.orthographic && camera.nearPlane == base.nearPlane &&
                camera.farPlane == base.farPlane), "Change projection and clip planes only at a camera cut");
            keys.push_back({frame, camera, cut});
        }
        if (!keys.empty()) { requireCase(view.setCamera(keys.front().camera), "Invalid first camera key"); }
    }

    void animate(render::RenderView& view, uint32_t frame) const
    {
        if (keys.empty()) { return; }
        auto next = std::upper_bound(keys.begin(), keys.end(), frame, [](uint32_t f, const CameraKey& key) { return f < key.frame; });
        const CameraKey& start = *std::prev(next);
        auto pose = start.camera;
        if (next != keys.end() && !next->cut) {
            const float t = float(frame - start.frame) / (next->frame - start.frame);
            for (size_t i = 0; i < 3; ++i) {
                pose.eye[i] = std::lerp(pose.eye[i], next->camera.eye[i], t);
                pose.center[i] = std::lerp(pose.center[i], next->camera.center[i], t);
                pose.up[i] = std::lerp(pose.up[i], next->camera.up[i], t);
            }
            pose.fovDegrees = std::lerp(pose.fovDegrees, next->camera.fovDegrees, t);
            pose.orthoHeight = std::lerp(pose.orthoHeight, next->camera.orthoHeight, t);
        }
        requireCase(view.setCamera(pose), "Degenerate interpolated camera at frame " + std::to_string(frame));
        if (start.frame == frame && start.cut) { view.cameraCut(); }
    }
};

} // namespace metallic::lookdev
