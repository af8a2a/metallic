#pragma once

#include "DebugCase.h"
#include "Runtime/Render/Debug/RenderDebug.h"

#include <deque>
#include <map>

namespace metallic::lookdev {

// The manifest is the commit marker. Incomplete runs retain evidence for
// diagnosis, but readers must never accept them as replayable bundles.
class BundleFiles {
public:
    explicit BundleFiles(const DebugCase& plan) : root_(plan.directory), remaining_(uint64_t(plan.budgetMiB) << 20) {}

    void open()
    {
        std::error_code error;
        if (!fs::create_directories(root_, error)) {
            throw debug::DebugError{"OutputError", "Cannot create new bundle " + utf8Path(root_) + ": " +
                (error ? error.message() : "directory already exists")};
        }
        rows_.open(root_ / "frames.jsonl", std::ios::binary);
        if (!rows_) { throw debug::DebugError{"OutputError", "Cannot open frame index"}; }
    }

    void write(const fs::path& relative, std::string_view bytes)
    {
        account(bytes.size());
        const auto path = root_ / relative;
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        if (ec) { throw debug::DebugError{"OutputError", ec.message()}; }
        std::ofstream stream(path, std::ios::binary);
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        stream.close();
        if (!stream) { throw debug::DebugError{"OutputError", "Cannot write " + utf8Path(path)}; }
    }

    Json writeJson(const fs::path& path, const Json& json)
    {
        const auto bytes = json.dump() + "\n";
        if (path == "case.json" && bytes.size() > (4u << 20)) {
            throw debug::DebugError{"BudgetExceeded", "Replay case including control journal exceeds 4 MiB"};
        }
        write(path, bytes);
        return {{"path", path.generic_string()}, {"sha256", debug::debugSha256(bytes)}};
    }

    void append(const Json& row)
    {
        const auto bytes = row.dump() + "\n";
        if (bytes.size() > (4u << 20) || indexBytes_ + bytes.size() > (192u << 20)) {
            throw debug::DebugError{"BudgetExceeded", "Frame index exceeds reader limits (4 MiB per row, 192 MiB total)"};
        }
        indexBytes_ += bytes.size();
        account(bytes.size());
        rows_ << bytes;
        if (!rows_) { throw debug::DebugError{"OutputError", "Cannot write frame index"}; }
        chain_ = debug::debugSha256(chain_ + bytes);
    }

    void publish(Json manifest)
    {
        rows_.close();
        if (!rows_) { throw debug::DebugError{"OutputError", "Cannot close frame index"}; }
        manifest["frameChainSha256"] = chain_;
        manifest["status"] = "complete";
        write("manifest.tmp", manifest.dump(2) + "\n");
        std::error_code ec;
        fs::rename(root_ / "manifest.tmp", root_ / "manifest.json", ec);
        if (ec) { throw debug::DebugError{"OutputError", "Cannot publish manifest: " + ec.message()}; }
    }

private:
    void account(uint64_t size)
    {
        if (size > remaining_) { throw debug::DebugError{"BudgetExceeded", "Bundle exceeds budgetMiB"}; }
        remaining_ -= size;
    }
    fs::path root_;
    uint64_t remaining_;
    uint64_t indexBytes_ = 0;
    std::ofstream rows_;
    std::string chain_;
};

inline std::string ppm(std::span<const uint32_t> pixels, uint32_t width, uint32_t height, uint32_t stride)
{
    std::string image = "P6\n" + std::to_string((width + stride - 1) / stride) + " " +
        std::to_string((height + stride - 1) / stride) + "\n255\n";
    image.reserve(image.size() + size_t((width + stride - 1) / stride) * ((height + stride - 1) / stride) * 3);
    for (uint32_t y = 0; y < height; y += stride) {
        for (uint32_t x = 0; x < width; x += stride) {
            image.append(reinterpret_cast<const char*>(&pixels[size_t(y) * width + x]), 3);
        }
    }
    return image;
}

inline Json frameTiming(const render::RenderGraphExecutionStats& stats)
{
    const auto ms = [](bool available, double value) -> Json { return available ? Json(value) : Json(nullptr); };
    Json nodes = Json::array();
    for (const auto& node : stats.nodes) {
        Json sections = Json::array();
        for (const auto& section : node.sections) {
            sections.push_back({{"name", section.name}, {"parent", section.parent == UINT32_MAX ? Json(nullptr) : Json(section.parent)},
                {"cpuMs", section.cpuMilliseconds}, {"gpuMs", ms(section.gpuTimingAvailable, section.gpuMilliseconds)},
                {"queue", static_cast<uint32_t>(section.queue)}, {"cpuOnly", section.cpuOnly}});
        }
        nodes.push_back({{"id", node.id}, {"name", node.name}, {"type", node.type},
            {"cpuMs", node.cpuMilliseconds}, {"gpuMs", ms(node.gpuTimingAvailable, node.gpuMilliseconds)},
            {"queue", static_cast<uint32_t>(node.queue)}, {"sections", std::move(sections)}});
    }
    return {{"executionId", stats.executionId}, {"graphGeneration", stats.graphGeneration},
        {"cpuMs", stats.cpuMilliseconds}, {"gpuMs", ms(stats.gpuTimingAvailable, stats.gpuMilliseconds)},
        {"overflow", stats.profilingOverflow}, {"nodes", std::move(nodes)},
        {"graphBytes", stats.graphManagedVramBytes}, {"historyBytes", stats.historyManagedVramBytes},
        {"providerBytes", stats.providerManagedVramBytes}, {"peakDeviceBytes", stats.peakDeviceTrackedVramBytes},
        {"asyncBranches", stats.asyncComputeBranches}, {"parallelPasses", stats.parallelRecordedPassCount},
        {"submissionBlockingPasses", stats.submissionBlockingPasses}, {"fallbackReasons", stats.conservativeFallbackReasons},
        {"scheduling", stats.scheduling.enabled ? Json{{"prepareNs", stats.scheduling.prepareNs},
            {"waitNs", stats.scheduling.waitNs}, {"frameWaitNs", stats.scheduling.frameWaitNs},
            {"submitNs", stats.scheduling.submitNs}} : Json(nullptr)},
        {"deviceBytes", stats.deviceTrackedVramBytes}, {"crossFrameWaits", stats.crossFrameWaitCount},
        {"submissionBatches", stats.submittedBatchCount}};
}

// Register the requests only after compilation and just before the runtime
// drains the queue. This works on frame zero and after a graph generation change.
class BundleObserver final : public render::IRenderDebugObserver {
public:
    explicit BundleObserver(const DebugCase& plan) : plan_(plan) {}
    render::RenderDebugRuntime runtime;
    std::optional<uint32_t> target;
    Json graph;
    Json bindings;

    void compiled(Json value) override
    {
        runtime.compiled(value);
        graph = std::move(value);
        declared_.clear();
        for (const auto* key : {"passes", "subsystems"}) {
            const auto group = graph.find(key); // Invalidation publishes the generation before the compiled inventory.
            if (group == graph.end()) { continue; }
            for (const auto& node : *group) {
                if (!node.value("active", false) || !node.contains("checkpoints")) { continue; }
                for (const auto& checkpoint : node.at("checkpoints")) {
                    declared_.emplace(node.at("name").get<std::string>(), checkpoint.get<std::string>());
                }
            }
        }
    }

    void beginExecution(render::Device& device, debug::DebugEvidenceStamp stamp,
        render::RenderSubsystemHost* subsystems) override
    {
        stamp_ = stamp;
        jobs_.clear();
        bindings = Json::array();
        observations_ = Json::array();
        if (target) {
            for (const auto& item : plan_.requests) {
                if (item.at("frame") != "all" && item.at("frame") != *target) { continue; }
                auto request = item;
                request.erase("frame");
                const auto method = request.contains("probes") ? "gpu.probe" : "capture.batch";
                const auto response = runtime.core().dispatch({{"method", method}, {"params", request}});
                if (response.at("status") != "ok") {
                    failure_ = {response.at("error").at("code"), response.at("error").at("message")};
                    break;
                }
                jobs_.push_back(response.at("result").at("job"));
            }
        }
        runtime.beginExecution(device, std::move(stamp), subsystems);
    }

    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t passId,
        std::string_view pass, std::span<const render::DebugResourceBinding> resources, const Json& values) override
    {
        const bool declared = declared_.contains({std::string(pass), std::string(checkpoint)});
        Json descriptions = Json::object();
        for (const auto& resource : resources) {
            const auto desc = runtime.describeResource(commands, resource);
            auto& entry = descriptions[resource.id];
            entry = Json::object();
            for (const auto* field : {"kind", "width", "height", "depth", "format", "size", "layout", "structureStride",
                    "captureSupported", "probeSupported", "reason", "requiresLayout", "layerCount", "mipCount", "visibility", "state"}) {
                if (desc.contains(field)) { entry[field] = desc.at(field); }
            }
            if (!declared) {
                entry.update({{"captureSupported", false}, {"probeSupported", false}, {"reason", "Undeclared checkpoint"}});
            }
        }
        bindings.push_back({{"pass", pass}, {"passId", passId}, {"checkpoint", checkpoint}, {"declared", declared},
            {"resources", std::move(descriptions)}});
        if (!values.empty()) {
            Json data = values;
            data.erase("streaming");
            data.erase("gpuScene");
            if (!data.empty()) {
                Json item{{"pass", pass}, {"checkpoint", checkpoint}, {"order", bindings.size() - 1}};
                if (data.dump().size() <= 16384) { item["values"] = std::move(data); }
                else { item["omitted"] = "Observation exceeds 16 KiB"; }
                observations_.push_back(std::move(item));
            }
        }
        runtime.boundary(commands, checkpoint, passId, pass, resources, values);
    }

    void endExecution(bool success) override { runtime.endExecution(success); }

    void complete(BundleFiles& files, Json& row)
    {
        runtime.poll();
        if (failure_) { throw *failure_; }
        const auto snapshot = runtime.core().latestSnapshot();
        if (!snapshot || snapshot->evidence.execution != stamp_.execution ||
            snapshot->evidence.generation != stamp_.generation || snapshot->evidence.graph != stamp_.graph) {
            throw debug::DebugError{"NotCaptured", "No completed snapshot for this execution"};
        }
        row["evidence"] = snapshot->evidence.value();
        row["debug"] = snapshot->values.at("debugControl");
        row["captures"] = Json::array();
        // A declaration alone says nothing about the actual resources seen.
        const auto graphHash = debug::debugSha256(graph.dump());
        if (graphHash != graphHash_) {
            graphHash_ = graphHash;
            graphFile_ = files.writeJson("graphs/" + graphHash + ".json", graph);
        }
        row["graph"] = graphFile_;
        row["observations"] = std::move(observations_);
        const Json observed{{"checkpoints", std::move(bindings)}};
        const auto hash = debug::debugSha256(observed.dump());
        if (hash != inventoryHash_) {
            inventoryHash_ = hash;
            inventory_ = files.writeJson("resources/" + hash + ".json", observed);
        }
        row["resources"] = inventory_;
        for (const auto& id : jobs_) {
            const auto job = runtime.core().completedCapture(id);
            if (!job) {
                const auto status = runtime.core().dispatch({{"method", "jobs.get"}, {"params", {{"job", id}}}});
                throw debug::DebugError{"NotCaptured", "Capture " + id + " failed: " + status.dump()};
            }
            const auto& evidence = job->snapshot.evidence;
            if (evidence.execution != stamp_.execution || evidence.generation != stamp_.generation ||
                evidence.graph != stamp_.graph || evidence.session != runtime.core().session()) {
                throw debug::DebugError{"StaleHandle", "Capture did not match its requested execution"};
            }
            const fs::path directory = fs::path("captures") / std::to_string(*target) / id;
            Json manifest = job->manifest();
            for (size_t i = 0; i < job->artifacts.size(); ++i) {
                const auto& bytes = job->artifacts[i].bytes;
                files.write(directory / (std::to_string(i) + ".bin"),
                    std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
                manifest["artifacts"][i]["sha256"] = debug::debugSha256(bytes);
            }
            auto reference = files.writeJson(directory / "manifest.json", debug::encodeLossless(manifest));
            reference["pass"] = evidence.pass;
            reference["checkpoint"] = evidence.checkpoint;
            if (job->snapshot.values.contains("probes")) { reference["probes"] = job->snapshot.values.at("probes"); }
            row["captures"].push_back(std::move(reference));
        }
    }

private:
    const DebugCase& plan_;
    debug::DebugEvidenceStamp stamp_;
    std::vector<std::string> jobs_;
    std::set<std::pair<std::string, std::string>> declared_;
    Json observations_;
    std::optional<debug::DebugError> failure_;
    std::string graphHash_, inventoryHash_;
    Json graphFile_, inventory_;
};

// Full resolution history is optional. Its upper bound is checked before
// starting the GPU workload. The first match retains a single contiguous window.
class FrameWindow {
public:
    explicit FrameWindow(const DebugCase& plan) : plan_(plan)
    {
        if (!plan.spec.contains("trigger")) { return; }
        const auto& trigger = plan.spec.at("trigger");
        checkFields(trigger, {"metric", "op", "value", "before", "after"}, "trigger");
        metric_ = caseString(trigger.at("metric"), "metric");
        requireCase(metric_ == "meanLuma" || metric_ == "lumaDelta" || metric_ == "gpuMs" ||
            metric_ == "validationErrors" || metric_.starts_with("probe."), "Unknown trigger metric");
        requireCase(metric_ != "validationErrors" || plan.validation, "validationErrors requires validation");
        op_ = trigger.at("op");
        requireCase(op_ == "gt" || op_ == "lt" || op_ == "ge" || op_ == "le", "Unknown trigger operator");
        threshold_ = caseNumber(trigger.at("value"), "trigger.value");
        before_ = caseCount(trigger.value("before", Json(0)), 0, 1024, "trigger.before");
        after_ = caseCount(trigger.value("after", Json(0)), 0, 1024, "trigger.after");
        const auto& extent = plan.spec.at("resolution");
        const uint64_t bytes = uint64_t(extent[0].get<uint32_t>()) * extent[1].get<uint32_t>() * 3;
        requireCase(before_ * bytes <= (256ull << 20), "Trigger pre-roll exceeds 256 MiB; reduce before or resolution");
    }

    void observe(BundleFiles& files, uint32_t frame, const render::RenderGraphPreviewRenderer& preview, Json& row)
    {
        const auto& pixels = preview.pixels();
        const uint32_t width = preview.width(), height = preview.height();
        const auto thumb = ppm(pixels, width, height, (width + 159) / 160);
        const auto thumbnailPath = "thumbnails/" + std::to_string(frame) + ".ppm";
        files.write(thumbnailPath, thumb);
        row["thumbnail"] = {{"path", thumbnailPath}, {"sha256", debug::debugSha256(thumb)}};
        uint64_t sum = 0;
        for (const auto pixel : pixels) {
            sum += (pixel & 255) * 2126 + ((pixel >> 8) & 255) * 7152 + ((pixel >> 16) & 255) * 722;
        }
        const double mean = double(sum) / (pixels.size() * 2550000.0);
        row["meanLuma"] = mean;
        row["lumaDelta"] = lastLuma_ ? Json(std::abs(mean - *lastLuma_)) : Json(nullptr);
        lastLuma_ = mean;
        while (!ring_.empty() && frame - ring_.front().first > before_) { ring_.pop_front(); }
        if (!metric_.empty() && !match_) {
            Json value;
            if (metric_ == "gpuMs") {
                if (row.at("timingResolved") == true && row.at("timing").at("overflow") == false) {
                    value = row.at("timing").at("gpuMs");
                }
            }
            else if (metric_.starts_with("probe.")) {
                const auto name = metric_.substr(6);
                for (const auto& capture : row.at("captures")) {
                    if (capture.contains("probes") && capture.at("probes").contains(name)) {
                        requireCase(value.is_null(), "Ambiguous probe trigger name: " + name);
                        value = capture.at("probes").at(name).at("matchedCount");
                    }
                }
            } else { value = row.at(metric_); }
            if (value.is_number()) {
                ++evaluations_;
                const double number = value.get<double>();
                if (op_ == "gt" ? number > threshold_ : op_ == "lt" ? number < threshold_ :
                    op_ == "ge" ? number >= threshold_ : number <= threshold_) {
                    match_ = frame;
                    hit_ = number;
                    for (const auto& [index, bytes] : ring_) { save(files, index, bytes); }
                    ring_.clear();
                }
            }
        }
        const bool keep = plan_.saveAll || plan_.saveFrames.contains(frame) || (match_ && frame <= *match_ + after_);
        // A replay can prove frame equality even when the original image was
        // outside the retention window. Benchmark mode never enters observe().
        auto bytes = ppm(pixels, width, height, 1);
        row["losslessSha256"] = debug::debugSha256(bytes);
        if (keep) {
            row["retention"] = "saved";
            save(files, frame, bytes);
        } else if (!match_ && before_) {
            row["retention"] = "pre-roll";
            if (ring_.size() == before_) { ring_.pop_front(); }
            ring_.emplace_back(frame, std::move(bytes));
        } else {
            row["retention"] = "digest";
        }
    }

    Json result() const
    {
        if (metric_.empty()) { return nullptr; }
        return {{"metric", metric_}, {"evaluated", evaluations_},
            {"state", match_ ? "triggered" : evaluations_ ? "not-triggered" : "inconclusive"},
            {"frame", match_ ? Json(*match_) : Json(nullptr)}, {"value", match_ ? Json(hit_) : Json(nullptr)},
            {"first", match_ ? Json(*match_ - std::min(*match_, before_)) : Json(nullptr)},
            {"last", match_ ? Json(std::min(plan_.count - 1, *match_ + after_)) : Json(nullptr)}};
    }

private:
    void save(BundleFiles& files, uint32_t frame, const std::string& bytes)
    {
        const auto name = "frames/" + std::to_string(frame);
        files.write(name + ".ppm", bytes);
    }
    const DebugCase& plan_;
    std::string metric_, op_;
    double threshold_ = 0, hit_ = 0;
    uint32_t before_ = 0, after_ = 0, evaluations_ = 0;
    std::optional<double> lastLuma_;
    std::optional<uint32_t> match_;
    std::deque<std::pair<uint32_t, std::string>> ring_;
};

class DebugBundle {
public:
    explicit DebugBundle(const DebugCase& plan) : plan_(plan), files_(plan), window_(plan)
    {
        files_.open();
        if (!plan.benchmark) {
            observer_.emplace(plan);
            preview_->setDebugObserver(&*observer_);
        }
    }
    ~DebugBundle() { closePreview(); }
    render::RenderGraphPreviewRenderer& preview() { return *preview_; }
    render::ValidationSink validationSink()
    {
        return plan_.validation ? observer_->runtime.validationSink() : render::ValidationSink{};
    }
    render::RenderDebugRuntime& runtime() { return observer_->runtime; }
    void storeSettings(const Json& settings) { settings_ = files_.writeJson("settings.json", settings); }
    void prepare(std::optional<uint32_t> index)
    {
        if (observer_) { observer_->target = index; }
    }
    void complete(std::optional<uint32_t> index, uint64_t ordinal, const render::RenderView& view,
        const std::vector<render::RenderGraphExecutionStats>& completed, const Json& changes, double renderMs)
    {
        const auto& submitted = preview_->executionStats();
        const auto match = std::find_if(completed.begin(), completed.end(), [&](const auto& stats) {
            return stats.executionId == submitted.executionId && stats.graphGeneration == submitted.graphGeneration;
        });
        Json row{{"ordinal", ordinal}, {"frame", index ? Json(*index) : Json(nullptr)},
            {"renderWallMs", renderMs},
            {"camera", view.cameraProperties()}, {"cutSerial", view.cutSerial()}, {"changes", changes},
            {"time", index ? Json(double(*index) / plan_.spec.at("fps").get<double>()) : Json(nullptr)},
            {"timing", frameTiming(match == completed.end() ? submitted : *match)}, {"timingResolved", match != completed.end()}};
        if (observer_) {
            observer_->complete(files_, row);
            if (plan_.validation) {
                const auto messages = runtime().core().events("validation");
                // The callback has no pass stamp. Count new arrivals in this interval only.
                const uint64_t dropped = messages.at("dropped");
                const auto& events = messages.at("events");
                uint32_t errors = 0;
                for (size_t i = validationCursor_ > dropped ? size_t(validationCursor_ - dropped) : 0; i < events.size(); ++i) {
                    if (events.at(i).at("severity") == render::ValidationSeverity::Error) { ++errors; }
                }
                row["validationErrors"] = validationCursor_ < dropped ? Json(nullptr) : Json(errors);
                validationCursor_ = dropped + events.size();
                row["validationDropped"] = messages.at("dropped");
            }
            if (index) { window_.observe(files_, *index, *preview_, row); }
        }
        files_.append(row);
    }
    void finish(const render::RenderSampleLoadResult& sample, std::string_view output, const fs::path& recording)
    {
        closePreview();
        const auto digest = files_.writeJson("case.json", plan_.spec);
        Json manifest{{"schema", "metallic.debug-bundle.v1"}, {"caseSha256", digest.at("sha256")},
            {"inputs", plan_.inputs}, {"replayCaseSha256", plan_.replay.empty() ? Json(nullptr) : Json(plan_.replayCaseHash)},
            {"sample", plan_.spec.at("sample")}, {"scene", sample.desc.scenePath}, {"graph", sample.graph.name()},
            {"output", output}, {"frames", plan_.count}, {"warmup", plan_.spec.at("warmup")},
            {"mode", plan_.spec.at("mode")}, {"clock", plan_.spec.at("clock")}, {"fps", plan_.spec.at("fps")},
            {"resolution", plan_.spec.at("resolution")}, {"trigger", window_.result()},
            {"settings", settings_},
            {"recording", recording.empty() ? Json(nullptr) : Json(utf8Path(recording))},
            {"session", observer_ ? Json(runtime().core().session()) : Json(nullptr)},
            {"validation", plan_.validation}, {"performanceEligible", plan_.benchmark}};
        if (!recording.empty()) {
            const auto videoHash = debug::debugFileSha256(recording);
            if (!videoHash) { throw videoHash.error(); }
            manifest["recordingSha256"] = *videoHash;
        }
#ifdef _WIN32
        std::wstring module(32768, L'\0');
        const auto length = GetModuleFileNameW(nullptr, module.data(), static_cast<DWORD>(module.size()));
        if (!length || length >= module.size()) { throw debug::DebugError{"InvalidFile", "Cannot locate current executable"}; }
        module.resize(length);
        const auto executableHash = debug::debugFileSha256(fs::path(module));
        if (!executableHash) { throw executableHash.error(); }
        manifest["executableSha256"] = *executableHash;
#endif
        if (plan_.validation) {
            auto messages = runtime().core().events("validation");
            const auto& events = messages.at("events");
            messages["retainedErrors"] = std::count_if(events.begin(), events.end(), [](const Json& item) {
                return item.at("severity") == render::ValidationSeverity::Error;
            });
            manifest["validationLog"] = files_.writeJson("validation.json", messages);
            manifest["synchronizationValidation"] = true;
        }
        files_.publish(std::move(manifest));
        const Json receipt{{"event", "LookDevDebugBundle"}, {"directory", utf8Path(plan_.directory)},
            {"frames", plan_.count}, {"mode", plan_.spec.at("mode")}, {"trigger", window_.result()}};
        std::puts(receipt.dump().c_str());
    }

private:
    // GPU readbacks need a live device. The Vulkan messenger in turn needs
    // its validation sink until device teardown has completed.
    void closePreview()
    {
        if (preview_ && observer_) {
            preview_->setDebugObserver(nullptr);
            observer_->runtime.stop();
            observer_->runtime.drain();
        }
        preview_.reset();
    }
    const DebugCase& plan_;
    BundleFiles files_;
    FrameWindow window_;
    Json settings_;
    uint64_t validationCursor_ = 0;
    std::optional<BundleObserver> observer_;
    std::optional<render::RenderGraphPreviewRenderer> preview_{std::in_place};
};

} // namespace metallic::lookdev
