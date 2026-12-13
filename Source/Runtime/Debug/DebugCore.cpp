#include "Runtime/Debug/DebugCore.h"
#include "Runtime/Debug/DebugProbe.h"
#include "Runtime/Debug/ShaderTraceCore.h"
#include "Runtime/Debug/DebugHash.h"

#include <algorithm>
#include <random>
#include <set>

namespace metallic::debug {
namespace {

[[noreturn]] void reject(std::string code, std::string message)
{
    throw DebugError{std::move(code), std::move(message)};
}

DebugValue perfCapabilities()
{
    // Report what this service knows, not what an external tool might be able to do here.
    const auto capability = [](const char* status, const char* provider, const char* reason,
                                DebugValue tool = nullptr, DebugValue repositoryScript = nullptr) -> DebugValue {
        return {{"status", status}, {"provider", provider}, {"reason", reason}, {"tool", std::move(tool)},
            {"repositoryScript", std::move(repositoryScript)}, {"toolVersion", nullptr}, {"verificationArtifact", nullptr}};
    };
    const auto nsight = [&](const char* reason) {
        return capability("blocked", "external", reason, "NVIDIA Nsight Graphics");
    };
    return {{"schemaVersion", 1}, {"scope", "target-debug-service"}, {"capabilities", {
        {"render_graph_checkpoint_capture", capability("supported-unverified", "debug-control",
            "capture.batch is implemented; the selected graph, checkpoint, resource and execution must still be validated.")},
        {"graphics_capture", nsight("No live Nsight capture or replay has been verified by this service.")},
        {"gpu_trace_metrics_export", nsight("No GPU Trace metrics export has been verified by this service.")},
        {"shader_summary_export", nsight("No Shader Summary export has been verified by this service.")},
        {"source_hotspots", nsight("A live Source/IL export and its shader selection have not been verified by this service.")},
        {"dependencies", nsight("Instruction dependency view and export availability have not been established for this installation.")},
        {"full_disassembly", nsight("Native disassembly availability for this installation and shader has not been established.")},
        {"nvperf_range_counters", capability("blocked", "external",
            "GPU, driver, SDK and counter permissions have not been checked; the external runner must verify them.",
            "NVIDIA Nsight Perf SDK", "Tools/Perf/NvPerf.py")},
        {"native_source_csv_parse", capability("supported-unverified", "repository-script",
            "The offline parser accepts supplied Source/IL exports; this does not establish live export or shader binding.",
            nullptr, "Tools/Perf/NsightSource.py")},
        {"workload_case", capability("supported-unverified", "repository-script",
            "Python manifests identify runner experiments. Live diagnostic cases have their own session and generation.",
            nullptr, "Tools/Perf/WorkloadCase.py")},
        {"experiment", capability("supported-unverified", "repository-script",
            "Experiment orchestration is external and has not been run by this service.",
            nullptr, "Tools/Perf/ExperimentRunner.py")},
        {"engine_case_registry", capability("supported-unverified", "debug-control",
            "The selected graph must have observed a frozen early or late stream software bin checkpoint.")},
        {"software_bins", capability("supported-unverified", "debug-control",
            "Diagnostic counters and indirect arguments require a successful tracked execution.")},
        {"timing_reduction", capability("supported-unverified", "metallicctl",
            "Offline reduction consumes validated samples from the external runner.")}
    }}};
}

bool terminal(std::string_view state)
{
    return state == "Ready" || state == "Cancelled" || state == "Failed";
}

const DebugValue* declaredCheckpoints(const DebugValue& node)
{
    const auto points = node.find("checkpoints");
    return points != node.end() && !points->empty() ? &*points : nullptr;
}

DebugValue page(DebugValue value, const DebugValue& params)
{
    if (!value.is_array()) { return value; }
    const uint64_t offset = debugUnsigned(params.value("offset", DebugValue(0)));
    const uint64_t count = std::min(debugUnsigned(params.value("count", DebugValue(256))), uint64_t(4096));
    const uint64_t size = value.size();
    if (offset > size) { reject("OutOfRange", "Page offset exceeds array length"); }
    DebugValue items = DebugValue::array();
    for (uint64_t i = offset; i < size && i - offset < count; ++i) { items.push_back(std::move(value[i])); }
    return {{"items", std::move(items)}, {"offset", offset}, {"total", size}, {"truncated", offset + count < size}};
}

} // namespace

DebugValue paginateDebugValue(DebugValue value, const DebugValue& params)
{
    return page(std::move(value), params);
}

DebugValue DebugCapture::manifest() const
{
    DebugValue result{{"version", 1}, {"evidence", snapshot.evidence.value()},
        {"values", snapshot.values}, {"artifacts", DebugValue::array()}};
    for (size_t i = 0; i < artifacts.size(); ++i) {
        auto item = artifacts[i].metadata;
        item["index"] = i;
        item["bytes"] = artifacts[i].bytes.size();
        item["layout"] = artifacts[i].layout.schema();
        item["file"] = std::to_string(i) + ".bin";
        result["artifacts"].push_back(std::move(item));
    }
    return result;
}

DebugResult<DebugValue> DebugCapture::evaluationRoot() const
{
    DebugValue root = snapshot.values;
    root["buffers"] = DebugValue::object();
    root["coverage"] = DebugValue::object();
    root.erase("shaderTraceCompletion");
    root.erase("shaderTrace"); // Offline results always come from the hashed raw artifact.
    uint64_t elementCount = 0;
    for (const auto& artifact : artifacts) {
        if (artifact.metadata.value("kind", "") == "shader-trace-v1") {
            auto decoded = decodeShaderTraceArtifact(artifact.bytes, artifact.metadata.at("sha256").get<std::string>());
            if (!decoded) { return std::unexpected(decoded.error()); }
            if (root.contains("shaderTrace")) { return std::unexpected(DebugError{"InvalidShaderTrace", "Duplicate trace artifact"}); }
            root["shaderTraceCompletion"] = {{"outcome",decoded->at("outcome")},
                {"selectedScopeComplete",decoded->at("selectedScopeComplete")}, {"parserVersion",kShaderTraceParserVersion}};
            root["shaderTrace"] = std::move(*decoded);
            root["coverage"]["shaderTrace"] = artifact.metadata;
            continue;
        }
        if (!artifact.layout.stride) { return std::unexpected(DebugError{"LayoutMismatch", "Missing layout"}); }
        elementCount += artifact.bytes.size() / artifact.layout.stride;
        if (elementCount > 262144) {
            return std::unexpected(DebugError{"BudgetExceeded", "CPU eval supports 262144 captured elements; capture a smaller range"});
        }
        auto decoded = decodeBuffer(artifact.bytes, artifact.layout);
        if (!decoded) { return std::unexpected(decoded.error()); }
        const std::string id = artifact.metadata.at("id").get<std::string>();
        if (artifact.metadata.value("kind", "") == "gpuProbe") {
            auto summary = summarizeProbe(artifact.bytes, artifact.metadata);
            if (!summary) { return std::unexpected(summary.error()); }
            root["probes"][artifact.metadata.at("name").get<std::string>()] = std::move(*summary);
        } else { root["buffers"][id] = std::move(*decoded); }
        root["coverage"][id] = artifact.metadata;
    }
    addCaptureRelations(root);
    return root;
}

DebugCore::DebugCore(DebugLimits limits) : limits_(limits)
{
    std::random_device random;
    std::array<uint8_t, 16> bytes;
    for (auto& b : bytes) { b = static_cast<uint8_t>(random()); }
    session_ = hexEncode(bytes);
    if (!limits_.snapshotCount || !limits_.queueCount || !limits_.commandsPerFrame ||
        !limits_.snapshotBytes || !limits_.jobBytes || !limits_.frameBytes || limits_.jobBytes > limits_.capturePoolBytes ||
        limits_.capturePoolBytes > (1ull << 30) || limits_.snapshotBytes > (1ull << 30) ||
        limits_.frameBytes > (1ull << 30) || !limits_.probeScanBytes || limits_.probeScanBytes > (1ull << 30) ||
        limits_.queueCount > 4096 || limits_.snapshotCount > 10000 || limits_.commandsPerFrame > 256) {
        throw std::invalid_argument("Invalid DebugLimits");
    }
}

void DebugCore::setProcess(uint32_t pid, std::string startTime)
{
    std::lock_guard lock(mutex_);
    process_ = {{"pid", pid}, {"startTime", std::move(startTime)}};
}

void DebugCore::setSchema(std::string name, DebugValue schema)
{
    std::lock_guard lock(mutex_);
    schemas_[std::move(name)] = std::move(schema);
}

void DebugCore::setGraph(DebugValue graph)
{
    // Publish the registration gate, not a resource capability: actual bindings,
    // initialized resource state and queue capabilities are checked at recording.
    for (const char* group : {"passes", "subsystems"}) {
        const auto nodes = graph.find(group);
        if (nodes == graph.end()) { continue; }
        for (auto& node : *nodes) {
            const bool active = node.value("active", false);
            const bool declared = active && declaredCheckpoints(node);
            const char* support = declared ? "unknown" : "unsupported";
            node["checkpointAvailability"] = {{"status", !active ? "inactive" : declared ? "declared" : "notDeclared"},
                {"capture", support}, {"probe", support}};
        }
    }
    std::lock_guard lock(mutex_);
    if (graph_.value("id", "") != graph.value("id", "") ||
        graph_.value("generation", uint64_t(0)) != graph.value("generation", uint64_t(0))) {
        perfCases_.clear();
    }
    graph_ = std::move(graph);
    for (auto& [id, job] : jobs_) {
        if (job.state == "Queued" && (job.request.graph != graph_.value("id", "") ||
                job.request.generation != graph_.value("generation", uint64_t(0)))) {
            job.state = "Failed";
            job.error = {"StaleHandle", "Graph or scene generation changed before capture"};
        }
    }
}

void DebugCore::setEngineState(DebugValue state)
{
    std::lock_guard lock(mutex_);
    engineState_ = std::move(state);
}

void DebugCore::pushEvent(std::string provider, DebugValue event)
{
    std::lock_guard lock(mutex_);
    auto& queue = events_[provider];
    if (queue.size() == 256) { queue.pop_front(); ++droppedEvents_[provider]; }
    queue.push_back(std::move(event));
}

DebugValue DebugCore::events(std::string_view provider) const
{
    std::lock_guard lock(mutex_);
    const std::string name(provider);
    const auto found = events_.find(name);
    return {{"events", found == events_.end() ? DebugValue::array() : DebugValue(found->second)},
        {"dropped", droppedEvents_.contains(name) ? droppedEvents_.at(name) : 0}};
}

void DebugCore::publish(DebugSnapshot snapshot)
{
    snapshot.evidence.session = session_;
    const uint64_t bytes = snapshot.values.dump(-1, ' ', false, DebugValue::error_handler_t::replace).size();
    if (bytes > limits_.snapshotBytes) { return; }
    std::lock_guard lock(mutex_);
    // Completion collection may happen out of order across graphs/queues.
    auto entry = std::make_shared<const DebugSnapshot>(std::move(snapshot));
    auto position = std::upper_bound(snapshots_.begin(), snapshots_.end(), entry,
        [](const auto& a, const auto& b) { return a->evidence.sample < b.first->evidence.sample; });
    snapshots_.insert(position, {std::move(entry), bytes});
    snapshotBytes_ += bytes;
    while (snapshots_.size() > limits_.snapshotCount || snapshotBytes_ > limits_.snapshotBytes) {
        snapshotBytes_ -= snapshots_.front().second;
        snapshots_.pop_front();
    }
}

void DebugCore::expireLocked()
{
    const auto now = std::chrono::steady_clock::now();
    for (auto& [id, job] : jobs_) {
        if (!terminal(job.state) && now >= job.deadline) {
            job.state = "Cancelled";
            job.error = {"Timeout", "Capture deadline reached; submitted work remains alive until completion"};
        }
    }
    updateWatchesLocked();
}

void DebugCore::expire()
{
    std::lock_guard lock(mutex_);
    expireLocked();
}

void DebugCore::pruneLocked(uint64_t needed)
{
    for (auto it = order_.begin(); it != order_.end() &&
            (captureBytes_ + needed > limits_.capturePoolBytes || jobs_.size() >= limits_.queueCount);) {
        auto found = jobs_.find(*it);
        const bool pinned = std::any_of(watches_.begin(), watches_.end(), [&](const auto& item) {
            return item.second.job == *it && (item.second.state == "Active" || item.second.state == "Triggered");
        });
        if (!pinned && found != jobs_.end() && terminal(found->second.state) &&
            (found->second.capture || found->second.reservedBytes == 0)) {
            captureBytes_ -= found->second.reservedBytes;
            jobs_.erase(found);
            it = order_.erase(it);
        } else { ++it; }
    }
}

std::vector<DebugCaptureRequest> DebugCore::takeRequests(std::string_view graph, uint64_t generation)
{
    std::lock_guard lock(mutex_);
    expireLocked();
    std::vector<DebugCaptureRequest> requests;
    const auto begin = std::chrono::steady_clock::now();
    ++executionTick_;
    uint32_t scheduled = 0;
    for (auto& [id, watch] : watches_) {
        if (scheduled >= limits_.commandsPerFrame || std::chrono::steady_clock::now() - begin >= std::chrono::milliseconds(1)) { break; }
        if (watch.state != "Active" || !watch.job.empty() || executionTick_ < watch.nextTick) { continue; }
        try { watch.job = enqueueCaptureLocked(watch.specification, true).at("job"); ++scheduled; }
        catch (const DebugError& error) { watch.state = "Failed"; watch.result = {{"reason", error.code}}; }
    }
    for (const auto& id : order_) {
        auto& job = jobs_.at(id);
        if (job.state != "Queued" || job.request.shaderTrace) { continue; }
        if (job.request.graph != graph || job.request.generation != generation) {
            job.state = "Failed";
            job.error = {"StaleHandle", "Capture generation is no longer current"};
            continue;
        }
        if (job.request.groupRemaining > limits_.commandsPerFrame - requests.size()) { break; }
        requests.push_back(job.request);
        job.state = "Recording";
        for (auto& [watchId, watch] : watches_) {
            if (watch.job == id && watch.state == "Active") {
                ++watch.samples; watch.nextTick = executionTick_ + watch.every;
            }
        }
        if (job.request.groupRemaining == 1 && (requests.size() >= limits_.commandsPerFrame ||
            std::chrono::steady_clock::now() - begin >= std::chrono::milliseconds(1))) { break; }
    }
    return requests;
}

bool DebugCore::reserve(std::string_view id, uint64_t bytes)
{
    std::lock_guard lock(mutex_);
    pruneLocked(bytes);
    auto found = jobs_.find(std::string(id));
    if (found == jobs_.end() || terminal(found->second.state) || found->second.reservedBytes ||
        bytes > limits_.jobBytes || bytes > limits_.capturePoolBytes - captureBytes_) { return false; }
    found->second.reservedBytes = bytes;
    captureBytes_ += bytes;
    return true;
}

void DebugCore::transition(std::string_view id, std::string state)
{
    std::lock_guard lock(mutex_);
    auto found = jobs_.find(std::string(id));
    if (found != jobs_.end() && !terminal(found->second.state)) { found->second.state = std::move(state); }
}

bool DebugCore::cancelled(std::string_view id) const
{
    std::lock_guard lock(mutex_);
    const auto found = jobs_.find(std::string(id));
    return found == jobs_.end() || found->second.state == "Cancelled" || found->second.state == "Failed";
}

void DebugCore::fail(std::string_view id, DebugError error)
{
    std::lock_guard lock(mutex_);
    const auto found = jobs_.find(std::string(id));
    if (found == jobs_.end()) { return; }
    auto& job = found->second;
    captureBytes_ -= job.reservedBytes;
    job.reservedBytes = 0;
    job.capture.reset();
    if (job.state != "Cancelled") { job.state = "Failed"; job.error = std::move(error); }
}

void DebugCore::complete(std::string_view id, std::shared_ptr<const DebugCapture> capture)
{
    std::lock_guard lock(mutex_);
    const auto found = jobs_.find(std::string(id));
    if (found == jobs_.end()) { return; }
    auto& job = found->second;
    if (job.state == "Cancelled" || job.state == "Failed") {
        captureBytes_ -= job.reservedBytes; job.reservedBytes = 0;
    } else {
        job.capture = std::move(capture);
        job.state = "Ready";
    }
    updateWatchesLocked();
}

DebugValue DebugCore::enqueueCaptureLocked(const DebugValue& params, bool probe)
{
    if (params.contains("frame")) {
        reject("Unsupported", "GPU jobs target the next eligible execution. Replay a case to capture a past frame.");
    }
    if (graph_.empty() || graph_.value("state", "Ready") != "Ready") { reject("NotReady", "No compiled graph"); }
    const auto specifications = params.contains("batches") ? params.at("batches") : DebugValue::array({params});
    if (!specifications.is_array() || specifications.empty() || specifications.size() > limits_.commandsPerFrame) {
        reject("InvalidArgument", "A checkpoint group must fit within commandsPerFrame");
    }
    std::vector<DebugJob> pending;
    for (const auto& specification : specifications) {
        if (specification.contains("frame")) {
            reject("Unsupported", "Historical GPU capture requires replay");
        }
        const auto resources = specification.value("resources", DebugValue::array());
        if (probe) {
            const auto valid = validateProbeSpecification(specification);
            if (!valid) { reject(valid.error().code, valid.error().message); }
        } else if (specification.contains("probes")) { reject("InvalidArgument", "GPU work requires gpu.probe"); }
        if (!resources.is_array() || (!probe && resources.empty()) || resources.size() > 64) { reject("InvalidArgument", "Expected 1..64 resources"); }
        const std::string pass = specification.at("pass").get<std::string>();
        const std::string checkpoint = specification.value("checkpoint", "AfterPass");
        bool valid = false;
        for (const char* group : {"passes", "subsystems"}) {
            for (const auto& node : graph_.value(group, DebugValue::array())) {
                if (node.at("name") != pass || !node.value("active", false)) { continue; }
                const auto* points = declaredCheckpoints(node);
                if (points && std::find(points->begin(), points->end(), checkpoint) != points->end()) { valid = true; }
            }
        }
        if (!valid) { reject("Unsupported", "Pass/checkpoint is not registered in the active graph"); }
        const auto generation = debugUnsigned(specification.value("generation", graph_.value("generation", DebugValue(0))));
        if (generation != graph_.value("generation", uint64_t(0))) { reject("StaleHandle", "Graph generation changed"); }
        std::set<std::string> names;
        for (const auto& resource : resources) {
            if (!resource.is_object() || !names.insert(resource.at("id").get<std::string>()).second) { reject("InvalidArgument", "Resource IDs must be unique"); }
        }
        const auto timeout = debugUnsigned(specification.value("timeoutMs", DebugValue(30000)), 300000);
        if (!timeout) { reject("InvalidArgument", "timeoutMs must be positive"); }
        DebugJob job;
        job.request = {"", graph_.value("id", ""), generation, specification, static_cast<uint32_t>(specifications.size() - pending.size())};
        job.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout);
        pending.push_back(std::move(job));
    }
    pruneLocked();
    if (pending.size() > limits_.queueCount - jobs_.size()) { reject("QueueFull", "Capture job queue is full"); }
    DebugValue result = DebugValue::array();
    for (auto& job : pending) {
        const std::string id = std::to_string(nextJob_++);
        job.request.id = id;
        result.push_back({{"job", id}, {"state", "Queued"}, {"generation", job.request.generation}});
        jobs_.emplace(id, std::move(job)); order_.push_back(id);
    }
    return params.contains("batches") ? DebugValue{{"jobs", std::move(result)}, {"sameExecution", true}} : result.front();
}

// Register frozen stream raster inputs only. No caller-supplied resource
// expression, program, file path or process command reaches the renderer.
DebugValue DebugCore::perfRouteLocked(std::string_view method, const DebugValue& params)
{
    const auto requireFields = [&](std::initializer_list<std::string_view> allowed) {
        for (const auto& [key, _] : params.items()) {
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
                reject("InvalidArgument", "Unknown perf parameter: " + key);
            }
        }
    };
    if (method == "perf.case.list") {
        requireFields({});
        return {{"cases", perfCases_}};
    }
    if (method != "perf.case.create" && method != "perf.collect" && method != "perf.analyze") {
        reject("Unsupported", "Unknown perf operation");
    }
    const auto generation = graph_.value("generation", uint64_t(0));
    const auto graph = graph_.value("id", "");
    if (params.contains("generation") && debugUnsigned(params.at("generation")) != generation) {
        reject("StaleHandle", "Graph generation changed");
    }
    const auto observed = [&](const std::string& pass, const std::string& checkpoint) -> const DebugValue& {
        const auto latest = std::find_if(snapshots_.rbegin(), snapshots_.rend(), [&](const auto& entry) {
            const auto& stamp = entry.first->evidence;
            return stamp.graph == graph && stamp.generation == generation &&
                stamp.provenance.value("completion", "") == "Ready" && stamp.provenance.value("executionComplete", false);
        });
        if (latest == snapshots_.rend()) { reject("NotReady", "Need a completed graph execution"); }
        const auto& snapshot = latest->first->values;
        const auto key = "hybrid." + pass + "." + checkpoint;
        if (!snapshot.contains(key)) { reject("Unsupported", "No stream software bins at this checkpoint"); }
        return snapshot.at(key);
    };
    if (method == "perf.case.create") {
        requireFields({"workload", "state", "pass", "generation"});
        const auto workload = params.at("workload").get<std::string>();
        const bool early = workload == "GPUDriven.Raster.Early.Software";
        if ((!early && workload != "GPUDriven.Raster.Late.Software") || params.at("state") != "frozen") {
            reject("Unsupported", "Expected a registered frozen early or late software raster case");
        }
        if (graph.empty() || graph_.value("state", "Ready") != "Ready") { reject("NotReady", "No compiled graph"); }
        const std::string checkpoint = early ? "AfterStreamEarlyBins" : "AfterStreamLateBins";
        const auto requested = params.value("pass", "");
        if (requested.size() > 128) { reject("BudgetExceeded", "Pass name exceeds 128 bytes"); }
        std::string pass;
        for (const auto& node : graph_.at("passes")) {
            if (!node.value("active", false) || node.value("type", "") != "VisibilityBufferPass" ||
                (!requested.empty() && node.at("name") != requested)) { continue; }
            const auto* points = declaredCheckpoints(node);
            if (!points || std::find(points->begin(), points->end(), checkpoint) == points->end()) { continue; }
            if (!pass.empty()) { reject("InvalidArgument", "Several raster passes are active. Specify pass"); }
            pass = node.at("name").get<std::string>();
        }
        if (pass.empty()) { reject("Unsupported", "No active stream raster checkpoint"); }
        if (pass.size() > 128) { reject("BudgetExceeded", "Pass name exceeds 128 bytes"); }
        const auto& identity = observed(pass, checkpoint);
        if (!identity.at("snapshotFrozen").get<bool>() || identity.at("forceHardware").get<bool>() ||
            !debugUnsigned(identity.at("freezeEpoch")) || identity.at("spirvFnv1a64") == "") {
            reject("Unsupported", "Requires a frozen raster cut and an identified software kernel");
        }
        DebugValue manifest{{"protocol", "metallic-perf-case-v1"}, {"session", session_}, {"graph", graph},
            {"generation", generation}, {"workload", workload}, {"state", "frozen"}, {"pass", pass},
            {"checkpoint", checkpoint}, {"shader", identity}, {"backend", "debug"}, {"level", "bins"},
            {"rawBytes", 76u}, {"scope", "single-execution software raster inputs"}};
        const auto id = debugSha256(manifest.dump());
        for (const auto& item : perfCases_) {
            if (item.at("id") == id) { return item; }
        }
        if (perfCases_.size() >= 16) { reject("BudgetExceeded", "At most 16 cases per graph generation"); }
        manifest["id"] = id;
        perfCases_.push_back(manifest);
        return manifest;
    }

    const auto id = params.at("case").get<std::string>();
    const auto selected = std::find_if(perfCases_.begin(), perfCases_.end(), [&](const auto& item) { return item.at("id") == id; });
    if (selected == perfCases_.end()) { reject("StaleHandle", "No such case for this graph generation"); }
    if (method == "perf.collect") {
        requireFields({"case", "backend", "level", "generation", "count", "timeoutMs"});
        if (params.value("backend", "debug") != "debug" || params.value("level", "bins") != "bins") {
            reject("Unsupported", "Only the debug bins backend is registered");
        }
        if (debugUnsigned(params.value("count", DebugValue(1))) != 1 || limits_.jobBytes < 76 || limits_.frameBytes < 76) {
            reject("BudgetExceeded", "A collection reads one 16-word bin header and three indirect arguments");
        }
        const auto pass = selected->at("pass").get<std::string>();
        if (observed(pass, selected->at("checkpoint").get_ref<const std::string&>()) != selected->at("shader")) {
            reject("StaleHandle", "Frozen raster identity changed");
        }
        const std::string prefix = "hybrid." + pass + ".";
        auto result = enqueueCaptureLocked({{"pass", pass}, {"checkpoint", selected->at("checkpoint")},
            {"generation", generation}, {"timeoutMs", params.value("timeoutMs", DebugValue(30000))},
            {"resources", {{{"id", prefix + "clusters"}, {"count", 16}},
                {{"id", prefix + "arguments"}, {"offset", 12}, {"count", 3}}}}}, false);
        auto& request = jobs_.at(result.at("job").get<std::string>()).request;
        request.perfCase = *selected;
        result["case"] = id;
        return result;
    }

    requireFields({"case", "job", "generation"});
    const auto job = params.at("job").get<std::string>();
    const auto found = jobs_.find(job);
    if (found == jobs_.end()) { reject("NotCaptured", "Job expired or was evicted"); }
    if (found->second.request.perfCase != *selected) { reject("StaleHandle", "Job does not belong to the requested case"); }
    const auto& capture = found->second.capture;
    if (!capture) {
        if (!found->second.error.code.empty()) { throw found->second.error; }
        reject("NotReady", "Collection has not completed");
    }
    const auto& evidence = capture->snapshot.evidence;
    if (!evidence.provenance.value("executionComplete", false) || evidence.provenance.value("completion", "") != "Ready") {
        reject("NotCaptured", "Incomplete execution");
    }
    const auto& artifacts = capture->artifacts;
    const auto bins = decodeBuffer(artifacts.at(0).bytes, artifacts.at(0).layout);
    const auto args = decodeBuffer(artifacts.at(1).bytes, artifacts.at(1).layout);
    if (!bins) { throw bins.error(); }
    if (!args) { throw args.error(); }
    uint64_t hardware = 0;
    for (size_t i = 0; i < 4; ++i) { hardware += debugUnsigned(bins->at(i)); }
    return {{"case", id}, {"job", job}, {"evidence", evidence.value()}, {"checkpoint", selected->at("checkpoint")},
        {"hardwareBinCount", hardware}, {"softwareBinCount", bins->at(4)}, {"capacity", bins->at(5)},
        {"width", bins->at(6)}, {"height", bins->at(7)}, {"activeGroups", bins->at(15)},
        {"candidates", bins->at(12)}, {"candidateOverflow", bins->at(14)}, {"softwareDispatch", *args},
        {"scope", "diagnostic bin counts and indirect arguments"}, {"normalTiming", false}, {"candidateAccepted", false}};
}

DebugValue debugErrorResponse(const DebugValue& id, std::string code, std::string message)
{
    return {{"version", 1}, {"id", id}, {"status", "error"}, {"error", {{"code", std::move(code)}, {"message", std::move(message)}}}};
}

DebugValue DebugCore::dispatch(const DebugValue& request)
{
    const auto id = request.is_object() ? request.value("id", DebugValue(nullptr)) : DebugValue(nullptr);
    try {
        if (!request.is_object() || request.value("version", 1) != 1 || !request.contains("method")) { reject("ProtocolError", "Expected version 1 request"); }
        if (request.contains("session") && request.at("session") != session_) { reject("StaleSession", "Engine process session changed"); }
        auto params = request.value("params", DebugValue::object());
        if (!params.is_object()) { reject("InvalidArgument", "params must be an object"); }
        auto result = route(request.at("method").get<std::string>(), params);
        return {{"version", 1}, {"id", id}, {"status", "ok"}, {"result", std::move(result)}};
    } catch (const DebugError& error) { return debugErrorResponse(id, error.code, error.message); }
    catch (const std::exception& error) { return debugErrorResponse(id, "InvalidArgument", error.what()); }
}

std::shared_ptr<const DebugSnapshot> DebugCore::latestSnapshot() const
{
    std::lock_guard lock(mutex_);
    for (auto it = snapshots_.rbegin(); it != snapshots_.rend(); ++it) {
        if (it->first->evidence.provenance.value("completion", "Ready") == "Ready") { return it->first; }
    }
    return {};
}

std::shared_ptr<const DebugCapture> DebugCore::completedCapture(std::string_view id) const
{
    std::lock_guard lock(mutex_);
    const auto found = jobs_.find(std::string(id));
    return found != jobs_.end() && found->second.state == "Ready" ? found->second.capture : nullptr;
}

DebugValue DebugCore::describeGraphLocked() const
{
    // Completion can be out of order. Never infer this frame's bindings from
    // another graph, a previous compilation, or a failed recording.
    const auto graphId = graph_.value("id", "");
    const auto generation = graph_.value("generation", uint64_t{0});
    const auto latest = std::find_if(snapshots_.rbegin(), snapshots_.rend(), [&](const auto& entry) {
        const auto& snapshot = *entry.first;
        const auto& stamp = snapshot.evidence;
        return stamp.graph == graphId && stamp.generation == generation && stamp.provenance.value("completion", "") == "Ready" &&
            stamp.provenance.value("executionComplete", false) && snapshot.values.contains("checkpointResources");
    });
    if (latest == snapshots_.rend()) { return graph_; }
    const auto& snapshot = *latest->first;
    const auto& observed = snapshot.values.at("checkpointResources");
    auto graph = graph_;
    graph["checkpointEvidence"] = {{"execution", snapshot.evidence.execution}, {"sample", snapshot.evidence.sample},
        {"completion", snapshot.evidence.provenance.at("completion")}};
    for (const char* group : {"passes", "subsystems"}) {
        const auto nodes = graph.find(group);
        if (nodes == graph.end()) { continue; }
        for (auto& node : *nodes) {
            const auto* declared = declaredCheckpoints(node);
            if (!declared || !node.value("active", false)) { continue; }
            const auto found = observed.find(node.at("name").get_ref<const std::string&>());
            if (found == observed.end()) { continue; }
            bool anyCapture = false, anyProbe = false, missing = false;
            for (const auto& checkpoint : *declared) {
                const auto& name = checkpoint.get_ref<const std::string&>();
                const auto resources = found->find(name);
                if (resources == found->end()) { missing = true; continue; }
                node["checkpointResources"][name] = *resources;
                for (const auto& binding : *resources) {
                    anyCapture |= binding.at("capture").get<bool>();
                    anyProbe |= binding.at("probe").get<bool>();
                }
            }
            auto& availability = node.at("checkpointAvailability");
            availability["capture"] = anyCapture ? "available" : missing ? "unknown" : "unsupported";
            availability["probe"] = anyProbe ? "available" : missing ? "unknown" : "unsupported";
        }
    }
    return graph;
}

DebugValue DebugCore::route(std::string_view method, const DebugValue& params)
{
    if (params.contains("frame") && (method == "watch.create" || method == "shader.watch")) {
        reject("Unsupported", "A watch cannot sample historical GPU state. Replay the case.");
    }
    if (params.contains("frame") && params.contains("job") &&
        (method == "eval" || method == "object.get" || method == "frame.latest")) {
        reject("InvalidArgument", "Choose a retained snapshot or an explicit capture job");
    }
    if (method == "perf.capabilities") {
        if (!params.empty()) { reject("InvalidArgument", "perf.capabilities takes no parameters"); }
        return perfCapabilities();
    }
    std::unique_lock lock(mutex_);
    expireLocked();
    if (method.starts_with("perf.")) { return perfRouteLocked(method, params); }
    if (method.starts_with("watch.")) { return watchRouteLocked(method, params); }
    if (method == "hello") {
        DebugValue providers = DebugValue::array();
        for (auto it = schemas_.begin(); it != schemas_.end(); ++it) { providers.push_back(it.key()); }
        return {{"protocolVersion", 1}, {"session", session_}, {"process", process_}, {"engine", engineState_},
            {"providers", std::move(providers)}, {"schemaMethod", "schema"}, {"transport", "u32le-json-client-ack"},
            {"methods", {"hello", "schema", "frame.latest", "rg.describe", "rg.trace", "object.get", "eval", "capture.batch", "gpu.probe", "perf.capabilities",
                "perf.case.create", "perf.case.list", "perf.collect", "perf.analyze", "shader.capabilities", "shader.sites", "shader.watch", "watch.create", "watch.get", "watch.list", "watch.cancel", "watch.delete", "jobs.get", "jobs.cancel", "artifact.read"}},
            {"limits", {{"snapshotCount", limits_.snapshotCount}, {"snapshotBytes", limits_.snapshotBytes}, {"capturePoolBytes", limits_.capturePoolBytes},
                {"jobBytes", limits_.jobBytes}, {"frameBytes", limits_.frameBytes}, {"queueCount", limits_.queueCount},
                {"commandsPerFrame", limits_.commandsPerFrame}, {"probeScanBytes", limits_.probeScanBytes},
                {"messageBytes", 1048576}, {"cpuEvalOperations", 1000000}}}, {"graph", describeGraphLocked()}};
    }
    if (method == "schema") {
        const auto name = params.value("name", "");
        if (name.empty()) { return schemas_; }
        if (!schemas_.contains(name)) { reject("NotFound", "Unknown schema"); }
        return schemas_.at(name);
    }
    if (method == "rg.describe") { return describeGraphLocked(); }
    if (method == "rg.trace") {
        const auto resource = params.at("resource").get<std::string>();
        const bool backward = params.value("direction", "backward") == "backward";
        std::set<std::string> visited{resource.substr(0, resource.find('.'))};
        DebugValue edges = DebugValue::array();
        auto remaining = graph_.value("edges", DebugValue::array());
        bool changed = true;
        while (changed) {
            changed = false;
            for (auto it = remaining.begin(); it != remaining.end();) {
                const auto src = it->at("srcPass").get<std::string>(), dst = it->at("dstPass").get<std::string>();
                if (visited.contains(backward ? dst : src)) {
                    changed = visited.insert(backward ? src : dst).second || changed;
                    edges.push_back(*it); it = remaining.erase(it);
                } else { ++it; }
            }
        }
        return {{"passes", visited}, {"edges", edges}, {"direction", backward ? "backward" : "forward"}};
    }
    if (method == "shader.capabilities") { return shaderCapabilities_; }
    if (method == "shader.sites") { return shaderSites_; }
    if (method == "shader.watch") {
        if (!shaderCapabilities_.value("configured", false)) { reject("RestartRequired", "Shader trace backend was not enabled at startup"); }
        if (!shaderCapabilities_.value("smokeVerified", false)) { reject("BackendUnavailable", "Current backend has not passed a live echo probe"); }
        for (const auto& [id, job] : jobs_) {
            if (job.request.shaderTrace && (!terminal(job.state) || (job.reservedBytes && !job.capture))) {
                reject("Busy", "One shader observation owns the backend until collection finishes");
            }
        }
        const auto found = std::find_if(shaderSites_.begin(), shaderSites_.end(), [&](const auto& site) {
            return site.at("name") == params.at("target").at("site") &&
                (!site.contains("phase") || site.at("phase") == params.at("target").value("phase", ""));
        });
        if (found == shaderSites_.end()) { reject("Unsupported", "Shader site is not registered"); }
        auto valid = validateShaderWatch(params, *found, graph_.value("generation", uint64_t(0)));
        if (!valid) { reject(valid.error().code, valid.error().message); }
        pruneLocked();
        if (jobs_.size() >= limits_.queueCount) { reject("QueueFull", "Capture job queue is full"); }
        const std::string id = std::to_string(nextJob_++);
        DebugJob job;
        job.request = {id, graph_.value("id", ""), graph_.value("generation", uint64_t(0)), params, 1, true};
        job.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(debugUnsigned(params.at("limits").at("timeoutMs"), 30000));
        jobs_.emplace(id, std::move(job)); order_.push_back(id);
        return {{"job", id}, {"state", "Queued"}};
    }
    if (method == "capture.batch" || method == "gpu.probe") { return enqueueCaptureLocked(params, method == "gpu.probe"); }
    if (method == "jobs.get" || method == "jobs.cancel" || method == "artifact.read") {
        const std::string id = params.at("job").get<std::string>();
        const auto found = jobs_.find(id);
        if (found == jobs_.end()) { reject("NotCaptured", "Job expired or was evicted"); }
        auto& job = found->second;
        if (method == "jobs.cancel" && !terminal(job.state)) { job.state = "Cancelled"; job.error = {"Cancelled", "Cancelled by client"}; }
        if (method == "artifact.read") {
            if (!job.capture) { reject("NotReady", "Capture is not ready"); }
            if (params.value("manifest", false)) {
                const auto capture = job.capture;
                lock.unlock();
                const auto bytes = encodeLossless(capture->manifest()).dump();
                const uint64_t offset = debugUnsigned(params.value("offset", DebugValue(0)));
                if (offset > bytes.size()) { reject("OutOfRange", "Manifest offset out of range"); }
                const uint64_t count = std::min({debugUnsigned(params.value("count", DebugValue(262144))), uint64_t(262144), uint64_t(bytes.size() - offset)});
                return {{"offset", offset}, {"total", bytes.size()}, {"hex", hexEncode({reinterpret_cast<const uint8_t*>(bytes.data()) + offset, static_cast<size_t>(count)})}};
            }
            const uint64_t index = debugUnsigned(params.at("index"));
            if (index >= job.capture->artifacts.size()) { reject("OutOfRange", "Artifact index out of range"); }
            const auto capture = job.capture;
            lock.unlock();
            const auto& bytes = capture->artifacts[index].bytes;
            const uint64_t offset = debugUnsigned(params.value("offset", DebugValue(0)));
            if (offset > bytes.size()) { reject("OutOfRange", "Byte offset out of range"); }
            const uint64_t count = std::min({debugUnsigned(params.value("count", DebugValue(262144))), uint64_t(262144), uint64_t(bytes.size() - offset)});
            return {{"offset", offset}, {"total", bytes.size()}, {"hex", hexEncode(std::span(bytes).subspan(offset, count))}};
        }
        DebugValue result{{"job", id}, {"state", job.state}, {"reservedBytes", job.reservedBytes}};
        if (!job.error.code.empty()) { result["error"] = {{"code", job.error.code}, {"message", job.error.message}}; }
        const auto capture = job.capture;
        lock.unlock();
        if (capture) {
            // Raw evidence is chunked through artifact.read, including the
            // manifest. A large metadata snapshot must not break job polling.
            result["evidence"] = capture->snapshot.evidence.value();
            result["artifactCount"] = capture->artifacts.size();
            if (capture->snapshot.values.contains("shaderTraceCompletion")) { result["shaderTrace"] = capture->snapshot.values.at("shaderTraceCompletion"); }
            if (capture->snapshot.values.contains("probes")) { result["probes"] = capture->snapshot.values.at("probes"); }
            if (params.value("includeCapture", false)) { result["capture"] = capture->manifest(); }
            if (params.value("stats", false)) {
                const auto stats = capture->statistics();
                if (!stats) { reject(stats.error().code, stats.error().message); }
                result["statistics"] = *stats;
            }
        }
        return result;
    }
    if (method == "frame.latest" || method == "object.get" || method == "eval") {
        std::shared_ptr<const DebugSnapshot> snapshot;
        std::shared_ptr<const DebugCapture> capture;
        if (params.contains("job")) {
            const auto found = jobs_.find(params.at("job").get<std::string>());
            if (found == jobs_.end() || !found->second.capture) { reject("NotCaptured", "Capture is unavailable"); }
            capture = found->second.capture;
        } else {
            for (auto it = snapshots_.rbegin(); it != snapshots_.rend(); ++it) {
                if (!params.value("recorded", false) && it->first->evidence.provenance.value("completion", "Ready") == "Untracked") { continue; }
                if ((!params.contains("frame") || it->first->evidence.execution == debugUnsigned(params.at("frame"))) &&
                    (!params.contains("graph") || it->first->evidence.graph == params.at("graph").get<std::string>())) { snapshot = it->first; break; }
            }
            if (!snapshot) { reject("NotCaptured", "No completed snapshot for the requested frame"); }
        }
        uint64_t latest = 0;
        for (auto it = snapshots_.rbegin(); it != snapshots_.rend(); ++it) {
            if (it->first->evidence.provenance.value("completion", "Ready") == "Ready") { latest = it->first->evidence.execution; break; }
        }
        lock.unlock();
        DebugValue root;
        DebugEvidenceStamp evidence;
        if (capture) {
            auto decoded = capture->evaluationRoot();
            if (!decoded) { reject(decoded.error().code, decoded.error().message); }
            root = std::move(*decoded); evidence = capture->snapshot.evidence;
        } else { root = snapshot->values; evidence = snapshot->evidence; }
        DebugValue result;
        if (method == "frame.latest") { result = root; }
        else {
            auto evaluated = evaluate(params.at(method == "eval" ? "expression" : "path").get<std::string>(), root);
            if (!evaluated) { reject(evaluated.error().code, evaluated.error().message); }
            result = page(std::move(*evaluated), params);
        }
        return {{"value", std::move(result)}, {"evidence", evidence.value()},
            {"source", capture ? "captured" : (evidence.provenance.value("completion", "Ready") == "Untracked" ? "recorded-untracked" : (params.contains("frame") ? "frame" : "latest-completed-frame"))},
            {"stalenessFrames", latest >= evidence.execution ? latest - evidence.execution : 0},
            {"coverage", root.value("coverage", DebugValue::object())}};
    }
    reject("Unsupported", "Unknown method: " + std::string(method));
}


void DebugCore::configureShaderTrace(DebugValue capabilities, DebugValue sites)
{
    std::lock_guard lock(mutex_);
    if (!sites.is_array() || sites.size() > 64) { throw std::invalid_argument("Invalid shader site registry"); }
    shaderCapabilities_ = std::move(capabilities); shaderSites_ = std::move(sites);
}

std::vector<DebugCaptureRequest> DebugCore::takeShaderRequests(std::string_view graph, uint64_t generation)
{
    std::lock_guard lock(mutex_);
    expireLocked();
    for (const auto& id : order_) {
        auto& job = jobs_.at(id);
        if (!job.request.shaderTrace || job.state != "Queued") { continue; }
        if (job.request.graph != graph || job.request.generation != generation) {
            job.state = "Failed"; job.error = {"StaleHandle", "Shader graph generation changed"}; continue;
        }
        job.state = "Planning";
        return {job.request};
    }
    return {};
}

void DebugCore::completeShaderTrace(std::string_view id, DebugValue bundle)
{
    // GPU/backend ownership must have ended before this call, including cancellation.
    std::lock_guard lock(mutex_);
    expireLocked();
    const auto found = jobs_.find(std::string(id));
    if (found == jobs_.end() || !found->second.request.shaderTrace) { return; }
    auto& job = found->second;
    if (!job.error.code.empty()) { bundle["health"]["stopReason"] = job.error.code; }
    if (bundle.at("dispatch").at("session") != session_ || bundle.at("dispatch").at("graph") != job.request.graph ||
        bundle.at("dispatch").at("generation") != job.request.generation || bundle.at("request") != job.request.specification) {
        captureBytes_ -= job.reservedBytes; job.reservedBytes = 0;
        job.state = "Failed"; job.error = {"StaleHandle", "Shader evidence does not belong to this job"}; return;
    }
    const auto analyzed = analyzeShaderTrace(bundle);
    if (!analyzed) {
        captureBytes_ -= job.reservedBytes; job.reservedBytes = 0;
        job.state = "Failed"; job.error = analyzed.error(); return;
    }
    const std::string serialized = encodeLossless(bundle).dump();
    if (serialized.size() > kShaderTraceArtifactBudget || serialized.size() > job.reservedBytes) {
        captureBytes_ -= job.reservedBytes; job.reservedBytes = 0;
        job.state = "Failed"; job.error = {"BudgetExceeded", "Shader artifact exceeds reservation"}; return;
    }
    auto capture = std::make_shared<DebugCapture>();
    const auto& d = bundle.at("dispatch");
    capture->snapshot.evidence = {.session = session_, .graph = job.request.graph, .generation = job.request.generation,
        .execution = debugUnsigned(d.at("execution")), .pass = d.value("pass", ""), .checkpoint = d.value("phase", ""),
        .provenance = {{"instrumentation", "Printf"}, {"performanceEligible", false}, {"completion", analyzed->at("targetExecutionStatus")}}};
    capture->snapshot.values["shaderTraceCompletion"] = {{"outcome",analyzed->at("outcome")},
        {"selectedScopeComplete",analyzed->at("selectedScopeComplete")}, {"parserVersion", kShaderTraceParserVersion}};
    DebugArtifact artifact;
    artifact.bytes.assign(serialized.begin(), serialized.end());
    artifact.layout = {"ShaderTraceJsonBytes", 1, {{"byte", "u8", 0}}};
    artifact.metadata = {{"id", "shaderTrace"}, {"kind", "shader-trace-v1"}, {"sha256", debugSha256(std::span(artifact.bytes))},
        {"parserVersion", kShaderTraceParserVersion}, {"performanceEligible", false}};
    capture->artifacts.push_back(std::move(artifact));
    job.capture = std::move(capture);
    // Terminal cancellation/timeout stays terminal, but its partial evidence is exportable.
    if (!terminal(job.state)) { job.state = "Ready"; }
}

} // namespace metallic::debug
