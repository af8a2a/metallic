#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Debug/GPUDebugProbe.h"
#include "Runtime/Debug/DebugProbe.h"

#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Task/TaskSystem.h"

#include <algorithm>
#include <cstring>

namespace metallic::render {
using debug::DebugValue;

namespace {
class GPUSceneProvider final : public debug::IDebugProvider {
public:
    explicit GPUSceneProvider(const GPUSceneSubsystem* scene) : scene_(scene) {}
    std::string_view name() const override { return "gpuScene"; }
    DebugValue schema() const override
    {
        return {{"fields", {"stats", "instances", "geometries", "drawSetGeneration", "drawSetRevision"}},
            {"recordLimit", 4096}, {"note", "CPU authored records; GPU worklists require capture"}};
    }
    void publish(DebugValue& destination) const override
    {
        if (!scene_) { destination = {{"available", false}}; return; }
        const auto& stats = scene_->stats();
        destination = {{"available", true}, {"drawSetGeneration", stats.drawSetGeneration}, {"drawSetRevision", stats.drawSetRevision},
            {"stats", {{"geometryCount", stats.geometryCount}, {"materialCount", stats.materialCount}, {"instanceCount", stats.instanceCount},
                {"viewCount", stats.viewCount}, {"invalidPrimitiveCount", stats.invalidPrimitiveCount}, {"skippedRenderNodeCount", stats.skippedRenderNodeCount}}},
            {"instances", DebugValue::array()}, {"geometries", DebugValue::array()}};
        for (const auto& instance : scene_->instances().first(std::min(scene_->instances().size(), size_t(4096)))) {
            destination["instances"].push_back({{"index", instance.id.index}, {"generation", instance.id.generation},
                {"geometryIndex", instance.geometry.index}, {"geometryGeneration", instance.geometry.generation},
                {"materialIndex", instance.material.index}, {"sourceRenderNodeIndex", instance.sourceRenderNodeIndex},
                {"visible", instance.visible}, {"bounds", {instance.localBoundingSphere.x, instance.localBoundingSphere.y, instance.localBoundingSphere.z, instance.localBoundingSphere.w}},
                {"transformRevision", instance.transformRevision}});
        }
        for (const auto& geometry : scene_->geometries().first(std::min(scene_->geometries().size(), size_t(4096)))) {
            destination["geometries"].push_back({{"index", geometry.id.index}, {"generation", geometry.id.generation},
                {"sourceRenderPrimitiveIndex", geometry.sourceRenderPrimitiveIndex}, {"vertexCount", geometry.vertexCount},
                {"indexCount", geometry.indexCount}, {"triangleCount", geometry.triangleCount}});
        }
        destination["instancesTruncated"] = scene_->instances().size() > 4096;
        destination["geometriesTruncated"] = scene_->geometries().size() > 4096;
    }
private:
    const GPUSceneSubsystem* scene_;
};

std::string textureLayout(Format format)
{
    switch (format) {
    case Format::R8Unorm: return "R8";
    case Format::R16Unorm: return "R16";
    case Format::RGBA8Unorm: case Format::RGBA8sRGB: return "RGBA8";
    case Format::BGRA8Unorm: case Format::BGRA8sRGB: return "BGRA8";
    case Format::B10G11R11UfloatPack32: return "B10G11R11_UFLOAT_PACK32";
    case Format::RGBA16Sfloat: return "RGBA16F";
    case Format::RGBA32Sfloat: return "RGBA32F";
    case Format::R16Sfloat: return "R16F";
    case Format::RG16Sfloat: return "RG16F";
    case Format::RG32Sfloat: return "RG32F";
    case Format::RG32Uint: return "RG32U";
    case Format::RGBA32Uint: return "RGBA32U";
    case Format::R32Sint: return "i32";
    case Format::RG32Sint: return "RG32I";
    case Format::RGBA32Sint: return "RGBA32I";
    case Format::R32Uint: return "u32";
    case Format::R32Sfloat: case Format::D32Sfloat: return "f32";
    default: return {};
    }
}

bool canCaptureTexture(CommandBuffer& commands, Format format)
{
    const auto queues = static_cast<uint32_t>(commands.queueCapabilities());
    const bool graphics = (queues & static_cast<uint32_t>(QueueAccessBits::Graphics)) != 0;
    const bool compute = (queues & static_cast<uint32_t>(QueueAccessBits::Compute)) != 0;
    return graphics || (compute && format != Format::D32Sfloat);
}

DebugValue resourceMetadata(const DebugResourceBinding& binding)
{
    DebugValue value = binding.metadata;
    value["id"] = binding.id;
    value["allocation"] = binding.allocation;
    value["captured"] = false;
    value["state"] = static_cast<uint32_t>(binding.state);
    value["offset"] = binding.offset;
    if (binding.texture) {
        const auto& desc = binding.texture->desc();
        value["kind"] = "texture";
        value["width"] = desc.width; value["height"] = desc.height;
        value["format"] = static_cast<uint32_t>(desc.format);
        value["layout"] = textureLayout(desc.format);
        value["textureType"] = static_cast<uint32_t>(desc.type);
        value["depth"] = desc.depth; value["mipCount"] = desc.mipCount; value["layerCount"] = desc.layerCount;
        if (value["layout"] == "" || (desc.type != TextureType::Texture2D && desc.type != TextureType::Texture3D) ||
            (uint32_t(desc.usage) & uint32_t(TextureUsageBits::TransferSource)) == 0) {
            value["captureSupported"] = false;
            value["reason"] = "Texture inspection requires a supported uncompressed 2D or 3D transfer-source texture";
        }
    } else if (binding.buffer) {
        value["kind"] = "buffer";
        value["size"] = binding.size ? binding.size : binding.buffer->desc().size - binding.offset;
        value["layout"] = binding.layout;
        value["structureStride"] = binding.buffer->desc().structureStride;
        if (value.value("captureSupported", true) &&
            !hasFlag(binding.buffer->desc().usage, BufferUsageBits::TransferSource)) {
            value["captureSupported"] = false;
            value["reason"] = "Buffer was not allocated for debug readback";
        }
        value["probeSupported"] = binding.state != ResourceState::Undefined && binding.metadata.value("captureSupported", true) &&
            (uint32_t(binding.buffer->desc().usage) & uint32_t(BufferUsageBits::Storage)) != 0;
    }
    if (value.value("captureSupported", true) && binding.state == ResourceState::Undefined) {
        value["captureSupported"] = false;
        value["reason"] = "Resource has not been initialized at this boundary";
    }
    return value;
}

} // namespace

struct RenderDebugRuntime::Execution {
    debug::DebugSnapshot snapshot;
    GPUCompletionPoint completion;
    std::vector<debug::DebugCaptureRequest> requests;
    uint64_t capturedBytes = 0;
    uint64_t recordingNs = 0;
    uint64_t probeRecordingNs = 0;
    uint64_t probeScanBytes = 0;
    uint64_t probeReadbackBytes = 0;
    bool ended = false;
    bool success = false;
};

struct RenderDebugRuntime::Readback {
    std::string job;
    std::shared_ptr<Execution> execution;
    std::shared_ptr<debug::DebugCapture> capture;
    std::vector<std::unique_ptr<Buffer>> buffers;
    std::vector<std::unique_ptr<Buffer>> probeOutputs;
    debug::DebugError recordingError;
    std::atomic<int> submission{0}; // 0 recorded, 1 submitted, -1 cancelled
};

struct RenderDebugRuntime::TaskSink final : task::ITaskEventSink {
    std::mutex mutex;
    debug::DebugCore* core = nullptr;
    void event(DebugValue value)
    {
        std::lock_guard lock(mutex);
        if (core) { core->pushEvent("tasks", std::move(value)); }
    }
    void onGraphSubmitted(const task::TaskGraphSnapshot& snapshot) override
    {
        DebugValue nodes = DebugValue::array(), edges = DebugValue::array();
        for (size_t i = 0; i < std::min(snapshot.nodes.size(), size_t(64)); ++i) {
            const auto& node = snapshot.nodes[i];
            nodes.push_back({{"id", node.handle.nodeIndex}, {"name", node.desc.name.substr(0, 128)}, {"category", node.desc.category.substr(0, 128)}});
        }
        for (size_t i = 0; i < std::min(snapshot.edges.size(), size_t(256)); ++i) {
            edges.push_back({snapshot.edges[i].prerequisite.nodeIndex, snapshot.edges[i].dependent.nodeIndex});
        }
        event({{"event", "submitted"}, {"execution", snapshot.executionId}, {"graph", snapshot.graphId}, {"name", snapshot.name.substr(0, 128)},
            {"nodes", std::move(nodes)}, {"edges", std::move(edges)}, {"nodeCount", snapshot.nodes.size()}, {"edgeCount", snapshot.edges.size()},
            {"truncated", snapshot.nodes.size() > 64 || snapshot.edges.size() > 256}});
    }
    void onTaskStateChanged(const task::TaskNodeEvent& changed) override
    {
        event({{"event", "task"}, {"execution", changed.executionId}, {"graph", changed.graphId},
            {"node", changed.node.handle.nodeIndex}, {"name", changed.node.desc.name.substr(0, 128)}, {"state", static_cast<uint32_t>(changed.node.state)},
            {"worker", changed.node.workerThreadId}, {"error", changed.node.error.substr(0, 4096)}});
    }
    void onGraphCompleted(const task::TaskGraphSnapshot& snapshot) override
    {
        event({{"event", "completed"}, {"execution", snapshot.executionId}, {"graph", snapshot.graphId}, {"status", static_cast<uint32_t>(snapshot.status)}});
    }
};

RenderDebugRuntime::RenderDebugRuntime(debug::DebugLimits limits, RenderDebugDetail detail)
    : core_(limits), server_(core_), detail_(detail), layouts_(renderDebugLayouts())
{
    DebugValue layouts = DebugValue::object();
    for (const auto& [name, type] : layouts_) { layouts[name] = type.schema(); }
    core_.setSchema("layouts", std::move(layouts));
    core_.setSchema("gpuScene", GPUSceneProvider(nullptr).schema());
    core_.setSchema("streaming", {{"fields", {"instances"}}, {"requestSourceFrame", "Explicitly tracked; null before any consumed GPU request"}});
    core_.setSchema("engine", {{"fields", {"frame", "device"}}});
    core_.setSchema("rg", {{"fields", {"passes", "edges", "resources"}}});
    core_.setSchema("resources", {{"access", "Descriptor only; capture.batch reads contents"}});
    core_.setSchema("tasks", {{"fields", {"events", "dropped"}}});
    core_.setSchema("validation", {{"fields", {"events", "dropped"}}, {"attribution", "No inferred pass association"}});
    core_.setSchema("probes", {{"operations", {"count", "outOfBounds", "nonFinite", "minMax"}},
        {"scalarTypes", {"u32", "i32", "f32"}}, {"predicates", {"all", "eq", "ne", "lt", "le", "gt", "ge"}},
        {"source", "Produced storage buffers at compute-capable checkpoints"}, {"maxProbesPerJob", 8},
        {"maxElementsPerProbe", 16u << 20}, {"scanBytesPerJobAndExecution", limits.probeScanBytes},
        {"maxGroupPartials", 256}, {"resultLayout", debug::probePartialLayout().schema()},
        {"watchLimit", 16}, {"watchSemantics", "Asynchronous; saves matching boundary evidence, never pauses execution"}});
}

RenderDebugRuntime::~RenderDebugRuntime()
{
    stop();
    drain();
}

debug::DebugResult<void> RenderDebugRuntime::start()
{
    return start(nullptr);
}

debug::DebugResult<void> RenderDebugRuntime::start(std::shared_ptr<debug::DebugFrameControl> control)
{
    if (auto* tasks = task::tryGetTaskSystem()) {
        taskSink_ = std::make_shared<TaskSink>(); taskSink_->core = &core_;
        taskSubscription_ = tasks->subscribe(taskSink_);
    }
    return server_.start(std::move(control));
}

void RenderDebugRuntime::stop()
{
    server_.stop();
    if (taskSink_) {
        { std::lock_guard lock(taskSink_->mutex); taskSink_->core = nullptr; }
        if (auto* tasks = task::tryGetTaskSystem()) { tasks->unsubscribe(taskSubscription_); }
        taskSink_.reset(); taskSubscription_ = 0;
    }
}

ValidationSink RenderDebugRuntime::validationSink()
{
    return {[](void* context, const ValidationMessage& message) noexcept {
        try {
            auto& runtime = *static_cast<RenderDebugRuntime*>(context);
            const auto copy = [](const char* text) { return text ? std::string(text).substr(0, 4096) : std::string(); };
            DebugValue objects = DebugValue::array();
            for (const auto& object : message.objects) {
                objects.push_back({{"handle", object.handle}, {"type", object.type}, {"name", copy(object.name)}});
            }
            runtime.core_.pushEvent("validation", {{"encoding", "metallic-validation-v1"}, {"severity", message.severity}, {"type", message.type},
                {"messageId", message.messageId}, {"messageIdName", copy(message.messageIdName)}, {"message", copy(message.message)},
                {"objects", objects}, {"execution", nullptr}, {"pass", nullptr},
                {"timestampNs", uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count())}});
        } catch (...) {} // Never throw through a Vulkan validation callback.
    }, this};
}

void RenderDebugRuntime::compiled(DebugValue graph)
{
    graph_ = std::move(graph);
    core_.setGraph(graph_);
}

void RenderDebugRuntime::beginExecution(Device& device, debug::DebugEvidenceStamp evidence, RenderSubsystemHost* subsystems)
{
    poll();
    device_ = &device; subsystems_ = subsystems;
    current_ = std::make_shared<Execution>();
    current_->snapshot.evidence = std::move(evidence);
    current_->snapshot.evidence.session = core_.session();
    current_->snapshot.evidence.sample = nextSample_++;
    auto& values = current_->snapshot.values;
    values = {{"frame", {{"id", current_->snapshot.evidence.execution}, {"frameSlot", current_->snapshot.evidence.frameSlot}}},
        {"rg", graph_}, {"resources", DebugValue::object()}, {"streaming", {{"instances", DebugValue::array()}}}};
    values["engine"] = {{"frame", values["frame"]}, {"device", {{"independentCopyQueue", device.capabilities().independentCopyQueue},
        {"meshShader", device.capabilities().meshShader}, {"rayQuery", device.capabilities().rayQuery}}}};
    if (detailedSnapshots()) {
        GPUSceneProvider(subsystems ? subsystems->get<GPUSceneSubsystem>() : nullptr).publish(values["gpuScene"]);
    }
    current_->requests = core_.takeRequests(current_->snapshot.evidence.graph, current_->snapshot.evidence.generation);
    executions_.push_back(current_);
}

DebugValue RenderDebugRuntime::describeResource(CommandBuffer& commands, const DebugResourceBinding& binding) const
{
    // Live discovery and offline plans must agree on binding capabilities.
    // Each request still validates its explicit layout, range and byte budget.
    auto result = resourceMetadata(binding);
    const auto layout = result.value("layout", "");
    const bool explicitLayout = binding.buffer && layout == "raw";
    const auto type = layouts_.find(layout);
    const bool knownLayout = explicitLayout || type != layouts_.end();
    const bool tracked = RenderFrameContext::from(commands) != nullptr;
    if (binding.texture && !canCaptureTexture(commands, binding.texture->desc().format)) {
        result["captureSupported"] = false;
        result["reason"] = "Queue does not support this texture readback";
    }
    result["captureSupported"] = tracked && knownLayout && (binding.buffer || binding.texture) &&
        result.value("captureSupported", true);
    result["probeSupported"] = tracked && result.value("probeSupported", false) &&
        (uint32_t(commands.queueCapabilities()) & uint32_t(QueueAccessBits::Compute)) != 0 &&
        (explicitLayout || (knownLayout && hasDebugProbeField(type->second)));
    if (explicitLayout) { result["requiresLayout"] = true; }
    if (!tracked) { result["reason"] = "Missing tracked RenderFrameContext"; }
    else if (!knownLayout && !result.contains("reason")) { result["reason"] = "No registered resource layout"; }
    return result;
}

void RenderDebugRuntime::boundary(CommandBuffer& commands, std::string_view checkpoint,
    uint32_t passId, std::string_view pass, std::span<const DebugResourceBinding> resources, const DebugValue& values)
{
    if (!current_) { return; }
    auto& snapshot = current_->snapshot;
    snapshot.evidence.passId = passId; snapshot.evidence.pass = pass;
    snapshot.evidence.checkpoint = checkpoint;
    snapshot.evidence.sample = nextSample_++;
    snapshot.evidence.provenance["recordedTimeNs"] = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    if (values.contains("gpuSceneView")) { snapshot.evidence.provenance["gpuSceneView"] = values.at("gpuSceneView"); }
    if (values.contains("streaming")) {
        snapshot.evidence.provenance["streaming"] = DebugValue::array();
        for (const auto& instance : values.at("streaming").at("instances")) {
            snapshot.evidence.provenance["streaming"].push_back({{"generation", instance.at("generation")}, {"frame", instance.at("frame")}, {"requestSourceFrame", instance.at("requestSourceFrame")}});
        }
    }
    auto* frame = RenderFrameContext::from(commands);
    if (frame) {
        current_->completion = frame->completion();
        snapshot.evidence.provenance["submissionFrame"] = frame->frameIndex();
        snapshot.evidence.frameSlot = frame->slotIndex();
    }
    for (auto it = values.begin(); it != values.end(); ++it) { snapshot.values[it.key()] = it.value(); }
    // A batch consumes the first occurrence of a checkpoint. Keep that
    // occurrence separate from the last-value resource index used by eval.
    auto& observed = snapshot.values["checkpointResources"][std::string(pass)];
    const std::string point(checkpoint);
    const bool first = !observed.contains(point);
    if (first) { observed[point] = DebugValue::array(); }
    for (const auto& binding : resources) {
        auto meta = describeResource(commands, binding);
        if (!binding.allocation) { meta["allocation"] = snapshot.evidence.generation; }
        meta["checkpoint"] = checkpoint;
        meta["pass"] = pass;
        meta["execution"] = snapshot.evidence.execution;
        meta["sample"] = snapshot.evidence.sample;
        if (first) {
            DebugValue item{{"id", binding.id}, {"kind", meta.value("kind", "unknown")},
                {"layout", meta.value("layout", "")}, {"state", meta.at("state")}, {"allocation", meta.at("allocation")},
                {"capture", meta.at("captureSupported")}, {"probe", meta.at("probeSupported")}};
            if (binding.texture) {
                for (const char* key : {"width", "height", "depth", "format"}) { item[key] = meta.at(key); }
            } else if (binding.buffer) {
                for (const char* key : {"size", "offset", "structureStride"}) { item[key] = meta.at(key); }
            }
            if (meta.contains("requiresLayout")) { item["requiresLayout"] = meta.at("requiresLayout"); }
            if (meta.contains("reason")) { item["reason"] = meta.at("reason"); }
            observed.at(point).push_back(std::move(item));
        }
        snapshot.values["resources"][binding.id] = std::move(meta);
    }
    for (auto it = current_->requests.begin(); it != current_->requests.end();) {
        if (it->specification.at("pass").get<std::string>() == pass && it->specification.value("checkpoint", "AfterPass") == checkpoint) {
            const auto started = std::chrono::steady_clock::now();
            capture(commands, *it, resources, snapshot);
            auto& elapsed = it->specification.contains("probes") ? current_->probeRecordingNs : current_->recordingNs;
            elapsed += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
            it = current_->requests.erase(it);
        } else { ++it; }
    }
}

void RenderDebugRuntime::capture(CommandBuffer& commands, const debug::DebugCaptureRequest& request,
    std::span<const DebugResourceBinding> resources, const debug::DebugSnapshot& snapshot)
{
    if (core_.cancelled(request.id)) { return; }
    auto reject = [&](std::string code, std::string message) { core_.fail(request.id, {std::move(code), std::move(message)}); };
    if (!metallic::render::RenderFrameContext::from(commands)) { reject("Unsupported", "GPU capture requires a tracked RenderFrameContext"); return; }
    const bool probing = request.specification.contains("probes");
    if (probing && !(uint32_t(commands.queueCapabilities()) & uint32_t(QueueAccessBits::Compute))) {
        reject("Unsupported", "GPU Probe requires a compute-capable command queue"); return;
    }
    auto prepared = prepareDebugProbes(request.specification, resources, layouts_, snapshot.evidence,
        core_.limits().probeScanBytes - current_->probeScanBytes);
    if (!prepared) { reject(prepared.error().code, prepared.error().message); return; }
    auto& probes = *prepared;
    struct Copy {
        const DebugResourceBinding* source;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t x = 0, y = 0, z = 0, width = 0, height = 0, depth = 1;
    };
    auto readback = std::make_shared<Readback>();
    readback->job = request.id; readback->execution = current_;
    readback->capture = std::make_shared<debug::DebugCapture>();
    readback->capture->snapshot = snapshot;
    if (!request.perfCase.is_null()) {
        const auto key = "hybrid." + snapshot.evidence.pass + "." + snapshot.evidence.checkpoint;
        if (!snapshot.values.contains(key) || snapshot.values.at(key) != request.perfCase.at("shader")) {
            reject("StaleHandle", "Raster state changed before collection");
            return;
        }
        readback->capture->snapshot.values["perfCase"] = request.perfCase;
    }
    std::vector<Copy> copies;
    uint64_t total = 0;
    try {
        for (const auto& spec : request.specification.value("resources", DebugValue::array())) {
            const std::string id = spec.at("id");
            const auto found = std::find_if(resources.begin(), resources.end(), [&](const auto& b) { return b.id == id; });
            if (found == resources.end()) { reject("NotFound", "Resource unavailable at checkpoint: " + id); return; }
            const auto& source = *found;
            if (!source.metadata.value("captureSupported", true)) {
                reject("Unsupported", source.metadata.value("reason", "No producer contract at this checkpoint")); return;
            }
            if (source.state == ResourceState::Undefined || (!source.buffer && !source.texture)) {
                reject("Unsupported", "Resource has no initialized state at checkpoint: " + id); return;
            }
            if (source.texture && (spec.contains("offset") || spec.contains("count"))) {
                reject("InvalidArgument", "Use roi and slices for texture " + id); return;
            }
            if (source.buffer && (spec.contains("roi") || spec.contains("slice") || spec.contains("sliceCount"))) {
                reject("InvalidArgument", "Use element offset and count for buffer " + id); return;
            }
            const uint64_t allocation = source.allocation ? source.allocation : snapshot.evidence.generation;
            if (spec.contains("allocation") && debug::debugUnsigned(spec.at("allocation")) != allocation) {
                reject("StaleHandle", "Resource allocation changed: " + id); return;
            }
            const std::string registered = source.texture ? textureLayout(source.texture->desc().format) : source.layout;
            const std::string layoutName = spec.value("layout", registered);
            if (!layouts_.contains(layoutName) || (layoutName != registered && registered != "raw")) {
                reject("LayoutMismatch", "Use the registered layout for " + id); return;
            }
            const auto& layout = layouts_.at(layoutName);
            if (spec.contains("layoutHash") && spec.at("layoutHash") != layout.layoutHash()) {
                reject("LayoutMismatch", "Layout hash mismatch for " + id); return;
            }
            Copy copy{&source};
            DebugValue metadata = resourceMetadata(source);
            metadata["allocation"] = allocation;
            metadata["evidence"] = snapshot.evidence.value();
            metadata["pass"] = snapshot.evidence.pass;
            metadata["checkpoint"] = snapshot.evidence.checkpoint;
            metadata["captured"] = true;
            metadata["contentVersion"] = snapshot.evidence.sample;
            metadata["layout"] = layoutName;
            metadata["layoutHash"] = layout.layoutHash();
            if (source.texture) {
                const auto& desc = source.texture->desc();
                if (!canCaptureTexture(commands, desc.format)) {
                    reject("Unsupported", "Texture ROI requires graphics/compute; depth capture requires a graphics-capable queue"); return;
                }
                if ((uint32_t(desc.usage) & uint32_t(TextureUsageBits::TransferSource)) == 0 ||
                    (desc.type != TextureType::Texture2D && desc.type != TextureType::Texture3D)) {
                    reject("Unsupported", "Texture does not support transfer-source capture"); return;
                }
                const auto roi = spec.value("roi", DebugValue{{"x", 0u}, {"y", 0u}, {"width", 1u}, {"height", 1u}});
                copy.x = static_cast<uint32_t>(debug::debugUnsigned(roi.at("x"), INT32_MAX));
                copy.y = static_cast<uint32_t>(debug::debugUnsigned(roi.at("y"), INT32_MAX));
                copy.z = static_cast<uint32_t>(debug::debugUnsigned(spec.value("slice", DebugValue(0u)), INT32_MAX));
                copy.depth = static_cast<uint32_t>(debug::debugUnsigned(spec.value("sliceCount", DebugValue(1u)), INT32_MAX));
                copy.width = static_cast<uint32_t>(debug::debugUnsigned(roi.at("width"), INT32_MAX));
                copy.height = static_cast<uint32_t>(debug::debugUnsigned(roi.at("height"), INT32_MAX));
                const uint32_t depth = desc.type == TextureType::Texture3D ? desc.depth : 1u;
                if (!copy.width || !copy.height || !copy.depth || copy.x >= desc.width || copy.y >= desc.height || copy.z >= depth ||
                    copy.depth > depth - copy.z ||
                    copy.width > desc.width - copy.x || copy.height > desc.height - copy.y) {
                    reject("OutOfRange", "ROI outside texture"); return;
                }
                const uint64_t pixels = uint64_t(copy.width) * copy.height;
                if (pixels > core_.limits().jobBytes / layout.stride / copy.depth) { reject("BudgetExceeded", "Texture ROI exceeds job budget"); return; }
                copy.bytes = pixels * layout.stride * copy.depth;
                metadata["roi"] = roi;
                metadata["slice"] = copy.z;
                metadata["sliceCount"] = copy.depth;
                metadata["completeCoverage"] = copy.width == desc.width && copy.height == desc.height && copy.depth == depth;
                if (layoutName == "R16") {
                    metadata["encoding"] = "unorm16-storage-values";
                } else {
                    metadata["encoding"] = (layoutName == "R8" || layoutName == "RGBA8" || layoutName == "BGRA8")
                        ? "unorm8-storage-values" : "native";
                }
            } else {
                const auto& desc = source.buffer->desc();
                if ((uint32_t(desc.usage) & uint32_t(BufferUsageBits::TransferSource)) == 0) {
                    reject("Unsupported", "Buffer was not allocated for debug readback"); return;
                }
                const uint64_t available = source.size ? source.size : desc.size - source.offset;
                const uint64_t offset = debug::debugUnsigned(spec.value("offset", DebugValue(0)));
                const uint64_t count = debug::debugUnsigned(spec.value("count", DebugValue(1)));
                if (source.offset > desc.size || available > desc.size - source.offset ||
                    offset > available / layout.stride || !count || count > available / layout.stride - offset) {
                    reject("OutOfRange", "Element range exceeds buffer view"); return;
                }
                copy.offset = source.offset + offset * layout.stride;
                copy.bytes = count * layout.stride;
                if (copy.offset % 4 || copy.bytes % 4) { reject("Unsupported", "Buffer copies require four-byte aligned ranges"); return; }
                metadata["elementOffset"] = offset; metadata["elementCount"] = count;
                metadata["capacity"] = available / layout.stride;
                metadata["completeCoverage"] = offset == 0 && copy.bytes == available;
            }
            if (copy.bytes > core_.limits().jobBytes - total) { reject("BudgetExceeded", "Batch exceeds job budget"); return; }
            total += copy.bytes;
            readback->capture->artifacts.push_back({std::move(metadata), layout, {}});
            copies.push_back(copy);
        }
    } catch (const std::exception& error) { reject("InvalidArgument", error.what()); return; }
    uint64_t probeBytes = 0;
    for (const auto& probe : probes) {
        const auto bytes = probe.push.groupCount * 32u;
        if (bytes > core_.limits().jobBytes - total) { reject("BudgetExceeded", "Probe result exceeds job budget"); return; }
        total += bytes; probeBytes += bytes;
        readback->capture->artifacts.push_back({probe.metadata, debug::probePartialLayout(), {}});
    }
    uint64_t metadataBytes = debug::encodeLossless(readback->capture->manifest()).dump().size();
    for (const auto& probe : probes) {
        // Completion adds a typed summary, including the user configuration and
        // coverage. Reserve its upper bound before recording, too.
        metadataBytes += debug::encodeLossless(probe.metadata).dump().size() + 1024;
    }
    // Charge scratch output as well as host readback so in-flight probes cannot
    // hide GPU allocations outside the evidence pool.
    if (metadataBytes > core_.limits().jobBytes - total || probeBytes > core_.limits().jobBytes - total - metadataBytes ||
        total > core_.limits().frameBytes - current_->capturedBytes || !core_.reserve(request.id, total + probeBytes + metadataBytes)) {
        reject("BudgetExceeded", "Capture pool or execution byte budget exceeded"); return;
    }
    // Allocate every destination before recording anything: batch preflight is atomic.
    for (const auto& copy : copies) {
        std::unique_ptr<Buffer> buffer;
        const Result<> result = device_->createBuffer(BufferDesc{.size = copy.bytes, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result) { reject("ReadbackAllocationFailed", resultToString(result)); return; }
        readback->buffers.push_back(std::move(buffer));
    }
    if (!probes.empty()) {
        if (!probeProgram_) { probeProgram_ = std::make_unique<ComputeKernel>(); }
        std::string log;
        auto result = initializeDebugProbe(*device_, *probeProgram_, log);
        if (!result) { reject("ProbeInitializationFailed", log); return; }
        for (const auto& probe : probes) {
            std::unique_ptr<Buffer> output, host;
            const uint64_t bytes = probe.push.groupCount * 32u;
            result = device_->createBuffer({.size = bytes, .structureStride = 32,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { output = std::move(rhiValue); });
            if (result) { result = device_->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { host = std::move(rhiValue); }); }
            if (!result) { reject("ProbeAllocationFailed", resultToString(result)); return; }
            readback->probeOutputs.push_back(std::move(output)); readback->buffers.push_back(std::move(host));
        }
    }
    auto transaction = std::make_shared<SubmissionTransaction>([readback] { readback->submission = 1; }, [readback] { readback->submission = -1; });
    if (!commands.addSubmissionTransaction(transaction)) { reject("InvalidState", "Could not track capture submission"); return; }
    metallic::render::RenderFrameContext::from(commands)->retain(readback);
    current_->capturedBytes += total;
    for (const auto& probe : probes) { current_->probeScanBytes += probe.scanBytes; }
    current_->probeReadbackBytes += probeBytes;
    for (size_t i = 0; i < copies.size(); ++i) {
        const auto& copy = copies[i];
        if (copy.source->texture) {
            TextureBarrierDesc barrier{
                .texture = copy.source->texture,
                .oldLayout = textureLayoutForResourceState(copy.source->state),
                .newLayout = TextureLayout::TransferSource,
                .before = resourceSyncScope(copy.source->state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            };
            if (auto commandResult = commands.synchronize({.textures = {&barrier, 1}}); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
            if (auto commandResult = (readback->buffers[i].get())->slice().and_then([&](const auto& bufferSlice) { return commands.copyTextureToBuffer({.texture = copy.source->texture, .buffer = bufferSlice,
                .bufferRowPitch = copy.width * readback->capture->artifacts[i].layout.stride,
                .bufferSlicePitch = copy.width * copy.height * readback->capture->artifacts[i].layout.stride,
                .textureOffsetX = static_cast<int32_t>(copy.x), .textureOffsetY = static_cast<int32_t>(copy.y),
                .textureOffsetZ = static_cast<int32_t>(copy.z),
                .width = copy.width, .height = copy.height, .depth = copy.depth}); }); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
            std::swap(barrier.before, barrier.after); std::swap(barrier.oldLayout, barrier.newLayout);
            if (auto commandResult = commands.synchronize({.textures = {&barrier, 1}}); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
        } else {
            BufferBarrierDesc barrier{
                .buffer = copy.source->buffer,
                .before = resourceSyncScope(copy.source->state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.offset = copy.offset, .size = copy.bytes},
            };
            if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
            {
                auto sourceSlice = copy.source->buffer->slice({copy.offset, copy.bytes});
                if (!sourceSlice) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(sourceSlice)}; readbacks_.push_back(std::move(readback)); return; }
                auto destinationSlice = (readback->buffers[i].get())->slice({0, copy.bytes});
                if (!destinationSlice) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(destinationSlice)}; readbacks_.push_back(std::move(readback)); return; }
                if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
            }
            std::swap(barrier.before, barrier.after);
            if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { core_.transition(request.id, "Recorded"); readback->recordingError = {"CopyRecordingFailed", resultToString(commandResult)}; readbacks_.push_back(std::move(readback)); return; }
        }
    }
    if (!probes.empty()) {
        const auto result = commands.recordIsolatedCompute([&]() -> Result<> {
            for (size_t i = 0; i < probes.size(); ++i) {
                const auto result = recordDebugProbe(*device_, commands, *probeProgram_, probes[i], *readback->probeOutputs[i], *readback->buffers[copies.size() + i]);
                if (!result) { return result; }
            }
            return {};
        });
        if (!result) {
            // Earlier dispatches/copies may already be recorded. Keep their
            // reservation and resources until submission completion or reset.
            core_.transition(request.id, "Recorded");
            readback->recordingError = {"ProbeRecordingFailed", resultToString(result)};
            readbacks_.push_back(std::move(readback)); return;
        }
    }
    core_.transition(request.id, "Recorded");
    readbacks_.push_back(std::move(readback));
}

void RenderDebugRuntime::endExecution(bool success)
{
    if (!current_) { return; }
    current_->ended = true; current_->success = success;
    current_->snapshot.evidence.provenance["executionComplete"] = success;
    for (const auto& request : current_->requests) { core_.fail(request.id, {"NotCaptured", "Execution did not reach requested checkpoint"}); }
    if (detailedSnapshots()) {
        current_->snapshot.values["tasks"] = core_.events("tasks");
        current_->snapshot.values["validation"] = core_.events("validation");
    }
    current_->snapshot.values["debugControl"] = {{"detail", detailedSnapshots() ? "full" : "resources"},
        {"recordedBytes", current_->capturedBytes},
        {"captureRecordingNs", current_->recordingNs}, {"gpuCaptureTimeNs", nullptr}, {"gpuProbesEnabled", true},
        {"probeScanBytes", current_->probeScanBytes}, {"probeReadbackBytes", current_->probeReadbackBytes},
        {"probeRecordingNs", current_->probeRecordingNs}, {"gpuProbeTimeNs", nullptr}};
    if (!current_->completion.valid()) {
        current_->snapshot.evidence.provenance["completion"] = "Untracked";
        core_.publish(current_->snapshot);
    }
    current_.reset();
}

void RenderDebugRuntime::poll()
{
    core_.expire();
    for (auto it = readbacks_.begin(); it != readbacks_.end();) {
        const auto readback = *it;
        const auto& completion = readback->execution->completion;
        if (readback->submission == 1) { core_.transition(readback->job, "Submitted"); }
        if (readback->submission == -1 || completion.isCancelled()) {
            core_.fail(readback->job, {"Cancelled", "Recording was not submitted"});
        } else if (readback->submission != 1 || !completion.isComplete()) { ++it; continue; }
        else if (core_.cancelled(readback->job)) { core_.complete(readback->job, nullptr); }
        else if (!readback->recordingError.code.empty()) { core_.fail(readback->job, readback->recordingError); }
        else {
            bool valid = true;
            for (size_t i = 0; i < readback->buffers.size(); ++i) {
                auto& buffer = *readback->buffers[i];
                buffer.invalidate();
                void* mapped = buffer.map();
                if (!mapped) { valid = false; break; }
                auto& bytes = readback->capture->artifacts[i].bytes;
                bytes.resize(buffer.desc().size);
                std::memcpy(bytes.data(), mapped, bytes.size());
                buffer.unmap();
            }
            if (valid) {
                for (const auto& artifact : readback->capture->artifacts) {
                    if (artifact.metadata.value("kind", "") != "gpuProbe") { continue; }
                    const auto summary = debug::summarizeProbe(artifact.bytes, artifact.metadata);
                    if (!summary) { valid = false; core_.fail(readback->job, summary.error()); break; }
                    readback->capture->snapshot.values["probes"][artifact.metadata.at("name").get<std::string>()] = *summary;
                }
            }
            if (valid) {
                readback->capture->snapshot.evidence.provenance["executionComplete"] = readback->execution->success;
                readback->capture->snapshot.evidence.provenance["completion"] = "Ready";
                core_.complete(readback->job, readback->capture);
            }
            else { core_.fail(readback->job, {"ReadbackFailed", "Could not map completed readback"}); }
        }
        readback->buffers.clear();
        readback->probeOutputs.clear();
        readback->capture.reset();
        readback->execution.reset();
        it = readbacks_.erase(it);
    }
    for (auto it = executions_.begin(); it != executions_.end();) {
        auto& execution = **it;
        if (!execution.ended) { ++it; continue; }
        if (execution.completion.valid() && !execution.completion.isCancelled() && !execution.completion.isComplete()) { ++it; continue; }
        if (execution.success && execution.completion.valid() && execution.completion.isComplete()) {
            execution.snapshot.evidence.provenance["completion"] = "Ready";
            core_.publish(std::move(execution.snapshot));
        }
        it = executions_.erase(it);
    }
}

void RenderDebugRuntime::drain()
{
    for (const auto& execution : executions_) {
        if (execution->completion.isSubmitted()) {
            const auto result = execution->completion.wait();
            if (!result) {
                for (const auto& readback : readbacks_) {
                    core_.fail(readback->job, {"DeviceLost", resultToString(result)});
                    readback->buffers.clear(); readback->probeOutputs.clear(); readback->capture.reset(); readback->execution.reset();
                }
                readbacks_.clear(); executions_.clear(); probeProgram_.reset(); return;
            }
        }
    }
    poll();
    for (const auto& readback : readbacks_) { core_.fail(readback->job, {"Cancelled", "Runtime shutdown"}); }
    readbacks_.clear(); executions_.clear(); current_.reset();
    probeProgram_.reset();
}

} // namespace metallic::render
