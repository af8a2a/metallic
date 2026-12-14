#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "RHITest.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Environment/WorldEnvironment.h"

#include <chrono>
#include <cstdlib>
#include <thread>

#include <filesystem>
#include <fstream>

#include <algorithm>
#include <cstring>
#include <bit>
#include <limits>
#include "Runtime/Render/Core/SlangCompiler.h"

namespace metallic::tests {
namespace {
using namespace render;
using debug::DebugValue;

#define DEBUG_REQUIRE(expression) do { const auto result = (expression); \
    if (!result) { return RHITestResult::fail(std::string(#expression) + ": " + resultToString(result)); } } while (false)

struct DebugCompileCounts {
    uint32_t compiled = 0;
    bool readback = false;
};

class DebugCheckpointPass final : public ComputePass {
public:
    explicit DebugCheckpointPass(std::shared_ptr<DebugCompileCounts> counts = {}) : counts_(std::move(counts)) {}
    QueueType queueType() const override { return QueueType::Copy; }
    bool supportsAsyncQueue() const override { return true; }
    std::vector<std::string> debugCheckpoints() const override { return {"Early", "Late", "AfterPass"}; }
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addBufferOutput("values").buffer(16, 4).transferWrite();
        return reflection;
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string&) override
    {
        if (counts_) { ++counts_->compiled; counts_->readback = context.debugReadback; }
        Result<> result = context.device->createBuffer({.size = 32, .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy}).transform([&](auto rhiValue) { upload_ = std::move(rhiValue); });
        if (!result) { return result; }
        void* mapped = upload_->map();
        if (!mapped) { return makeError(Error::Failure); }
        const uint32_t words[] = {11, 1, 2, 3, 22, 4, 5, 6};
        std::memcpy(mapped, words, sizeof(words)); upload_->flush(); upload_->unmap();
        return {};
    }
    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto* output = context.output("values");
        auto& commands = context.commandBuffer();
        {
            auto sourceSlice = upload_.get()->slice({0, 16});
            if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
            auto destinationSlice = output->buffer->slice({0, 16});
            if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
            if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
        }
        const DebugResourceBinding binding{.id = "Ids", .buffer = output->buffer, .state = output->state, .size = 16};
        context.debugCheckpoint("Early", std::span(&binding, 1), {{"sourcePhase", "Early"}});
        BufferBarrierDesc barrier{
            .buffer = output->buffer,
            .before = metallic::render::resourceSyncScope(output->state, metallic::render::PipelineStageBits::AllCommands),
            .after = metallic::render::resourceSyncScope(output->state, metallic::render::PipelineStageBits::AllCommands),
        };
        if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        {
            auto sourceSlice = upload_.get()->slice({16, 16});
            if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
            auto destinationSlice = output->buffer->slice({0, 16});
            if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
            if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
        }
        context.debugCheckpoint("Late", std::span(&binding, 1), {{"sourcePhase", "Late"},
            {"detailedSnapshots", context.detailedDebugSnapshots()}});
        return context.properties().value("fail", false) ? makeError(Error::Failure) : Result<>{};
    }
private:
    std::shared_ptr<DebugCompileCounts> counts_;
    std::unique_ptr<Buffer> upload_;
};

DebugValue call(RenderDebugRuntime& runtime, std::string method, DebugValue params = DebugValue::object())
{
    return runtime.core().dispatch({{"id", "gpu-test"}, {"method", method}, {"params", params}});
}

std::string capture(RenderDebugRuntime& runtime, const char* checkpoint)
{
    auto response = call(runtime, "capture.batch", {{"pass", "Probe"}, {"checkpoint", checkpoint},
        {"resources", DebugValue::array({{{"id", "Ids"}, {"count", 4}}})}});
    return response.at("result").at("job");
}

struct FrameCommands {
    RenderFrameContext frame;
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    QueueSubmissionTracker tracker;
    ~FrameCommands()
    {
        if (frame.completion().isSubmitted()) { (void)frame.wait(); }
        if (pool) { (void)pool->reset(); }
        (void)frame.reset();
    }
    Result<> initialize(Device& device, Queue& queue)
    {
        auto result = device.createCommandPool(queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); });
        if (result) { result = pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }); }
        return result ? tracker.initialize(device, queue) : result;
    }
    Result<> begin(uint64_t index)
    {
        auto result = frame.begin(index);
        if (result) { result = pool->reset(); }
        return result ? commands->begin(frame.submissionContext()) : result;
    }
    Result<> submit()
    {
        auto result = commands->end();
        if (!result) { return result; }
        CommandBuffer* raw = commands.get();
        return tracker.submit({.commandBuffers = {&raw, 1}}, frame);
    }
};

class DebugControlCaptureTest final : public RHITest {
public:
    DebugControlCaptureTest() { name = "DebugControl checkpoint capture and lifetime"; type = RHITestType::Command; }
    RHITestResult run(RHITestContext& context) override
    {
        for (const auto detail : {RenderDebugDetail::Full, RenderDebugDetail::Resources}) {
            const auto result = runMode(context, detail);
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass("Full/resource-only checkpoint copies, provenance, resize and cancellation verified");
    }

private:
    RHITestResult runMode(RHITestContext& context, RenderDebugDetail detail)
    {
        registerRenderGraphPassType("DebugCheckpointPass", "Debug capture fixture", [] { return std::make_unique<DebugCheckpointPass>(); });
        RenderGraph graph;
        graph.addNode("DebugCheckpointPass", "Probe"); graph.markOutput("Probe.values");
        RenderDebugRuntime runtime({}, detail);
        RenderGraphExecutor executor;
        FrameCommands frame;
        std::string log;
        // Legacy callers without readback capability need one resource upgrade.
        DEBUG_REQUIRE(executor.compile(context.device, graph, 4, 4, log));
        if (!executor.setDebugObserver(&runtime)) { return RHITestResult::fail("Initial debug attachment did not request a resource upgrade"); }
        DEBUG_REQUIRE(executor.compile(context.device, graph, 4, 4, log));
        executor.setDebugObserver(&runtime);
        if (!executor.compiled()) { return RHITestResult::fail("Reattaching the same observer invalidated the graph"); }
        DEBUG_REQUIRE(frame.initialize(context.device, context.graphicsQueue));
        const auto group = call(runtime, "capture.batch", {{"batches", {
            {{"pass", "Probe"}, {"checkpoint", "Early"}, {"resources", {{{"id", "Ids"}, {"count", 4}}}}},
            {{"pass", "Probe"}, {"checkpoint", "Late"}, {"resources", {{{"id", "Ids"}, {"count", 4}}}}}}}});
        if (group["status"] != "ok") { return RHITestResult::fail(group.dump()); }
        const std::string early = group["result"]["jobs"][0]["job"], late = group["result"]["jobs"][1]["job"];
        DEBUG_REQUIRE(frame.begin(70));
        DEBUG_REQUIRE(executor.execute(*frame.commands));
        runtime.poll();
        if (runtime.core().completedCapture(early) || runtime.core().latestSnapshot() ||
            call(runtime, "rg.describe").at("result").contains("checkpointEvidence")) {
            return RHITestResult::fail("Inspector exposed unsubmitted GPU data");
        }
        if (call(runtime, "jobs.get", {{"job", early}})["result"]["state"] != "Recorded" ||
            call(runtime, "frame.latest")["status"] != "error") {
            return RHITestResult::fail("Unsubmitted recording was published as complete");
        }
        DEBUG_REQUIRE(frame.submit()); DEBUG_REQUIRE(frame.frame.wait(5'000'000'000ull)); runtime.poll();
        const auto inspectorCapture = runtime.core().completedCapture(late);
        if (!inspectorCapture || inspectorCapture->artifacts[0].bytes.size() != 16 || !runtime.core().latestSnapshot()) {
            return RHITestResult::fail("Inspector did not receive completed buffer bytes");
        }
        const auto snapshot = runtime.core().latestSnapshot();
        const bool full = detail == RenderDebugDetail::Full;
        const auto view = call(runtime, "rg.describe").at("result");
        const auto& point = view.at("passes").at(0).at("checkpointResources");
        if (view.at("checkpointEvidence").at("execution") != snapshot->evidence.execution ||
            point.at("Early").at(0).at("id") != "Ids" || point.at("Early").at(0).at("capture") != true ||
            point.at("Late").at(0).at("id") != "Ids" || point.at("Late").at(0).at("capture") != true ||
            point.at("AfterPass").at(0).at("id") != "Probe.values") {
            return RHITestResult::fail("Checkpoint discovery lost an earlier binding or its capture state");
        }
        if (snapshot->values.contains("gpuScene") != full || snapshot->values.contains("tasks") != full ||
            snapshot->values.contains("validation") != full ||
            snapshot->values.at("debugControl").at("detail") != (full ? "full" : "resources") ||
            inspectorCapture->snapshot.values.at("detailedSnapshots") != full ||
            !snapshot->values.at("resources").contains("Probe.values") || !snapshot->values.contains("rg")) {
            return RHITestResult::fail("Debug detail policy lost resource evidence or retained unrelated diagnostics");
        }
        for (const auto& [id, expected] : {std::pair{early, 11u}, std::pair{late, 22u}}) {
            const auto result = call(runtime, "eval", {{"job", id}, {"expression", "buffers[\"Ids\"][0]"}});
            if (result.value("status", "") != "ok" || result["result"]["value"] != expected) {
                return RHITestResult::fail("Checkpoint copy did not preserve original data: " + result.dump());
            }
            if (result["result"]["evidence"]["provenance"]["submissionFrame"] != 70) {
                return RHITestResult::fail("Lost external submission frame identity");
            }
        }
        // The copy-queue self-submitting route uses the same observer, including
        // aggregate completion and cancellation semantics.
        const std::string next = capture(runtime, "Early");
        DEBUG_REQUIRE(executor.execute({.graphicsQueue = &context.graphicsQueue, .copyQueue = context.device.getQueue(QueueType::Copy)}));
        DEBUG_REQUIRE(executor.waitForSubmittedWork(5'000'000'000ull)); runtime.poll();
        if (call(runtime, "eval", {{"job", next}, {"expression", "buffers[\"Ids\"][0]"}})["result"]["value"] != 11 ||
            call(runtime, "eval", {{"job", late}, {"expression", "buffers[\"Ids\"][0]"}})["result"]["value"] != 22) {
            return RHITestResult::fail("Self submission or retained capture changed content");
        }
        const auto stale = capture(runtime, "Early");
        DEBUG_REQUIRE(executor.compile(context.device, graph, 8, 8, log));
        if (call(runtime, "jobs.get", {{"job", stale}})["result"]["error"]["code"] != "StaleHandle") {
            return RHITestResult::fail("Resize did not invalidate queued capture");
        }
        const auto reloadStale = capture(runtime, "Early");
        DEBUG_REQUIRE(executor.reloadShaders(log));
        if (call(runtime, "jobs.get", {{"job", reloadStale}})["result"]["error"]["code"] != "StaleHandle") {
            return RHITestResult::fail("Shader reload did not invalidate queued capture");
        }
        graph.setNodeRuntimeProperty(graph.findNode("Probe")->id, "fail", true);
        executor.syncRuntimeProperties(graph);
        const auto abandoned = capture(runtime, "Early");
        DEBUG_REQUIRE(frame.begin(71));
        if (executor.execute(*frame.commands)) { return RHITestResult::fail("Expected fixture recording failure"); }
        DEBUG_REQUIRE(frame.pool->reset()); frame.frame.cancel(); runtime.poll();
        if (call(runtime, "jobs.get", {{"job", abandoned}})["result"]["state"] == "Ready") {
            return RHITestResult::fail("Abandoned recording produced evidence");
        }
        // Submit a recorded prefix after the pass reports failure, then reject
        // a later segment. Already accepted evidence must survive frame.cancel.
        // A failed execution invalidates the executor's resource state tracking.
        DEBUG_REQUIRE(executor.compile(context.device, graph, 8, 8, log));
        const auto prefixJob = capture(runtime, "Early");
        DEBUG_REQUIRE(frame.begin(72));
        if (executor.execute(*frame.commands)) { return RHITestResult::fail("Expected prefix fixture failure"); }
        DEBUG_REQUIRE(frame.commands->end());
        CommandBuffer* raw = frame.commands.get();
        GPUCompletionPoint prefix, failed;
        DEBUG_REQUIRE(frame.tracker.submitSegment({.commandBuffers = {&raw, 1}}, frame.frame).transform([&](auto value) { prefix = std::move(value); }));
        if (frame.tracker.submitSegment({.commandBuffers = std::array<render::CommandBuffer*, 1>{nullptr}}, frame.frame).transform([&](auto value) { failed = std::move(value); })) { return RHITestResult::fail("Expected rejected tail submission"); }
        frame.frame.cancel(); DEBUG_REQUIRE(frame.frame.wait()); runtime.poll();
        const auto prefixResult = call(runtime, "eval", {{"job", prefixJob}, {"expression", "buffers[\"Ids\"][0]"}});
        if (prefixResult["status"] != "ok" || prefixResult["result"]["value"] != 11 ||
            prefixResult["result"]["evidence"]["provenance"]["executionComplete"] != false) {
            return RHITestResult::fail("Submitted prefix capture was released early or attributed to a complete execution");
        }
        DEBUG_REQUIRE(executor.compile(context.device, graph, 8, 8, log));
        const auto legacyJob = capture(runtime, "Early");
        DEBUG_REQUIRE(frame.pool->reset()); DEBUG_REQUIRE(frame.commands->begin());
        (void)executor.execute(*frame.commands); DEBUG_REQUIRE(frame.commands->end());
        const auto legacy = call(runtime, "frame.latest", {{"recorded", true}});
        if (legacy["result"]["source"] != "recorded-untracked" ||
            call(runtime, "jobs.get", {{"job", legacyJob}})["result"]["error"]["code"] != "Unsupported") {
            return RHITestResult::fail("Legacy metadata was unavailable or an untracked GPU capture was accepted");
        }
        DEBUG_REQUIRE(frame.pool->reset());
        runtime.drain();
        executor.setDebugObserver(nullptr);
        return RHITestResult::pass("Early/late copies, external/self submission, overwrite isolation, resize and cancellation verified");
    }
};

class DebugControlObserverLifecycleTest final : public RHITest {
public:
    DebugControlObserverLifecycleTest() { name = "DebugControl observer attachment preserves prepared resources"; type = RHITestType::Command; }
    RHITestResult run(RHITestContext& context) override
    {
        const auto counts = std::make_shared<DebugCompileCounts>();
        registerRenderGraphPassType("DebugObserverLifecyclePass", "Debug observer lifecycle fixture",
            [counts] { return std::make_unique<DebugCheckpointPass>(counts); });
        RenderGraph graph;
        graph.addNode("DebugObserverLifecyclePass", "Probe"); graph.markOutput("Probe.values");
        RenderDebugRuntime runtime({}, RenderDebugDetail::Resources);
        RenderGraphExecutor executor;
        std::string log;
        RenderGraphCompileOptions options;
        options.enableDebugReadback = true;
        DEBUG_REQUIRE(executor.compile(context.device, graph, 4, 4, options, log));
        if (counts->compiled != 1 || !counts->readback || !executor.compiled()) {
            return RHITestResult::fail("Readback capability was not prepared without an observer");
        }
        auto* buffer = executor.outputResource("Probe.values")->buffer;
        DEBUG_REQUIRE(executor.execute({.graphicsQueue = &context.graphicsQueue}));
        DEBUG_REQUIRE(executor.waitForSubmittedWork());
        if (runtime.core().latestSnapshot()) { return RHITestResult::fail("Detached observer received execution evidence"); }
        uint64_t generation = 0;
        for (int cycle = 0; cycle < 3; ++cycle) {
            if (executor.setDebugObserver(&runtime) || !executor.compiled()) {
                return RHITestResult::fail("Attaching an observer invalidated a capture-capable graph");
            }
            const auto description = call(runtime, "rg.describe");
            if (description.value("status", "") != "ok" || !description.at("result").contains("generation")) {
                return RHITestResult::fail("Attachment did not publish the existing graph metadata");
            }
            const auto current = description.at("result").at("generation").get<uint64_t>();
            if (cycle && current != generation) { return RHITestResult::fail("Observer reattachment changed graph generation"); }
            generation = current;
            const auto job = capture(runtime, "Late");
            DEBUG_REQUIRE(executor.execute({.graphicsQueue = &context.graphicsQueue}));
            DEBUG_REQUIRE(executor.waitForSubmittedWork()); runtime.poll();
            const auto value = call(runtime, "eval", {{"job", job}, {"expression", "buffers[\"Ids\"][0]"}});
            if (value.value("status", "") != "ok" || value.at("result").at("value") != 22) {
                return RHITestResult::fail("Reattached observer could not capture the prepared GPU buffer: " + value.dump());
            }
            const auto snapshot = runtime.core().latestSnapshot();
            runtime.drain();
            if (executor.setDebugObserver(nullptr) || !executor.compiled()) {
                return RHITestResult::fail("Detachment invalidated readback-capable resources");
            }
            DEBUG_REQUIRE(executor.execute({.graphicsQueue = &context.graphicsQueue}));
            DEBUG_REQUIRE(executor.waitForSubmittedWork()); runtime.poll();
            if (counts->compiled != 1 || executor.outputResource("Probe.values")->buffer != buffer ||
                runtime.core().latestSnapshot() != snapshot) {
                return RHITestResult::fail("Observer visibility recompiled a pass, replaced its buffer, or kept publishing while detached");
            }
        }
        // A graph compiled without readback capability must still request the
        // resource upgrade; silently attaching would issue invalid Vulkan copies.
        RenderGraphExecutor unprepared;
        DEBUG_REQUIRE(unprepared.compile(context.device, graph, 4, 4, log));
        if (!unprepared.setDebugObserver(&runtime) || unprepared.compiled()) {
            return RHITestResult::fail("An unprepared graph did not request a debug resource rebuild");
        }
        unprepared.setDebugObserver(nullptr);
        return RHITestResult::pass("Repeated attach/capture/detach reuses passes, buffers and graph generation; unprepared attachment requests rebuild");
    }
};

class DebugPackedTexturePass final : public UnsafePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addTextureOutput("color").transferWrite().format = Format::B10G11R11UfloatPack32;
        return reflection;
    }
    Result<> execute(RenderGraphExecutionContext& context) override
    {
        return context.commandBuffer().clearColorTexture(*context.outputTexture("color").texture(),
            TextureLayout::TransferDestination, {1.0f, 2.0f, 0.5f, 0.0f});
    }
};

class DebugControlCheckpointDiscoveryTest final : public RHITest {
public:
    DebugControlCheckpointDiscoveryTest() { name = "DebugControl checkpoint discovery from a compiled graph"; type = RHITestType::Command; }
    RHITestResult run(RHITestContext& context) override
    {
        registerRenderGraphPassType("DebugDiscoveryDefaultPass", "Default checkpoint fixture", [] { return std::make_unique<DebugPackedTexturePass>(); });
        registerRenderGraphPassType("DebugDiscoverySpecializedPass", "Specialized checkpoint fixture", [] { return std::make_unique<DebugCheckpointPass>(); });
        RenderGraph graph;
        graph.addNode("DebugDiscoveryDefaultPass", "Default");
        graph.addNode("DebugDiscoverySpecializedPass", "Specialized");
        graph.addNode("DebugDiscoverySpecializedPass", "Inactive");
        graph.markOutput("Default.color");
        graph.markOutput("Specialized.values");
        RenderDebugRuntime runtime;
        RenderGraphExecutor executor;
        executor.setDebugObserver(&runtime);
        std::string log;
        DEBUG_REQUIRE(executor.compile(context.device, graph, 4, 4, log));

        const auto description = call(runtime, "rg.describe");
        if (description.value("status", "") != "ok") { return RHITestResult::fail(description.dump()); }
        const auto& passes = description.at("result").at("passes");
        const auto findPass = [&](const char* name) {
            return std::find_if(passes.begin(), passes.end(), [&](const auto& node) { return node.at("name") == name; });
        };
        const auto defaultPass = findPass("Default");
        const auto specialized = findPass("Specialized");
        const auto inactive = findPass("Inactive");
        const DebugValue declared{{"status", "declared"}, {"capture", "unknown"}, {"probe", "unknown"}};
        const DebugValue unsupported{{"status", "inactive"}, {"capture", "unsupported"}, {"probe", "unsupported"}};
        if (defaultPass == passes.end() || !defaultPass->at("active").get<bool>() ||
            defaultPass->at("checkpoints") != DebugValue::array({"AfterPass"}) || defaultPass->at("checkpointAvailability") != declared ||
            specialized == passes.end() || !specialized->at("active").get<bool>() ||
            specialized->at("checkpoints") != DebugValue::array({"Early", "Late", "AfterPass"}) || specialized->at("checkpointAvailability") != declared ||
            inactive == passes.end() || inactive->at("active").get<bool>() || inactive->contains("checkpoints") ||
            inactive->at("checkpointAvailability") != unsupported) {
            return RHITestResult::fail("Unexpected checkpoint discovery from compiled graph: " + passes.dump());
        }
        return RHITestResult::pass("Default and specialized declarations and a culled pass are distinguishable before execution");
    }
};

class DebugControlTextureTest final : public RHITest {
public:
    DebugControlTextureTest() { name = "DebugControl texture ROI and validation events"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        RenderDebugRuntime runtime;
        RenderGraphExecutor executor;
        FrameCommands frame;
        executor.setDebugObserver(&runtime);
        RenderGraph graph = RenderGraph::createDefaultTriangleGraph();
        const std::string output = graph.firstOutputName();
        registerRenderGraphPassType("DebugPackedTexturePass", "Packed texture fixture", [] { return std::make_unique<DebugPackedTexturePass>(); });
        graph.addNode("DebugPackedTexturePass", "Packed");
        graph.markOutput("Packed.color");
        std::string log;
        DEBUG_REQUIRE(executor.compile(context.device, graph, 16, 16, log));
        const std::string pass = output.substr(0, output.find('.'));
        const auto queued = call(runtime, "capture.batch", {{"pass", pass}, {"resources", DebugValue::array({
            {{"id", output}, {"roi", {{"x", 4}, {"y", 4}, {"width", 3}, {"height", 2}}}}})}});
        if (queued["status"] != "ok") { return RHITestResult::fail(queued.dump()); }
        const auto packedJob = call(runtime, "capture.batch", {{"pass", "Packed"}, {"resources", {{{"id", "Packed.color"}}}}});
        if (packedJob["status"] != "ok") { return RHITestResult::fail(packedJob.dump()); }
        DEBUG_REQUIRE(frame.initialize(context.device, context.graphicsQueue));
        DEBUG_REQUIRE(frame.begin(0)); DEBUG_REQUIRE(executor.execute(*frame.commands));
        DEBUG_REQUIRE(frame.submit()); DEBUG_REQUIRE(frame.frame.wait()); runtime.poll();
        const auto job = queued["result"]["job"];
        auto response = call(runtime, "eval", {{"job", job}, {"expression", "count(buffers[\"" + output + "\"])"}});
        if (response["status"] != "ok" || response["result"]["value"] != 6 || response["result"]["coverage"][output]["completeCoverage"] != false) {
            return RHITestResult::fail("ROI shape or coverage mismatch: " + response.dump());
        }
        const auto capture = runtime.core().completedCapture(packedJob["result"]["job"].get<std::string>());
        if (!capture || capture->artifacts.size() != 1 || capture->artifacts[0].layout.name != "B10G11R11_UFLOAT_PACK32") {
            return RHITestResult::fail("Packed float texture did not publish its native layout");
        }
        const auto& artifact = capture->artifacts[0];
        const auto decoded = debug::decodeBuffer(artifact.bytes, artifact.layout);
        // R=1, G=2, B=0.5 have biased exponents 15, 16, 14 and zero mantissas.
        constexpr uint32_t packed = (15u << 6) | (16u << 17) | (14u << 27);
        if (!decoded || *decoded != DebugValue::array({{{"packed", packed}}})) {
            return RHITestResult::fail("Packed float texture readback lost native RGB bits");
        }
        const auto sink = runtime.validationSink();
        sink.callback(sink.context, {.severity = render::ValidationSeverity::Error, .messageId = 7, .messageIdName = "fixture", .message = "validation evidence"});
        const auto events = runtime.core().events("validation");
        if (events["events"][0]["encoding"] != "metallic-validation-v1" ||
            events["events"][0]["severity"].get<ValidationSeverity>() != ValidationSeverity::Error ||
            events["events"][0]["messageId"] != 7 || !events["events"][0]["execution"].is_null()) {
            return RHITestResult::fail("Validation event lost severity/identity or invented frame association");
        }
        runtime.drain();
        return RHITestResult::pass();
    }
};


class DebugControlShadowRayTest final : public RHITest {
public:
    DebugControlShadowRayTest()
    {
        name = "DebugControl deferred shadow rays";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        RenderDebugRuntime runtime;
        RenderGraphPreviewRenderer preview;
        DEBUG_REQUIRE(initializeSharedPreview(preview, context.enableValidation, true, false));
        if (!preview.device()->capabilities().clusterAccelerationStructure) {
            return RHITestResult::skip("RayTracedShadowPass requires CLAS");
        }
        preview.setDebugObserver(&runtime);
        preview.setEnvironment({.enabled = false});
        environment::WorldEnvironment sky;
        sky.sun.enabled = true;
        sky.sun.direction = float3(0, -0.2f, -1);
        sky.sun.illuminance = 3;
        sky.sun.angularRadius = 0;
        sky.moon.enabled = false;
        if (!preview.setWorldEnvironment(sky)) { return RHITestResult::fail("Cannot set Sun for ray capture"); }
        const RenderGraphProperties camera{{"eye", {0, 0.25, 3}}, {"center", {0, 0.15, 0}}};
        RenderGraph graph;
        graph.setViewProperties({{"camera", camera}, {"temporalJitter", false}});
        if (!graph.addNode("VisibilityBufferPass", "Raster", {{"path", "Asset/meet_mat.glb"},
                {"camera", camera}, {"enableClusterRtx", true}, {"enableClas", true}, {"maxResidentPages", 128}}) ||
            !graph.addNode("RayTracedShadowPass", "Shadows", {{"rayTracedShadows", true}, {"shadowLightIndex", 0},
                {"sigmaDenoise", false}, {"diagnosticCaptureRays", true}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"path", "Asset/meet_mat.glb"}, {"camera", camera}}) ||
            !graph.addNode("FinalBlitPass", "Display", {{"toneCurve", "none"}}) ||
            !graph.addEdge("Raster.depth", "Shadows.depth") || !graph.addEdge("Raster.rasterInfo", "Shadows.rasterInfo") ||
            !graph.addEdge("Raster.accelerationStructure", "Shadows.accelerationStructure") ||
            !graph.addEdge("Raster.depth", "Deferred.depth") || !graph.addEdge("Raster.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("Raster.visibility", "Deferred.visibility") || !graph.addEdge("Raster.domain", "Deferred.domain") ||
            !graph.addEdge("Shadows.shadow", "Deferred.shadow") || !graph.addEdge("Shadows.parameters", "Deferred.shadowParameters") ||
            !graph.addEdge("Deferred.color", "Display.source") || !graph.markOutput("Display.color")) {
            return RHITestResult::fail("Could not construct deferred shadow graph");
        }
        const auto render = [&] {
            const auto result = preview.render(graph, 64, 48);
            runtime.poll();
            return bool(result);
        };
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto view = call(runtime, "rg.describe").at("result");
        const auto& passes = view.at("passes");
        const auto pass = std::find_if(passes.begin(), passes.end(), [](const auto& p) { return p.at("name") == "Shadows"; });
        if (pass == passes.end() || !pass->contains("checkpointResources") ||
            !pass->at("checkpointResources").contains("ShadowRayCapture")) {
            return RHITestResult::fail("Missing conditional shadow ray checkpoint");
        }
        const auto& entries = pass->at("checkpointResources").at("ShadowRayCapture");
        if (entries.size() != 2 || entries.at(0).at("id") != "shadowRays" || entries.at(1).at("id") != "shadowParameters" ||
            entries.at(0).at("capture") != true || entries.at(1).at("capture") != false ||
            entries.at(0).at("probe") != true || entries.at(1).at("probe") != true) {
            return RHITestResult::fail("Incorrect ray/parameter binding capabilities: " + entries.dump());
        }
        const auto probe = call(runtime, "gpu.probe", {{"pass", "Shadows"}, {"checkpoint", "ShadowRayCapture"},
            {"resources", {{{"id", "shadowRays"}, {"count", 64 * 48}}}},
            {"probes", {{{"id", "shadowRays"}, {"name", "active"}, {"field", "active"}, {"count", 64 * 48},
                    {"operation", "count"}, {"predicate", "eq"}, {"value", 1}},
                {{"id", "shadowParameters"}, {"name", "enabled"}, {"field", "control"}, {"count", 1},
                    {"operation", "count"}, {"predicate", "eq"}, {"value", 1}}}}});
        const auto resolve = call(runtime, "capture.batch", {{"pass", "Deferred"}, {"checkpoint", "DeferredLighting"},
            {"resources", {{{"id", "Deferred.color"}, {"roi", {{"x", 0}, {"y", 0}, {"width", 8}, {"height", 8}}}}}}});
        if (probe.at("status") != "ok" || resolve.at("status") != "ok") {
            return RHITestResult::fail(probe.dump() + resolve.dump());
        }
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto rays = runtime.core().completedCapture(probe.at("result").at("job").get<std::string>());
        const auto color = runtime.core().completedCapture(resolve.at("result").at("job").get<std::string>());
        if (!rays || !color || rays->artifacts.size() != 3 || color->artifacts.size() != 1 ||
            rays->snapshot.evidence.execution != color->snapshot.evidence.execution ||
            rays->snapshot.evidence.sample >= color->snapshot.evidence.sample) {
            return RHITestResult::fail("Missing paired shadow and deferred captures");
        }
        const auto& records = rays->artifacts.at(0);
        const auto decoded = debug::decodeBuffer(records.bytes, records.layout);
        if (!decoded || decoded->size() != 64 * 48) { return RHITestResult::fail("Invalid shadow ray layout"); }
        const auto active = std::count_if(decoded->begin(), decoded->end(), [](const auto& ray) { return ray.at("active") == 1; });
        const auto& results = rays->snapshot.values.at("probes");
        if (!active || results.at("active").at("matchedCount") != active || results.at("enabled").at("matchedCount") != 1) {
            return RHITestResult::fail("Shadow ray readback and GPU probes disagree");
        }
        preview.setDebugObserver(nullptr);
        return RHITestResult::pass("Probed active shadow rays match the deferred frame");
    }
};

class DebugControlStreamShadowTest final : public RHITest {
public:
    DebugControlStreamShadowTest()
    {
        name = "DebugControl stream shadow checkpoints";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        RenderDebugRuntime runtime;
        RenderGraphPreviewRenderer preview;
        DEBUG_REQUIRE(initializeSharedPreview(preview, context.enableValidation, true, false));
        preview.setDebugObserver(&runtime);
        preview.setEnvironment({.enabled = false});
        environment::WorldEnvironment sky;
        sky.sun.enabled = true;
        sky.sun.direction = float3(1, -1, 0);
        sky.sun.illuminance = 3;
        sky.moon.enabled = false;
        if (!preview.setWorldEnvironment(sky)) { return RHITestResult::fail("Cannot set Sun for shadow capture"); }

        const RenderGraphProperties camera{{"eye", {0, 0.25, 3}}, {"center", {0, 0.15, 0}}};
        RenderGraph graph;
        graph.setViewProperties({{"camera", camera}, {"temporalJitter", false}});
        if (!graph.addNode("VisibilityBufferPass", "GPUDriven", {{"path", "Asset/meet_mat.glb"},
                {"camera", camera}, {"enableClusterRtx", false}, {"enableClas", false},
                {"maxResidentPages", 128}, {"maxLockedFallbackPages", 128}, {"maxActiveGroups", 2048}}) ||
            !graph.addNode("VirtualShadowMapPass", "Shadows", {{"pageSize", 32}, {"virtualPagesPerAxis", 4},
                {"clipmapCount", 2}, {"physicalPageCount", 16}, {"shadowDebug", true}}) ||
            !graph.addNode("FinalBlitPass", "FinalBlit") ||
            !graph.addEdge("GPUDriven.depth", "Shadows.depth") ||
            !graph.addEdge("GPUDriven.visibility", "Shadows.visibility") ||
            !graph.addEdge("GPUDriven.rasterInfo", "Shadows.rasterInfo") ||
            !graph.addEdge("Shadows.debug", "FinalBlit.source") || !graph.markOutput("FinalBlit.color")) {
            return RHITestResult::fail("Could not construct streaming shadow graph");
        }
        const auto render = [&] {
            const auto result = preview.render(graph, 96, 64);
            runtime.poll();
            return bool(result);
        };
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto view = call(runtime, "rg.describe").at("result");
        const auto& passes = view.at("passes");
        const auto pass = std::find_if(passes.begin(), passes.end(), [](const auto& p) { return p.at("name") == "Shadows"; });
        if (pass == passes.end() || !pass->contains("checkpointResources") ||
            !pass->at("checkpointResources").contains("VirtualShadowMapPages")) {
            return RHITestResult::fail("Missing VSM pages checkpoint");
        }
        const auto& resources = pass->at("checkpointResources").at("VirtualShadowMapPages");
        for (const char* id : {"atlas", "pageTable", "projections"}) {
            const auto binding = std::find_if(resources.begin(), resources.end(), [&](const auto& r) { return r.at("id") == id; });
            const bool isBuffer = std::string_view(id) != "atlas";
            if (binding == resources.end() || binding->at("capture") != true || binding->at("probe") != isBuffer ||
                (!isBuffer && (binding->at("width") != 128 || binding->at("height") != 128 || binding->at("depth") != 1)) ||
                binding->at("state") != uint32_t(ResourceState::ShaderRead) ||
                binding->at("layout") != (isBuffer ? "u32" : "f32")) {
                return RHITestResult::fail("Incorrect VSM binding capability: " + resources.dump());
            }
        }
        const DebugValue spec{{"pass", "Shadows"}, {"checkpoint", "VirtualShadowMapPages"},
            {"resources", {{{"id", "atlas"}, {"roi", {{"x", 0}, {"y", 0}, {"width", 128}, {"height", 128}}}},
                {{"id", "pageTable"}, {"count", 16}}, {{"id", "projections"}, {"count", 28}}}}};
        const auto group = call(runtime, "capture.batch", {{"batches", DebugValue::array({spec})}});
        if (group.at("status") != "ok") { return RHITestResult::fail(group.dump()); }
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto job = group.at("result").at("jobs").at(0).at("job").get<std::string>();
        const auto capture = runtime.core().completedCapture(job);
        if (!capture || capture->artifacts.size() != 3 || capture->snapshot.evidence.checkpoint != "VirtualShadowMapPages") {
            return RHITestResult::fail("Missing VSM capture: " + call(runtime, "jobs.get", {{"job", job}}).dump());
        }
        const auto& buffers = capture->artifacts;
        if (buffers[0].bytes.size() != 128 * 128 * sizeof(float) || buffers[1].bytes.size() != 16 * sizeof(uint32_t) ||
            buffers[2].bytes.size() != 28 * sizeof(uint32_t) ||
            std::ranges::all_of(buffers[2].bytes, [](auto byte) { return byte == 0; })) {
            return RHITestResult::fail("Unexpected VSM atlas, page table or projection data");
        }
        // Physical placement can vary. Inspect the whole small atlas instead
        // of assuming that an arbitrary tile contains a rasterized caster.
        bool written = false;
        for (size_t offset = 0; offset < buffers[0].bytes.size(); offset += sizeof(float)) {
            float depth;
            std::memcpy(&depth, buffers[0].bytes.data() + offset, sizeof(depth));
            if (!(depth >= 0 && depth <= 1)) { return RHITestResult::fail("Invalid VSM depth"); }
            written |= depth > 0;
        }
        if (!written) { return RHITestResult::fail("VSM capture contains only clear depth"); }
        // Only the explicit CLI fixture opens a transport. The normal suite
        // performs the same readback with no IPC, file polling or delay.
        const char* serve = std::getenv("METALLIC_TEST_DEBUG_CONTROL_E2E");
        if (serve && std::string_view(serve) == "1") {
            const auto started = runtime.start();
            if (!started) { return RHITestResult::fail(started.error().message); }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
            for (;;) {
                std::error_code ec;
                if (std::filesystem::exists(context.outputDirectory / "DebugControl.finished", ec)) { break; }
                if (ec) { return RHITestResult::fail(ec.message()); }
                if (std::chrono::steady_clock::now() >= deadline) {
                    return RHITestResult::fail("Timed out waiting for DebugControl.finished");
                }
                if (!render()) { return RHITestResult::fail(preview.lastLog()); }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            runtime.stop();
        }
        preview.setDebugObserver(nullptr);
        return RHITestResult::pass("VSM depth ROI, page table and projection recorded at VirtualShadowMapPages");
    }
};

class DebugControlPassOutputsTest final : public RHITest {
public:
    DebugControlPassOutputsTest()
    {
        name = "DebugControl built-in output checkpoints";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        for (const auto& source : {
                 Source{"SceneMaterialVisualizationPass", "MaterialVisualization", RenderDebugDetail::Full},
                 Source{"ScenePathTracePass", "PathTraceOutput", RenderDebugDetail::Resources},
                 Source{"SceneRealtimeLightingPass", "RealtimeLighting", RenderDebugDetail::Full}}) {
            auto result = runSource(context, source);
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass("Pass-owned color and LUT copies match AfterPass and the preview");
    }

private:
    struct Source {
        const char* type;
        const char* checkpoint;
        RenderDebugDetail detail;
    };
    struct Point {
        std::string pass;
        std::string name;
        std::string resource;
    };

    RHITestResult runSource(RHITestContext& context, const Source& source)
    {
        RenderDebugRuntime runtime({}, source.detail);
        RenderGraphPreviewRenderer preview;
        DEBUG_REQUIRE(initializeSharedPreview(preview, context.enableValidation, true, false));
        preview.setDebugObserver(&runtime);
        preview.setEnvironment({.enabled = false});
        RenderGraph graph;
        RenderGraphProperties settings = {{"path", "Asset/meet_mat.glb"},
            {"camera", {{"eye", {0, 0.25, 3}}, {"center", {0, 0.15, 0}}}}};
        if (!graph.addNode(source.type, "Source", settings) || !graph.addNode("FinalBlitPass", "Display") ||
            !graph.markOutput("Display.color")) {
            return RHITestResult::fail("Could not build graph for " + std::string(source.type));
        }
        std::vector<Point> points{{"Source", source.checkpoint, "Source.color"}};
        if (std::string_view(source.type) == "SceneMaterialVisualizationPass") {
            if (!graph.addEdge("Source.color", "Display.source")) { return RHITestResult::fail("Missing diagnostic edge"); }
        } else {
            if (!graph.addNode("AutoExposurePass", "Exposure") || !graph.addNode("ColorGradingLUTPass", "Grade") ||
                !graph.addEdge("Source.color", "Exposure.source") || !graph.addEdge("Exposure.color", "Display.source") ||
                !graph.addEdge("Grade.lut", "Display.lut")) {
                return RHITestResult::fail("Could not build HDR output chain");
            }
            points.push_back({"Exposure", "PostprocessParameters", "Exposure.color"});
            points.push_back({"Grade", "PostprocessParameters", "Grade.lut"});
        }
        points.push_back({"Display", "PostprocessParameters", "Display.color"});
        const auto render = [&] {
            const auto status = preview.render(graph, 64, 48);
            runtime.poll();
            return bool(status);
        };
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto description = call(runtime, "rg.describe");
        if (description.at("status") != "ok" || !description.at("result").contains("checkpointEvidence") ||
            description.at("result") != call(runtime, "hello").at("result").at("graph")) {
            return RHITestResult::fail("Missing or inconsistent completed checkpoint evidence for " + std::string(source.type));
        }
        const auto& passes = description.at("result").at("passes");
        DebugValue batches = DebugValue::array();
        for (const auto& point : points) {
            const auto pass = std::find_if(passes.begin(), passes.end(), [&](const auto& p) { return p.at("name") == point.pass; });
            if (pass == passes.end() || !pass->contains("checkpointResources") ||
                !pass->at("checkpointResources").contains(point.name)) {
                return RHITestResult::fail("No observed output at " + point.pass + "/" + point.name);
            }
            const auto& bindings = pass->at("checkpointResources").at(point.name);
            if (bindings.size() != 1 || bindings.at(0).at("id") != point.resource ||
                bindings.at(0).at("capture") != true || bindings.at(0).at("probe") != false) {
                return RHITestResult::fail("Incorrect texture capability for " + point.pass + ": " + bindings.dump());
            }
            for (const auto& checkpoint : {point.name, std::string("AfterPass")}) {
                DebugValue spec = {{"id", point.resource}, {"roi", {{"x", 24}, {"y", 16}, {"width", 16}, {"height", 16}}}};
                if (point.pass == "Grade") { spec["slice"] = 23; }
                batches.push_back({{"pass", point.pass}, {"checkpoint", checkpoint}, {"resources", DebugValue::array({spec})}});
            }
        }
        const auto group = call(runtime, "capture.batch", {{"batches", batches}});
        if (group.at("status") != "ok") { return RHITestResult::fail(group.dump()); }
        if (!render()) { return RHITestResult::fail(preview.lastLog()); }
        const auto& jobs = group.at("result").at("jobs");
        for (size_t i = 0; i < points.size(); ++i) {
            const auto& point = points[i];
            auto read = [&](size_t index) { return runtime.core().completedCapture(jobs.at(index).at("job").get<std::string>()); };
            const auto capture = read(2 * i);
            const auto after = read(2 * i + 1);
            if (!capture || !after || capture->artifacts.size() != 1 || after->artifacts.size() != 1) {
                return RHITestResult::fail("Missing pass output " + point.resource + ": " +
                    call(runtime, "jobs.get", {{"job", jobs.at(2 * i).at("job")}}).dump());
            }
            const auto& artifact = capture->artifacts.front();
            if (capture->snapshot.evidence.checkpoint != point.name || after->snapshot.evidence.checkpoint != "AfterPass" ||
                capture->snapshot.evidence.execution != after->snapshot.evidence.execution ||
                capture->snapshot.evidence.sample >= after->snapshot.evidence.sample ||
                artifact.bytes.size() != 256 * artifact.layout.stride || artifact.bytes != after->artifacts.front().bytes) {
                return RHITestResult::fail("Output changed before AfterPass at " + point.resource);
            }
            if (point.pass == "Display") {
                if (artifact.layout.name != "RGBA8" || artifact.layout.stride != 4 || preview.pixels().size() != 64 * 48) {
                    return RHITestResult::fail("Expected a 64x48 RGBA8 display");
                }
                for (uint32_t row = 0; row < 16; ++row) {
                    if (std::memcmp(artifact.bytes.data() + row * 64,
                            preview.pixels().data() + (row + 16) * 64 + 24, 64)) {
                        return RHITestResult::fail("PostprocessParameters differs from the independent display readback");
                    }
                }
            }
        }
        preview.setDebugObserver(nullptr);
        return RHITestResult::pass();
    }
};

// The fixture fits in one 256 KiB transport page per artifact. Export the
// actual lossless manifest and bytes that metallicctl receives. Re-evaluate
// each copy independently, after the late write has replaced the early data.
RHITestResult checkCheckpointExport(RHITestContext& context, RenderDebugRuntime& runtime,
    const std::string& job, const std::string& point, uint32_t word, uint32_t matched)
{
    const auto online = call(runtime, "eval", {{"job", job}, {"expression", "buffers.Ids[0]"}});
    const auto liveProbe = call(runtime, "eval", {{"job", job}, {"expression", "probes.bounds.matchedCount"}});
    if (online.at("status") != "ok" || online.at("result").at("value") != word ||
        liveProbe.at("status") != "ok" || liveProbe.at("result").at("value") != matched) {
        return RHITestResult::fail("Wrong live capture or probe at " + point);
    }
    const auto original = runtime.core().completedCapture(job);
    if (!original || original->snapshot.evidence.checkpoint != point) {
        return RHITestResult::fail("Wrong checkpoint stamp for " + point);
    }
    const auto directory = context.outputDirectory / ("DebugControl-" + point);
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) { return RHITestResult::fail(ec.message()); }
    const auto write = [&](const std::filesystem::path& path, DebugValue query, size_t size) {
        query["job"] = job;
        const auto result = call(runtime, "artifact.read", std::move(query));
        if (result.at("status") != "ok" || result.at("result").at("total") != size) { return false; }
        const auto bytes = debug::hexDecode(result.at("result").at("hex").get<std::string>());
        if (!bytes || bytes->size() != size) { return false; }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes->data()), size);
        out.close();
        return bool(out);
    };
    debug::DebugCapture copy;
    for (size_t i = 0; i < original->artifacts.size(); ++i) {
        const auto& source = original->artifacts[i];
        const auto path = directory / (std::to_string(i) + ".bin");
        if (!write(path, {{"index", i}}, source.bytes.size())) { return RHITestResult::fail("Cannot export " + path.string()); }
        auto& artifact = copy.artifacts.emplace_back();
        artifact.metadata = source.metadata;
        artifact.layout = source.layout;
        artifact.bytes.resize(source.bytes.size());
        std::ifstream input(path, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(artifact.bytes.data()), artifact.bytes.size()) || artifact.bytes != source.bytes) {
            return RHITestResult::fail("Checkpoint artifact mismatch in " + path.string());
        }
    }
    const auto path = directory / "manifest.json";
    const auto manifest = original->manifest();
    if (!write(path, {{"manifest", true}}, debug::encodeLossless(manifest).dump().size())) {
        return RHITestResult::fail("Cannot export " + path.string());
    }
    std::ifstream input(path, std::ios::binary);
    const auto saved = DebugValue::parse(input, nullptr, false);
    if (saved != debug::encodeLossless(manifest)) { return RHITestResult::fail("Checkpoint manifest mismatch at " + point); }
    copy.snapshot.values = debug::decodeLossless(saved).at("values");
    const auto decoded = copy.evaluationRoot();
    if (!decoded || decoded->at("buffers").at("Ids").at(0) != word ||
        decoded->at("probes").at("bounds").at("matchedCount") != matched) {
        return RHITestResult::fail("Offline capture or probe mismatch at " + point);
    }
    return RHITestResult::pass();
}

class DebugControlGPUProbeTest final : public RHITest {
public:
    DebugControlGPUProbeTest() { name = "DebugControl fixed GPU probes watch and binding restoration"; type = RHITestType::Command; }
    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<Device> device;
        RenderDebugRuntime runtime;
        auto setup = createDevice({.applicationName = "Debug GPU Probe", .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true, .validationSink = runtime.validationSink()}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!setup && hasError(setup, Error::Unsupported)) { return RHITestResult::skip("Descriptor heap unavailable"); }
        DEBUG_REQUIRE(setup);
        auto& queue = *device->getQueue(QueueType::Graphics);
        FrameCommands frame;
        DEBUG_REQUIRE(frame.initialize(*device, queue));
        runtime.compiled({{"id", "probe-graph"}, {"generation", 1}, {"passes", {{{"name", "Probe"},
            {"active", true}, {"checkpoints", {"Early", "Late", "AfterPass"}}}}}});
        std::unique_ptr<Buffer> upload, ids, floats, signedValues, records, sentinel;
        const auto hostBuffer = [&](const void* data, uint64_t bytes, std::unique_ptr<Buffer>& output) -> Result<> {
            auto result = device->createBuffer({.size = bytes, .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { output = std::move(rhiValue); });
            if (!result) { return result; }
            auto* mapped = output->map(); if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data, bytes); output->flush(); output->unmap(); return {};
        };
        constexpr uint32_t kCount = 65539;
        std::vector<uint32_t> words(kCount * 2);
        for (uint32_t i = 0; i < kCount; ++i) { words[i] = i; words[i + kCount] = i; }
        words[0] = 11; words[kCount - 1] = UINT32_MAX; words[kCount] = 22; words[kCount * 2 - 1] = 77;
        DEBUG_REQUIRE(hostBuffer(words.data(), words.size() * 4, upload));
        const uint32_t floatBits[] = {0xc0200000, 0x40a00000, 0x7fc00000, 0x7f800000, 0xff800000, 0, 0x80000000};
        DEBUG_REQUIRE(hostBuffer(floatBits, sizeof(floatBits), floats));
        const int32_t signedWords[] = {INT32_MIN, -1, 0, INT32_MAX};
        DEBUG_REQUIRE(hostBuffer(signedWords, sizeof(signedWords), signedValues));
        const uint32_t cluster[] = {0, 0, 0, 0x10000003, 0, 0, 0, 0x00000001};
        DEBUG_REQUIRE(hostBuffer(cluster, sizeof(cluster), records));
        DEBUG_REQUIRE(device->createBuffer({.size = kCount * 4, .usage = BufferUsageBits::Storage |
            BufferUsageBits::TransferDestination | BufferUsageBits::TransferSource}).transform([&](auto rhiValue) { ids = std::move(rhiValue); }));
        DEBUG_REQUIRE(device->createBuffer({.size = 4, .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource}).transform([&](auto rhiValue) { sentinel = std::move(rhiValue); }));
        const DebugResourceBinding bindings[] = {
            {.id = "Ids", .buffer = ids.get(), .state = ResourceState::ShaderRead, .size = kCount * 4},
            {.id = "Floats", .buffer = floats.get(), .state = ResourceState::ShaderRead, .layout = "f32"},
            {.id = "Signed", .buffer = signedValues.get(), .state = ResourceState::ShaderRead, .layout = "i32"},
            {.id = "Records", .buffer = records.get(), .state = ResourceState::ShaderRead, .layout = "VisibleClusterRecord"},
            {.id = "Sentinel", .buffer = sentinel.get(), .state = ResourceState::General}};
        DebugValue specs{{"pass", "Probe"}, {"checkpoint", "Early"}, {"probes", {
            {{"id", "Ids"}, {"name", "bounds"}, {"operation", "outOfBounds"}, {"count", kCount}, {"upper", 200}},
            {{"id", "Ids"}, {"name", "count"}, {"operation", "count"}, {"count", kCount}, {"predicate", "ge"}, {"value", 200}},
            {{"id", "Floats"}, {"name", "finite"}, {"operation", "nonFinite"}, {"count", 7}},
            {{"id", "Signed"}, {"name", "signed"}, {"operation", "outOfBounds"}, {"count", 4}, {"lower", -1}, {"upper", 1}},
            {{"id", "Records"}, {"name", "packed"}, {"operation", "count"}, {"field", "source"}, {"count", 2}, {"predicate", "eq"}, {"value", 1}}
        }}};
        auto liveSpec = specs;
        liveSpec["resources"] = {{{"id", "Ids"}, {"count", 4}}};
        auto lateSpec = liveSpec;
        lateSpec["checkpoint"] = "Late";
        lateSpec["resources"].push_back({{"id", "Sentinel"}, {"count", 1}});
        const auto response = call(runtime, "gpu.probe", {{"batches", {liveSpec, lateSpec}}});
        if (response["status"] != "ok") { return RHITestResult::fail(response.dump()); }
        const auto early = response["result"]["jobs"][0]["job"], late = response["result"]["jobs"][1]["job"];
        const auto watch = call(runtime, "watch.create", {{"probe", lateSpec}, {"everyExecutions", 2},
            {"trigger", {{"probe", "bounds"}, {"value", 0}}}})["result"]["watch"];
        ShaderCompileResult shader;
        DEBUG_REQUIRE(compileSlangShaderToSpirv({.moduleName = "FrameResourceProbe", .entryPointName = "copyValue",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }));
        ComputeProgram original;
        const ComputeResourceBindingDesc programBindings[] = {
            {METALLIC_RESOURCE_MEMBER(FrameCopyProbeResources, input)},
            {METALLIC_RESOURCE_MEMBER(FrameCopyProbeResources, output)}};
        std::string log;
        DEBUG_REQUIRE(original.initialize(*device, {
            .spirv = shader.spirv,
            .pushConstantSize = 4,
            .bindings = {programBindings, 2},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::FrameCopyProbeResources),
        }, log));
        DEBUG_REQUIRE(frame.begin(1));
        auto& commands = *frame.commands;
        commands.hostWriteBarrier();
        BufferBarrierDesc sourceBarrier{.buffer = ids.get(), .before = {}, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
        if (auto commandResult = commands.synchronize({.buffers = {&sourceBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = upload.get()->slice({0, kCount * 4});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = ids.get()->slice({0, kCount * 4});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        sourceBarrier.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite}; sourceBarrier.after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead};
        if (auto commandResult = commands.synchronize({.buffers = {&sourceBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        BufferBarrierDesc outBarrier{.buffer = sentinel.get(), .before = {}, .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
        if (auto commandResult = commands.synchronize({.buffers = {&outBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        const ComputeDispatchBinding originalBindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, input), .buffer = ids.get()}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::FrameCopyProbeResources, output), .buffer = sentinel.get()}};
        const uint32_t index = 0;
        DEBUG_REQUIRE(original.dispatch({
            .commandBuffer = &commands,
            .bindings = {originalBindings, 2},
            .pushData = &index,
            .pushDataSize = 4,
        }));
        runtime.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 9}, nullptr);
        runtime.boundary(commands, "Early", 0, "Probe", bindings, DebugValue::object());
        std::swap(sourceBarrier.before, sourceBarrier.after); if (auto commandResult = commands.synchronize({.buffers = {&sourceBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = upload.get()->slice({kCount * 4, kCount * 4});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = ids.get()->slice({0, kCount * 4});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        std::swap(sourceBarrier.before, sourceBarrier.after); if (auto commandResult = commands.synchronize({.buffers = {&sourceBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        outBarrier.before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}; if (auto commandResult = commands.synchronize({.buffers = {&outBarrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        // No rebind: debug instrumentation must restore heap, pipeline and push data.
        if (auto commandResult = commands.dispatch(1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }
        runtime.boundary(commands, "Late", 0, "Probe", bindings, DebugValue::object());
        // An additional visit cannot replace the binding seen by the batch.
        runtime.boundary(commands, "Early", 0, "Probe", {}, DebugValue::object());
        const DebugResourceBinding other[] = {
            {.id = "Wide", .buffer = signedValues.get(), .state = ResourceState::ShaderRead, .layout = "u64"},
            {.id = "Raw", .buffer = signedValues.get(), .state = ResourceState::ShaderRead, .layout = "raw"},
            {.id = "Unknown", .buffer = signedValues.get(), .state = ResourceState::ShaderRead, .layout = "Unregistered"},
            {.id = "Uninitialized", .buffer = signedValues.get(), .state = ResourceState::Undefined}};
        runtime.boundary(commands, "AfterPass", 0, "Probe", other, DebugValue::object());
        runtime.endExecution(true); runtime.poll();
        if (call(runtime, "jobs.get", {{"job", early}})["result"]["state"] != "Recorded") {
            return RHITestResult::fail("Probe not recorded or was published before submission: " + call(runtime, "jobs.get", {{"job", early}}).dump());
        }
        DEBUG_REQUIRE(frame.submit()); DEBUG_REQUIRE(frame.frame.wait()); runtime.poll();
        auto first = call(runtime, "jobs.get", {{"job", early}}), second = call(runtime, "jobs.get", {{"job", late}});
        if (first["result"]["state"] != "Ready" || second["result"]["state"] != "Ready") { return RHITestResult::fail(first.dump() + second.dump()); }
        const auto& a = first["result"]["probes"];
        const auto& b = second["result"]["probes"];
        if (a["bounds"]["matchedCount"] != kCount - 200 || a["bounds"]["firstIndex"] != 200 || a["bounds"]["max"] != UINT32_MAX ||
            a["count"]["matchedCount"] != kCount - 200 || b["bounds"]["matchedCount"] != kCount - 201 || b["bounds"]["max"] != kCount - 2 ||
            a["finite"]["finiteCount"] != 4 || a["finite"]["nanCount"] != 1 || a["finite"]["infCount"] != 2 ||
            a["finite"]["min"] != -2.5 || a["finite"]["max"] != 5.0 || a["finite"]["firstIndex"] != 2 ||
            a["signed"]["matchedCount"] != 2 || a["signed"]["min"] != INT32_MIN || a["signed"]["max"] != INT32_MAX ||
            a["packed"]["matchedCount"] != 1) { return RHITestResult::fail("GPU reduction mismatch: " + first.dump() + second.dump()); }
        const auto description = call(runtime, "rg.describe").at("result");
        const auto& points = description.at("passes").at(0).at("checkpointResources");
        for (const auto* point : {"Early", "Late"}) {
            const auto& ids = points.at(point).at(0);
            if (ids.at("id") != "Ids" || ids.at("layout") != "u32" ||
                ids.at("size") != kCount * sizeof(uint32_t) || ids.at("offset") != 0 ||
                ids.at("capture") != true || ids.at("probe") != true) {
                return RHITestResult::fail("Submitted ID buffer was missing from checkpoint discovery");
            }
        }
        const auto& diagnostic = points.at("AfterPass");
        if (diagnostic.size() != 4 ||
            diagnostic.at(0).at("capture") != true || diagnostic.at(0).at("probe") != false ||
            diagnostic.at(1).at("requiresLayout") != true || diagnostic.at(1).at("probe") != true ||
            diagnostic.at(2).at("capture") != false || diagnostic.at(2).at("probe") != false ||
            diagnostic.at(3).at("capture") != false || diagnostic.at(3).at("probe") != false) {
            return RHITestResult::fail("Unusable layout or state advertised as a supported binding: " + diagnostic.dump());
        }
        auto checked = checkCheckpointExport(context, runtime, early.get<std::string>(), "Early", 11, kCount - 200);
        if (!checked.passed) { return checked; }
        checked = checkCheckpointExport(context, runtime, late.get<std::string>(), "Late", 22, kCount - 201);
        if (!checked.passed) { return checked; }
        const auto restored = call(runtime, "eval", {{"job", late}, {"expression", "buffers.Sentinel[0]"}});
        if (restored["result"]["value"] != 22) { return RHITestResult::fail("Probe disturbed original compute binding: " + restored.dump()); }
        const auto triggered = call(runtime, "watch.get", {{"watch", watch}});
        if (triggered["result"]["state"] != "Triggered" || triggered["result"]["result"]["evidence"]["execution"] != 9) {
            return RHITestResult::fail("Watch did not retain exact-boundary evidence: " + triggered.dump());
        }
        if (call(runtime, "eval", {{"job", early}, {"expression", "probes.bounds.matchedCount"}})["result"]["value"] != kCount - 200) {
            return RHITestResult::fail("Typed probe evaluation differs from online result");
        }
        DebugValue invalid = DebugValue::array();
        auto bad = specs; bad["probes"] = DebugValue::array({specs["probes"][0]});
        bad["probes"][0]["field"] = "missing"; invalid.push_back(bad);
        bad["probes"][0].erase("field"); bad["probes"][0]["layoutHash"] = "wrong"; invalid.push_back(bad);
        bad["probes"][0].erase("layoutHash"); bad["probes"][0]["count"] = kCount + 1; invalid.push_back(bad);
        bad["probes"][0]["count"] = kCount; bad["probes"][0]["operation"] = "nonFinite"; invalid.push_back(bad);
        bad["probes"][0]["operation"] = "outOfBounds"; bad["probes"][0]["allocation"] = 2; invalid.push_back(bad);
        const auto rejected = call(runtime, "gpu.probe", {{"batches", invalid}});
        DEBUG_REQUIRE(frame.begin(2));
        runtime.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 10}, nullptr);
        runtime.boundary(commands, "Early", 0, "Probe", bindings, DebugValue::object()); runtime.endExecution(true);
        const char* expectedErrors[] = {"LayoutMismatch", "LayoutMismatch", "OutOfRange", "TypeMismatch", "StaleHandle"};
        for (size_t i = 0; i < 5; ++i) {
            const auto status = call(runtime, "jobs.get", {{"job", rejected["result"]["jobs"][i]["job"]}});
            if (status["result"]["error"]["code"] != expectedErrors[i] || status["result"]["reservedBytes"] != 0) {
                return RHITestResult::fail("Invalid probe was not rejected atomically: " + status.dump());
            }
        }
        DEBUG_REQUIRE(frame.submit()); DEBUG_REQUIRE(frame.frame.wait()); runtime.poll();
        const auto cancelJob = call(runtime, "gpu.probe", specs)["result"]["job"];
        DEBUG_REQUIRE(frame.begin(3));
        runtime.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 11}, nullptr);
        runtime.boundary(commands, "Early", 0, "Probe", bindings, DebugValue::object()); runtime.endExecution(true);
        DEBUG_REQUIRE(frame.submit());
        const auto cancelled = call(runtime, "jobs.cancel", {{"job", cancelJob}});
        if (cancelled["result"]["reservedBytes"] == 0) { return RHITestResult::fail("Cancelled GPU probe released its reservation early"); }
        DEBUG_REQUIRE(frame.frame.wait()); runtime.poll();
        const auto cancelDone = call(runtime, "jobs.get", {{"job", cancelJob}});
        if (cancelDone["result"]["state"] != "Cancelled" || cancelDone["result"]["reservedBytes"] != 0) {
            return RHITestResult::fail("Cancelled GPU probe leaked its reservation");
        }
        debug::DebugLimits tinyLimits; tinyLimits.probeScanBytes = 4;
        RenderDebugRuntime tiny(tinyLimits);
        tiny.compiled({{"id", "probe-graph"}, {"generation", 1}, {"passes", {{{"name", "Probe"}, {"active", true}, {"checkpoints", {"Early"}}}}}});
        const auto budgetJob = call(tiny, "gpu.probe", specs)["result"]["job"];
        DEBUG_REQUIRE(frame.begin(4));
        tiny.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 12}, nullptr);
        tiny.boundary(commands, "Early", 0, "Probe", bindings, DebugValue::object()); tiny.endExecution(true);
        if (call(tiny, "jobs.get", {{"job", budgetJob}})["result"]["error"]["code"] != "BudgetExceeded") {
            return RHITestResult::fail("GPU scan budget was not enforced");
        }
        DEBUG_REQUIRE(frame.submit()); DEBUG_REQUIRE(frame.frame.wait()); tiny.poll(); tiny.drain();
        // The same probe must work on the actual compute queue, with shared
        // source/result allocations and that queue's tracked completion.
        if (auto* computeQueue = device->getQueue(QueueType::Compute)) {
            FrameCommands computeFrame;
            DEBUG_REQUIRE(computeFrame.initialize(*device, *computeQueue));
            auto computeSpec = specs;
            computeSpec["probes"] = DebugValue::array({specs["probes"][2]});
            const auto computeJob = call(runtime, "gpu.probe", computeSpec)["result"]["job"];
            DEBUG_REQUIRE(computeFrame.begin(5)); computeFrame.commands->hostWriteBarrier();
            runtime.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 13}, nullptr);
            runtime.boundary(*computeFrame.commands, "Early", 0, "Probe", bindings, DebugValue::object()); runtime.endExecution(true);
            DEBUG_REQUIRE(computeFrame.submit()); DEBUG_REQUIRE(computeFrame.frame.wait()); runtime.poll();
            const auto completed = call(runtime, "jobs.get", {{"job", computeJob}});
            if (completed["result"]["state"] != "Ready" || completed["result"]["probes"]["finite"]["matchedCount"] != 3) {
                return RHITestResult::fail("Compute queue probe failed: " + completed.dump());
            }
        }
        if (auto* copyQueue = device->getQueue(QueueType::Copy)) {
            FrameCommands copyFrame;
            DEBUG_REQUIRE(copyFrame.initialize(*device, *copyQueue));
            if (!(uint32_t(copyFrame.commands->queueCapabilities()) & uint32_t(QueueAccessBits::Compute))) {
                const auto copyJob = call(runtime, "gpu.probe", specs)["result"]["job"];
                DEBUG_REQUIRE(copyFrame.begin(6));
                runtime.beginExecution(*device, {.graph = "probe-graph", .generation = 1, .execution = 14}, nullptr);
                runtime.boundary(*copyFrame.commands, "Early", 0, "Probe", bindings, DebugValue::object()); runtime.endExecution(true);
                if (call(runtime, "jobs.get", {{"job", copyJob}})["result"]["error"]["code"] != "Unsupported") {
                    return RHITestResult::fail("Transfer-only queue accepted a compute probe");
                }
                DEBUG_REQUIRE(copyFrame.commands->end()); copyFrame.frame.cancel(); runtime.poll();
            }
        }
        const auto events = runtime.core().events("validation");
        for (const auto& event : events["events"]) {
            // Keep loader GENERAL events in captured evidence; fail on API validation errors.
            if (event["severity"].get<ValidationSeverity>() == ValidationSeverity::Error &&
                hasFlag(event["type"].get<ValidationCategory>(), ValidationCategory::Validation)) {
                return RHITestResult::fail("Probe validation error: " + event.dump());
            }
        }
        runtime.drain();
        return RHITestResult::pass("GPU count, OOB, NaN/Inf, extrema, packed fields, checkpoint isolation and watch verified");
    }
};

METALLIC_REGISTER_RHI_TEST(DebugControlShadowRayTest);
METALLIC_REGISTER_RHI_TEST(DebugControlStreamShadowTest);
METALLIC_REGISTER_RHI_TEST(DebugControlPassOutputsTest);
METALLIC_REGISTER_RHI_TEST(DebugControlGPUProbeTest);
METALLIC_REGISTER_RHI_TEST(DebugControlCaptureTest);
METALLIC_REGISTER_RHI_TEST(DebugControlObserverLifecycleTest);
METALLIC_REGISTER_RHI_TEST(DebugControlCheckpointDiscoveryTest);
METALLIC_REGISTER_RHI_TEST(DebugControlTextureTest);
#undef DEBUG_REQUIRE
} // namespace
} // namespace metallic::tests
