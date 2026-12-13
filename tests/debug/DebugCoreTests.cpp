#include "Runtime/Debug/DebugCore.h"
#include "Runtime/Debug/DebugFrameControl.h"
#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Debug/DebugTransport.h"
#include "Runtime/Debug/DebugProbe.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace metallic::debug;

TEST(DebugEval, TypedPredicatesAndIntegerPrecision)
{
    DebugValue root{{"records", {{{"id", 0u}}, {{"id", 9u}}, {{"id", 2u}}}}, {"limit", 3u}, {"large", UINT64_MAX}};
    auto result = evaluate("count(records, x => x.id >= limit)", root);
    ASSERT_TRUE(result); EXPECT_EQ(*result, 1u);
    result = evaluate("findFirst(records, x => x.id >= limit)", root);
    ASSERT_TRUE(result); EXPECT_EQ(*result, 1u);
    result = evaluate("large == 18446744073709551615", root);
    ASSERT_TRUE(result); EXPECT_EQ(*result, true);
    EXPECT_EQ(evaluate("large + 1", root).error().code, "Overflow");
    EXPECT_EQ(evaluate("large == 18446744073709551615.0", root).error().code, "PrecisionLoss");
    EXPECT_EQ(evaluate("records[3]", root).error().code, "OutOfRange");
    EXPECT_EQ(evaluate("system(1)", root).error().code, "Unsupported");
    EXPECT_FALSE(evaluate("records[0].id = 17", root));
    EXPECT_FALSE(evaluate("1 / 0", root));
    EXPECT_EQ(*evaluate("false && missing.field", root), false);
    EXPECT_EQ(*evaluate("-9223372036854775808 < -1", root), true);
    EXPECT_EQ(*evaluate("2 + 3 * 4", root), 14u);
    EXPECT_EQ(evaluate("count(records)", root, 1).error().code, "BudgetExceeded");
}

TEST(DebugTypes, LosslessWireAndLayouts)
{
    DebugValue value{{"unsigned", UINT64_MAX}, {"signed", INT64_MIN}, {"nan", std::numeric_limits<double>::quiet_NaN()}};
    const auto decoded = decodeLossless(DebugValue::parse(encodeLossless(value).dump()));
    EXPECT_EQ(decoded["unsigned"].get<uint64_t>(), UINT64_MAX);
    EXPECT_EQ(decoded["signed"].get<int64_t>(), INT64_MIN);
    EXPECT_TRUE(std::isnan(decoded["nan"].get<double>()));
    DebugTypeDesc layout{"Test", 8, {{"id", "u32", 0}, {"flag", "u32", 4}}};
    const uint32_t words[] = {42, 1};
    auto rows = decodeBuffer({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, layout);
    ASSERT_TRUE(rows); EXPECT_EQ((*rows)[0]["id"], 42);
    const auto hash = layout.layoutHash(); layout.fields[1].offset = 8;
    EXPECT_NE(hash, layout.layoutHash());
    EXPECT_FALSE(decodeBuffer({reinterpret_cast<const uint8_t*>(words), sizeof(words)}, layout));
}

static DebugValue graph(uint64_t generation = 1)
{
    return {{"id", "graph"}, {"generation", generation}, {"passes", {{{"name", "Cull"}, {"active", true}, {"checkpoints", {"AfterPass"}}}}}};
}

static DebugValue request(DebugCore& core, std::string method, DebugValue params = DebugValue::object())
{
    return core.dispatch({{"id", "test"}, {"method", method}, {"params", params}});
}

TEST(DebugHash, BlockAndPaddingBoundaries)
{
    EXPECT_EQ(debugSha256(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(debugSha256(std::string(56, 'a')), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    EXPECT_EQ(debugSha256(std::string(64, 'a')), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
    EXPECT_EQ(debugSha256(std::string(1000, 'a')), "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
}

TEST(DebugCore, HistoricalFramesNeverDispatchCurrentGpuJobs)
{
    DebugCore core;
    core.setGraph(graph());
    const DebugValue selection{{"frame", 0}, {"pass", "Cull"}, {"resources", {{{"id", "indices"}}}}};
    for (const auto* method : {"gpu.probe", "capture.batch"}) {
        EXPECT_EQ(request(core, method, selection)["error"]["code"], "Unsupported");
        EXPECT_EQ(request(core, method, {{"batches", {selection}}})["error"]["code"], "Unsupported");
    }
    EXPECT_EQ(request(core, "watch.create", selection)["error"]["code"], "Unsupported");
    EXPECT_EQ(request(core, "shader.watch", selection)["error"]["code"], "Unsupported");
    EXPECT_EQ(request(core, "eval", {{"frame", 1}, {"job", "2"}})["error"]["code"], "InvalidArgument");
    EXPECT_TRUE(core.takeRequests("graph", 1).empty());
}

TEST(DebugFrameControl, OptInSessionAndExpiredRequests)
{
    using namespace std::chrono_literals;
    DebugCore core;
    DebugFrameControl control;
    EXPECT_FALSE(request(core, "hello")["result"].contains("control"));
    auto dispatch = [&](const DebugValue& message) {
        return control.dispatch(core, message, {}, DebugFrameControl::Clock::now() + 10ms);
    };
    EXPECT_EQ(dispatch({{"method", "hello"}})["result"]["control"]["sessionRequired"], true);
    DebugValue change{{"method", "settings.set"}, {"id", 9}};
    EXPECT_EQ(dispatch(change)["error"]["code"], "StaleSession");
    change["session"] = "stale";
    EXPECT_EQ(dispatch(change)["error"]["code"], "StaleSession");
    change["session"] = core.session();
    EXPECT_EQ(dispatch(change)["error"]["code"], "Timeout");
    EXPECT_FALSE(control.service([](auto, auto) { ADD_FAILURE(); return DebugValue(); }));
}

TEST(DebugFrameControl, AppliesOnceOnRenderOwnerAndReturnsAcknowledgement)
{
    using namespace std::chrono_literals;
    DebugCore core;
    DebugFrameControl control;
    DebugValue reply;
    std::jthread client([&](std::stop_token stop) {
        reply = control.dispatch(core, {{"method", "playback.step"}, {"id", 42}, {"session", core.session()},
            {"params", {{"count", 3}}}}, stop, DebugFrameControl::Clock::now() + 5s);
    });
    auto service = [](const auto& method, const auto& params) {
        EXPECT_EQ(method, "playback.step");
        EXPECT_EQ(params.at("count"), 3);
        return DebugValue{{"nextFrame", 8}};
    };
    EXPECT_TRUE(control.service(service, 3s));
    client.join();
    EXPECT_EQ(reply["id"], 42);
    EXPECT_EQ(reply["status"], "ok");
    EXPECT_EQ(reply["result"]["nextFrame"], 8);
    EXPECT_FALSE(control.service(service));
}

TEST(DebugCore, CheckpointDiscoveryReflectsRegistrationNotResourceSupport)
{
    DebugCore core;
    auto snapshot = graph();
    snapshot["passes"].push_back({{"name", "Specialized"}, {"active", true}, {"checkpoints", {"Early", "Late", "AfterPass"}}});
    snapshot["passes"].push_back({{"name", "Inactive"}, {"active", false}});
    snapshot["passes"].push_back({{"name", "NoCheckpoints"}, {"active", true}, {"checkpoints", DebugValue::array()}});
    core.setGraph(snapshot);

    const auto description = request(core, "rg.describe");
    const auto hello = request(core, "hello");
    ASSERT_EQ(description.at("status"), "ok");
    ASSERT_EQ(hello.at("status"), "ok");
    auto result = description.at("result");
    EXPECT_EQ(hello.at("result").at("graph"), result);
    const auto& passes = result.at("passes");
    ASSERT_EQ(passes.size(), 4u);
    const DebugValue declared{{"status", "declared"}, {"capture", "unknown"}, {"probe", "unknown"}};
    const DebugValue inactive{{"status", "inactive"}, {"capture", "unsupported"}, {"probe", "unsupported"}};
    const DebugValue notDeclared{{"status", "notDeclared"}, {"capture", "unsupported"}, {"probe", "unsupported"}};
    EXPECT_EQ(passes.at(0).at("checkpointAvailability"), declared);
    EXPECT_EQ(passes.at(1).at("checkpointAvailability"), declared);
    EXPECT_EQ(passes.at(2).at("checkpointAvailability"), inactive);
    EXPECT_EQ(passes.at(3).at("checkpointAvailability"), notDeclared);
    for (auto& pass : result.at("passes")) { pass.erase("checkpointAvailability"); }
    EXPECT_EQ(result, snapshot); // Existing fields, order, and the absent inactive list are unchanged.

    const auto captureAt = [&](const char* pass, const char* checkpoint) {
        return request(core, "capture.batch", {{"pass", pass}, {"checkpoint", checkpoint}, {"resources", {{{"id", "ids"}}}}});
    };
    EXPECT_EQ(captureAt("Cull", "AfterPass").at("status"), "ok");
    EXPECT_EQ(captureAt("Specialized", "Early").at("status"), "ok");
    EXPECT_EQ(captureAt("Cull", "Early")["error"]["code"], "Unsupported");
    EXPECT_EQ(captureAt("Inactive", "AfterPass")["error"]["code"], "Unsupported");
    EXPECT_EQ(captureAt("NoCheckpoints", "AfterPass")["error"]["code"], "Unsupported");

    const auto probeAt = [&](const char* pass, const char* checkpoint) {
        return request(core, "gpu.probe", {{"pass", pass}, {"checkpoint", checkpoint},
            {"probes", {{{"id", "ids"}, {"name", "bounds"}, {"operation", "outOfBounds"}, {"upper", 4}, {"count", 4}}}}});
    };
    EXPECT_EQ(probeAt("Specialized", "Late").at("status"), "ok");
    EXPECT_EQ(probeAt("Inactive", "AfterPass")["error"]["code"], "Unsupported");
}

TEST(DebugCore, CheckpointResourcesUseTheLatestCompletedSampleOfThisGraphGeneration)
{
    DebugCore core;
    auto declaration = graph();
    declaration["passes"].push_back({{"name", "Resolve"}, {"active", true},
        {"checkpoints", {"Early", "Late", "AfterPass"}}});
    declaration["passes"].push_back({{"name", "Missing"}, {"active", true}, {"checkpoints", {"AfterPass"}}});
    declaration["passes"].push_back({{"name", "Disabled"}, {"active", false}, {"checkpoints", {"AfterPass"}}});
    declaration["subsystems"] = {{{"name", "Stream"}, {"active", true}, {"checkpoints", {"Pages"}}}};
    core.setGraph(declaration);

    DebugSnapshot sample;
    sample.evidence.graph = "graph";
    sample.evidence.generation = 1;
    sample.evidence.execution = 5;
    sample.evidence.sample = 30;
    sample.evidence.provenance = {{"executionComplete", true}, {"completion", "Ready"}};
    auto& observed = sample.values["checkpointResources"];
    const DebugValue buffer = {{{"id", "ids"}, {"capture", true}, {"probe", true}, {"allocation", 9}}};
    const DebugValue color = {{{"id", "color"}, {"capture", true}, {"probe", false}, {"allocation", 3}}};
    const DebugValue unavailable = {{{"id", "depth"}, {"capture", false}, {"probe", false}, {"reason", "uninitialized"}}};
    observed["Cull"]["AfterPass"] = buffer;
    observed["Resolve"]["Early"] = unavailable;
    observed["Resolve"]["Late"] = color;
    observed["Resolve"]["Undeclared"] = buffer;
    observed["Disabled"]["AfterPass"] = buffer;
    observed["Stream"]["Pages"] = DebugValue::array();
    core.publish(sample);

    // Simulate late completion and several newer samples ineligible for this graph.
    auto other = sample;
    other.values["checkpointResources"]["Cull"]["AfterPass"] = color;
    other.evidence.sample = 29;
    core.publish(other);
    other.evidence.sample = 31;
    other.evidence.graph = "elsewhere";
    core.publish(other);
    other.evidence.graph = "graph";
    other.evidence.sample = 32;
    other.evidence.generation = 2;
    core.publish(other);
    other.evidence.generation = 1;
    other.evidence.sample = 33;
    other.evidence.provenance["executionComplete"] = false;
    core.publish(other);
    other.evidence.sample = 34;
    other.evidence.provenance = {{"executionComplete", true}, {"completion", "Untracked"}};
    core.publish(other);

    const auto view = request(core, "rg.describe").at("result");
    EXPECT_EQ(request(core, "hello").at("result").at("graph"), view);
    EXPECT_EQ(view.at("checkpointEvidence").at("sample"), 30);
    EXPECT_EQ(view.at("checkpointEvidence").at("execution"), 5);
    const auto& passes = view.at("passes");
    EXPECT_EQ(passes.at(0).at("checkpointResources").at("AfterPass"), buffer);
    EXPECT_EQ(passes.at(0).at("checkpointAvailability").at("probe"), "available");
    const auto& resolve = passes.at(1);
    EXPECT_EQ(resolve.at("checkpointResources").at("Early"), unavailable);
    EXPECT_EQ(resolve.at("checkpointResources").at("Late"), color);
    EXPECT_FALSE(resolve.at("checkpointResources").contains("Undeclared"));
    EXPECT_EQ(resolve.at("checkpointAvailability").at("capture"), "available");
    EXPECT_EQ(resolve.at("checkpointAvailability").at("probe"), "unknown");
    EXPECT_FALSE(passes.at(2).contains("checkpointResources"));
    EXPECT_FALSE(passes.at(3).contains("checkpointResources"));
    EXPECT_EQ(view.at("subsystems").at(0).at("checkpointAvailability").at("capture"), "unsupported");

    // An observed empty point is conclusive. Do not union old resources into a new frame.
    sample.evidence.sample = 35;
    observed["Resolve"]["Late"] = DebugValue::array();
    observed["Resolve"]["AfterPass"] = DebugValue::array();
    core.publish(sample);
    const auto latest = request(core, "rg.describe").at("result");
    EXPECT_TRUE(latest.at("passes").at(1).at("checkpointResources").at("Late").empty());
    EXPECT_EQ(latest.at("passes").at(1).at("checkpointAvailability").at("capture"), "unsupported");

    core.setGraph(graph(3));
    const auto next = request(core, "rg.describe").at("result");
    EXPECT_FALSE(next.contains("checkpointEvidence"));
    EXPECT_FALSE(next.at("passes").at(0).contains("checkpointResources"));
    EXPECT_EQ(next.at("passes").at(0).at("checkpointAvailability").at("probe"), "unknown");
}

TEST(DebugCore, PerfCapabilitiesKeepsLiveVerificationSeparateFromRepositorySupport)
{
    DebugCore core;
    const auto hello = request(core, "hello");
    ASSERT_EQ(hello.at("status"), "ok");
    const auto& methods = hello.at("result").at("methods");
    for (const auto* method : {"perf.capabilities", "perf.case.create", "perf.case.list", "perf.collect", "perf.analyze"}) {
        EXPECT_NE(std::find(methods.begin(), methods.end(), method), methods.end());
    }

    const auto response = request(core, "perf.capabilities");
    ASSERT_EQ(response.at("status"), "ok");
    const auto& result = response.at("result");
    EXPECT_EQ(result.at("schemaVersion"), 1);
    EXPECT_EQ(result.at("scope"), "target-debug-service");
    const auto& capabilities = result.at("capabilities");
    ASSERT_TRUE(capabilities.is_object());
    for (const auto& [id, capability] : capabilities.items()) {
        SCOPED_TRACE(id);
        EXPECT_NE(capability.at("status"), "verified");
        EXPECT_FALSE(capability.at("reason").get<std::string>().empty());
        EXPECT_TRUE(capability.at("toolVersion").is_null());
        EXPECT_TRUE(capability.at("verificationArtifact").is_null());
    }
    for (const auto* id : {"graphics_capture", "gpu_trace_metrics_export", "shader_summary_export",
             "source_hotspots", "dependencies", "full_disassembly", "nvperf_range_counters"}) {
        EXPECT_EQ(capabilities.at(id).at("status"), "blocked") << id;
        EXPECT_EQ(capabilities.at(id).at("provider"), "external") << id;
    }
    EXPECT_EQ(capabilities.at("render_graph_checkpoint_capture").at("status"), "supported-unverified");
    EXPECT_EQ(capabilities.at("render_graph_checkpoint_capture").at("provider"), "debug-control");
    for (const auto* id : {"native_source_csv_parse", "workload_case", "experiment"}) {
        EXPECT_EQ(capabilities.at(id).at("status"), "supported-unverified") << id;
        EXPECT_EQ(capabilities.at(id).at("provider"), "repository-script") << id;
        EXPECT_TRUE(capabilities.at(id).at("repositoryScript").is_string()) << id;
    }
    for (const auto* id : {"engine_case_registry", "software_bins", "timing_reduction"}) {
        EXPECT_EQ(capabilities.at(id).at("status"), "supported-unverified");
    }
}

TEST(DebugCore, PerfRejectsUnknownOperationsAndInvalidParameters)
{
    DebugCore core;
    EXPECT_EQ(request(core, "perf.capabilities", {{"workload", "example"}})["error"]["code"], "InvalidArgument");
    EXPECT_EQ(request(core, "perf.capabilities", DebugValue::array())["error"]["code"], "InvalidArgument");
    EXPECT_EQ(core.dispatch({{"method", "perf.capabilities"}, {"session", "wrong"}})["error"]["code"], "StaleSession");
    for (const auto* method : {"perf.import", "perf.case.delete", "perf.experiment"}) {
        EXPECT_EQ(request(core, method)["error"]["code"], "Unsupported") << method;
    }
}

static DebugValue rasterGraph(uint64_t generation = 1)
{
    auto value = graph(generation);
    value["passes"].push_back({{"name", "VB"}, {"type", "VisibilityBufferPass"}, {"active", true},
        {"checkpoints", {"AfterStreamEarlyBins", "AfterStreamLateBins"}}});
    return value;
}

static DebugSnapshot rasterSnapshot(uint64_t sample = 1, uint64_t epoch = 1)
{
    DebugSnapshot snapshot;
    snapshot.evidence = {.graph = "graph", .generation = 1, .execution = sample, .sample = sample,
        .provenance = {{"executionComplete", true}, {"completion", "Ready"}}};
    const DebugValue identity{{"snapshotFrozen", true}, {"freezeEpoch", epoch}, {"forceHardware", false},
        {"spirvFnv1a64", "1234"}, {"candidateCapacity", 1000u}};
    snapshot.values = {{"hybrid.VB.AfterStreamEarlyBins", identity}, {"hybrid.VB.AfterStreamLateBins", identity}};
    return snapshot;
}

static DebugValue earlyCase()
{
    return {{"workload", "GPUDriven.Raster.Early.Software"}, {"state", "frozen"}};
}

TEST(DebugCore, PerfRegistrationRequiresObservedFrozenPassAndBoundsCaseCount)
{
    DebugCore core;
    const auto create = [&](DebugValue args) { return request(core, "perf.case.create", std::move(args)); };
    EXPECT_EQ(create(earlyCase())["error"]["code"], "NotReady");
    EXPECT_EQ(create({{"workload", "unregistered"}, {"state", "frozen"}})["error"]["code"], "Unsupported");
    auto args = earlyCase();
    args["state"] = "moving";
    EXPECT_EQ(create(args)["error"]["code"], "Unsupported");
    args = earlyCase();
    args["out"] = "not-a-server-option";
    EXPECT_EQ(create(args)["error"]["code"], "InvalidArgument");
    core.setGraph(rasterGraph());
    EXPECT_EQ(create(earlyCase())["error"]["code"], "NotReady");
    auto observation = rasterSnapshot();
    observation.evidence.provenance["executionComplete"] = false;
    core.publish(observation);
    EXPECT_EQ(create(earlyCase())["error"]["code"], "NotReady");
    core.publish(rasterSnapshot(2, 0));
    EXPECT_EQ(create(earlyCase())["error"]["code"], "Unsupported");
    auto graphWithTwo = rasterGraph();
    auto other = graphWithTwo.at("passes").at(1);
    other["name"] = "Other";
    graphWithTwo["passes"].push_back(other);
    core.setGraph(graphWithTwo);
    core.publish(rasterSnapshot(4));
    core.publish(rasterSnapshot(3, 0)); // Older completions must not replace newer observations.
    EXPECT_EQ(create(earlyCase())["error"]["code"], "InvalidArgument");
    args = earlyCase();
    args["pass"] = "Other";
    EXPECT_EQ(create(args)["error"]["code"], "Unsupported");
    args["pass"] = "VB";
    auto first = create(args);
    ASSERT_EQ(first.at("status"), "ok");
    auto id = first.at("result").at("id").get<std::string>();
    EXPECT_EQ(id.size(), 64u);
    EXPECT_EQ(create(args), first);
    EXPECT_EQ(request(core, "perf.case.list")["result"]["cases"].size(), 1u);
    core.setGraph(rasterGraph());
    EXPECT_EQ(create(earlyCase()), first);
    for (uint64_t i = 2; i <= 16; ++i) {
        core.publish(rasterSnapshot(i + 4, i));
        EXPECT_EQ(create(earlyCase())["status"], "ok");
    }
    core.publish(rasterSnapshot(21, 17));
    EXPECT_EQ(create(earlyCase())["error"]["code"], "BudgetExceeded");
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}})["error"]["code"], "StaleHandle");
    core.setGraph(rasterGraph(2));
    EXPECT_TRUE(request(core, "perf.case.list")["result"]["cases"].empty());
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}})["error"]["code"], "StaleHandle");
    EXPECT_EQ(create(earlyCase())["error"]["code"], "NotReady");
}

TEST(DebugCore, PerfCollectionUsesOneBoundedJobAndRejectsCrossCaseAnalysis)
{
    DebugCore core;
    core.setGraph(rasterGraph());
    core.publish(rasterSnapshot());
    const auto manifest = request(core, "perf.case.create", earlyCase()).at("result");
    const auto id = manifest.at("id");
    auto late = earlyCase();
    late["workload"] = "GPUDriven.Raster.Late.Software";
    const auto lateId = request(core, "perf.case.create", late).at("result").at("id");
    ASSERT_NE(id, lateId);
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}, {"count", 2}})["error"]["code"], "BudgetExceeded");
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}, {"backend", "shell"}})["error"]["code"], "Unsupported");
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}, {"generation", 2}})["error"]["code"], "StaleHandle");
    EXPECT_EQ(request(core, "perf.collect", {{"case", id}, {"resources", {}}})["error"]["code"], "InvalidArgument");
    EXPECT_TRUE(core.takeRequests("graph", 1).empty());
    const auto job = request(core, "perf.collect", {{"case", id}}).at("result").at("job").get<std::string>();
    const DebugValue args{{"case", id}, {"job", job}};
    EXPECT_EQ(request(core, "perf.analyze", args)["error"]["code"], "NotReady");
    EXPECT_EQ(request(core, "perf.analyze", {{"case", lateId}, {"job", job}})["error"]["code"], "StaleHandle");
    auto requests = core.takeRequests("graph", 1);
    ASSERT_EQ(requests.size(), 1u);
    const auto& command = requests[0];
    EXPECT_EQ(command.perfCase, manifest);
    EXPECT_EQ(command.specification.at("checkpoint"), "AfterStreamEarlyBins");
    const auto& resources = command.specification.at("resources");
    ASSERT_EQ(resources.size(), 2u);
    EXPECT_EQ(resources.at(0).at("id"), "hybrid.VB.clusters");
    EXPECT_EQ(resources.at(0).at("count"), 16);
    EXPECT_EQ(resources.at(1).at("id"), "hybrid.VB.arguments");
    EXPECT_EQ(resources.at(1).at("offset"), 12);
    EXPECT_EQ(resources.at(1).at("count"), 3);
    ASSERT_TRUE(core.reserve(job, 76));
    auto capture = std::make_shared<DebugCapture>();
    capture->snapshot = rasterSnapshot();
    capture->snapshot.evidence.checkpoint = command.specification.at("checkpoint");
    capture->snapshot.values["perfCase"] = manifest;
    const auto append = [&](std::initializer_list<uint32_t> data) {
        DebugArtifact a{{}, {"u32", 4, {{"value", "u32", 0}}}, std::vector<uint8_t>(data.size() * 4)};
        std::memcpy(a.bytes.data(), data.begin(), a.bytes.size());
        capture->artifacts.push_back(std::move(a));
    };
    append({1, 2, 3, 4, 5, 1000, 1280, 720, 8, 0, 0, 1, 17, 128, 0, 10});
    append({5, 1, 1});
    core.complete(job, capture);
    const auto result = request(core, "perf.analyze", args).at("result");
    EXPECT_EQ(result.at("hardwareBinCount"), 10);
    EXPECT_EQ(result.at("softwareBinCount"), 5);
    EXPECT_EQ(result.at("candidates"), 17);
    EXPECT_EQ(result.at("softwareDispatch"), DebugValue::array({5, 1, 1}));
    EXPECT_EQ(result.at("normalTiming"), false);
    EXPECT_EQ(result.at("candidateAccepted"), false);

    DebugCore cappedCore({.jobBytes = 75});
    cappedCore.setGraph(rasterGraph());
    cappedCore.publish(rasterSnapshot());
    const auto other = request(cappedCore, "perf.case.create", earlyCase()).at("result").at("id");
    EXPECT_NE(other, id);
    EXPECT_EQ(request(cappedCore, "perf.collect", {{"case", other}})["error"]["code"], "BudgetExceeded");
    EXPECT_TRUE(cappedCore.takeRequests("graph", 1).empty());
}

TEST(DebugCore, InspectorBorrowsOnlyCompletedImmutableEvidence)
{
    DebugLimits limits;
    limits.snapshotCount = 1;
    DebugCore core(limits);
    core.setGraph(graph());
    DebugSnapshot snapshot;
    snapshot.evidence.execution = 1;
    snapshot.evidence.provenance["completion"] = "Untracked";
    core.publish(snapshot);
    EXPECT_FALSE(core.latestSnapshot());
    snapshot.evidence.provenance["completion"] = "Ready";
    core.publish(snapshot);
    const auto borrowed = core.latestSnapshot();
    ASSERT_TRUE(borrowed);
    snapshot.evidence.execution = 2;
    core.publish(snapshot);
    EXPECT_EQ(borrowed->evidence.execution, 1);
    EXPECT_EQ(core.latestSnapshot()->evidence.execution, 2);

    const auto queued = request(core, "capture.batch", {{"pass", "Cull"}, {"resources", {{{"id", "ids"}, {"count", 1}}}}});
    const std::string job = queued.at("result").at("job");
    EXPECT_FALSE(core.completedCapture(job));
    auto capture = std::make_shared<DebugCapture>();
    capture->artifacts.push_back({{}, {"u32", 4, {{"value", "u32", 0}}}, {42, 0, 0, 0}});
    core.complete(job, capture);
    ASSERT_TRUE(core.completedCapture(job));
    EXPECT_EQ(core.completedCapture(job)->artifacts[0].bytes[0], 42);
    EXPECT_FALSE(core.completedCapture("missing"));
}

TEST(DebugCore, CompletionAndStaleGeneration)
{
    DebugCore core; core.setGraph(graph());
    EXPECT_EQ(request(core, "frame.latest")["error"]["code"], "NotCaptured");
    DebugSnapshot snapshot; snapshot.evidence.execution = 4; snapshot.values = {{"frame", {{"id", 4}}}};
    core.publish(snapshot);
    EXPECT_EQ(request(core, "eval", {{"expression", "frame.id"}})["result"]["value"], 4);
    auto capture = request(core, "capture.batch", {{"pass", "Cull"}, {"resources", {{{"id", "ids"}, {"count", 4}}}}});
    ASSERT_EQ(capture["status"], "ok");
    core.setGraph(graph(2));
    auto job = request(core, "jobs.get", {{"job", capture["result"]["job"]}});
    EXPECT_EQ(job["result"]["state"], "Failed");
    EXPECT_EQ(job["result"]["error"]["code"], "StaleHandle");
}

TEST(DebugCore, CancellationRetainsReservationUntilGPUCompletion)
{
    DebugLimits limits; limits.capturePoolBytes = 16; limits.jobBytes = 16;
    DebugCore core(limits); core.setGraph(graph());
    const auto first = request(core, "capture.batch", {{"pass", "Cull"}, {"resources", {{{"id", "ids"}}}}})["result"]["job"].get<std::string>();
    ASSERT_EQ(core.takeRequests("graph", 1).size(), 1u);
    ASSERT_TRUE(core.reserve(first, 16));
    core.transition(first, "Submitted");
    request(core, "jobs.cancel", {{"job", first}});
    const auto second = request(core, "capture.batch", {{"pass", "Cull"}, {"resources", {{{"id", "ids"}}}}})["result"]["job"].get<std::string>();
    core.takeRequests("graph", 1);
    EXPECT_FALSE(core.reserve(second, 16));
    core.complete(first, std::make_shared<DebugCapture>());
    EXPECT_TRUE(core.reserve(second, 16));
}

TEST(DebugCore, BoundedQueueGroupPaginationAndTimeout)
{
    DebugLimits limits; limits.queueCount = 3; limits.commandsPerFrame = 2; limits.snapshotCount = 2;
    DebugCore core(limits); core.setGraph(graph());
    const DebugValue specification{{"pass", "Cull"}, {"resources", {{{"id", "ids"}}}}};
    ASSERT_EQ(request(core, "capture.batch", specification)["status"], "ok");
    auto group = request(core, "capture.batch", {{"batches", {specification, specification}}});
    ASSERT_EQ(group["status"], "ok");
    EXPECT_EQ(request(core, "capture.batch", specification)["error"]["code"], "QueueFull");
    EXPECT_EQ(core.takeRequests("graph", 1).size(), 1u); // Never split a group.
    EXPECT_EQ(core.takeRequests("graph", 1).size(), 2u);
    for (uint64_t i = 1; i <= 3; ++i) {
        DebugSnapshot snapshot; snapshot.evidence.execution = i; snapshot.evidence.sample = i;
        snapshot.values = {{"a", {10u, 20u, 30u}}, {"n", i}}; core.publish(std::move(snapshot));
    }
    EXPECT_EQ(request(core, "eval", {{"expression", "n"}, {"frame", 1}})["error"]["code"], "NotCaptured");
    const auto page = request(core, "object.get", {{"path", "a"}, {"offset", 1}, {"count", 1}})["result"]["value"];
    EXPECT_EQ(page["items"], DebugValue::array({20})); EXPECT_EQ(page["truncated"], true);
    EXPECT_EQ(request(core, "eval", {{"expression", "n"}, {"frame", 2}})["result"]["source"], "frame");
    EXPECT_EQ(request(core, "object.get", {{"path", "a"}, {"offset", -1}})["error"]["code"], "InvalidArgument");

    DebugCore timeoutCore; timeoutCore.setGraph(graph());
    auto timed = specification; timed["timeoutMs"] = 1;
    const auto job = request(timeoutCore, "capture.batch", timed)["result"]["job"];
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    EXPECT_EQ(request(timeoutCore, "jobs.get", {{"job", job}})["result"]["error"]["code"], "Timeout");
    auto invalid = specification; invalid["checkpoint"] = "Unregistered";
    EXPECT_EQ(request(timeoutCore, "capture.batch", {{"batches", {specification, invalid}}})["status"], "error");
    EXPECT_TRUE(timeoutCore.takeRequests("graph", 1).empty()); // Atomic enqueue preflight.
}

TEST(DebugTypes, PackedFieldsAndDecodeWorkBudget)
{
    DebugTypeDesc layout{"Page", 4, {{"state", "u32", 0, 1, 0, 3, 1, {{"2", "Resident"}}}, {"offset", "u32", 0, 1, 3, 29, 8}}};
    const uint32_t word = 512u | 2u;
    auto result = decodeBuffer({reinterpret_cast<const uint8_t*>(&word), 4}, layout);
    ASSERT_TRUE(result); EXPECT_EQ((*result)[0]["state"]["name"], "Resident"); EXPECT_EQ((*result)[0]["offset"], 512u);
    EXPECT_THROW(debugUnsigned(-1), std::invalid_argument);
    EXPECT_THROW(debugUnsigned(1ull << 32, UINT32_MAX), std::invalid_argument);
    EXPECT_THROW(debugUnsigned(1.5), std::invalid_argument);
    DebugTypeDesc scalar{"u32", 4, {{"value", "u32", 0}}};
    EXPECT_EQ(decodeBuffer(std::vector<uint8_t>((1048576 + 1) * 4), scalar).error().code, "BudgetExceeded");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(evaluate("min(a)", {{"a", {1.0, nan}}})->get<double>()));
    EXPECT_EQ(evaluate("x + 1.0", {{"x", UINT64_MAX}}).error().code, "PrecisionLoss");
}

TEST(DebugCapture, ScopedRelationsMissingDependenciesAndNonFiniteStatistics)
{
    DebugCapture capture;
    capture.snapshot.values = {{"gpuScene", {{"available", true}, {"stats", {{"instanceCount", 1}, {"geometryCount", 1}}},
        {"instances", {{{"index", 0u}, {"geometryIndex", 0u}}}}, {"geometries", {{{"index", 0u}}}}}}};
    const auto add = [&](std::string id, DebugTypeDesc layout, const void* data, size_t size, uint64_t offset = 0) {
        DebugArtifact artifact;
        artifact.metadata = {{"id", id}, {"pass", "P"}, {"layout", layout.name}, {"elementOffset", offset}, {"capacity", 16u}, {"completeCoverage", false}};
        artifact.layout = std::move(layout); artifact.bytes.resize(size); std::memcpy(artifact.bytes.data(), data, size);
        capture.artifacts.push_back(std::move(artifact));
    };
    const uint32_t records[] = {1, 0, 0, 0, 2, 9, 7, 1u << 28};
    add("streaming.P.visibleClusters", {"VisibleClusterRecord", 16, {{"clusterIndex", "u32", 0}, {"instanceIndex", "u32", 4}, {"dataIndex", "u32", 8}, {"flags", "u32", 12}}}, records, sizeof(records));
    const uint32_t header[] = {3, 2, 32, 1, 99};
    add("streaming.P.activeHeader", {"MeshletStreamGPUActiveHeader", 20, {{"activeGroupCount", "u32", 0}, {"activeGroupCapacity", "u32", 4}, {"maxActiveGroupClusters", "u32", 8}, {"overflowCount", "u32", 12}, {"frameIndex", "u32", 16}}}, header, sizeof(header));
    auto root = capture.evaluationRoot(); ASSERT_TRUE(root);
    const auto& links = root->at("links").at("streaming.P.visibleClusters").at("items");
    // Unreferenced storage must not revive retired source-0 Resident semantics.
    EXPECT_EQ(links[0]["source"], "Unknown"); EXPECT_EQ(links[0]["recordValidity"], "Unverified");
    EXPECT_EQ(links[0]["geometry"]["status"], "Captured"); EXPECT_EQ(links[0]["meshlet"]["status"], "MissingDependency");
    EXPECT_EQ(links[1]["source"], "StreamPage"); EXPECT_EQ(links[1]["activeGroup"]["status"], "MissingDependency");
    EXPECT_EQ(links[1]["recordValidity"], "Unverified"); EXPECT_EQ(links[1]["instance"]["status"], "OutOfRange");
    EXPECT_EQ(root->at("diagnostics")[0]["code"], "CounterExceedsCapacity");
    const float values[] = {1, 3, INFINITY, NAN};
    add("samples", {"f32", 4, {{"value", "f32", 0}}}, values, sizeof(values), 4);
    const auto stats = capture.statistics(); ASSERT_TRUE(stats);
    EXPECT_EQ((*stats)["samples"]["fields"]["value"]["mean"], 2.0);
    EXPECT_EQ((*stats)["samples"]["fields"]["value"]["nanCount"], 1);
    EXPECT_EQ((*stats)["samples"]["fields"]["value"]["infCount"], 1);
    EXPECT_EQ((*stats)["samples"]["coverage"]["elementOffset"], 4);
    EXPECT_EQ((*stats)["samples"]["coverage"]["completeCoverage"], false);
}

#ifdef _WIN32
TEST(DebugTransport, RoundTripSessionAndShutdown)
{
    DebugCore core;
    DebugServer server(core);
    auto started = server.start(); ASSERT_TRUE(started) << started.error().message;
    auto reply = debugRequest(GetCurrentProcessId(), {{"method", "hello"}});
    ASSERT_TRUE(reply) << reply.error().message;
    ASSERT_EQ((*reply)["status"], "ok");
    EXPECT_EQ((*reply)["result"]["session"], core.session());
    reply = debugRequest(GetCurrentProcessId(), {{"method", "perf.capabilities"}, {"session", core.session()}});
    ASSERT_TRUE(reply) << reply.error().message;
    EXPECT_EQ((*reply).at("status"), "ok");
    EXPECT_EQ((*reply).at("result"), request(core, "perf.capabilities").at("result"));
    reply = debugRequest(GetCurrentProcessId(), {{"method", "hello"}, {"session", "wrong"}});
    ASSERT_TRUE(reply); EXPECT_EQ((*reply)["error"]["code"], "StaleSession");
    EXPECT_EQ(debugRequest(GetCurrentProcessId(), {{"method", "eval"}, {"padding", std::string(1u << 20, 'x')}}).error().code, "ProtocolError");
    const std::wstring path = L"\\\\.\\pipe\\Metallic.Debug." + std::to_wstring(GetCurrentProcessId());
    ASSERT_TRUE(WaitNamedPipeW(path.c_str(), 1000));
    const HANDLE abandoned = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    ASSERT_NE(abandoned, INVALID_HANDLE_VALUE);
    CloseHandle(abandoned); // A disconnected client must not terminate the server.
    reply = debugRequest(GetCurrentProcessId(), {{"method", "hello"}}, 1000);
    ASSERT_TRUE(reply); EXPECT_EQ((*reply)["status"], "ok");
    server.stop();
}
#endif


TEST(DebugProbe, ProtocolAndBoundedWatchLifecycle)
{
    DebugCore core;
    core.setGraph(graph());
    DebugValue spec{{"pass", "Cull"}, {"probes", {{{"id", "indices"}, {"name", "bounds"},
        {"operation", "outOfBounds"}, {"upper", 4}, {"count", 8}}}}};
    auto bad = spec;
    bad["probes"][0]["operation"] = "arbitraryShader";
    EXPECT_EQ(request(core, "gpu.probe", bad)["error"]["code"], "Unsupported");
    EXPECT_EQ(request(core, "capture.batch", spec)["error"]["code"], "InvalidArgument");
    bad = spec; bad["probes"][0]["count"] = -1;
    EXPECT_EQ(request(core, "gpu.probe", bad)["error"]["code"], "InvalidArgument");
    bad = spec; bad["probes"].push_back(bad["probes"][0]);
    EXPECT_EQ(request(core, "gpu.probe", bad)["error"]["code"], "InvalidArgument");
    const DebugValue config{{"probe", spec}, {"everyExecutions", 3}, {"maxSamples", 3},
        {"trigger", {{"probe", "bounds"}, {"field", "matchedCount"}, {"op", "gt"}, {"value", 0}}}};
    auto response = request(core, "watch.create", config);
    ASSERT_EQ(response["status"], "ok") << response.dump();
    const auto id = response["result"]["watch"];
    auto pending = core.takeRequests("graph", 1);
    ASSERT_EQ(pending.size(), 1);
    const auto first = pending[0].id;
    EXPECT_TRUE(core.reserve(first, 32));
    auto capture = std::make_shared<DebugCapture>();
    capture->snapshot.values["probes"]["bounds"] = {{"matchedCount", 0}};
    core.complete(first, capture);
    EXPECT_EQ(request(core, "jobs.get", {{"job", first}})["result"]["reservedBytes"], 0);
    EXPECT_TRUE(core.takeRequests("graph", 1).empty());
    EXPECT_TRUE(core.takeRequests("graph", 1).empty());
    pending = core.takeRequests("graph", 1);
    ASSERT_EQ(pending.size(), 1);
    const auto second = pending[0].id;
    auto hit = std::make_shared<DebugCapture>();
    hit->snapshot.evidence.execution = 4;
    hit->snapshot.values["probes"]["bounds"] = {{"matchedCount", 2}};
    EXPECT_TRUE(core.reserve(second, 32)); core.complete(second, hit);
    response = request(core, "watch.get", {{"watch", id}});
    EXPECT_EQ(response["result"]["state"], "Triggered");
    EXPECT_EQ(response["result"]["samples"], 2);
    EXPECT_EQ(response["result"]["result"]["evidence"]["execution"], 4);
    EXPECT_EQ(response["result"]["job"], second);
    EXPECT_TRUE(core.takeRequests("graph", 1).empty());
    EXPECT_EQ(request(core, "watch.delete", {{"watch", id}})["status"], "ok");
    EXPECT_TRUE(request(core, "watch.list")["result"].empty());
    response = request(core, "watch.create", config);
    const auto stale = response["result"]["watch"];
    core.setGraph(graph(2));
    EXPECT_EQ(request(core, "watch.get", {{"watch", stale}})["result"]["result"]["reason"], "StaleHandle");
    response = request(core, "watch.create", config);
    const auto cancelId = response["result"]["watch"];
    pending = core.takeRequests("graph", 2); ASSERT_EQ(pending.size(), 1);
    EXPECT_TRUE(core.reserve(pending[0].id, 64));
    request(core, "watch.cancel", {{"watch", cancelId}});
    EXPECT_EQ(request(core, "jobs.get", {{"job", pending[0].id}})["result"]["reservedBytes"], 64);
    core.complete(pending[0].id, nullptr);
    EXPECT_EQ(request(core, "jobs.get", {{"job", pending[0].id}})["result"]["reservedBytes"], 0);
    auto one = config; one["maxSamples"] = 1;
    response = request(core, "watch.create", one);
    const auto limited = response["result"]["watch"];
    pending = core.takeRequests("graph", 2); ASSERT_EQ(pending.size(), 1);
    core.complete(pending[0].id, capture);
    EXPECT_EQ(request(core, "watch.get", {{"watch", limited}})["result"]["state"], "Completed");
    EXPECT_TRUE(core.takeRequests("graph", 2).empty());
    one["timeoutMs"] = 1;
    response = request(core, "watch.create", one);
    const auto timed = response["result"]["watch"];
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    EXPECT_EQ(request(core, "watch.get", {{"watch", timed}})["result"]["state"], "Expired");
}

TEST(DebugProbe, PartialMergeAndOfflineEvaluation)
{
    const uint32_t words[] = {2, 1, 1, 0, 0xc0200000, 0x40a00000, 2, 0x7fc00000,
                             1, 2, 0, 2, 0, 0, 3, 0x7f800000};
    DebugArtifact artifact;
    artifact.layout = probePartialLayout();
    artifact.bytes.assign(reinterpret_cast<const uint8_t*>(words), reinterpret_cast<const uint8_t*>(words) + sizeof(words));
    artifact.metadata = {{"id", "probe.finite"}, {"name", "finite"}, {"kind", "gpuProbe"}, {"source", "FloatBuffer"},
        {"operation", "nonFinite"}, {"scalarType", "f32"}, {"field", "value"}, {"elementCount", 6}, {"elementOffset", 10},
        {"configuration", DebugValue::object()}, {"coverage", {{"completeCoverage", false}}}};
    auto summary = summarizeProbe(artifact.bytes, artifact.metadata);
    ASSERT_TRUE(summary);
    EXPECT_EQ((*summary)["matchedCount"], 3); EXPECT_EQ((*summary)["finiteCount"], 3);
    EXPECT_EQ((*summary)["min"], -2.5); EXPECT_EQ((*summary)["max"], 5.0);
    EXPECT_EQ((*summary)["firstIndex"], 12); EXPECT_TRUE(std::isnan((*summary)["firstValue"].get<double>()));
    DebugCapture capture; capture.artifacts.push_back(artifact);
    const auto root = capture.evaluationRoot(); ASSERT_TRUE(root);
    EXPECT_EQ(*evaluate("probes.finite.matchedCount", *root), 3);
    EXPECT_FALSE(root->at("buffers").contains("FloatBuffer"));
    EXPECT_EQ(decodeLossless(encodeLossless(capture.manifest()))["artifacts"][0]["kind"], "gpuProbe");
    artifact.metadata["elementCount"] = 7;
    EXPECT_EQ(summarizeProbe(artifact.bytes, artifact.metadata).error().code, "InvalidProbeResult");
}
