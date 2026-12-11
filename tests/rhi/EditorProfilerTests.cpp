#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "ImGuiTestSnapshot.h"
#include "Editor/EditorProfiler.h"
#include "Runtime/Render/GAPI/RHIEvents.h"
#include "Runtime/Render/RenderSample.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;

void checkProfile(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

bool saveProfilerPanel(EditorProfiler& profiler, const char* tab, const std::filesystem::path& path,
    std::string& message, bool sortGpu);

class EditorProfilerHistoryTest final : public RHITest {
public:
    EditorProfilerHistoryTest() { type = RHITestType::Command; name = "editor_profiler_history"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            EditorProfiler profiler;
            RenderGraphExecutionStats stats{.executionId = 10, .graphGeneration = 1, .cpuMilliseconds = 2};
            stats.nodes.push_back({.id = 7, .name = "Visibility", .type = "VisibilityBufferPass", .cpuMilliseconds = 1});
            stats.preparation = {
                {.name = "Preflight", .cpuMilliseconds = 4, .cpuOnly = true},
                {.name = "Poll completions", .parent = 0, .cpuMilliseconds = 3, .cpuOnly = true},
                {.name = "Scene revisions", .parent = 0, .cpuMilliseconds = .1, .cpuOnly = true},
                {.name = "Submission slot wait", .cpuMilliseconds = .2, .cpuOnly = true}};
            stats.nodes[0].sections.push_back({.name = "Software", .queue = QueueType::Compute, .cpuMilliseconds = .1});
            stats.streaming.push_back({.passName = "Visibility", .assetPath = "scene-a", .generation = 1, .frameIndex = 10,
                .geometryUsedBytes = 1024, .geometryBudgetBytes = 4096, .totalPages = 100, .residentPages = 4});
            {
                auto frame = profiler.beginFrame();
                {
                    auto recording = profiler.scope("Record graph");
                    auto child = profiler.scope("Record commands");
                }
                profiler.addRenderGraphStats(stats);
            }
            stats.executionId = 11; stats.streaming[0].frameIndex = 11;
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
            auto completed = stats; completed.executionId = 10; completed.gpuTimingAvailable = true; completed.gpuMilliseconds = 3;
            completed.nodes[0].gpuTimingAvailable = true; completed.nodes[0].gpuMilliseconds = 2;
            completed.nodes[0].sections[0].gpuTimingAvailable = true; // Valid zero duration remains available.
            profiler.updateRenderGraphGpuStats(completed);
            const auto& displayed = profiler.displayFrame();
            const auto findPreparation = [&](const char* name) {
                const auto found = std::find_if(displayed.nodes.begin(), displayed.nodes.end(),
                    [&](const auto& node) { return node.name == name; });
                checkProfile(found != displayed.nodes.end(), std::string("Missing preparation scope: ") + name);
                return static_cast<size_t>(found - displayed.nodes.begin());
            };
            const size_t preflight = findPreparation("Graph preparation / Preflight");
            const size_t poll = findPreparation("Poll completions");
            const size_t revisions = findPreparation("Scene revisions");
            const size_t slot = findPreparation("Graph preparation / Submission slot wait");
            const size_t recording = findPreparation("Record graph");
            const size_t commands = findPreparation("Record commands");
            checkProfile(displayed.nodes[0].beginTime && displayed.nodes[recording].beginTime &&
                displayed.nodes[commands].beginTime && displayed.nodes[commands].parent == recording &&
                displayed.nodes[0].beginTime <= displayed.nodes[recording].beginTime &&
                displayed.nodes[recording].beginTime <= displayed.nodes[commands].beginTime,
                "Native CPU scopes lost their frame-relative chronology");
            checkProfile(!displayed.nodes[preflight].beginTime && !displayed.nodes[poll].beginTime &&
                !displayed.nodes.back().beginTime, "A duration-only graph scope acquired a synthetic start time");
            checkProfile(displayed.nodes[poll].parent == preflight && displayed.nodes[revisions].parent == preflight &&
                displayed.nodes[slot].parent == displayed.nodes[preflight].parent &&
                displayed.nodes[poll].cpuOnly && !displayed.nodes[poll].gpuTimingAvailable &&
                displayed.nodes[poll].cpuMilliseconds == 3,
                "Preparation hierarchy/timing was flattened or contaminated by delayed GPU results");
            checkProfile(displayed.index == 0 && displayed.nodes.back().gpuTimingAvailable && displayed.nodes.back().gpuMilliseconds == 0,
                "delayed nested/zero GPU result not backfilled into completed frame");
            checkProfile(!profiler.history().back().nodes.back().gpuTimingAvailable, "GPU result incorrectly attached to current frame");
            for (uint64_t i = 12; i < 130; ++i) {
                stats.executionId = i; stats.streaming[0].frameIndex = i;
                auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats);
            }
            checkProfile(profiler.history().size() == 100 && profiler.streamingHistory()[0].samples.size() == 100, "history is not bounded");
            stats.graphGeneration = 2; stats.executionId = 10;
            stats.streaming[0].generation = 2; stats.streaming[0].frameIndex = 0;
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
            profiler.updateRenderGraphGpuStats(completed);
            checkProfile(profiler.history().size() == 1 && !profiler.displayFrame().nodes.back().gpuTimingAvailable,
                "old graph timing contaminated recompiled graph with reused execution ID");
            checkProfile(profiler.streamingHistory().size() == 1 && profiler.streamingHistory()[0].samples.size() == 1,
                "reloaded stream retained old history");
            { auto frame = profiler.beginFrame(); }
            checkProfile(profiler.streamingHistory().empty() && profiler.displayFrame().nodes.size() == 1,
                "leaving streaming scene retained stale data");
            return RHITestResult::pass("Delayed GPU backfill, nested zero duration, bounded histories, reload and scene removal");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerHistoryTest);

class EditorProfilerIdleTest final : public RHITest {
public:
    EditorProfilerIdleTest() { type = RHITestType::Command; name = "editor_profiler_idle"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            EditorProfiler profiler;
            profiler.addIdleSample("Outside Frame", 10);
            profiler.beginCapture();
            {
                auto frame = profiler.beginFrame();
                profiler.addIdleSample("Reflex Frame Pacing", 8);
                {
                    auto render = profiler.scope("Render Frame");
                    auto idle = profiler.idleScope("Wait Slot Completion");
                }
                profiler.addIdleSample("Invalid", -1);
                profiler.addIdleSample("Invalid", std::numeric_limits<double>::quiet_NaN());
            }
            profiler.endCapture();
            const auto& raw = profiler.history().back();
            checkProfile(raw.nodes.size() == 4, "Idle samples escaped their frame or accepted invalid durations");
            checkProfile(!raw.nodes[0].cpuIdle && !raw.nodes[2].cpuIdle && raw.nodes[3].parent == 2,
                "Idle classification contaminated parent work or lost nesting");
            checkProfile(!raw.nodes[1].beginTime, "A duration-only wait acquired a synthetic start time");
            for (const size_t index : {size_t(1), size_t(3)}) {
                const auto& node = raw.nodes[index];
                checkProfile(node.cpuOnly && node.cpuIdle && !node.gpuTimingAvailable && node.name.starts_with("Idle / "),
                    "Idle scope is not explicitly identified as a CPU wait");
                checkProfile(profiler.capturedFrames().front().nodes[index].cpuIdle,
                    "Capture lost idle classification");
            }
            const size_t idleId = raw.nodes[1].scopeId;
            checkProfile(profiler.historyStatistics(idleId).cpu.average == 8 &&
                profiler.historyStatistics(idleId).gpu.count == 0, "Idle duration contaminated GPU statistics");
            { auto frame = profiler.beginFrame(); }
            const auto presentation = profiler.presentationFrame();
            checkProfile(presentation.nodes[idleId].cpuIdle && std::isnan(presentation.nodes[idleId].cpuMilliseconds),
                "Absent idle scope lost classification or injected a zero sample");
            checkProfile(profiler.historyStatistics(idleId).cpu.count == 1, "Absent wait entered idle averages");
            return RHITestResult::pass("CPU idle scopes retain hierarchy, capture metadata and intermittent history");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerIdleTest);


class EditorProfilerIdleAccountingTest final : public RHITest {
public:
    EditorProfilerIdleAccountingTest() { type = RHITestType::Command; name = "editor_profiler_idle_accounting"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            EditorProfiler profiler;
            profiler.beginCapture();
            {
                auto frame = profiler.beginFrame();
                const auto pacingStart = EditorProfiler::Clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                profiler.addIdleSample("Reflex Frame Pacing", std::chrono::duration<double, std::milli>(
                    EditorProfiler::Clock::now() - pacingStart).count());
                {
                    auto render = profiler.scope("Render Frame");
                    {
                        auto outerIdle = profiler.idleScope("Wait Slot Completion");
                        {
                            auto innerIdle = profiler.idleScope("Nested Fence Wait");
                            std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        }
                        // An imported sub-measurement within the outer wait must not be subtracted twice either.
                        profiler.addIdleSample("Nested Reported Wait", 0.5);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            profiler.endCapture();
            const auto& raw = profiler.history().back();
            const auto find = [&](const char* name) -> const EditorProfiler::Node& {
                const auto found = std::find_if(raw.nodes.begin(), raw.nodes.end(),
                    [&](const auto& node) { return node.name == name; });
                checkProfile(found != raw.nodes.end(), std::string("Missing idle accounting node: ") + name);
                return *found;
            };
            const auto& pacing = find("Idle / Reflex Frame Pacing");
            const auto& outer = find("Idle / Wait Slot Completion");
            const auto& inner = find("Idle / Nested Fence Wait");
            const auto& reported = find("Idle / Nested Reported Wait");
            const auto& render = find("Render Frame");
            const auto& root = raw.nodes.front();
            checkProfile(pacing.cpuMilliseconds > 0 && inner.cpuMilliseconds > 0 && reported.cpuMilliseconds == 0.5,
                "Idle measurements were removed or changed instead of excluded from Frame cost");
            checkProfile(std::abs(raw.cpuIdleMilliseconds - pacing.cpuMilliseconds - outer.cpuMilliseconds) < 1e-9,
                "Nested measured/reported waits were subtracted more than once");
            checkProfile(render.cpuMilliseconds >= outer.cpuMilliseconds && outer.cpuMilliseconds >= inner.cpuMilliseconds,
                "Frame idle exclusion changed inclusive parent or idle scope measurements");
            checkProfile(root.cpuMilliseconds > 0 && root.cpuMilliseconds < raw.cpuWallMilliseconds &&
                std::abs(root.cpuMilliseconds + raw.cpuIdleMilliseconds - raw.cpuWallMilliseconds) < 1e-9,
                "Frame CPU cost still includes pacing or lost non-idle work");
            const auto& capture = profiler.capturedFrames().front();
            checkProfile(capture.nodes.front().cpuMilliseconds == root.cpuMilliseconds &&
                capture.cpuWallMilliseconds == raw.cpuWallMilliseconds && capture.cpuIdleMilliseconds == raw.cpuIdleMilliseconds,
                "Capture and history use different Frame accounting");
            const auto presented = profiler.presentationFrame();
            checkProfile(presented.nodes.front().cpuMilliseconds == root.cpuMilliseconds &&
                presented.cpuWallMilliseconds == raw.cpuWallMilliseconds && presented.cpuIdleMilliseconds == raw.cpuIdleMilliseconds,
                "Presentation dropped frame wall/idle metadata");
            const auto aggregate = profiler.historyStatistics(root.scopeId).cpu;
            checkProfile(aggregate.count == 1 && aggregate.average == root.cpuMilliseconds &&
                aggregate.minimum == root.cpuMilliseconds && aggregate.maximum == root.cpuMilliseconds,
                "Frame history statistics use inclusive wall time");
            {
                auto frame = profiler.beginFrame();
                profiler.addIdleSample("Oversized External Sample", 1e9);
            }
            const auto& oversized = profiler.history().back();
            checkProfile(oversized.nodes.front().cpuMilliseconds == 0 &&
                oversized.nodes[1].cpuMilliseconds == 1e9 && oversized.cpuWallMilliseconds > 0,
                "External idle duration larger than the frame produced negative work or destroyed the raw sample");
            { auto frame = profiler.beginFrame(); }
            const auto& active = profiler.history().back();
            checkProfile(active.cpuIdleMilliseconds == 0 && active.nodes.front().cpuMilliseconds == active.cpuWallMilliseconds,
                "Idle accounting leaked into a later frame without waits");
            return RHITestResult::pass("Frame CPU excludes pacing and nested idle once while preserving parent scopes, raw waits, capture and history");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerIdleAccountingTest);

class EditorProfilerEditorAccountingTest final : public RHITest {
public:
    EditorProfilerEditorAccountingTest() { type = RHITestType::Command; name = "editor_profiler_editor_accounting"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            EditorProfiler profiler;
            { auto outside = profiler.editorScope("Outside Frame"); }
            profiler.beginCapture();
            {
                auto frame = profiler.beginFrame();
                auto render = profiler.scope("Render Frame");
                {
                    auto panels = profiler.editorScope("Panels");
                    {
                        auto child = profiler.editorScope("Profiler Panel");
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    {
                        auto wait = profiler.idleScope("Panel Wait");
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                {
                    auto wait = profiler.idleScope("Outer Wait");
                    auto child = profiler.editorScope("Editor During Wait");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                {
                    auto work = profiler.scope("Scene Work");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            profiler.endCapture();
            const auto& raw = profiler.history().back();
            const auto find = [&](const char* name) -> const EditorProfiler::Node& {
                const auto found = std::find_if(raw.nodes.begin(), raw.nodes.end(),
                    [&](const auto& node) { return node.name == name; });
                checkProfile(found != raw.nodes.end(), std::string("Missing editor accounting node: ") + name);
                return *found;
            };
            const auto& panels = find("Panels");
            const auto& child = find("Profiler Panel");
            const auto& wait = find("Idle / Outer Wait");
            const auto& work = find("Scene Work");
            const auto& root = raw.nodes.front();
            checkProfile(raw.nodes.size() == 8 && panels.cpuEditor && panels.cpuOnly && !panels.cpuIdle &&
                child.cpuEditor && !find("Render Frame").cpuEditor && !work.cpuEditor,
                "Editor classification leaked to normal work or outside the active frame");
            checkProfile(panels.cpuMilliseconds >= child.cpuMilliseconds && child.cpuMilliseconds > 0 &&
                raw.cpuEditorMilliseconds == panels.cpuMilliseconds && raw.cpuIdleMilliseconds == wait.cpuMilliseconds,
                "Nested editor/idle intervals were excluded twice or raw UI timing was lost");
            checkProfile(root.cpuMilliseconds >= work.cpuMilliseconds && root.cpuMilliseconds < raw.cpuWallMilliseconds &&
                std::abs(root.cpuMilliseconds + raw.cpuIdleMilliseconds + raw.cpuEditorMilliseconds - raw.cpuWallMilliseconds) < 1e-9,
                "Frame cost includes editor UI or excludes scene work");
            const auto& captured = profiler.capturedFrames().front();
            checkProfile(captured.cpuEditorMilliseconds == raw.cpuEditorMilliseconds &&
                captured.nodes.front().cpuMilliseconds == root.cpuMilliseconds && captured.nodes[panels.scopeId].cpuEditor,
                "Capture lost editor overhead metadata or uses different Frame cost");
            const auto presented = profiler.presentationFrame();
            checkProfile(presented.cpuEditorMilliseconds == raw.cpuEditorMilliseconds && presented.nodes[panels.scopeId].cpuEditor &&
                presented.nodes.front().cpuMilliseconds == root.cpuMilliseconds,
                "Presentation lost editor classification or Frame accounting");
            checkProfile(profiler.historyStatistics(root.scopeId).cpu.average == root.cpuMilliseconds &&
                profiler.historyStatistics(panels.scopeId).cpu.average == panels.cpuMilliseconds,
                "History did not retain adjusted Frame and inclusive panel timings");
            { auto frame = profiler.beginFrame(); }
            const auto& active = profiler.history().back();
            checkProfile(active.cpuEditorMilliseconds == 0 && active.cpuIdleMilliseconds == 0 &&
                active.nodes.front().cpuMilliseconds == active.cpuWallMilliseconds,
                "Editor exclusion leaked into a subsequent frame");
            return RHITestResult::pass("Frame excludes editor overhead once, preserving raw UI scopes, scene work and metadata");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerEditorAccountingTest);

EditorProfiler::Aggregate bruteProfilerAggregate(const EditorProfiler& profiler, size_t scopeId, bool gpu)
{
    EditorProfiler::Aggregate result;
    for (const auto& frame : profiler.history()) {
        for (const auto& node : frame.nodes) {
            if (node.scopeId != scopeId || (gpu && !node.gpuTimingAvailable)) { continue; }
            const double value = gpu ? node.gpuMilliseconds : node.cpuMilliseconds;
            if (!std::isfinite(value)) { continue; }
            result.average += value;
            if (!result.count) { result.minimum = result.maximum = value; }
            else { result.minimum = std::min(result.minimum, value); result.maximum = std::max(result.maximum, value); }
            ++result.count;
        }
    }
    if (result.count) { result.average /= static_cast<double>(result.count); }
    return result;
}

void checkProfilerAggregates(EditorProfiler& profiler, const std::string& phase)
{
    std::set<size_t> scopes;
    for (const auto& frame : profiler.history()) {
        for (const auto& node : frame.nodes) {
            checkProfile(node.scopeId != SIZE_MAX, phase + ": raw history node has no stable scope ID");
            scopes.insert(node.scopeId);
        }
    }
    for (const auto& node : profiler.presentationFrame().nodes) {
        checkProfile(node.scopeId != SIZE_MAX, phase + ": presentation node has no stable scope ID");
        scopes.insert(node.scopeId);
    }
    for (size_t scopeId : scopes) {
        const auto actual = profiler.historyStatistics(scopeId);
        for (bool gpu : {false, true}) {
            const auto expected = bruteProfilerAggregate(profiler, scopeId, gpu);
            const auto& aggregate = gpu ? actual.gpu : actual.cpu;
            const auto label = phase + ": scope " + std::to_string(scopeId) + (gpu ? " GPU" : " CPU");
            checkProfile(aggregate.count == expected.count, label + " sample count differs from raw history");
            if (!expected.count) { continue; }
            const auto close = [](double a, double b) {
                return std::isfinite(a) && std::abs(a - b) <= 1e-10 * std::max(1.0, std::abs(b));
            };
            checkProfile(close(aggregate.average, expected.average) && close(aggregate.minimum, expected.minimum) &&
                close(aggregate.maximum, expected.maximum), label + " aggregate differs from raw history");
        }
    }
    const auto unknown = profiler.historyStatistics(SIZE_MAX);
    checkProfile(unknown.cpu.count == 0 && unknown.gpu.count == 0, phase + ": invalid scope returned samples");
}

size_t profilerChild(const EditorProfiler::Frame& frame, size_t parent, const char* name, size_t occurrence = 0)
{
    checkProfile(parent < frame.nodes.size(), "Invalid fixture parent");
    for (size_t child : frame.nodes[parent].children) {
        if (frame.nodes[child].name == name && occurrence-- == 0) { return child; }
    }
    throw std::runtime_error(std::string("Missing fixture scope: ") + name);
}

class EditorProfilerIncrementalStatisticsTest final : public RHITest {
public:
    EditorProfilerIncrementalStatisticsTest() { type = RHITestType::Command; name = "editor_profiler_incremental_statistics"; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double infinity = std::numeric_limits<double>::infinity();
            EditorProfiler cpuProfiler;
            const auto emitCpu = [&](uint32_t index) {
                std::vector<RenderGraphProfileSection> sections;
                if (index % 2) { sections.push_back({.name = "Conditional insertion", .cpuMilliseconds = 9}); }
                const auto first = static_cast<uint32_t>(sections.size());
                sections.push_back({.name = "Repeated", .cpuMilliseconds = 20.0 + index % 3});
                sections.push_back({.name = "Leaf", .parent = first, .cpuMilliseconds = 2.0 + index % 3});
                const auto second = static_cast<uint32_t>(sections.size());
                sections.push_back({.name = "Repeated", .cpuMilliseconds = 200.0 + index % 5});
                sections.push_back({.name = "Leaf", .parent = second, .cpuMilliseconds = 40.0 + index % 5});
                sections.push_back({.name = "Rolling extrema", .cpuMilliseconds = index == 0 ? 0.0 : index == 1 ? 1000.0 : 10.0 + index % 41});
                const double edge = index % 5 == 0 ? 0.0 : index % 5 == 1 ? nan : index % 5 == 2 ? infinity : index % 5 == 3 ? -infinity : 4.0;
                sections.push_back({.name = "Nonfinite", .cpuMilliseconds = edge});
                sections.push_back({.name = "Valid zero", .cpuMilliseconds = 0});
                if (index % 3 == 0) { sections.push_back({.name = "Missing sometimes", .cpuMilliseconds = 7}); }
                if (index == 0) { sections.push_back({.name = "Vanished", .cpuMilliseconds = 12}); }
                auto frame = cpuProfiler.beginFrame();
                cpuProfiler.addCpuProfile(sections);
            };
            emitCpu(0);
            const auto& initial = cpuProfiler.history().back();
            const size_t firstRepeated = initial.nodes[profilerChild(initial, 0, "Repeated")].scopeId;
            const size_t secondRepeated = initial.nodes[profilerChild(initial, 0, "Repeated", 1)].scopeId;
            const size_t firstLeaf = initial.nodes[profilerChild(initial, profilerChild(initial, 0, "Repeated"), "Leaf")].scopeId;
            const size_t secondLeaf = initial.nodes[profilerChild(initial, profilerChild(initial, 0, "Repeated", 1), "Leaf")].scopeId;
            const size_t rolling = initial.nodes[profilerChild(initial, 0, "Rolling extrema")].scopeId;
            const size_t vanished = initial.nodes[profilerChild(initial, 0, "Vanished")].scopeId;
            const size_t zero = initial.nodes[profilerChild(initial, 0, "Valid zero")].scopeId;
            checkProfile(firstRepeated != secondRepeated && firstLeaf != secondLeaf,
                "Repeated sibling occurrences or their children share a scope identity");
            checkProfilerAggregates(cpuProfiler, "Initial CPU sample");
            for (uint32_t index = 1; index < 120; ++index) {
                emitCpu(index);
                const auto& current = cpuProfiler.history().back();
                const size_t first = profilerChild(current, 0, "Repeated");
                const size_t second = profilerChild(current, 0, "Repeated", 1);
                checkProfile(current.nodes[first].scopeId == firstRepeated && current.nodes[second].scopeId == secondRepeated &&
                    current.nodes[profilerChild(current, first, "Leaf")].scopeId == firstLeaf &&
                    current.nodes[profilerChild(current, second, "Leaf")].scopeId == secondLeaf,
                    "Conditional sibling insertion changed occurrence/subtree identities");
                if (index < 5 || index >= 98) { checkProfilerAggregates(cpuProfiler, "CPU frame " + std::to_string(index)); }
                if (index == 99) {
                    const auto extrema = cpuProfiler.historyStatistics(rolling).cpu;
                    checkProfile(extrema.count == 100 && extrema.minimum == 0 && extrema.maximum == 1000,
                        "Full CPU window lost seeded extrema");
                }
                if (index == 100) {
                    const auto extrema = cpuProfiler.historyStatistics(rolling).cpu;
                    checkProfile(extrema.count == 100 && extrema.minimum >= 10 && extrema.maximum == 1000 &&
                        cpuProfiler.historyStatistics(vanished).cpu.count == 0,
                        "Evicting first sample retained minimum or a vanished scope sample");
                }
                if (index == 101) {
                    const auto extrema = cpuProfiler.historyStatistics(rolling).cpu;
                    checkProfile(extrema.minimum >= 10 && extrema.maximum <= 50,
                        "Evicting previous maximum retained stale CPU extrema");
                }
            }
            checkProfile(cpuProfiler.history().size() == 100 && cpuProfiler.historyStatistics(zero).cpu.count == 100 &&
                cpuProfiler.historyStatistics(zero).cpu.average == 0 && cpuProfiler.historyStatistics(firstRepeated).cpu.maximum < 30 &&
                cpuProfiler.historyStatistics(secondRepeated).cpu.minimum >= 200,
                "Missing/zero samples or repeated siblings were combined incorrectly");
            const auto lastCpu = cpuProfiler.history().back();
            cpuProfiler.clearHistory();
            const auto clearedCpu = cpuProfiler.presentationFrame();
            checkProfile(cpuProfiler.history().empty() && clearedCpu.nodes.size() == lastCpu.nodes.size(),
                "Clear did not rebuild presentation from only the latest CPU frame");
            for (const auto& node : clearedCpu.nodes) {
                const auto statistics = cpuProfiler.historyStatistics(node.scopeId);
                checkProfile(statistics.cpu.count == 0 && statistics.gpu.count == 0,
                    "Clear presentation repopulated history statistics with latest values");
                checkProfile(node.name != "Vanished", "Clear retained an expired presentation scope");
            }
            checkProfilerAggregates(cpuProfiler, "Cleared CPU history");
            emitCpu(120);
            checkProfile(cpuProfiler.history().size() == 1, "CPU samples did not restart after clear");
            checkProfilerAggregates(cpuProfiler, "Restarted CPU history");

            EditorProfiler gpuProfiler;
            const auto graphStats = [](uint64_t executionId, uint64_t generation, bool available, double value) {
                RenderGraphExecutionStats stats{.executionId = executionId, .graphGeneration = generation,
                    .cpuMilliseconds = 5, .gpuMilliseconds = value, .gpuTimingAvailable = available};
                stats.nodes.push_back({.id = 7, .name = "GPU pass", .type = "Test", .cpuMilliseconds = 2,
                    .gpuMilliseconds = value, .gpuTimingAvailable = available});
                stats.nodes[0].sections = {
                    {.name = "Repeated", .cpuMilliseconds = .5, .gpuMilliseconds = value, .gpuTimingAvailable = available},
                    {.name = "Leaf", .parent = 0, .cpuMilliseconds = .1, .gpuMilliseconds = value * .1, .gpuTimingAvailable = available},
                    {.name = "Repeated", .cpuMilliseconds = 5, .gpuMilliseconds = value * 10, .gpuTimingAvailable = available},
                    {.name = "Leaf", .parent = 2, .cpuMilliseconds = 1, .gpuMilliseconds = value * 2, .gpuTimingAvailable = available}};
                return stats;
            };
            const auto emitGpu = [&](const RenderGraphExecutionStats& stats) {
                auto frame = gpuProfiler.beginFrame();
                gpuProfiler.addRenderGraphStats(stats);
            };
            emitGpu(graphStats(1, 1, false, 999));
            emitGpu(graphStats(2, 1, false, 999));
            emitGpu(graphStats(3, 1, true, 0));
            const auto& gpuInitial = gpuProfiler.history().back();
            const size_t envelopeIndex = profilerChild(gpuInitial, 0, "RenderGraph GPU envelope");
            const size_t passIndex = profilerChild(gpuInitial, envelopeIndex, "GPU pass (Test)");
            const size_t pass = gpuInitial.nodes[passIndex].scopeId;
            const size_t gpuFirst = gpuInitial.nodes[profilerChild(gpuInitial, passIndex, "Repeated")].scopeId;
            const size_t gpuSecond = gpuInitial.nodes[profilerChild(gpuInitial, passIndex, "Repeated", 1)].scopeId;
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 1 && gpuProfiler.historyStatistics(pass).gpu.average == 0,
                "Unavailable GPU value was counted or available zero was dropped");
            checkProfilerAggregates(gpuProfiler, "Initial GPU samples");
            auto completed = graphStats(1, 1, true, 10);
            gpuProfiler.updateRenderGraphGpuStats(completed);
            checkProfilerAggregates(gpuProfiler, "Delayed GPU backfill");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 2 && gpuProfiler.historyStatistics(pass).gpu.average == 5 &&
                !gpuProfiler.history()[1].nodes[passIndex].gpuTimingAvailable && gpuProfiler.history()[2].nodes[passIndex].gpuMilliseconds == 0,
                "Backfill changed the wrong execution or did not add a matching sample");
            gpuProfiler.updateRenderGraphGpuStats(completed);
            checkProfilerAggregates(gpuProfiler, "Repeated GPU backfill");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 2, "Repeated GPU completion duplicated a sample");
            completed = graphStats(1, 1, true, 2);
            gpuProfiler.updateRenderGraphGpuStats(completed);
            checkProfilerAggregates(gpuProfiler, "Corrected GPU backfill");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.average == 1 && gpuProfiler.historyStatistics(pass).gpu.maximum == 2 &&
                gpuProfiler.historyStatistics(gpuFirst).gpu.maximum == 2 && gpuProfiler.historyStatistics(gpuSecond).gpu.maximum == 20,
                "GPU correction retained stale extrema or conflated repeated siblings");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(2, 1, true, 14));
            checkProfilerAggregates(gpuProfiler, "Second delayed GPU result");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 1, false, 999));
            checkProfilerAggregates(gpuProfiler, "Invalidated GPU result");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 2 && gpuProfiler.historyStatistics(pass).gpu.average == 7,
                "Invalidating GPU availability retained the previous sample");
            completed = graphStats(2, 1, true, nan);
            completed.gpuMilliseconds = infinity;
            completed.nodes[0].sections[2].gpuMilliseconds = -infinity;
            gpuProfiler.updateRenderGraphGpuStats(completed);
            checkProfilerAggregates(gpuProfiler, "Nonfinite GPU correction");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 1 && gpuProfiler.historyStatistics(pass).gpu.average == 0,
                "Nonfinite GPU correction was counted");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(2, 1, true, 6));
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 1, true, 0));
            checkProfilerAggregates(gpuProfiler, "Restored GPU samples and valid zero");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 3 && gpuProfiler.historyStatistics(pass).cpu.count == 3 &&
                gpuProfiler.historyStatistics(pass).cpu.average == 2, "GPU correction changed CPU statistics or dropped a valid zero");
            for (uint64_t executionId = 4; executionId <= 105; ++executionId) {
                emitGpu(graphStats(executionId, 1, true, 15.0 + executionId % 7));
                if (executionId >= 103) { checkProfilerAggregates(gpuProfiler, "GPU rollover " + std::to_string(executionId)); }
            }
            const auto rolled = gpuProfiler.historyStatistics(pass).gpu;
            checkProfile(rolled.count == 100 && rolled.minimum >= 15 && rolled.maximum <= 21,
                "GPU rollover retained evicted zero/minimum or correction extrema");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 1, true, 9999));
            checkProfilerAggregates(gpuProfiler, "Completion for evicted execution");
            checkProfile(gpuProfiler.historyStatistics(pass).gpu.count == 100 && gpuProfiler.historyStatistics(pass).gpu.maximum <= 21,
                "Completion outside history reinserted an evicted GPU sample");
            emitGpu(graphStats(1, 2, false, 999));
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 1, true, 9999));
            checkProfilerAggregates(gpuProfiler, "Old generation with reused execution ID");
            const auto& newGeneration = gpuProfiler.history().back();
            const size_t newPassIndex = profilerChild(newGeneration, profilerChild(newGeneration, 0, "RenderGraph GPU envelope"), "GPU pass (Test)");
            const size_t newPass = newGeneration.nodes[newPassIndex].scopeId;
            checkProfile(gpuProfiler.history().size() == 1 && gpuProfiler.historyStatistics(newPass).gpu.count == 0,
                "Old generation contaminated new graph statistics");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 2, true, 11));
            checkProfilerAggregates(gpuProfiler, "Current generation completion");
            checkProfile(gpuProfiler.historyStatistics(newPass).gpu.count == 1 && gpuProfiler.historyStatistics(newPass).gpu.average == 11,
                "Current generation completion was not recorded");
            const auto lastGpu = gpuProfiler.history().back();
            gpuProfiler.clearHistory();
            const auto clearedGpu = gpuProfiler.presentationFrame();
            checkProfile(clearedGpu.nodes.size() == lastGpu.nodes.size(), "Clear lost latest GPU presentation topology");
            gpuProfiler.updateRenderGraphGpuStats(graphStats(1, 2, true, 19));
            checkProfilerAggregates(gpuProfiler, "GPU completion after clear");
            checkProfile(gpuProfiler.history().empty(), "Completion after clear created a history frame");
            for (const auto& node : gpuProfiler.presentationFrame().nodes) {
                const auto statistics = gpuProfiler.historyStatistics(node.scopeId);
                checkProfile(statistics.cpu.count == 0 && statistics.gpu.count == 0,
                    "Latest GPU presentation contaminated cleared history statistics");
            }
            emitGpu(graphStats(2, 2, true, 4));
            checkProfilerAggregates(gpuProfiler, "GPU restart after clear");
            checkProfile(gpuProfiler.history().size() == 1, "GPU history did not restart after clear");

            EditorProfiler reusedExecution;
            for (int index = 0; index < 2; ++index) {
                auto stats = graphStats(42, 1, false, 999);
                stats.nodes[0].cpuMilliseconds = 3 + index;
                auto frame = reusedExecution.beginFrame();
                reusedExecution.addRenderGraphStats(stats);
            }
            const auto& reusedFrame = reusedExecution.history().back();
            const size_t reusedPass = reusedFrame.nodes[profilerChild(reusedFrame,
                profilerChild(reusedFrame, 0, "RenderGraph GPU envelope"), "GPU pass (Test)")].scopeId;
            reusedExecution.updateRenderGraphGpuStats(graphStats(42, 1, true, 8));
            checkProfilerAggregates(reusedExecution, "GPU completion shared by multiple history frames");
            checkProfile(reusedExecution.historyStatistics(reusedPass).gpu.count == 2 &&
                reusedExecution.historyStatistics(reusedPass).gpu.average == 8 &&
                reusedExecution.historyStatistics(reusedPass).cpu.average == 3.5,
                "Shared execution completion did not update every history contribution");
            reusedExecution.updateRenderGraphGpuStats(graphStats(42, 1, true, 2));
            checkProfilerAggregates(reusedExecution, "Correction shared by multiple history frames");
            checkProfile(reusedExecution.historyStatistics(reusedPass).gpu.count == 2 &&
                reusedExecution.historyStatistics(reusedPass).gpu.maximum == 2,
                "Shared execution correction duplicated contributions or retained old extrema");
            reusedExecution.updateRenderGraphGpuStats(graphStats(42, 1, false, 999));
            checkProfilerAggregates(reusedExecution, "Invalidation shared by multiple history frames");
            checkProfile(reusedExecution.historyStatistics(reusedPass).gpu.count == 0,
                "Shared execution invalidation did not remove every history contribution");

            EditorProfiler fullCatalog;
            std::vector<RenderGraphProfileSection> catalogSections;
            for (size_t index = 0; index < 8191; ++index) {
                catalogSections.push_back({.name = "Catalog " + std::to_string(index), .cpuMilliseconds = 5});
            }
            { auto frame = fullCatalog.beginFrame(); fullCatalog.addCpuProfile(catalogSections); }
            const auto fullView = fullCatalog.presentationFrame();
            const size_t known = fullView.nodes[profilerChild(fullView, 0, "Catalog 0")].scopeId;
            checkProfile(fullView.nodes.size() == 8192 && !fullView.profilingOverflow,
                "Scope catalog did not accept its exact capacity");
            for (size_t index = 0; index < 4; ++index) {
                std::vector<RenderGraphProfileSection> overflowSections{{.name = "Catalog 0", .cpuMilliseconds = 7}};
                for (size_t item = 0; item < 16; ++item) {
                    overflowSections.push_back({.name = "Overflow " + std::to_string(index * 16 + item), .cpuMilliseconds = 99});
                }
                { auto frame = fullCatalog.beginFrame(); fullCatalog.addCpuProfile(overflowSections); }
                const auto view = fullCatalog.presentationFrame();
                checkProfile(view.nodes.size() == 8192 && view.profilingOverflow &&
                    view.nodes[profilerChild(view, 0, "Catalog 0")].scopeId == known,
                    "Overflow grew the scope catalog, lost a known identity or omitted its warning");
                const auto& raw = fullCatalog.history().back();
                for (size_t item = 2; item < raw.nodes.size(); ++item) {
                    checkProfile(raw.nodes[item].scopeId == SIZE_MAX,
                        "A new name acquired a scope identity after catalog capacity was exhausted");
                }
                const auto actual = fullCatalog.historyStatistics(known).cpu;
                const auto expected = bruteProfilerAggregate(fullCatalog, known, false);
                checkProfile(actual.count == index + 2 && actual.count == expected.count &&
                    actual.average == expected.average && actual.minimum == 5 && actual.maximum == 7,
                    "Catalog overflow stopped updating a known scope or counted rejected names");
            }
            return RHITestResult::pass("Raw-history CPU/GPU aggregates, 100-sample extrema eviction, occurrence identities, missing/nonfinite/zero samples, shared-execution GPU corrections, resets and bounded scope catalog");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerIncrementalStatisticsTest);

class EditorProfilerCaptureTest final : public RHITest {
public:
    EditorProfilerCaptureTest() { type = RHITestType::Command; name = "editor_profiler_capture_attribution"; }
    RHITestResult run(RHITestContext&) override
    {
        EditorProfiler profiler;
        profiler.beginCapture();
        RenderGraphExecutionStats stats{.graphGeneration=1};
        stats.nodes.push_back({.id=7, .name="Pass", .cpuMilliseconds=1});
        stats.streaming.push_back({.passName="Pass", .assetPath="capture", .generation=1});
        for (uint64_t i=0; i<140; ++i) {
            stats.executionId=i; stats.streaming[0].frameIndex=i;
            auto frame=profiler.beginFrame(); profiler.addRenderGraphStats(stats);
        }
        profiler.endCapture();
        checkProfile(profiler.history().size()==100 && profiler.capturedFrames().size()==140,
            "Capture was truncated with UI history");
        checkProfile(profiler.capturedFrames()[0].streaming[0].frameIndex==0,
            "Capture lost original streaming frame");
        auto completed=stats; completed.executionId=0; completed.gpuTimingAvailable=true;
        completed.nodes[0].gpuTimingAvailable=true; completed.nodes[0].gpuMilliseconds=0;
        // Resolve old capture after a graph reload reuses the same execution ID.
        stats.graphGeneration=2; stats.executionId=0;
        { auto frame=profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
        profiler.updateRenderGraphGpuStats(completed);
        checkProfile(profiler.capturedFrames()[0].nodes.back().gpuTimingAvailable &&
            profiler.capturedFrames()[0].nodes.back().gpuMilliseconds==0,
            "Completed capture did not accept a delayed valid zero GPU result");
        checkProfile(!profiler.capturedFrames().back().nodes.back().gpuTimingAvailable &&
            !profiler.history().back().nodes.back().gpuTimingAvailable,
            "GPU result crossed frame/generation boundaries");
        profiler.beginCapture();
        { auto frame=profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
        profiler.endCapture();
        profiler.updateRenderGraphGpuStats(completed);
        checkProfile(profiler.capturedFrames().size()==1 && !profiler.capturedFrames()[0].nodes.back().gpuTimingAvailable,
            "Restarted capture retained stale GPU mappings");
        return RHITestResult::pass("Unbounded capture retains frame/stream identity beyond UI history and accepts only matching delayed GPU results");
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerCaptureTest);

class EditorProfilerIntermittentScopesTest final : public RHITest {
public:
    EditorProfilerIntermittentScopesTest() { type = RHITestType::Command; name = "editor_profiler_intermittent_scopes"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            EditorProfiler profiler;
            profiler.beginCapture();
            auto emit = [&](bool optional) {
                auto frame = profiler.beginFrame();
                auto parent = profiler.scope("Raster");
                if (optional) { auto scope = profiler.scope("Optional HZB"); }
                { auto stable = profiler.scope("Always"); auto child = profiler.scope("Child"); }
            };
            const auto find = [&](const EditorProfiler::Frame& frame, const char* name) {
                for (size_t i = 0; i < frame.nodes.size(); ++i) { if (frame.nodes[i].name == name) { return i; } }
                return SIZE_MAX;
            };
            emit(false);
            const auto first = profiler.presentationFrame();
            const auto stable = find(first, "Always"), child = find(first, "Child");
            emit(true);
            const auto withOptional = profiler.presentationFrame();
            const auto optional = find(withOptional, "Optional HZB");
            checkProfile(optional != SIZE_MAX && find(withOptional, "Always") == stable && find(withOptional, "Child") == child,
                "New conditional scope changed existing UI node identities");
            for (int i = 0; i < 20; ++i) {
                emit(i % 2 == 0);
                const auto view = profiler.presentationFrame();
                checkProfile(view.nodes.size() == withOptional.nodes.size() && find(view, "Always") == stable &&
                    view.nodes[child].parent == stable && std::isfinite(view.nodes[optional].cpuMilliseconds) == (i % 2 == 0),
                    "Intermittent scope changed topology or retained a stale last duration");
            }
            checkProfile(find(profiler.displayFrame(), "Optional HZB") == SIZE_MAX &&
                find(profiler.capturedFrames().back(), "Optional HZB") == SIZE_MAX,
                "Presentation placeholders leaked into raw history/capture");
            std::filesystem::create_directories(context.outputDirectory);
            std::string log;
            checkProfile(saveProfilerPanel(profiler, "Table", context.outputDirectory / "Profiler-Stable-Scopes.png", log, false), log);
            for (int i = 0; i < 101; ++i) { emit(false); }
            checkProfile(find(profiler.presentationFrame(), "Optional HZB") == optional,
                "History rollover removed a known scope");
            profiler.clearHistory();
            checkProfile(find(profiler.presentationFrame(), "Optional HZB") == SIZE_MAX,
                "Clear history retained old UI scope catalog");
            RenderGraphExecutionStats stats{.executionId = 1, .graphGeneration = 1};
            stats.nodes.push_back({.id = 1, .name = "GPU pass", .cpuMilliseconds = 1});
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
            profiler.presentationFrame();
            stats.graphGeneration = 2; stats.nodes[0].name = "New pass";
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
            checkProfile(find(profiler.presentationFrame(), "GPU pass ()") == SIZE_MAX,
                "Graph generation retained stale UI topology");
            { auto frame = profiler.beginFrame(); }
            checkProfile(profiler.presentationFrame().nodes.size() == 1, "Scene exit retained old graph rows");
            return RHITestResult::pass("Stable intermittent topology and identities, missing last values, history rollover, raw capture isolation and reset");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerIntermittentScopesTest);

class EditorProfilerSortingTest final : public RHITest {
public:
    EditorProfilerSortingTest() { type = RHITestType::Command; name = "editor_profiler_column_sorting"; }
    RHITestResult run(RHITestContext& testContext) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};
        try {
            auto& io = ImGui::GetIO(); io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(1500, 1000); io.DeltaTime = 1.f / 60;
            unsigned char* pixels = nullptr; int width = 0, height = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height); io.Fonts->SetTexID(ImTextureID(1));
            EditorProfiler profiler;
            RenderGraphExecutionStats stats{.graphGeneration = 1, .gpuTimingAvailable = true};
            const char* names[]{"Alpha", "Bravo", "Charlie", "Missing", "Zero"};
            const QueueType queues[]{QueueType::Graphics, QueueType::Compute, QueueType::Copy, QueueType::Graphics, QueueType::Compute};
            const double gpu[2][5]{{9, 2, 3, 999, 0}, {1, 8, 3, 999, 0}};
            const double cpu[2][5]{{4, 1, 10, 5, 0}, {2, 1, 0, 5, 0}};
            for (uint32_t f = 0; f < 2; ++f) {
                stats.executionId = f; stats.nodes.clear();
                for (uint32_t n = 0; n < 5; ++n) {
                    stats.nodes.push_back({.id = n, .name = names[n], .type = "Test", .cpuMilliseconds = cpu[f][n],
                        .gpuMilliseconds = gpu[f][n], .gpuTimingAvailable = n != 3, .queue = queues[n]});
                }
                stats.nodes[0].sections = {{.name = "Alpha child low", .gpuMilliseconds = 1, .gpuTimingAvailable = true},
                    {.name = "Alpha child high", .gpuMilliseconds = 7, .gpuTimingAvailable = true}};
                auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats);
            }
            const auto draw = [&](bool expand = true) {
                ImGui::NewFrame();
                if (ImGui::FindWindowByName("Profiler")) { ImGui::SetWindowSize("Profiler", io.DisplaySize); }
                ImGui::SetNextWindowPos(ImVec2(0, 0));
                ImGui::LogToBuffer(expand ? 16 : 0);
                bool open = true; profiler.drawWindow(&open, {});
                std::string text = context->LogBuffer.c_str();
                ImGui::LogFinish(); ImGui::Render();
                return text;
            };
            const auto table = [&]() {
                // BeginTabItem adds a scope ID; this isolated context owns one table.
                return context->Tables.GetAliveCount() ? context->Tables.GetByIndex(0) : nullptr;
            };
            const auto click = [&](ImVec2 point) {
                io.AddMousePosEvent(point.x, point.y); draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, true); draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, false); draw();
                io.AddMousePosEvent(-100, -100);
                return draw();
            };
            const auto header = [&](int column) {
                auto* t = table(); checkProfile(t && column < t->ColumnsCount, "missing profiler table column");
                return click(ImVec2(t->Columns[column].MinX + 15, t->OuterRect.Min.y + ImGui::GetTextLineHeight() * .5f));
            };
            const auto expectOrder = [&](const std::string& text, std::initializer_list<const char*> expected) {
                size_t previousPosition = 0;
                for (auto* name : expected) {
                    const auto position = text.find(std::string(name) + " (Test)");
                    checkProfile(position != std::string::npos && position >= previousPosition, "incorrect order at " + std::string(name) + "\n" + text);
                    previousPosition = position;
                }
            };
            draw(); draw();
            expectOrder(draw(), {"Alpha", "Bravo", "Charlie", "Missing", "Zero"});
            auto text = header(1);
            expectOrder(text, {"Alpha", "Bravo", "Charlie", "Zero", "Missing"});
            checkProfile(text.find("Alpha child high") < text.find("Alpha child low") && text.find("Alpha child low") < text.find("Bravo (Test)"),
                "sorting flattened child scopes or failed to sort siblings");
            expectOrder(header(1), {"Zero", "Charlie", "Alpha", "Bravo", "Missing"});
            expectOrder(header(1), {"Alpha", "Bravo", "Charlie", "Missing", "Zero"});
            expectOrder(header(2), {"Charlie", "Missing", "Alpha", "Bravo", "Zero"});
            expectOrder(header(2), {"Zero", "Bravo", "Alpha", "Charlie", "Missing"});
            expectOrder(header(0), {"Alpha", "Bravo", "Charlie", "Missing", "Zero"});
            expectOrder(header(0), {"Zero", "Missing", "Charlie", "Bravo", "Alpha"});
            expectOrder(header(3), {"Bravo", "Zero", "Charlie", "Alpha", "Missing"});
            // Toggle Detailed through the real checkbox and exercise every added column.
            click(ImVec2(17, 59));
            checkProfile(table()->ColumnsCount == 10, "Detailed checkbox did not expose timing columns");
            expectOrder(header(4), {"Bravo", "Charlie", "Alpha", "Zero", "Missing"});
            expectOrder(header(5), {"Charlie", "Bravo", "Alpha", "Zero", "Missing"});
            expectOrder(header(6), {"Alpha", "Bravo", "Charlie", "Zero", "Missing"});
            expectOrder(header(7), {"Missing", "Alpha", "Bravo", "Charlie", "Zero"});
            expectOrder(header(8), {"Missing", "Alpha", "Bravo", "Charlie", "Zero"});
            expectOrder(header(9), {"Charlie", "Missing", "Alpha", "Bravo", "Zero"});
            // A backfilled result changes ordering without clicking the header again.
            header(1);
            auto backfill = stats; backfill.nodes[3].gpuTimingAvailable = true; backfill.nodes[3].gpuMilliseconds = 20;
            profiler.updateRenderGraphGpuStats(backfill);
            expectOrder(draw(), {"Missing", "Alpha", "Bravo", "Charlie", "Zero"});
            // Close Alpha by its stable ImGui ID, then sort while keeping it closed.
            const auto& frame = profiler.displayFrame();
            size_t alpha = 0;
            for (size_t i = 0; i < frame.nodes.size(); ++i) { if (frame.nodes[i].name == "Alpha (Test)") { alpha = i; break; } }
            std::vector<size_t> chain;
            for (size_t i = alpha;; i = frame.nodes[i].parent) { chain.push_back(i); if (i == 0) { break; } }
            ImGuiID id = table()->ID;
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const void* pointer = reinterpret_cast<void*>(*it + 1); id = ImHashData(&pointer, sizeof(pointer), id);
            }
            table()->InnerWindow->StateStorage.SetInt(id, 0);
            checkProfile(draw(false).find("Alpha child low") == std::string::npos, "failed to collapse fixture scope");
            auto* t = table();
            const auto old = context->CurrentTable; context->CurrentTable = t;
            ImGui::TableSetColumnSortDirection(1, ImGuiSortDirection_Ascending, false);
            context->CurrentTable = old;
            text = draw(false);
            checkProfile(table()->InnerWindow->StateStorage.GetInt(id, -1) == 0 && text.find("Alpha child low") == std::string::npos,
                "sorting changed collapsed scope identity");
            const auto stableNodeCount = profiler.presentationFrame().nodes.size();
            for (uint32_t i = 0; i < 12; ++i) {
                stats.executionId = 100 + i;
                stats.nodes[0].sections.clear();
                if (i % 2 == 0) {
                    stats.nodes[0].sections = {{.name = "Alpha child low", .gpuTimingAvailable = true},
                        {.name = "Alpha child high", .gpuTimingAvailable = true}};
                }
                { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
                text = draw(false);
                checkProfile(profiler.presentationFrame().nodes.size() == stableNodeCount &&
                    table()->InnerWindow->StateStorage.GetInt(id, -1) == 0 && text.find("Alpha child low") == std::string::npos,
                    "Conditional child changed the live ImGui collapse state");
            }
            std::filesystem::create_directories(testContext.outputDirectory);
            std::ofstream(testContext.outputDirectory / "ProfilerSortedTable.txt") << text;
            return RHITestResult::pass("Real column clicks: tri-state, all timing/name/queue columns, missing/zero/ties, subtree ordering, GPU backfill and collapsed identity");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerSortingTest);

class EditorProfilerFilterTest final : public RHITest {
public:
    EditorProfilerFilterTest() { type = RHITestType::Command; name = "editor_profiler_filter"; }
    RHITestResult run(RHITestContext& testContext) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};
        try {
            auto& io = ImGui::GetIO(); io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(1300, 900); io.DeltaTime = 1.f / 60;
            unsigned char* pixels = nullptr; int atlasWidth = 0, atlasHeight = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &atlasWidth, &atlasHeight); io.Fonts->SetTexID(ImTextureID(1));
            EditorProfiler profiler;
            RenderGraphExecutionStats stats{.graphGeneration = 1, .gpuTimingAvailable = true};
            stats.nodes = {{.id = 1, .name = "Alpha", .type = "Test", .cpuMilliseconds = 4,
                .gpuMilliseconds = 5, .gpuTimingAvailable = true},
                {.id = 2, .name = "Bravo", .type = "Test", .cpuMilliseconds = 2,
                .gpuMilliseconds = 3, .gpuTimingAvailable = true}};
            stats.nodes[0].sections = {{.name = "Needle stage", .cpuMilliseconds = 1,
                .gpuMilliseconds = 2, .gpuTimingAvailable = true},
                {.name = "Other stage", .cpuMilliseconds = 1, .gpuMilliseconds = 1, .gpuTimingAvailable = true}};
            profiler.beginCapture();
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stats); }
            profiler.endCapture();
            const auto original = profiler.history().front();
            const auto draw = [&](const char* activate = nullptr) {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos(ImVec2(0, 0)); ImGui::SetNextWindowSize(io.DisplaySize);
                if (activate) {
                    auto* window = ImGui::FindWindowByName("Profiler");
                    context->NavWindow = window;
                    context->NavActivateId = window->GetID(activate);
                    context->NavActivateDownId = context->NavActivateId;
                    context->NavActivateFlags = ImGuiActivateFlags_PreferInput;
                }
                ImGui::LogToBuffer(0);
                bool open = true; profiler.drawWindow(&open, {});
                std::string text = context->LogBuffer.c_str();
                ImGui::LogFinish(); ImGui::Render();
                return text;
            };
            const auto clear = [&]() {
                // Commit the active input before navigating to the button, as Tab/Enter does.
                io.AddKeyEvent(ImGuiKey_Enter, true); draw();
                io.AddKeyEvent(ImGuiKey_Enter, false); draw();
                draw("Clear"); return draw();
            };
            const auto filter = [&](const char* value) {
                clear();
                draw("##ProfilerFilter");
                io.AddInputCharactersUTF8(value);
                draw();
                return draw();
            };
            const auto selectTab = [&](const char* name) {
                auto* window = ImGui::FindWindowByName("Profiler");
                auto* bar = context->TabBars.GetByKey(window->GetID("ProfilerTabs"));
                checkProfile(bar != nullptr, "Missing profiler tabs");
                for (auto& tab : bar->Tabs) {
                    if (std::string_view(ImGui::TabBarGetTabName(bar, &tab)) == name) { bar->NextSelectedTabId = tab.ID; }
                }
                draw(); return draw();
            };
            draw(); draw();
            const auto baseline = draw();
            checkProfile(baseline.find("Needle stage") != std::string::npos && baseline.find("Bravo (Test)") != std::string::npos,
                "Unfiltered fixture is incomplete");
            const auto frame = profiler.presentationFrame();
            size_t alpha = 0;
            for (size_t i = 0; i < frame.nodes.size(); ++i) { if (frame.nodes[i].name == "Alpha (Test)") { alpha = i; } }
            auto* table = context->Tables.GetByIndex(0);
            checkProfile(table != nullptr && alpha != 0, "Missing collapse fixture");
            std::vector<size_t> chain;
            for (size_t i = alpha;; i = frame.nodes[i].parent) { chain.push_back(i); if (i == 0) { break; } }
            ImGuiID alphaId = table->ID;
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const void* pointer = reinterpret_cast<void*>(*it + 1); alphaId = ImHashData(&pointer, sizeof(pointer), alphaId);
            }
            table->InnerWindow->StateStorage.SetInt(alphaId, 0);
            checkProfile(draw().find("Needle stage") == std::string::npos, "Fixture scope did not collapse");
            auto text = filter("nEeDlE");
            checkProfile(text.find("Needle stage") != std::string::npos && text.find("Alpha (Test)") != std::string::npos &&
                text.find("Bravo (Test)") == std::string::npos && text.find("Other stage") == std::string::npos,
                "Case-insensitive filtering did not retain only the matching ancestor path\n" + text);
            std::filesystem::create_directories(testContext.outputDirectory);
            std::string imageMessage;
            checkProfile(saveImGuiTestDrawDataPng(*ImGui::GetDrawData(), pixels, atlasWidth, atlasHeight, 1300, 900,
                testContext.outputDirectory / "ProfilerFilteredTable.png", imageMessage), imageMessage);
            text = clear();
            checkProfile(text.find("Bravo (Test)") != std::string::npos && text.find("Needle stage") == std::string::npos &&
                table->InnerWindow->StateStorage.GetInt(alphaId, -1) == 0,
                "Clearing filter lost the original unfiltered collapse state: " + std::to_string(table->InnerWindow->StateStorage.GetInt(alphaId, -1)) + "\n" + text);
            for (const char* tab : {"Table", "BarChart", "LineChart", "PieChart"}) {
                selectTab(tab);
                text = filter("nEeDlE");
                checkProfile(text.find("Needle stage") != std::string::npos && text.find("Bravo (Test)") == std::string::npos &&
                    text.find("Other stage") == std::string::npos, std::string(tab) + " did not filter chart/legend scopes\n" + text);
                text = filter("no-such-scope-9876");
                checkProfile(text.find("No matching scopes") != std::string::npos && text.find("Needle stage") == std::string::npos,
                    std::string(tab) + " did not show an empty result\n" + text);
            }
            checkProfile(profiler.history().size() == 1 && profiler.capturedFrames().size() == 1 &&
                profiler.history().front().nodes.size() == original.nodes.size(), "Filtering modified recorded samples");
            for (size_t i = 0; i < original.nodes.size(); ++i) {
                const auto& node = original.nodes[i];
                checkProfile(profiler.history().front().nodes[i].cpuMilliseconds == node.cpuMilliseconds &&
                    profiler.capturedFrames().front().nodes[i].cpuMilliseconds == node.cpuMilliseconds &&
                    profiler.historyStatistics(node.scopeId).cpu.average == node.cpuMilliseconds,
                    "Filtering modified captured values or history statistics");
            }
            std::ofstream(testContext.outputDirectory / "ProfilerFilteredEmpty.txt") << text;
            return RHITestResult::pass("Real filter text input: case-insensitive paths, collapsed ancestor visibility, clear restoration, all timing charts and unchanged history");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerFilterTest);

class EditorProfilerTooltipViewportTest final : public RHITest {
public:
    EditorProfilerTooltipViewportTest() { type = RHITestType::Command; name = "editor_profiler_tooltip_viewport"; }
    RHITestResult run(RHITestContext&) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup()
            {
                ImGui::SetCurrentContext(context);
                ImGui::DestroyPlatformWindows();
                ImGui::DestroyContext(context);
                ImGui::SetCurrentContext(previous);
            }
        } cleanup{context, previous};
        try {
            auto& io = ImGui::GetIO();
            io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(480, 520); io.DeltaTime = 1.f / 60;
            io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
            io.BackendFlags |= ImGuiBackendFlags_PlatformHasViewports | ImGuiBackendFlags_RendererHasViewports |
                ImGuiBackendFlags_HasMouseHoveredViewport;
            unsigned char* pixels = nullptr; int width = 0, height = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height); io.Fonts->SetTexID(ImTextureID(1));
            // Exercise ImGui's real platform viewport lifecycle without opening OS windows.
            auto& platform = ImGui::GetPlatformIO();
            platform.Platform_CreateWindow = [](ImGuiViewport* viewport) { viewport->PlatformHandle = viewport; };
            platform.Platform_DestroyWindow = [](ImGuiViewport* viewport) { viewport->PlatformHandle = nullptr; };
            platform.Platform_GetWindowPos = [](ImGuiViewport* viewport) { return viewport->Pos; };
            platform.Platform_SetWindowPos = [](ImGuiViewport*, ImVec2) {};
            platform.Platform_GetWindowSize = [](ImGuiViewport* viewport) { return viewport->Size; };
            platform.Platform_SetWindowSize = [](ImGuiViewport*, ImVec2) {};
            platform.Platform_ShowWindow = [](ImGuiViewport*) {};
            platform.Platform_SetWindowTitle = [](ImGuiViewport*, const char*) {};
            platform.Platform_SetWindowFocus = [](ImGuiViewport*) {};
            platform.Platform_GetWindowFocus = [](ImGuiViewport*) { return true; };
            platform.Platform_GetWindowMinimized = [](ImGuiViewport*) { return false; };
            ImGuiPlatformMonitor monitor;
            monitor.MainSize = monitor.WorkSize = ImVec2(1920, 1080);
            platform.Monitors.push_back(monitor);
            auto* mainViewport = ImGui::GetMainViewport();
            mainViewport->PlatformHandle = mainViewport;
            EditorProfiler profiler;
            for (uint32_t i = 0; i < 4; ++i) {
                auto frame = profiler.beginFrame();
                profiler.addIdleSample("A measured scope with a long descriptive label", 2 + i);
            }
            const auto selectTab = [&](const char* name) {
                for (int i = 0; i < context->TabBars.GetMapSize(); ++i) {
                    auto* bar = context->TabBars.TryGetMapData(i);
                    if (bar == nullptr) { continue; }
                    for (auto& tab : bar->Tabs) {
                        if (std::string_view(ImGui::TabBarGetTabName(bar, &tab)) == name) { bar->NextSelectedTabId = tab.ID; }
                    }
                }
            };
            for (bool detached : {false, true}) {
                const ImVec2 origin(detached ? 700.f : 0.f, 0);
                const auto draw = [&] {
                    ImGui::NewFrame();
                    ImGui::SetNextWindowPos(origin);
                    ImGui::SetNextWindowSize(io.DisplaySize);
                    if (!detached) { ImGui::SetNextWindowViewport(mainViewport->ID); }
                    bool open = true; profiler.drawWindow(&open, {});
                    ImGui::Render();
                    ImGui::UpdatePlatformWindows();
                };
                io.AddMousePosEvent(-100, -100);
                selectTab("Table");
                for (int i = 0; i < 4; ++i) { draw(); }
                auto* host = ImGui::FindWindowByName("Profiler")->Viewport;
                checkProfile((host != mainViewport) == detached, "Profiler fixture did not use the expected host viewport");
                const int expectedViewportCount = detached ? 2 : 1;
                checkProfile(platform.Viewports.Size == expectedViewportCount, "Unexpected fixture platform viewport");
                for (const char* tab : {"Table", "LineChart"}) {
                    selectTab(tab); draw(); draw();
                    ImVec2 point(origin.x + 450, origin.y + 430);
                    if (std::string_view(tab) == "Table") {
                        auto* table = context->Tables.GetByIndex(0);
                        checkProfile(table != nullptr, "Missing profiler tooltip table");
                        point = ImVec2(table->OuterRect.Min.x + 30,
                            table->OuterRect.Min.y + ImGui::GetFrameHeight() + ImGui::GetTextLineHeight() * .5f);
                    }
                    io.AddMouseViewportEvent(host->ID);
                    io.AddMousePosEvent(point.x, point.y);
                    bool tooltipSeen = false;
                    for (int i = 0; i < 5; ++i) {
                        draw();
                        for (auto* window : context->Windows) {
                            if (window->Active && (window->Flags & ImGuiWindowFlags_Tooltip)) {
                                tooltipSeen = true;
                                checkProfile(window->Viewport == host, std::string(tab) + " tooltip escaped its profiler host viewport");
                            }
                        }
                        checkProfile(platform.Viewports.Size == expectedViewportCount,
                            std::string(tab) + " hover added a transient platform viewport and would suspend Reflex");
                    }
                    checkProfile(tooltipSeen, std::string(tab) + " fixture did not trigger a tooltip");
                    io.AddMousePosEvent(-100, -100);
                    for (int i = 0; i < 4; ++i) { draw(); }
                }
            }
            return RHITestResult::pass("Table and history tooltips retain main or detached host viewport without transient platform windows");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerTooltipViewportTest);

class EditorProfilerTimelineTest final : public RHITest {
public:
    EditorProfilerTimelineTest() { type = RHITestType::Command; name = "editor_profiler_timeline"; }
    RHITestResult run(RHITestContext&) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};

        try {
            auto& io = ImGui::GetIO();
            io.IniFilename = nullptr;
            constexpr int width = 930, height = 730;
            io.DisplaySize = ImVec2(width, height);
            unsigned char* atlas = nullptr;
            int atlasWidth = 0, atlasHeight = 0;
            io.Fonts->GetTexDataAsRGBA32(&atlas, &atlasWidth, &atlasHeight);
            io.Fonts->SetTexID(ImTextureID(1));

            EditorProfiler profiler;
            bool open = true;
            const auto draw = [&] {
                ImGui::NewFrame();
                ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f));
                ImGui::LogToBuffer();
                profiler.drawWindow(&open, {});
                std::string labels = context->LogBuffer.c_str();
                ImGui::LogFinish();
                ImGui::Render();
                return labels;
            };
            draw();
            auto* window = ImGui::FindWindowByName("Profiler");
            checkProfile(window != nullptr, "Missing Profiler window");
            ImGui::SetWindowSize("Profiler", ImVec2(width - 16.0f, height - 16.0f));
            auto* tabs = context->TabBars.GetByKey(window->GetID("ProfilerTabs"));
            checkProfile(tabs != nullptr, "Missing Profiler tab bar");
            for (auto& tab : tabs->Tabs) {
                if (std::string_view(ImGui::TabBarGetTabName(tabs, &tab)) == "timeline chart") {
                    tabs->NextSelectedTabId = tab.ID;
                    break;
                }
            }
            checkProfile(tabs->NextSelectedTabId != 0, "Missing timeline chart tab");
            checkProfile(draw().find("Press Record to capture CPU frames") != std::string::npos,
                "Timeline recording was not off at startup");
            checkProfile(ImGui::FindWindowByName("timeline") == nullptr, "Timeline opened a standalone window");
            const ImVec2 start(tabs->BarRect.Min.x, tabs->BarRect.Max.y + tabs->ItemSpacingY);
            const auto clickRecordButton = [&] {
                io.AddMousePosEvent(start.x + 8.0f, start.y + 8.0f);
                draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
                draw();
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
                draw();
                return draw();
            };
            {
                auto frame = profiler.beginFrame();
                checkProfile(!profiler.recordingTimelineFrame(), "Timeline captured a frame with Record off");
                const auto labels = clickRecordButton();
                checkProfile(labels.find("Stop Recording") != std::string::npos &&
                    labels.find("Waiting for a completed CPU frame") != std::string::npos,
                    "Record did not activate on an empty timeline");
                checkProfile(!profiler.recordingTimelineFrame(), "Timeline started capture partway through a frame");
            }
            checkProfile(profiler.timelineHistory().empty(), "Timeline retained a partial frame after starting");

            const auto recordFrame = [&](int waitMs) {
                using namespace std::chrono_literals;
                auto frame = profiler.beginFrame();
                checkProfile(profiler.recordingTimelineFrame(), "Timeline did not begin capturing the next full frame");
                const auto pacingBegin = EditorProfiler::Clock::now();
                std::this_thread::sleep_for(2ms);
                const auto pacingEnd = EditorProfiler::Clock::now();
                profiler.addIdleSample("Reflex Frame Pacing",
                    std::chrono::duration<double, std::milli>(pacingEnd - pacingBegin).count(), pacingBegin);
                auto render = profiler.scope("Render Frame");
                {
                    auto idle = profiler.idleScope("Wait Slot Completion");
                    std::this_thread::sleep_for(std::chrono::milliseconds(waitMs));
                }
                {
                    auto editor = profiler.editorScope("Editor panels");
                    std::this_thread::sleep_for(2ms);
                }
                {
                    auto graph = profiler.scope("RenderGraph Preview");
                    RenderGraphExecutionStats stats{.graphGeneration = 1};
                    const auto subsystemBegin = EditorProfiler::Clock::now();
                    std::this_thread::sleep_for(1ms);
                    const auto subsystemEnd = EditorProfiler::Clock::now();
                    const RenderGraphCPUInterval subsystemTime{subsystemBegin, subsystemEnd};
                    stats.subsystems = {
                        {.name = "Subsystems / Begin frame", .cpuMilliseconds = subsystemTime.milliseconds(),
                            .cpuOnly = true, .cpuInterval = subsystemTime},
                        {.name = "render.gpu-scene", .parent = 0, .cpuMilliseconds = subsystemTime.milliseconds(),
                            .cpuOnly = true, .cpuInterval = subsystemTime},
                    };
                    const auto prepareBegin = EditorProfiler::Clock::now();
                    std::this_thread::sleep_for(2ms);
                    const auto prepareEnd = EditorProfiler::Clock::now();
                    const auto visibilityBegin = EditorProfiler::Clock::now();
                    std::this_thread::sleep_for(1ms);
                    const auto visibilityPrepareEnd = EditorProfiler::Clock::now();
                    const RenderGraphCPUInterval setupTime{prepareEnd, visibilityBegin};
                    stats.recordingBoundaries = {
                        {.name = "Set up pass / Visibility", .cpuMilliseconds = setupTime.milliseconds(),
                            .cpuOnly = true, .cpuInterval = setupTime},
                        {.name = "Apply access plan", .parent = 0, .cpuMilliseconds = setupTime.milliseconds(),
                            .cpuOnly = true, .cpuInterval = setupTime},
                    };
                    stats.workerIntervals.resize(2);
                    const auto recordWorker = [](RenderGraphWorkerInterval& interval, const char* name, int duration) {
                        interval.name = name;
                        interval.workerThreadId = std::hash<std::thread::id>{}(std::this_thread::get_id());
                        interval.begin = EditorProfiler::Clock::now();
                        const RHIOperationScope wait(RHIOperation::FenceWait);
                        std::this_thread::sleep_for(std::chrono::milliseconds(duration));
                        interval.end = EditorProfiler::Clock::now();
                    };
                    {
                        std::jthread first(recordWorker, std::ref(stats.workerIntervals[0]), "Prepare visibility resources", 4);
                        std::jthread second(recordWorker, std::ref(stats.workerIntervals[1]), "Record lighting batch", 5);
                        std::this_thread::sleep_for(1ms);
                        const RHIOperationScope submit(RHIOperation::Submit);
                        const RHIOperationScope native(RHIOperation::NativeSubmit);
                        std::this_thread::sleep_for(2ms);
                    }
                    const auto visibilityEnd = EditorProfiler::Clock::now();
                    const RenderGraphCPUInterval visibility{visibilityBegin, visibilityEnd};
                    const RenderGraphCPUInterval visibilityExecute{visibilityPrepareEnd, visibilityEnd};
                    stats.nodes.push_back({.id = 0, .name = "Visibility", .type = "VisibilityBufferPass",
                        .cpuMilliseconds = visibility.milliseconds(), .cpuInterval = visibility,
                        .cpuPrepareInterval = RenderGraphCPUInterval{visibilityBegin, visibilityPrepareEnd},
                        .cpuExecuteInterval = visibilityExecute});
                    stats.nodes[0].sections.push_back({.name = "Cull instances",
                        .cpuMilliseconds = visibilityExecute.milliseconds(), .cpuInterval = visibilityExecute});
                    const auto& worker = stats.workerIntervals[1];
                    const RenderGraphCPUInterval record{worker.begin, worker.end};
                    stats.nodes.push_back({.id = 1, .name = "Lighting", .type = "TestPass",
                        .cpuMilliseconds = record.milliseconds(), .cpuPrepareInterval = RenderGraphCPUInterval{prepareBegin, prepareEnd},
                        .cpuExecuteInterval = record, .cpuWorkerThreadId = worker.workerThreadId});
                    profiler.addRenderGraphStats(stats);
                }
            };
            for (int i = 0; i < 20; ++i) { recordFrame(1 + (i % 5)); }
            const auto& latest = profiler.timelineHistory().back();
            const auto findNode = [&](std::string_view name) -> const EditorProfiler::Node& {
                const auto found = std::ranges::find(latest.nodes, name, &EditorProfiler::Node::name);
                checkProfile(found != latest.nodes.end(), "Missing imported timeline scope " + std::string(name));
                return *found;
            };
            const auto& pacing = findNode("Idle / Reflex Frame Pacing");
            const auto& renderFrame = findNode("Render Frame");
            checkProfile(pacing.cpuOnly && pacing.cpuIdle && pacing.parent == 0 && pacing.beginTime &&
                pacing.beginTime >= latest.nodes.front().beginTime && pacing.beginTime < renderFrame.beginTime &&
                pacing.cpuMilliseconds > 0.0,
                "Timeline lost the measured idle interval before rendering");
            const auto& hook = findNode("render.gpu-scene");
            checkProfile(hook.beginTime && latest.nodes[hook.parent].name == "Subsystems / Begin frame",
                "Subsystem hook lost its actual start time or phase");
            const auto& accessPlan = findNode("Apply access plan");
            checkProfile(accessPlan.beginTime && accessPlan.cpuOnly && !accessPlan.gpuTimingAvailable &&
                latest.nodes[accessPlan.parent].name == "Set up pass / Visibility",
                "Recording boundary lost its CPU-only timing or its parent scope");
            const auto& visibility = findNode("Visibility (VisibilityBufferPass)");
            checkProfile(visibility.beginTime && findNode("Prepare").beginTime && findNode("Execute").beginTime &&
                findNode("Cull instances").beginTime == findNode("Execute").beginTime,
                "Serial pass or its measured child scopes were not positioned");
            const auto& record = findNode("Lighting / Record");
            checkProfile(!findNode("Lighting (TestPass)").beginTime && !findNode("Lighting / Prepare").cpuWorkerThreadId &&
                record.beginTime && record.cpuWorkerThreadId == latest.workerIntervals[1].workerThreadId,
                "Parallel pass preparation and recording did not retain separate thread ownership");
            checkProfile(latest.workerIntervals.size() == 2 &&
                latest.workerIntervals[0].workerThreadId != latest.workerIntervals[1].workerThreadId,
                "Editor history lost the separate render workers");
            checkProfile(latest.rhiIntervals.size() == 2 && std::string_view(latest.rhiIntervals[0].name) == "Native Queue Submit" &&
                std::string_view(latest.rhiIntervals[1].name) == "Queue Submit" &&
                latest.rhiIntervals[1].begin <= latest.rhiIntervals[0].begin && latest.rhiIntervals[0].end <= latest.rhiIntervals[1].end,
                "Editor history lost nested RHI intervals or mixed in RHI calls from worker threads");
            checkProfile(draw().find("Editor frame 20") != std::string::npos, "Live timeline did not show the latest CPU frame");
            if (const char* screenshot = std::getenv("METALLIC_TEST_TIMELINE_PNG")) {
                std::string message;
                const bool saved = saveImGuiTestDrawDataPng(*ImGui::GetDrawData(), atlas, atlasWidth, atlasHeight,
                    width, height, screenshot, message);
                checkProfile(saved, message);
            }

            {
                auto frame = profiler.beginFrame();
                checkProfile(clickRecordButton().find("Editor frame 20") != std::string::npos,
                    "Stop Recording did not retain the latest complete frame");
            }
            checkProfile(profiler.timelineHistory().size() == 20, "Timeline appended a frame after stopping");

            checkProfile(clickRecordButton().find("Stop Recording") != std::string::npos, "Timeline did not restart recording");
            const float firstBarX = start.x + window->WorkRect.GetWidth() / (2.0f * profiler.timelineHistory().size());
            io.AddMousePosEvent(firstBarX, start.y + ImGui::GetFrameHeightWithSpacing() + ImGui::GetTextLineHeight());
            draw();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            const auto pinned = draw();
            checkProfile(pinned.find("Editor frame 1 Wall") != std::string::npos, "Click did not select the first frame");
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            checkProfile(draw().find("Stop Recording") == std::string::npos, "Selecting a history frame left recording active");

            ImGui::SetWindowSize("Profiler", ImVec2(width - 16.0f, 380.0f));
            draw();
            draw();
            const auto timelineChild = std::ranges::find_if(window->DC.ChildWindows, [](const ImGuiWindow* child) {
                return std::string_view(child->Name).find("CPU scopes") != std::string_view::npos;
            });
            checkProfile(timelineChild != window->DC.ChildWindows.end(), "Missing timeline canvas child");
            auto* canvas = *timelineChild;
            checkProfile(canvas->ScrollbarY && canvas->ScrollMax.y > 0.0f, "Timeline fixture needs a vertical scrollbar");
            const ImVec2 dragStart = canvas->InnerClipRect.GetCenter();
            const auto rulerLabelPositions = [&] {
                std::vector<float> positions;
                constexpr ImU32 kRulerLabelColor = IM_COL32(191, 205, 219, 255);
                for (const auto& vertex : canvas->DrawList->VtxBuffer) {
                    if (vertex.col == kRulerLabelColor) { positions.push_back(vertex.pos.x); }
                }
                return positions;
            };
            const auto unzoomedRuler = rulerLabelPositions();
            io.AddMousePosEvent(dragStart.x, dragStart.y);
            draw();
            io.AddMouseWheelEvent(0.0f, 2.0f);
            draw();
            const auto rulerBefore = rulerLabelPositions();
            checkProfile(!rulerBefore.empty() && rulerBefore != unzoomedRuler && canvas->Scroll.y == 0.0f,
                "Wheel over the canvas did not zoom without scrolling the tracks");

            const ImVec2 scrollbar = ImGui::GetWindowScrollbarRect(canvas, ImGuiAxis_Y).GetCenter();
            io.AddMousePosEvent(scrollbar.x, scrollbar.y);
            draw();
            io.AddMouseWheelEvent(0.0f, -1.0f);
            draw();
            draw();
            checkProfile(canvas->Scroll.y > 0.0f, "Wheel over the scrollbar did not scroll down");
            checkProfile(rulerLabelPositions() == rulerBefore, "Wheel over the scrollbar zoomed the timeline");
            io.AddMouseWheelEvent(0.0f, 1.0f);
            draw();
            draw();
            checkProfile(canvas->Scroll.y == 0.0f && rulerLabelPositions() == rulerBefore,
                "Wheel over the scrollbar did not scroll back up without zooming");

            io.AddMousePosEvent(dragStart.x, dragStart.y);
            draw();
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
            draw();
            checkProfile(context->ActiveId == canvas->GetID("Timeline canvas"), "Middle press did not capture the canvas");
            io.AddMousePosEvent(dragStart.x + 64.0f, dragStart.y);
            draw();
            checkProfile(rulerBefore != rulerLabelPositions(), "Middle drag did not pan the time ruler");
            io.AddMousePosEvent(dragStart.x + 64.0f, canvas->InnerClipRect.Min.y - 20.0f);
            draw();
            draw();
            checkProfile(canvas->Scroll.y > 0.0f, "Middle drag did not scroll the tracks outside the canvas");
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
            draw();
            checkProfile(context->ActiveId == 0, "Middle release left the timeline captured");

            RenderGraphExecutionStats stale{.graphGeneration = 2};
            stale.nodes.push_back({.id = 0, .name = "Color", .type = "TestPass"});
            stale.workerIntervals = latest.workerIntervals;
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stale); }
            for (int i = 0; i < 104; ++i) { auto frame = profiler.beginFrame(); }
            checkProfile(profiler.history().front().index > 20 && profiler.timelineHistory().size() == 20 &&
                profiler.timelineHistory().front().index == 1 && profiler.timelineHistory().back().index == 20 &&
                draw().find("Editor frame 1 Wall") != std::string::npos,
                "Stopped timeline changed when the render graph reset and timing history advanced");

            checkProfile(clickRecordButton().find("Stop Recording") != std::string::npos, "Timeline did not restart recording");
            const auto resumedIndex = profiler.nextFrameIndex();
            { auto frame = profiler.beginFrame(); profiler.addRenderGraphStats(stale); }
            checkProfile(profiler.timelineHistory().size() == 21 && profiler.timelineHistory().back().index == resumedIndex &&
                profiler.timelineHistory().back().workerIntervals.empty() &&
                draw().find("Editor frame " + std::to_string(resumedIndex)) != std::string::npos,
                "Timeline did not append a fresh frame and follow it after restarting");
            for (int i = 0; i < 104; ++i) { auto frame = profiler.beginFrame(); }
            checkProfile(profiler.timelineHistory().size() == 100 &&
                profiler.timelineHistory().front().index == resumedIndex + 5, "Timeline history is not bounded");
            profiler.clearHistory();
            checkProfile(profiler.timelineHistory().empty(), "Clear history retained timeline frames");
            return RHITestResult::pass("Profiler timeline recording, frozen history, restart, and wheel and drag navigation");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerTimelineTest);

// Render real ImGui draw data offscreen for UI QA, without creating an OS window
// or taking over the user's desktop. Only the font atlas is used by this panel.
bool saveProfilerPanel(EditorProfiler& profiler, const char* tab, const std::filesystem::path& path, std::string& message, bool sortGpu = false)
{
    auto* previous = ImGui::GetCurrentContext();
    auto* context = ImGui::CreateContext();
    struct Cleanup {
        ImGuiContext* context;
        ImGuiContext* previous;
        ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
    } cleanup{context, previous};
    auto& io = ImGui::GetIO(); io.IniFilename = nullptr; io.LogFilename = nullptr;
    constexpr int width = 1180, height = 1120;
    io.DisplaySize = ImVec2(width, height); io.DeltaTime = 1.0f / 60;
    io.Fonts->AddFontDefault();
    unsigned char* atlas = nullptr; int tw = 0, th = 0;
    io.Fonts->GetTexDataAsRGBA32(&atlas, &tw, &th); io.Fonts->SetTexID(ImTextureID(1));
    for (int f = 0; f < 4; ++f) {
        ImGui::NewFrame();
        if (sortGpu && context->Tables.GetAliveCount()) {
            auto* table = context->Tables.GetByIndex(0);
            const auto previousTable = context->CurrentTable;
            context->CurrentTable = table;
            ImGui::TableSetColumnSortDirection(1, ImGuiSortDirection_Descending, false);
            context->CurrentTable = previousTable;
        }
        if (auto* window = ImGui::FindWindowByName("Profiler")) {
            ImGui::SetWindowSize("Profiler", ImVec2(width, height), ImGuiCond_Always);
            if (auto* bar = context->TabBars.GetByKey(window->GetID("ProfilerTabs"))) {
                for (auto& item : bar->Tabs) {
                    if (std::string_view(ImGui::TabBarGetTabName(bar, &item)) == tab) { bar->NextSelectedTabId = item.ID; }
                }
            }
        }
        ImGui::SetNextWindowPos(ImVec2(0, 0)); ImGui::SetNextWindowSize(ImVec2(width, height));
        bool open = true;
        const bool expandTable = std::string_view(tab) == "Table";
        if (expandTable) { ImGui::LogToBuffer(16); }
        profiler.drawWindow(&open, {});
        if (expandTable) { ImGui::LogFinish(); }
        ImGui::Render();
    }
    const auto* data = ImGui::GetDrawData();
    return saveImGuiTestDrawDataPng(*data, atlas, tw, th, width, height, path, message);
}

class MiniZorahProfilerTest final : public RHITest {
public:
    MiniZorahProfilerTest() { type = RHITestType::Rendering; name = "minizorah_profiler_streaming"; }
    RHITestResult run(RHITestContext& context) override
    {
        if (!std::getenv("METALLIC_TEST_MINIZORAH")) { return RHITestResult::skip("Set METALLIC_TEST_MINIZORAH=1 for full scene profiler validation"); }
        std::filesystem::create_directories(context.outputDirectory);
        const bool stress = std::getenv("METALLIC_TEST_CLAS_ROAM_STRESS") != nullptr;
        const uint32_t frameCount = stress ? 2400u : 360u;
        Json report{{"stress", stress}, {"resolution", {1920, 1080}}, {"lodPixelError", 1.5}, {"frames", Json::array()}};
        const auto save = [&]() { std::ofstream(context.outputDirectory / "MiniZorahProfiler.json") << report.dump(2); };
        try {
            std::string log; RenderSampleLoadResult sample;
            checkProfile(loadBuiltInRenderSample("gpu-driven-minizorah-vbuffer", sample, log), log);
            auto graph = std::move(sample.graph);
            const bool clasEnabled = std::getenv("METALLIC_TEST_CLAS_OFF") == nullptr;
            graph.findNode("GPUDriven")->properties["enableClas"] = clasEnabled;
            report["clasEnabled"] = clasEnabled;
            graph.findNode("GPUDriven")->properties["maxClasBytes"] = (std::getenv("METALLIC_TEST_CLAS_LEGACY") ? 1536ull : 512ull) << 20;
            graph.findNode("GPUDriven")->properties["compactClas"] = std::getenv("METALLIC_TEST_CLAS_LEGACY") == nullptr;
            graph.findNode("GPUDriven")->properties["coldPageRetentionFrames"] = std::getenv("METALLIC_TEST_CLAS_LEGACY") ? 0 : 120;
            const auto node = graph.findNode("GPUDriven")->id;
            graph.findNode(node)->properties["debugStreamingPages"] = false;
            graph.findNode(node)->properties["asyncLateRaster"] = true;
            if (stress) {
                // Force pending CLAS and geometry cache turnover without
                // exhausting system VRAM or depending on interactive input.
                graph.findNode(node)->properties["maxClasBytes"] = 64ull << 20;
                graph.findNode(node)->properties["maxResidentBytes"] = 128ull << 20;
            }
            RenderView view;
            const Json original = graph.viewProperties().at("camera");
            checkProfile(view.setCameraProperties(original), "invalid camera");
            RenderGraphPreviewRenderer preview;
            checkProfile(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)), "preview initialization failed");
            preview.bindRenderView(&view);
            EditorProfiler profiler;
            bool sawCompute = false, sawResident = false; uint64_t bytes = 0; uint32_t peakRequests = 0;
            for (uint32_t f = 0; f < frameCount; ++f) {
                // Exercise both recording layouts regardless of sample defaults.
                const bool asyncRaster = f >= frameCount / 2;
                graph.setNodeRuntimeProperty(node, "asyncSoftwareRaster", asyncRaster);
                Json camera = original;
                // Finish with a stationary view so asynchronous build/move and
                // cold retirement can converge independently of fresh demand.
                const uint32_t cameraFrame = stress ? f : std::min(f, 179u);
                const float angle = f < 60 ? 0.0f : stress
                    ? std::sin(float(f - 60) * .021f) * 2.7f
                    : std::sin(float(cameraFrame - 60) * .04f) * .16f;
                if (stress) {
                    camera["eye"][0] = original["eye"][0].get<float>() + 12.f * std::sin(float(f) * .007f);
                    camera["eye"][2] = original["eye"][2].get<float>() + 5.f * std::sin(float(f) * .013f);
                }
                const float x = original["center"][0].get<float>() - original["eye"][0].get<float>();
                const float z = original["center"][2].get<float>() - original["eye"][2].get<float>();
                camera["center"][0] = camera["eye"][0].get<float>() + std::cos(angle)*x + std::sin(angle)*z;
                camera["center"][2] = camera["eye"][2].get<float>() - std::sin(angle)*x + std::cos(angle)*z;
                checkProfile(view.setCameraProperties(camera), "invalid roaming camera");
                {
                    auto frame = profiler.beginFrame();
                    auto renderScope = profiler.scope("Render");
                    checkProfile(bool(preview.render(graph, 1920, 1080, "GPUDriven.color", false)), preview.lastLog());
                    profiler.addRenderGraphStats(preview.executionStats());
                }
                std::vector<RenderGraphExecutionStats> completed;
                checkProfile(bool(preview.collectCompletedGpuExecutionStats().transform([&](auto value) { completed = std::move(value); })) && completed.size() == 1, "missing GPU frame sample");
                const auto& stats = completed.front(); profiler.updateRenderGraphGpuStats(stats);
                checkProfile(stats.gpuTimingAvailable && !stats.profilingOverflow, "GPU envelope unavailable or scope overflow");
                checkProfile(stats.streaming.size() == 1, "streaming sample missing without debug observer");
                const auto& stream = stats.streaming.front();
                report["lastObservedStream"] = {{"pages", stream.totalPages}, {"resident", stream.residentPages},
                    {"used", stream.geometryUsedBytes}, {"budget", stream.geometryBudgetBytes}, {"frame", stream.frameIndex}};
                checkProfile(stream.totalPages > 100000 && stream.residentPages <= stream.totalPages &&
                    stream.geometryBudgetBytes > 0 && stream.geometryUsedBytes <= stream.geometryBudgetBytes,
                    "invalid current-scene residency counters");
                sawResident |= stream.residentPages > 0 && stream.geometryUsedBytes > 0;
                checkProfile(stream.clasEnabled == clasEnabled && stream.clasUsedBytes <= stream.clasCapacityBytes &&
                    (clasEnabled ? stream.clasCapacityBytes > 0 : stream.clasUsedBytes == 0),
                    "stream CLAS pool missing or exceeded capacity");
                checkProfile(stream.clasBuiltClusters <= 8192, "CLAS exceeded per-frame build budget");
                if (f > 2) { checkProfile(stream.feedbackFrame != UINT64_MAX, "feedback age unavailable when debug capture is disabled"); }
                bytes += stream.uploadBytes; peakRequests = std::max(peakRequests, stream.requests);
                Json nodes = Json::array();
                bool sawCandidates = false, sawTraversal = false, sawClassify = false, sawHardware = false, sawRaster = false;
                for (const auto& pass : stats.nodes) {
                    checkProfile(pass.gpuTimingAvailable, "missing pass GPU timing: " + pass.name);
                    Json sections = Json::array();
                    for (const auto& section : pass.sections) {
                        if (section.cpuOnly) {
                            checkProfile(!section.gpuTimingAvailable, "CPU-only work acquired a GPU interval: " + section.name);
                        } else {
                            checkProfile(section.gpuTimingAvailable && std::isfinite(section.gpuMilliseconds) && section.gpuMilliseconds >= 0,
                                "missing inner GPU timing: " + section.name);
                        }
                        sawCandidates |= section.name == "Candidates"; sawTraversal |= section.name == "Stream traversal";
                        sawClassify |= section.name == "Soft/hard classification"; sawHardware |= section.name == "Hardware raster";
                        sawRaster |= section.name == "Visibility raster";
                        if (section.name == "Visibility raster" || section.name == "Stream traversal" || section.name == "Stream End") {
                            checkProfile(section.parent == UINT32_MAX, "streaming and raster must be separate top-level scopes");
                        }
                        if (section.name == "Stream early" || section.name == "Stream late") {
                            // Stage instrumentation wraps the helper's scope of
                            // the same name. Both must remain inside raster work.
                            bool insideRaster = false;
                            for (uint32_t ancestor = section.parent, depth = 0;
                                 ancestor < pass.sections.size() && depth < pass.sections.size(); ++depth) {
                                if (pass.sections[ancestor].name == "Visibility raster") { insideRaster = true; break; }
                                ancestor = pass.sections[ancestor].parent;
                            }
                            checkProfile(insideRaster, "raster phases missing their visibility-only ancestor");
                        }
                        sawCompute |= section.name == "Software raster" && section.queue == QueueType::Compute;
                        if (section.name == "Software raster") {
                            checkProfile(section.queue == (asyncRaster ? QueueType::Compute : QueueType::Graphics),
                                "software raster scope attributed to the wrong queue");
                        }
                        sections.push_back({{"name",section.name},{"parent",section.parent},{"cpuOnly",section.cpuOnly},{"queue",section.queue == QueueType::Compute ? "compute" : "graphics"},
                            {"gpuMs",section.gpuMilliseconds},{"cpuMs",section.cpuMilliseconds}});
                    }
                    nodes.push_back({{"name",pass.name},{"gpuMs",pass.gpuMilliseconds},{"cpuMs",pass.cpuMilliseconds},{"sections",sections}});
                }
                checkProfile(sawCandidates && sawTraversal && sawClassify && sawHardware && sawRaster, "missing GPUDriven stage instrumentation");
                report["frames"].push_back({{"frame",f},{"asyncRaster",asyncRaster},{"gpuMs",stats.gpuMilliseconds},{"cpuMs",stats.cpuMilliseconds},{"nodes",nodes},
                    {"streamFrame",stream.frameIndex},{"residentPages",stream.residentPages},{"pendingPages",stream.pendingPages},
                    {"clasBytes", stream.clasUsedBytes}, {"clasEncodedBytes", stream.clasEncodedBytes},
                    {"clasWorstCaseBytes", stream.clasWorstCaseBytes}, {"clasScratchBytes", stream.clasScratchBytes}, {"clasMovedClusters", stream.clasMovedClusters}, {"clasPages", stream.clasResidentPages}, {"clasClusters", stream.clasResidentClusters},
                    {"clasBuiltPages", stream.clasBuiltPages}, {"clasBuiltClusters", stream.clasBuiltClusters},
                    {"clasPendingPages", stream.clasPendingPages}, {"clasRejectedPages", stream.clasRejectedPages},
                    {"clasTotalBuiltPages", stream.clasTotalBuiltPages},
                    {"geometryBytes",stream.geometryUsedBytes},{"budgetBytes",stream.geometryBudgetBytes},{"requests",stream.requests},
                    {"uploads",stream.uploads},{"evictions",stream.evictions},{"uploadBytes",stream.uploadBytes}});
            }
            if (stress) {
                uint64_t evictions = 0, deferred = 0;
                for (const auto& sample : report["frames"]) {
                    evictions += sample["evictions"].get<uint32_t>();
                    deferred += sample["clasRejectedPages"].get<uint32_t>();
                }
                checkProfile(evictions > 100 && deferred > 100, "Roam stress did not exercise eviction and CLAS pressure");
                report["evictionsObserved"] = evictions;
                report["clasDeferralsObserved"] = deferred;
            } else if (clasEnabled) {
                const auto& finalStream = profiler.streamingHistory().front().samples.back();
                checkProfile(finalStream.clasResidentPages > 1000, "MiniZorah CLAS did not stream into residency");
                checkProfile(finalStream.clasPendingPages == 0 && finalStream.clasRejectedPages == 0 &&
                    finalStream.clasResidentPages == finalStream.residentPages, "MiniZorah CLAS backlog did not converge");
            }
            checkProfile(bytes > 0 && peakRequests > 0 && sawCompute && sawResident, "did not observe streaming traffic or async compute timings");
            for (const char* tab : {"Table", "Streaming", "LineChart", "BarChart"}) {
                checkProfile(saveProfilerPanel(profiler, tab, context.outputDirectory / (std::string("Profiler-")+tab+".png"), log), log);
            }
            checkProfile(saveProfilerPanel(profiler, "Table", context.outputDirectory / "Profiler-Table-Sorted.png", log, true), log);
            report["status"] = "passed"; report["asyncComputeTimed"] = sawCompute;
            report["uploadBytesObserved"] = bytes; report["peakRequests"] = peakRequests;
            save();
            return RHITestResult::pass(std::to_string(frameCount) + " MiniZorah frames: nested GPU timings, asynchronous software raster, streaming telemetry and offscreen Profiler UI");
        } catch (const std::exception& error) { report["status"] = "failed"; report["error"] = error.what(); save(); return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MiniZorahProfilerTest);

class EditorProfilerLiveGPUTimingTest final : public RHITest {
public:
    EditorProfilerLiveGPUTimingTest() { type = RHITestType::Rendering; name = "editor_profiler_live_gpu_timing_column"; }
    RHITestResult run(RHITestContext& testContext) override
    {
        auto* previous = ImGui::GetCurrentContext();
        auto* context = ImGui::CreateContext();
        struct Cleanup {
            ImGuiContext* context;
            ImGuiContext* previous;
            ~Cleanup() { ImGui::DestroyContext(context); ImGui::SetCurrentContext(previous); }
        } cleanup{context, previous};
        try {
            auto& io = ImGui::GetIO(); io.IniFilename = nullptr; io.LogFilename = nullptr;
            io.DisplaySize = ImVec2(1500, 1000); io.DeltaTime = 1.f / 60;
            unsigned char* pixels = nullptr; int width = 0, height = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height); io.Fonts->SetTexID(ImTextureID(1));

            RenderGraphPreviewRenderer preview;
            auto initResult = metallic::tests::initializeSharedPreview(preview, testContext.enableValidation, false, false);
            if (!initResult) {
                if (hasError(initResult, Error::Unsupported)) {
                    return RHITestResult::skip("RenderGraphPreviewRenderer is unsupported");
                }
                return RHITestResult::fail("initializeSharedPreview failed");
            }
            if (!preview.device() || !preview.device()->capabilities().timestampQueries) {
                return RHITestResult::skip("Device does not support GPU timestamp queries");
            }

            RenderGraph graph;
            graph.setName("EditorProfilerLiveGPUTiming");
            graph.addNode("TriangleRasterPass", "Triangle");
            graph.addNode("RenderGraphBufferWritePass", "Write");
            graph.markOutput("Triangle.color");
            graph.markOutput("Write.data");

            EditorProfiler profiler;
            {
                auto frame = profiler.beginFrame();
                auto renderScope = profiler.scope("Render");
                checkProfile(bool(preview.render(graph, 64, 64, "Triangle.color", false)), preview.lastLog());
                profiler.addRenderGraphStats(preview.executionStats());
            }
            std::vector<RenderGraphExecutionStats> completed;
            checkProfile(bool(preview.collectCompletedGpuExecutionStats()
                .transform([&](auto value) { completed = std::move(value); })) && completed.size() == 1u,
                "missing completed live GPU execution stats");
            const auto& stats = completed.front();
            checkProfile(stats.gpuTimingAvailable && stats.gpuMilliseconds > 0.0 && !stats.profilingOverflow,
                "live self-submitted GPU envelope unavailable, non-positive, or overflowed");
            profiler.updateRenderGraphGpuStats(stats);

            const auto& display = profiler.displayFrame();
            const size_t renderIndex = profilerChild(display, 0, "Render");
            const size_t envelopeIndex = profilerChild(display, renderIndex, "RenderGraph GPU envelope");
            const size_t triangleIndex = profilerChild(display, envelopeIndex, "Triangle (TriangleRasterPass)");
            const size_t writeIndex = profilerChild(display, envelopeIndex, "Write (RenderGraphBufferWritePass)");
            checkProfile(display.nodes[envelopeIndex].gpuTimingAvailable && display.nodes[envelopeIndex].gpuMilliseconds > 0.0,
                "EditorProfiler displayFrame missing positive GPU envelope timing");
            checkProfile(display.nodes[triangleIndex].gpuTimingAvailable && display.nodes[triangleIndex].gpuMilliseconds > 0.0,
                "EditorProfiler displayFrame missing positive GPU timing for Triangle pass");
            checkProfile(display.nodes[writeIndex].gpuTimingAvailable && display.nodes[writeIndex].gpuMilliseconds > 0.0,
                "EditorProfiler displayFrame missing positive GPU timing for Write pass");

            // Render Profiler panel via headless ImGui and verify non-empty GPU column output.
            const auto draw = [&]() {
                ImGui::NewFrame();
                if (ImGui::FindWindowByName("Profiler")) { ImGui::SetWindowSize("Profiler", io.DisplaySize); }
                ImGui::SetNextWindowPos(ImVec2(0, 0));
                ImGui::LogToBuffer(16);
                bool open = true;
                profiler.drawWindow(&open, {});
                std::string text = context->LogBuffer.c_str();
                ImGui::LogFinish();
                ImGui::Render();
                return text;
            };
            draw();
            const std::string panelText = draw();
            const auto checkRowHasNonZeroGpu = [&](std::string_view label) {
                const size_t pos = panelText.find(label);
                checkProfile(pos != std::string::npos, "Profiler panel missing row: " + std::string(label) + "\n" + panelText);
                const size_t lineEnd = panelText.find('\n', pos);
                const std::string line = panelText.substr(pos, lineEnd == std::string::npos ? std::string::npos : lineEnd - pos);
                // Table columns are formatted as: "<label> | <GPU ms> | <CPU ms> | <Queue> |"
                const size_t firstSep = line.find('|');
                const size_t secondSep = firstSep == std::string::npos ? std::string::npos : line.find('|', firstSep + 1);
                checkProfile(firstSep != std::string::npos && secondSep != std::string::npos,
                    "Profiler row missing GPU column separator: " + line);
                std::string gpuCell = line.substr(firstSep + 1, secondSep - firstSep - 1);
                const auto firstDigit = gpuCell.find_first_of("0123456789.");
                checkProfile(firstDigit != std::string::npos,
                    "Profiler GPU column did not render a numeric timing for " + std::string(label) + ": " + line);
                const double shownMs = std::stod(gpuCell.substr(firstDigit));
                checkProfile(shownMs > 0.0, "Profiler GPU column rendered non-positive value for " + std::string(label) + ": " + line);
            };
            checkRowHasNonZeroGpu("RenderGraph GPU envelope");
            checkRowHasNonZeroGpu("Triangle (TriangleRasterPass)");
            checkRowHasNonZeroGpu("Write (RenderGraphBufferWritePass)");

            return RHITestResult::pass("Live self-submitted GPU timings populated non-zero GPU columns in EditorProfiler");
        } catch (const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(EditorProfilerLiveGPUTimingTest);

} // namespace
} // namespace metallic::tests
