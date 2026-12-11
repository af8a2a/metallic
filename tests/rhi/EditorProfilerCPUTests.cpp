#include <gtest/gtest.h>

#include "Editor/EditorProfiler.h"
#include "ImGuiTestSnapshot.h"
#include "Runtime/Render/GAPI/RHIEvents.h"
#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace metallic::tests {
namespace {

using namespace render;

void checkProfile(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

TEST(RHICPU, editor_profiler_timeline)
{
    struct RHIProfilingGuard {
        const render::RHIOperationObserver* previous =
            render::rhiOperationObserver.load(std::memory_order_acquire);

        RHIProfilingGuard()
        {
            render::profiling::initializeRHIProfiling();
        }

        ~RHIProfilingGuard()
        {
            render::rhiOperationObserver.store(previous, std::memory_order_release);
        }
    } rhiProfilingGuard;

    auto* previous = ImGui::GetCurrentContext();
    auto* context = ImGui::CreateContext();
    struct Cleanup {
        ImGuiContext* context;
        ImGuiContext* previous;
        ~Cleanup()
        {
            ImGui::DestroyContext(context);
            ImGui::SetCurrentContext(previous);
        }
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
        for (int i = 0; i < 20; ++i) {
            recordFrame(1 + (i % 5));
        }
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
                if (vertex.col == kRulerLabelColor) {
                    positions.push_back(vertex.pos.x);
                }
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
        {
            auto frame = profiler.beginFrame();
            profiler.addRenderGraphStats(stale);
        }
        for (int i = 0; i < 104; ++i) {
            auto frame = profiler.beginFrame();
        }
        checkProfile(profiler.history().front().index > 20 && profiler.timelineHistory().size() == 20 &&
            profiler.timelineHistory().front().index == 1 && profiler.timelineHistory().back().index == 20 &&
            draw().find("Editor frame 1 Wall") != std::string::npos,
            "Stopped timeline changed when the render graph reset and timing history advanced");

        checkProfile(clickRecordButton().find("Stop Recording") != std::string::npos, "Timeline did not restart recording");
        const auto resumedIndex = profiler.nextFrameIndex();
        {
            auto frame = profiler.beginFrame();
            profiler.addRenderGraphStats(stale);
        }
        checkProfile(profiler.timelineHistory().size() == 21 && profiler.timelineHistory().back().index == resumedIndex &&
            profiler.timelineHistory().back().workerIntervals.empty() &&
            draw().find("Editor frame " + std::to_string(resumedIndex)) != std::string::npos,
            "Timeline did not append a fresh frame and follow it after restarting");
        for (int i = 0; i < 104; ++i) {
            auto frame = profiler.beginFrame();
        }
        checkProfile(profiler.timelineHistory().size() == 100 &&
            profiler.timelineHistory().front().index == resumedIndex + 5, "Timeline history is not bounded");
        profiler.clearHistory();
        checkProfile(profiler.timelineHistory().empty(), "Clear history retained timeline frames");
    } catch (const std::exception& error) {
        FAIL() << error.what();
    }
}

} // namespace
} // namespace metallic::tests
