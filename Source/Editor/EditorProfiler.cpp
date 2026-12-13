#include "Editor/EditorProfiler.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Editor/NsightCaptureLauncher.h"
#include "Runtime/Render/Profiling/NsightGraphicsCapture.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <iterator>
#include <limits>
#include <numeric>
#include <utility>

namespace metallic {
namespace {

constexpr size_t kProfilerHistorySize = 100;
constexpr size_t kProfilerRHIIntervalLimit = 512;
constexpr size_t kProfilerScopeTreeLimit = 8192;
constexpr uint32_t kIdleColor = 0x9299a3ffu;
constexpr float kPi = 3.14159265358979323846f;

ImU32 imguiColor(uint32_t rgba)
{
    const int r = static_cast<int>((rgba >> 24u) & 0xffu);
    const int g = static_cast<int>((rgba >> 16u) & 0xffu);
    const int b = static_cast<int>((rgba >> 8u) & 0xffu);
    const int a = static_cast<int>(rgba & 0xffu);
    return IM_COL32(r, g, b, a);
}

const EditorProfiler::Node* nodeByPath(const EditorProfiler::Frame& frame, const std::vector<std::string>& path)
{
    if (frame.nodes.empty()) { return nullptr; }
    size_t index = 0;
    for (const auto& part : path) {
        const auto& children = frame.nodes[index].children;
        const auto iter = std::find_if(children.begin(), children.end(), [&](size_t child) { return frame.nodes[child].name == part; });
        if (iter == children.end()) { return nullptr; }
        index = *iter;
    }
    return &frame.nodes[index];
}

bool containsKeyword(std::string_view text, std::string_view keyword)
{
    return std::search(text.begin(), text.end(), keyword.begin(), keyword.end(), [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    }) != text.end();
}

struct ScopeFilter {
    bool active;
    std::vector<std::string> labels;
    std::vector<bool> matches;
    std::vector<bool> visible;

    ScopeFilter(const EditorProfiler::Frame& frame, std::string_view keyword) : active(!keyword.empty())
    {
        if (!active) {
            matches.resize(frame.nodes.size(), true);
            visible.resize(frame.nodes.size(), true);
            return;
        }
        labels.reserve(frame.nodes.size());
        matches.reserve(frame.nodes.size());
        visible.resize(frame.nodes.size());
        for (size_t i = 0; i < frame.nodes.size(); ++i) {
            const auto& node = frame.nodes[i];
            labels.push_back(i ? labels[node.parent] + " / " + node.name : node.name);
            matches.push_back(containsKeyword(labels.back(), keyword));
            if (matches.back()) {
                size_t ancestor = i;
                while (!visible[ancestor]) {
                    visible[ancestor] = true;
                    if (!ancestor) { break; }
                    ancestor = frame.nodes[ancestor].parent;
                }
            }
        }
    }
};

std::optional<size_t> drawTimelineHistory(const std::deque<EditorProfiler::Frame>& history, size_t selected)
{
    const ImVec2 size(std::max(1.0f, ImGui::GetContentRegionAvail().x), 2.5f * ImGui::GetTextLineHeight());
    ImGui::InvisibleButton("Frame history", size);
    const ImVec2 lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    const float stride = size.x / static_cast<float>(history.size());
    const auto& tallest = *std::max_element(history.begin(), history.end(), [](const auto& a, const auto& b) {
        return a.cpuWallMilliseconds < b.cpuWallMilliseconds;
    });
    const double maximum = std::max(tallest.cpuWallMilliseconds, 0.01);

    auto* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(lo, hi, IM_COL32(23, 26, 33, 255));
    for (size_t i = 0; i < history.size(); ++i) {
        const auto& frame = history[i];
        const float x = lo.x + static_cast<float>(i) * stride;
        const float height = std::max(1.0f, static_cast<float>(frame.cpuWallMilliseconds / maximum) * (size.y - 4.0f));
        const bool active = i == selected;
        if (active) {
            draw->AddRectFilled(ImVec2(x, lo.y), ImVec2(x + stride, hi.y), IM_COL32(45, 83, 94, 255));
        }
        draw->AddRectFilled(ImVec2(x, hi.y - height), ImVec2(x + stride - std::min(1.0f, stride * 0.25f), hi.y),
            active ? IM_COL32(114, 221, 208, 255) : IM_COL32(76, 109, 140, 255));
    }

    if (!ImGui::IsItemHovered()) { return std::nullopt; }
    const float offset = ImGui::GetIO().MousePos.x - lo.x;
    const size_t index = std::min(static_cast<size_t>(std::max(0.0f, offset) / stride), history.size() - 1);
    const auto& frame = history[index];
    const bool clicked = ImGui::IsItemClicked();
    ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
    ImGui::SetTooltip("Frame %llu\nWall %.2f ms   CPU %.2f ms",
        static_cast<unsigned long long>(frame.index), frame.cpuWallMilliseconds, frame.nodes.front().cpuMilliseconds);
    if (clicked) { return index; }
    return std::nullopt;
}

enum class TimelineScopeKind { Work, Idle, Editor, RHI, Worker };

struct TimelineSpan {
    const char* name;
    size_t node;
    size_t lane;
    int row;
    double begin;
    double duration;
    TimelineScopeKind kind;
};

struct TimelineLane {
    std::string name;
    int row;
};

double timelineTickStep(double target)
{
    const double magnitude = std::pow(10.0, std::floor(std::log10(target)));
    for (const double scale : {1.0, 2.0, 5.0}) {
        const double step = scale * magnitude;
        if (step >= target) { return step; }
    }
    return 10.0 * magnitude;
}

void appendTimelineLane(std::vector<TimelineLane>& lanes, std::vector<TimelineSpan>& spans, int& rowCount,
    std::string name, std::vector<TimelineSpan>& samples)
{
    std::stable_sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {
        if (a.begin == b.begin) { return a.duration > b.duration; }
        return a.begin < b.begin;
    });
    const size_t lane = lanes.size();
    lanes.push_back({std::move(name), rowCount++});
    std::vector<double> rowEnds;
    // Distinct recorders can time overlapping intervals on the same thread.
    // Keep contained scopes below their active parents and overlapping intervals legible.
    constexpr double kTimestampToleranceMs = 1e-9;
    for (auto& sample : samples) {
        if (sample.duration <= 0.0) { continue; }
        const double end = sample.begin + sample.duration;
        size_t row = 0;
        for (size_t i = 0; i < rowEnds.size(); ++i) {
            if (rowEnds[i] + kTimestampToleranceMs >= end) { row = i + 1; }
        }
        while (row < rowEnds.size() && rowEnds[row] > sample.begin + kTimestampToleranceMs) { ++row; }
        if (row == rowEnds.size()) { rowEnds.push_back(end); }
        else { rowEnds[row] = end; }
        sample.lane = lane;
        sample.row = rowCount + static_cast<int>(row);
        spans.push_back(sample);
    }
    rowCount += static_cast<int>(rowEnds.size());
}

void drawTimelineScopes(const EditorProfiler::Frame& frame, double& startMs, double& rangeMs)
{
    const auto origin = *frame.nodes.front().beginTime;
    const auto milliseconds = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
    std::vector<TimelineLane> lanes;
    std::vector<TimelineSpan> spans;
    std::vector<TimelineSpan> mainSamples;
    std::map<uint64_t, std::vector<TimelineSpan>> workerSamples;
    int rowCount = 0;
    const auto makeSpan = [&](const auto& interval, const char* name, TimelineScopeKind kind) {
        return TimelineSpan{name, SIZE_MAX, 0, 0, milliseconds(interval.begin - origin),
            milliseconds(interval.end - interval.begin), kind};
    };
    for (const auto& interval : frame.workerIntervals) {
        workerSamples[interval.workerThreadId].push_back(makeSpan(interval, interval.name.c_str(), TimelineScopeKind::Worker));
    }
    const auto visit = [&](auto&& self, size_t index, TimelineScopeKind kind) -> void {
        const auto& node = frame.nodes[index];
        if (kind == TimelineScopeKind::Work) {
            if (node.cpuIdle) { kind = TimelineScopeKind::Idle; }
            if (node.cpuEditor) { kind = TimelineScopeKind::Editor; }
        }
        if (node.beginTime) {
            auto& destination = node.cpuWorkerThreadId ? workerSamples[*node.cpuWorkerThreadId] : mainSamples;
            destination.push_back({node.name.c_str(), index, 0, 0, milliseconds(*node.beginTime - origin),
                index == 0 ? frame.cpuWallMilliseconds : node.cpuMilliseconds, kind});
        }
        for (const size_t child : node.children) { self(self, child, kind); }
    };
    visit(visit, 0, TimelineScopeKind::Work);
    appendTimelineLane(lanes, spans, rowCount, "Main Thread", mainSamples);

    if (!frame.rhiIntervals.empty()) {
        std::vector<TimelineSpan> operations;
        operations.reserve(frame.rhiIntervals.size());
        for (const auto& interval : frame.rhiIntervals) {
            operations.push_back(makeSpan(interval, interval.name, TimelineScopeKind::RHI));
        }
        appendTimelineLane(lanes, spans, rowCount, "RHI CPU (Main Thread)", operations);
    }
    for (auto& [threadId, samples] : workerSamples) {
        char name[48];
        std::snprintf(name, sizeof(name), "Render worker %016llx", static_cast<unsigned long long>(threadId));
        appendTimelineLane(lanes, spans, rowCount, name, samples);
    }

    if (!ImGui::BeginChild("CPU scopes", ImVec2(0, 0), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::EndChild();
        return;
    }
    // BeginChild runs the native scrollbar's hit test before the canvas is submitted.
    const bool scrollbarHovered = ImGui::GetCurrentContext()->HoveredId ==
        ImGui::GetWindowScrollbarID(ImGui::GetCurrentWindow(), ImGuiAxis_Y);
    const float rowHeight = ImGui::GetTextLineHeightWithSpacing() + 2.0f;
    const float rulerHeight = rowHeight + 3.0f;
    const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float height = std::max(ImGui::GetContentRegionAvail().y, rulerHeight + rowHeight * rowCount);
    ImGui::InvisibleButton("Timeline canvas", ImVec2(width, height),
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    const auto& io = ImGui::GetIO();
    const bool hovered = ImGui::IsItemHovered();
    const ImGuiID wheelOwner = ImGui::GetItemID();
    float wheel = 0.0f;
    if ((hovered || scrollbarHovered) && ImGui::TestKeyOwner(ImGuiKey_MouseWheelY, wheelOwner)) {
        // Share ownership so a wheel event can cross directly between the canvas and scrollbar.
        ImGui::SetKeyOwner(ImGuiKey_MouseWheelY, wheelOwner);
        wheel = io.MouseWheel;
    }
    const bool active = ImGui::IsItemActive();
    const bool middlePanning = active && ImGui::IsMouseDragging(ImGuiMouseButton_Middle);
    const bool panning = middlePanning || (active && ImGui::IsMouseDragging(ImGuiMouseButton_Left));
    constexpr double kMinimumRangeMs = 0.01;
    const double fullRange = std::max(frame.cpuWallMilliseconds, kMinimumRangeMs);
    double visibleRange = rangeMs > 0.0 ? std::min(rangeMs, fullRange) : fullRange;
    double visibleStart = std::clamp(startMs, 0.0, fullRange - visibleRange);
    if (wheel != 0.0f) {
        if (scrollbarHovered || io.KeyShift) {
            ImGui::SetScrollY(ImGui::GetScrollY() - wheel * rowHeight * 3.0f);
        } else {
            const double cursor = static_cast<double>((io.MousePos.x - lo.x) / width);
            const double zoomedRange = std::clamp(visibleRange * std::pow(1.25, -wheel), kMinimumRangeMs, fullRange);
            startMs = visibleStart + cursor * (visibleRange - zoomedRange);
            rangeMs = zoomedRange < fullRange ? zoomedRange : 0.0;
            visibleRange = zoomedRange;
            startMs = visibleStart = std::clamp(startMs, 0.0, fullRange - visibleRange);
        }
    }
    if (panning) {
        startMs = visibleStart = std::clamp(visibleStart - io.MouseDelta.x * visibleRange / width,
            0.0, fullRange - visibleRange);
        if (middlePanning) {
            ImGui::SetScrollY(ImGui::GetScrollY() - io.MouseDelta.y);
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
        } else if (visibleRange < fullRange) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }
    }

    const auto xAt = [&](double time) { return lo.x + static_cast<float>((time - visibleStart) * width / visibleRange); };
    const float bodyY = lo.y + rulerHeight;
    auto* draw = ImGui::GetWindowDrawList();
    draw->PushClipRect(lo, hi, true);
    draw->AddRectFilled(lo, hi, IM_COL32(23, 26, 33, 255));
    const float rulerY = std::max(lo.y, draw->GetClipRectMin().y);
    const float rulerBottom = rulerY + rulerHeight;
    draw->AddRectFilled(ImVec2(lo.x, rulerY), ImVec2(hi.x, rulerBottom), IM_COL32(35, 42, 53, 255));
    draw->PushClipRect(ImVec2(lo.x, rulerBottom), hi, true);
    for (int row = 1; row < rowCount; row += 2) {
        const float y = bodyY + row * rowHeight;
        draw->AddRectFilled(ImVec2(lo.x, y), ImVec2(hi.x, y + rowHeight), IM_COL32(29, 32, 40, 255));
    }
    draw->PopClipRect();

    const double tickStep = timelineTickStep(visibleRange * ImGui::CalcTextSize("00.000 ms  ").x / width);
    const int precision = std::max(0, static_cast<int>(-std::floor(std::log10(tickStep))));
    const double visibleEnd = visibleStart + visibleRange;
    for (double tick = std::ceil(visibleStart / tickStep) * tickStep; tick <= visibleEnd; tick += tickStep) {
        const float x = xAt(tick);
        draw->AddLine(ImVec2(x, rulerBottom - 4.0f), ImVec2(x, hi.y), IM_COL32(86, 99, 119, 100));
        char label[48];
        std::snprintf(label, sizeof(label), "%.*f ms", precision, tick);
        if (x + 4.0f + ImGui::CalcTextSize(label).x <= hi.x) {
            draw->AddText(ImVec2(x + 4.0f, rulerY + 2.0f), IM_COL32(191, 205, 219, 255), label);
        }
    }
    draw->AddLine(ImVec2(lo.x, rulerBottom), ImVec2(hi.x, rulerBottom), IM_COL32(86, 99, 119, 160));

    const TimelineSpan* hoveredSpan = nullptr;
    const float textInset = (rowHeight - ImGui::GetFontSize()) * 0.5f;
    draw->PushClipRect(ImVec2(lo.x, rulerBottom), hi, true);
    for (const auto& lane : lanes) {
        const float y = bodyY + lane.row * rowHeight;
        draw->AddRectFilled(ImVec2(lo.x, y), ImVec2(hi.x, y + rowHeight - 1.0f), IM_COL32(39, 49, 61, 255));
        draw->AddText(ImVec2(lo.x + 4.0f, y + textInset), IM_COL32(208, 224, 239, 255), lane.name.c_str());
    }
    for (const auto& span : spans) {
        const double end = span.begin + span.duration;
        if (end <= visibleStart || span.begin >= visibleEnd) { continue; }
        const float left = xAt(std::max(span.begin, visibleStart));
        const float right = xAt(std::min(end, visibleEnd));
        const float y = bodyY + span.row * rowHeight + 1.0f;
        const float bottom = y + rowHeight - 2.0f;
        if (right <= left || y >= draw->GetClipRectMax().y || bottom <= draw->GetClipRectMin().y) { continue; }

        ImU32 fill;
        switch (span.kind) {
        case TimelineScopeKind::Work:
            if (span.node == 0) { fill = IM_COL32(51, 77, 101, 255); }
            else {
                ImVec4 tint = ImGui::ColorConvertU32ToFloat4(imguiColor(frame.nodes[span.node].color));
                tint.x *= 0.57f;
                tint.y *= 0.57f;
                tint.z *= 0.57f;
                fill = ImGui::ColorConvertFloat4ToU32(tint);
            }
            break;
        case TimelineScopeKind::Idle: fill = IM_COL32(91, 69, 48, 255); break;
        case TimelineScopeKind::Editor: fill = IM_COL32(78, 67, 113, 255); break;
        case TimelineScopeKind::RHI: fill = IM_COL32(43, 90, 114, 255); break;
        case TimelineScopeKind::Worker: fill = IM_COL32(41, 101, 87, 255); break;
        }
        const bool hit = hovered && !panning && io.MousePos.x >= left && io.MousePos.x < right &&
            io.MousePos.y >= std::max(y, rulerBottom) && io.MousePos.y < bottom;
        draw->AddRectFilled(ImVec2(left, y), ImVec2(right, bottom), fill);
        if (hit) {
            hoveredSpan = &span;
            draw->AddRect(ImVec2(left, y), ImVec2(right, bottom), IM_COL32(237, 247, 255, 235));
        }
        if (right - left > 20.0f) {
            const ImVec4 clip(left + 3.0f, y, right - 3.0f, bottom);
            draw->AddText(nullptr, 0.0f, ImVec2(left + 4.0f, y + textInset - 1.0f),
                IM_COL32(250, 251, 253, 255), span.name, nullptr, 0.0f, &clip);
        }
    }
    draw->PopClipRect();
    draw->PopClipRect();

    if (hoveredSpan) {
        std::string path = hoveredSpan->name;
        for (size_t index = hoveredSpan->node; index != 0 && index != SIZE_MAX;) {
            index = frame.nodes[index].parent;
            path = frame.nodes[index].name + " / " + path;
        }
        ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
        if (ImGui::BeginTooltip()) {
            ImGui::TextDisabled("%s", lanes[hoveredSpan->lane].name.c_str());
            ImGui::TextUnformatted(path.c_str());
            ImGui::Text("Start %.3f ms   Duration %.3f ms", hoveredSpan->begin, hoveredSpan->duration);
            if (hoveredSpan->kind == TimelineScopeKind::Idle) { ImGui::TextDisabled("Wait"); }
            if (hoveredSpan->kind == TimelineScopeKind::Editor) { ImGui::TextDisabled("Editor UI"); }
            ImGui::EndTooltip();
        }
    }
    ImGui::EndChild();
}

double sampleValue(const EditorProfiler::Node* node, bool gpu)
{
    return node && (!gpu || node->gpuTimingAvailable)
        ? (gpu ? node->gpuMilliseconds : node->cpuMilliseconds) : std::numeric_limits<double>::quiet_NaN();
}

void drawDuration(double value, bool available = true)
{
    if (available && std::isfinite(value)) { ImGui::Text("%.3f", value); }
    else { ImGui::TextDisabled("--"); }
}

const char* queueName(render::QueueType queue)
{
    return queue == render::QueueType::Compute ? "Compute" : queue == render::QueueType::Copy ? "Copy" : "Graphics";
}

enum class ProfilerColumn : ImGuiID {
    Timer = 1, GPUAverage, CPUAverage, Queue, GPULast, GPUMinimum, GPUMaximum, CPULast, CPUMinimum, CPUMaximum
};

using ProfilerTableRow = EditorProfiler::HistoryStatistics;

const char* tableQueueName(const EditorProfiler::Node& node)
{
    if (node.cpuIdle) { return "CPU Idle"; }
    if (node.cpuEditor) { return "CPU Editor"; }
    if (node.cpuOnly || node.renderGraphExecutionId == UINT64_MAX) { return "CPU"; }
    return node.renderGraphNodeId == UINT32_MAX ? "Envelope" : queueName(node.queue);
}

double tableSortValue(const EditorProfiler::Node& node, const ProfilerTableRow& row, ProfilerColumn column)
{
    const double missing = std::numeric_limits<double>::quiet_NaN();
    switch (column) {
    case ProfilerColumn::GPUAverage: return row.gpu.count ? row.gpu.average : missing;
    case ProfilerColumn::CPUAverage: return row.cpu.count ? row.cpu.average : missing;
    case ProfilerColumn::GPULast: return node.gpuTimingAvailable ? node.gpuMilliseconds : missing;
    case ProfilerColumn::GPUMinimum: return row.gpu.count ? row.gpu.minimum : missing;
    case ProfilerColumn::GPUMaximum: return row.gpu.count ? row.gpu.maximum : missing;
    case ProfilerColumn::CPULast: return node.cpuMilliseconds;
    case ProfilerColumn::CPUMinimum: return row.cpu.count ? row.cpu.minimum : missing;
    case ProfilerColumn::CPUMaximum: return row.cpu.count ? row.cpu.maximum : missing;
    default: return missing;
    }
}

void drawProfilerTableNode(const EditorProfiler::Frame& frame,
    size_t index, uint32_t depth, bool detailed, const std::vector<ProfilerTableRow>& rows,
    const ImGuiTableColumnSortSpecs* sort, const ScopeFilter& filter)
{
    if (!filter.visible[index]) { return; }
    const auto& node = frame.nodes[index];
    const bool children = !node.children.empty();
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAllColumns | ImGuiTreeNodeFlags_SpanFullWidth;
    if (!children) { flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_Bullet | ImGuiTreeNodeFlags_NoTreePushOnOpen; }
    else if (depth < 4) { flags |= ImGuiTreeNodeFlags_DefaultOpen; }
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const bool present = std::isfinite(node.cpuMilliseconds);
    ImGui::PushStyleColor(ImGuiCol_Text, present ? imguiColor(node.color) : ImGui::GetColorU32(ImGuiCol_TextDisabled));
    if (filter.active && !filter.matches[index]) { ImGui::SetNextItemOpen(true, ImGuiCond_Always); }
    const bool open = ImGui::TreeNodeEx(reinterpret_cast<void*>(index + 1), flags, "%s", node.name.c_str());
    ImGui::PopStyleColor();
    const auto& row = rows[index];
    const auto& gpu = row.gpu;
    const auto& cpu = row.cpu;
    if (ImGui::IsItemHovered()) {
        // Keep profiler hover UI in its host viewport: a transient platform
        // window adds a swapchain and suspends Reflex for the whole editor.
        ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
        ImGui::SetTooltip("%s\nCPU samples: %zu | GPU samples: %zu\nAbsent scopes and missing GPU queries are excluded from averages.\nNested / concurrent intervals must not be added together.", present ? "Recorded in displayed frame" : "Not recorded in displayed frame; historical row retained", cpu.count, gpu.count);
    }
    ImGui::TableNextColumn(); drawDuration(gpu.average, gpu.count != 0);
    ImGui::TableNextColumn(); drawDuration(cpu.average, cpu.count != 0);
    ImGui::TableNextColumn();
    if (node.renderGraphExecutionId != UINT64_MAX) { ImGui::TextUnformatted(tableQueueName(node)); }
    else { ImGui::TextDisabled("%s", tableQueueName(node)); }
    if (detailed) {
        ImGui::TableNextColumn(); drawDuration(node.gpuMilliseconds, node.gpuTimingAvailable);
        ImGui::TableNextColumn(); drawDuration(gpu.minimum, gpu.count != 0);
        ImGui::TableNextColumn(); drawDuration(gpu.maximum, gpu.count != 0);
        ImGui::TableNextColumn(); drawDuration(node.cpuMilliseconds);
        ImGui::TableNextColumn(); drawDuration(cpu.minimum, cpu.count != 0);
        ImGui::TableNextColumn(); drawDuration(cpu.maximum, cpu.count != 0);
    }
    if (open && children) {
        // Sort only a display copy of siblings. Original node indices and their
        // parent ID stack stay stable, so sorting never moves or reopens a scope.
        auto children = node.children;
        if (sort && sort->SortDirection != ImGuiSortDirection_None) {
            const auto column = static_cast<ProfilerColumn>(sort->ColumnUserID);
            std::stable_sort(children.begin(), children.end(), [&](size_t a, size_t b) {
                const auto& left = frame.nodes[a];
                const auto& right = frame.nodes[b];
                int order = 0;
                if (column == ProfilerColumn::Timer) { order = left.name.compare(right.name); }
                else if (column == ProfilerColumn::Queue) { order = std::string_view(tableQueueName(left)).compare(tableQueueName(right)); }
                else {
                    const double x = tableSortValue(left, rows[a], column);
                    const double y = tableSortValue(right, rows[b], column);
                    const bool xValid = std::isfinite(x), yValid = std::isfinite(y);
                    // Missing queries stay last in both directions; zero is valid.
                    if (xValid != yValid) { return xValid; }
                    if (!xValid) { return false; }
                    order = x < y ? -1 : x > y ? 1 : 0;
                }
                return sort->SortDirection == ImGuiSortDirection_Ascending ? order < 0 : order > 0;
            });
        }
        for (const size_t child : children) {
            drawProfilerTableNode(frame, child, depth + 1, detailed, rows, sort, filter);
        }
        ImGui::TreePop();
    }
}

void drawProfilerTable(const EditorProfiler::Frame& frame, const EditorProfiler& profiler, bool detailed, const ScopeFilter& filter)
{
    if (frame.nodes.empty()) { ImGui::TextDisabled("No profiler samples yet."); return; }
    if (!filter.visible[0]) { ImGui::TextDisabled("No matching scopes."); return; }
    if (!ImGui::BeginTable("ProfilerTable", detailed ? 10 : 4, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
        ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX |
        ImGuiTableFlags_Sortable | ImGuiTableFlags_SortTristate, ImVec2(0, 0))) { return; }
    const auto setupColumn = [](const char* name, ProfilerColumn column, float width, bool numeric = true) {
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed |
            (numeric ? ImGuiTableColumnFlags_PreferSortDescending : ImGuiTableColumnFlags_None), width, static_cast<ImGuiID>(column));
    };
    ImGui::TableSetupColumn("Timer", ImGuiTableColumnFlags_WidthStretch, 300, static_cast<ImGuiID>(ProfilerColumn::Timer));
    setupColumn("GPU avg ms", ProfilerColumn::GPUAverage, 90);
    setupColumn("CPU avg ms", ProfilerColumn::CPUAverage, 90);
    setupColumn("Queue", ProfilerColumn::Queue, 90, false);
    if (detailed) {
        setupColumn("GPU last", ProfilerColumn::GPULast, 85);
        setupColumn("GPU min", ProfilerColumn::GPUMinimum, 85);
        setupColumn("GPU max", ProfilerColumn::GPUMaximum, 85);
        setupColumn("CPU last", ProfilerColumn::CPULast, 85);
        setupColumn("CPU min", ProfilerColumn::CPUMinimum, 85);
        setupColumn("CPU max", ProfilerColumn::CPUMaximum, 85);
    }
    ImGui::TableSetupScrollFreeze(1, 1);
    ImGui::TableHeadersRow();
    auto* specs = ImGui::TableGetSortSpecs();
    const auto* sort = specs && specs->SpecsCount > 0 ? &specs->Specs[0] : nullptr;
    // Appends, evictions and delayed GPU results already updated the aggregates.
    // Sorting reads them directly, independently of ImGui's SpecsDirty flag.
    std::vector<ProfilerTableRow> rows(frame.nodes.size());
    for (size_t i = 0; i < frame.nodes.size(); ++i) { rows[i] = profiler.historyStatistics(frame.nodes[i].scopeId); }
    if (filter.active) { ImGui::PushID("FilteredScopes"); }
    drawProfilerTableNode(frame, 0, 0, detailed, rows, sort, filter);
    if (filter.active) { ImGui::PopID(); }
    if (specs) { specs->SpecsDirty = false; }
    ImGui::EndTable();
}

struct PlotSeries {
    std::string name;
    ImU32 color;
    std::vector<double> values;
};

// NaN means unavailable, producing a gap rather than a misleading zero sample.
void drawHistoryPlot(const char* title, const std::vector<uint64_t>& frames, const std::vector<PlotSeries>& series,
    const char* unit, float height, bool stacked = false, double reference = 0.0)
{
    ImGui::PushID(title);
    ImGui::TextUnformatted(title);
    if (frames.empty()) { ImGui::TextDisabled("No samples."); ImGui::PopID(); return; }
    const float width = std::max(ImGui::GetContentRegionAvail().x, 120.0f);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const ImVec2 lo(pos.x + 55, pos.y + 8), hi(pos.x + width - 10, pos.y + height - 24);
    auto* draw = ImGui::GetWindowDrawList();
    ImGui::InvisibleButton("plot", ImVec2(width, height));
    draw->AddRectFilled(lo, hi, IM_COL32(25, 27, 31, 255));
    double maximum = reference;
    for (size_t i = 0; i < frames.size(); ++i) {
        double sum = 0;
        for (const auto& line : series) {
            if (i >= line.values.size() || !std::isfinite(line.values[i])) { continue; }
            sum = stacked ? sum + line.values[i] : std::max(sum, line.values[i]);
        }
        maximum = std::max(maximum, sum);
    }
    maximum = std::max(maximum * 1.08, 1.0);
    const auto xAt = [&](size_t i) {
        return lo.x + (hi.x - lo.x) * float(frames[i] - frames.front()) / float(std::max<uint64_t>(frames.back() - frames.front(), 1));
    };
    const auto yAt = [&](double value) { return hi.y - float(std::clamp(value / maximum, 0.0, 1.0)) * (hi.y - lo.y); };
    char text[96];
    for (int grid = 0; grid <= 4; ++grid) {
        const double value = maximum * grid / 4;
        const float y = yAt(value);
        draw->AddLine(ImVec2(lo.x, y), ImVec2(hi.x, y), IM_COL32(80, 82, 88, 100));
        std::snprintf(text, sizeof(text), "%.1f", value);
        draw->AddText(ImVec2(pos.x, y - 6), IM_COL32(190, 190, 195, 255), text);
    }
    std::vector<double> base(frames.size(), 0);
    for (const auto& line : series) {
        for (size_t i = 0; i < frames.size(); ++i) {
            if (i >= line.values.size() || !std::isfinite(line.values[i])) { continue; }
            const double value = line.values[i];
            const ImVec2 point(xAt(i), yAt(base[i] + value));
            if (i && std::isfinite(line.values[i - 1])) {
                const ImVec2 previous(xAt(i - 1), yAt(base[i - 1] + line.values[i - 1]));
                if (stacked) {
                    // Adjacent filled spans share an edge; antialiasing each one
                    // produces vertical seams in otherwise constant memory usage.
                    const auto flags = draw->Flags;
                    draw->Flags &= ~ImDrawListFlags_AntiAliasedFill;
                    draw->AddQuadFilled(previous, point, ImVec2(point.x, yAt(base[i])),
                        ImVec2(previous.x, yAt(base[i - 1])), (line.color & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 170));
                    draw->Flags = flags;
                }
                draw->AddLine(previous, point, line.color, 1.5f);
            } else { draw->AddCircleFilled(point, 2, line.color); }
        }
        if (stacked) {
            for (size_t i = 0; i < frames.size(); ++i) { if (std::isfinite(line.values[i])) { base[i] += line.values[i]; } }
        }
    }
    if (reference > 0) {
        const float y = yAt(reference);
        for (float x = lo.x; x < hi.x; x += 9) { draw->AddLine(ImVec2(x, y), ImVec2(std::min(x + 5, hi.x), y), IM_COL32(235, 215, 135, 200)); }
    }
    std::snprintf(text, sizeof(text), "%llu", static_cast<unsigned long long>(frames.front()));
    draw->AddText(ImVec2(lo.x, hi.y + 4), IM_COL32_WHITE, text);
    std::snprintf(text, sizeof(text), "frame %llu", static_cast<unsigned long long>(frames.back()));
    draw->AddText(ImVec2(std::max(lo.x, hi.x - ImGui::CalcTextSize(text).x), hi.y + 4), IM_COL32_WHITE, text);
    if (ImGui::IsItemHovered()) {
        const double fraction = std::clamp(double((ImGui::GetIO().MousePos.x - lo.x) / (hi.x - lo.x)), 0.0, 1.0);
        const auto target = frames.front() + uint64_t(fraction * double(frames.back() - frames.front()));
        auto it = std::lower_bound(frames.begin(), frames.end(), target);
        size_t i = it == frames.end() ? frames.size() - 1 : size_t(it - frames.begin());
        if (i && target - frames[i - 1] < frames[i] - target) { --i; }
        draw->AddLine(ImVec2(xAt(i), lo.y), ImVec2(xAt(i), hi.y), IM_COL32(255, 255, 255, 160));
        ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
        if (ImGui::BeginTooltip()) {
            ImGui::Text("Frame %llu", static_cast<unsigned long long>(frames[i]));
            for (const auto& line : series) {
                if (std::isfinite(line.values[i])) { ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(line.color), "%s: %.3f %s", line.name.c_str(), line.values[i], unit); }
                else { ImGui::TextDisabled("%s: pending / unavailable", line.name.c_str()); }
            }
            if (reference > 0) { ImGui::Text("Capacity / budget: %.1f %s", reference, unit); }
            ImGui::EndTooltip();
        }
    }
    const float legendRight = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    for (size_t i = 0; i < series.size(); ++i) {
        if (i && ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + ImGui::CalcTextSize(series[i].name.c_str()).x < legendRight) {
            ImGui::SameLine();
        }
        ImGui::PushStyleColor(ImGuiCol_Text, series[i].color);
        ImGui::TextWrapped("%s", series[i].name.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::PopID();
}

std::vector<std::string> nodePath(const EditorProfiler::Frame& frame, size_t index)
{
    std::vector<std::string> path;
    while (index && index < frame.nodes.size()) { path.push_back(frame.nodes[index].name); index = frame.nodes[index].parent; }
    std::reverse(path.begin(), path.end());
    return path;
}

const EditorProfiler::Node* chooseChartScope(const EditorProfiler::Frame& frame, int& metric, std::vector<std::string>& path)
{
    ImGui::SetNextItemWidth(120);
    ImGui::Combo("Metric", &metric, "CPU\0GPU\0");
    const auto* selected = nodeByPath(frame, path);
    if (!selected || (metric == 1 && selected->renderGraphExecutionId == UINT64_MAX)) {
        for (size_t i = 0; i < frame.nodes.size(); ++i) {
            if (frame.nodes[i].renderGraphExecutionId != UINT64_MAX) { path = nodePath(frame, i); selected = &frame.nodes[i]; break; }
        }
    }
    ImGui::SetNextItemWidth(-65);
    if (ImGui::BeginCombo("Scope", selected ? selected->name.c_str() : "Frame")) {
        for (size_t i = 0; i < frame.nodes.size(); ++i) {
            const auto& node = frame.nodes[i];
            if (metric == 1 && node.renderGraphExecutionId == UINT64_MAX) { continue; }
            auto candidate = nodePath(frame, i);
            std::string label = "Frame";
            for (const auto& part : candidate) { label += " / " + part; }
            if (ImGui::Selectable(label.c_str(), candidate == path)) { path = std::move(candidate); selected = &node; }
        }
        ImGui::EndCombo();
    }
    return selected;
}

void drawTimingCharts(const EditorProfiler::Frame& frame, const EditorProfiler& profiler,
    int& metric, std::vector<std::string>& path, bool lines, const ScopeFilter& filter)
{
    const auto& history = profiler.history();
    std::vector<std::pair<std::vector<std::string>, const EditorProfiler::Node*>> paths;
    if (filter.active) {
        ImGui::SetNextItemWidth(120);
        ImGui::Combo("Metric", &metric, "CPU\0GPU\0");
        ImGui::TextDisabled("Showing all matching scope paths.");
        for (size_t i = 0; i < frame.nodes.size(); ++i) {
            if (filter.matches[i] && (metric == 0 || frame.nodes[i].renderGraphExecutionId != UINT64_MAX)) {
                paths.push_back({nodePath(frame, i), &frame.nodes[i]});
            }
        }
    } else {
        const auto* selected = chooseChartScope(frame, metric, path);
        if (!selected) { return; }
        paths.push_back({path, selected});
        for (auto child : selected->children) {
            auto childPath = path; childPath.push_back(frame.nodes[child].name);
            paths.push_back({std::move(childPath), &frame.nodes[child]});
        }
    }
    if (paths.empty()) { ImGui::TextDisabled("No matching scopes for this metric."); return; }
    const bool gpu = metric == 1;
    ImGui::TextDisabled("Elapsed ms; nested and concurrent intervals overlap.");
    const auto label = [&](const EditorProfiler::Node* node) -> const std::string& {
        return filter.active ? filter.labels[static_cast<size_t>(node - frame.nodes.data())] : node->name;
    };
    if (lines) {
        std::vector<uint64_t> frames;
        for (const auto& sample : history) { frames.push_back(sample.index); }
        std::vector<PlotSeries> series;
        for (const auto& [p, node] : paths) {
            PlotSeries line{label(node), imguiColor(node->color), {}};
            for (const auto& sample : history) { line.values.push_back(sampleValue(nodeByPath(sample, p), gpu)); }
            series.push_back(std::move(line));
        }
        drawHistoryPlot(gpu ? "GPU history (ms)" : "CPU history (ms)", frames, series, "ms",
            std::max(160.0f, ImGui::GetContentRegionAvail().y - 95));
    } else {
        double max = 0.001;
        for (const auto& [p, node] : paths) {
            const auto stats = profiler.historyStatistics(node->scopeId);
            max = std::max(max, (gpu ? stats.gpu : stats.cpu).average);
        }
        for (const auto& [p, node] : paths) {
            const auto stats = profiler.historyStatistics(node->scopeId);
            const auto& avg = gpu ? stats.gpu : stats.cpu;
            ImGui::TextUnformatted(label(node).c_str());
            char label[64];
            if (avg.count) { std::snprintf(label, sizeof(label), "%.3f ms (%zu samples)", avg.average, avg.count); }
            else { std::snprintf(label, sizeof(label), "pending / unavailable"); }
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, imguiColor(node->color));
            ImGui::ProgressBar(float(avg.average / max), ImVec2(-1, 20), label);
            ImGui::PopStyleColor();
        }
    }
}

void drawStreaming(const std::vector<EditorProfiler::StreamingHistory>& sources, std::string& selected, bool& showBudget, std::string_view keyword)
{
    if (sources.empty()) { ImGui::TextDisabled("The current scene has no meshlet streaming runtime."); return; }
    const auto matches = [&](const auto& source) {
        return keyword.empty() || containsKeyword(source.passName, keyword) || containsKeyword(source.assetPath, keyword);
    };
    auto it = std::find_if(sources.begin(), sources.end(), [&](const auto& source) { return source.passName == selected && matches(source); });
    if (it == sources.end()) { it = std::find_if(sources.begin(), sources.end(), matches); }
    if (it == sources.end()) { ImGui::TextDisabled("No matching streaming sources."); return; }
    selected = it->passName;
    if (ImGui::BeginCombo("Source", selected.c_str())) {
        for (const auto& source : sources) {
            if (matches(source) && ImGui::Selectable(source.passName.c_str(), source.passName == selected)) { selected = source.passName; }
        }
        ImGui::EndCombo();
    }
    it = std::find_if(sources.begin(), sources.end(), [&](const auto& source) { return source.passName == selected; });
    ImGui::TextWrapped("Asset: %s", it->assetPath.c_str());
    if (it->samples.empty()) { return; }
    const auto& last = it->samples.back();
    constexpr double mib = 1024.0 * 1024.0;
    ImGui::Text("Geometry %.1f / %.1f MiB | Resident %u / %u pages", last.geometryUsedBytes / mib,
        last.geometryBudgetBytes / mib, last.residentPages, last.totalPages);
    if (last.clasEnabled) {
        ImGui::Text("CLAS %.1f / %.1f MiB | Resident %u pages / %u clusters", last.clasUsedBytes / mib,
            last.clasCapacityBytes / mib, last.clasResidentPages, last.clasResidentClusters);
        ImGui::Text("CLAS backing %.1f MiB in %u chunks | Free inside backing %.1f MiB",
            last.clasAllocatedBytes / mib, last.clasStorageChunks,
            (last.clasAllocatedBytes >= last.clasUsedBytes ? last.clasAllocatedBytes - last.clasUsedBytes : 0) / mib);
        ImGui::Text("CLAS start/grow %.1f / %.1f MiB | empty %.1f MiB | growths %llu | returned %.1f MiB",
            last.clasStartBytes / mib, last.clasGrowBytes / mib, last.clasEmptyBytes / mib,
            static_cast<unsigned long long>(last.clasGrowthCount), last.clasReleasedBytes / mib);
        ImGui::Text("CLAS roots used/backing %.1f / %.1f MiB | transient %.1f / %.1f MiB | fragmented free %.1f MiB",
            last.clasPersistentUsedBytes / mib, last.clasPersistentAllocatedBytes / mib,
            last.clasTransientUsedBytes / mib, last.clasTransientAllocatedBytes / mib, last.clasFragmentedFreeBytes / mib);
        ImGui::Text("CLAS root growth %.1f MiB", last.clasPersistentGrowBytes / mib);
        if (last.clasEncodedBytes) {
            ImGui::Text("CLAS encoded %.1f MiB | Fixed slots %.1f MiB | Build/move workspace %.1f MiB",
                last.clasEncodedBytes / mib, last.clasWorstCaseBytes / mib, last.clasScratchBytes / mib);
            ImGui::Text("CLAS relocated %u clusters this frame", last.clasMovedClusters);
        }
        ImGui::Text("CLAS built %u pages / %u clusters | Pending %u | Retiring %u | Budget deferred %u",
            last.clasBuiltPages, last.clasBuiltClusters, last.clasPendingPages, last.clasRetiringPages, last.clasRejectedPages);
    }
    else { ImGui::TextDisabled("CLAS: disabled for this rendering path"); }
    ImGui::Text("Pending pages %u | I/O queued %u, active %u | Upload pipeline %u", last.pendingPages, last.ioQueued, last.ioActive, last.uploadQueued);
    ImGui::Text("Requests %u | Completed uploads %u | Evictions %u | Upload %.3f MiB/frame", last.requests, last.uploads, last.evictions, last.uploadBytes / mib);
    const auto& speed = last.throughput;
    ImGui::Text("Load %.1f MiB/s (%.0f pages/s) | Prepared %.1f MiB/s", speed.loadedStoredMiBPerSecond,
        speed.loadedPagesPerSecond, speed.preparedMiBPerSecond);
    ImGui::Text("Copy payload %.1f MiB/s | Geometry ready %.1f MiB/s (%.0f pages/s)", speed.transferMiBPerSecond,
        speed.geometryReadyMiBPerSecond, speed.geometryReadyPagesPerSecond);
    ImGui::TextDisabled("Rolling %.2f s; load counts mapped file payload, not physical disk I/O. Ready = completed upload receipt.", speed.windowSeconds);
    ImGui::Text("GPU installation pages %llu | Small-batch CPU pages %llu",
        static_cast<unsigned long long>(last.totalGpuDecompressedPages),
        static_cast<unsigned long long>(speed.totals.smallBatchCpuPages));
    if (last.feedbackFrame == UINT64_MAX) { ImGui::TextDisabled("Feedback: pending"); }
    else { ImGui::TextDisabled("Stream frame %llu | Feedback frame %llu (age %llu)",
        static_cast<unsigned long long>(last.frameIndex), static_cast<unsigned long long>(last.feedbackFrame),
        static_cast<unsigned long long>(last.frameIndex >= last.feedbackFrame ? last.frameIndex - last.feedbackFrame : 0)); }
    if (last.requestOverflows || last.allocationFailures || last.loadFailures) {
        ImGui::TextColored(ImVec4(1, .65f, .2f, 1), "Request overflow %u | Allocation failures %u | Total I/O failures %llu",
            last.requestOverflows, last.allocationFailures, static_cast<unsigned long long>(last.loadFailures));
    }
    if (last.allocationFailures) {
        ImGui::TextWrapped("No eviction candidate selected: %u | Eviction scheduling rejected: %u | Storage allocation failed: %u | Address range overflow: %u",
            last.allocationBudgetDeferrals, last.allocationEvictionSchedulingFailures,
            last.allocationStorageFailures, last.allocationAddressRangeOverflows);
        ImGui::TextWrapped("No candidate by cause | Page limit %u | Byte limit %u | Fragmentation %u",
            last.allocationPageLimit, last.allocationByteLimit, last.allocationFragmentation);
    }
    ImGui::TextDisabled("CPU-visible counters; requests refer to completed GPU feedback. Upload pipeline includes I/O.");
    if (last.lodTransitionTelemetryEnabled && ImGui::CollapsingHeader("LOD Transition Diagnostics", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Demanded %u | Own page blocked %u | Dependency blocked %u", last.lodDemandedGroups,
            last.lodOwnPageBlockedGroups, last.lodDependencyBlockedGroups);
        ImGui::Text("Selected threshold %u groups / %u clusters | Catch-up %u / %u",
            last.lodThresholdSelectedGroups, last.lodThresholdSelectedClusters,
            last.lodCatchupSelectedGroups, last.lodCatchupSelectedClusters);
        ImGui::Text("Unclassified new selections %u / %u | Catch-up active %u",
            last.lodUnclassifiedSelectedGroups, last.lodUnclassifiedSelectedClusters, last.lodCatchupActivatedGroups);
        ImGui::TextDisabled("Instance-groups in emitted geometry cut; excludes capacity fallback. History %.1f MiB.",
            last.lodTransitionHistoryBytes / mib);
        ImGui::TextDisabled("Threshold/catch-up require consecutive automatic visible frames. First/reentry remains unclassified.");
    }
    if (ImGui::CollapsingHeader("Page Prefetch")) {
        ImGui::Text("Retention %s | Demand reserve %.1f MiB | Reclaim target %.1f MiB",
            last.adaptivePageRetentionEnabled ? "bounded headroom" : "legacy", last.geometryDemandReserveBytes / mib,
            last.geometryReclaimReserveBytes / mib);
        ImGui::Text("Cold cache %.1f MiB | Pending frees %.1f MiB | Evicted %.1f MiB (%u unused prefetch)",
            last.coldResidentBytes / mib, last.pendingFreeBytes / mib, last.evictedGeometryBytes / mib,
            last.evictedPrefetchPages);
        ImGui::Text("Prefetch %s | Memory watermark %s | Queue %s", last.prefetchEnabled ? "enabled" : "disabled",
            last.prefetchMemoryWatermarkBlocked ? "blocked" : "available", last.prefetchQueueBlocked ? "blocked" : "available");
        ImGui::Text("Forecast %s | Horizon %.1f ms | Move %.3f | Rotate %.2f deg",
            last.prefetchForecastActive ? "active" : "inactive", last.prefetchHorizonMilliseconds,
            last.prefetchTranslationDistance, last.prefetchRotationDegrees);
        ImGui::Text("Recent demand latency p95 %.1f ms (%llu samples)",
            last.prefetchDemandLatencyP95Milliseconds, static_cast<unsigned long long>(last.prefetchLatencySamples));
        ImGui::TextWrapped("GPU prefetch quota %u | Attempts %u | Dropped %u | Issued %u",
            last.prefetchGpuLimit, last.prefetchGpuRequests, last.prefetchGpuDropped,
            last.prefetchGpuRequests - last.prefetchGpuDropped);
        ImGui::TextWrapped("CPU deferrals | Demand queue %u | Prefetch queue %u | Prefetch memory %u",
            last.demandQueueDeferrals, last.prefetchQueueDeferrals, last.prefetchMemoryDeferrals);
        ImGui::Text("Total admitted/used/deferred %llu/%llu/%llu",
            static_cast<unsigned long long>(last.totalPrefetchAdmitted), static_cast<unsigned long long>(last.totalPrefetchUsed),
            static_cast<unsigned long long>(last.totalPrefetchDeferred));
    }
    if (ImGui::CollapsingHeader("CPU Request / Reclaim Work")) {
        const auto& work = last.cpuWork;
        ImGui::Text("Allocation attempts %u | Budget retries suppressed %u",
            work.allocationAttempts, work.budgetRetrySuppressed);
        ImGui::Text("Demand transitions %u | Epoch updates %u | Stale batches %u",
            work.demandTransitions, work.demandEpochUpdates, work.demandStaleBatches);
        ImGui::Text("Unused membership checks %u | Prefetch checks %u | Cold candidate checks %u",
            work.demandMembershipTests, work.demandPrefetchVisited, work.coldCandidateTests);
        ImGui::Text("Resident visits %u | Newer than feedback %u", work.demandVisited, work.demandNewerThanFeedback);
        ImGui::Text("Unused %u | Refreshed %u | Incomplete feedback protected %u",
            work.demandUnused, work.demandRefreshed, work.demandIncompleteProtected);
        ImGui::Separator();
        ImGui::Text("Cold candidates %u | Scheduling visits %u | CLAS lookups %u",
            work.coldCandidates, work.coldVisited, work.coldClasLookups);
        ImGui::Text("Rejected: state %u | Age %u | Schedule failed %u",
            work.coldStateRejected, work.coldAgeRejected, work.coldScheduleFailed);
        ImGui::Text("Scheduled: pressure %u | Retention %u | Pending free credits %u",
            work.coldPressureScheduled, work.coldRetentionScheduled, work.pendingFreePages);
        ImGui::TextDisabled("Current frame work counts, including repeated visits. Timings: Table > Stream Begin.");
    }
    std::vector<uint64_t> frames;
    std::vector<PlotSeries> memory{{"Geometry", IM_COL32(64, 218, 100, 255), {}}, {"CLAS", IM_COL32(75, 151, 250, 255), {}}};
    std::vector<PlotSeries> pages{{"Requests", IM_COL32(255, 211, 92, 255), {}}, {"Uploads", IM_COL32(92, 217, 161, 255), {}}, {"Evictions", IM_COL32(246, 123, 123, 255), {}}};
    std::vector<PlotSeries> uploads{{"Upload MiB/frame", IM_COL32(104, 178, 248, 255), {}}};
    std::vector<PlotSeries> throughput{{"Loaded payload", IM_COL32(255, 211, 92, 255), {}},
        {"Copy payload", IM_COL32(104, 178, 248, 255), {}}, {"Geometry ready", IM_COL32(92, 217, 161, 255), {}}};
    std::vector<PlotSeries> pending{{"Pending pages", IM_COL32(255, 211, 92, 255), {}}, {"I/O queued", IM_COL32(246, 123, 123, 255), {}}, {"I/O active", IM_COL32(104, 178, 248, 255), {}}};
    std::vector<PlotSeries> clasTraffic{{"Built pages", IM_COL32(75, 151, 250, 255), {}},
        {"Pending pages", IM_COL32(255, 211, 92, 255), {}}, {"Retiring pages", IM_COL32(246, 123, 123, 255), {}}};
    for (const auto& sample : it->samples) {
        clasTraffic[0].values.push_back(sample.clasBuiltPages);
        clasTraffic[1].values.push_back(sample.clasPendingPages);
        clasTraffic[2].values.push_back(sample.clasRetiringPages);
        frames.push_back(sample.frameIndex);
        memory[0].values.push_back(sample.geometryUsedBytes / mib); memory[1].values.push_back(sample.clasUsedBytes / mib);
        pages[0].values.push_back(sample.requests); pages[1].values.push_back(sample.uploads); pages[2].values.push_back(sample.evictions);
        uploads[0].values.push_back(sample.uploadBytes / mib);
        throughput[0].values.push_back(sample.throughput.loadedStoredMiBPerSecond);
        throughput[1].values.push_back(sample.throughput.transferMiBPerSecond);
        throughput[2].values.push_back(sample.throughput.geometryReadyMiBPerSecond);
        pending[0].values.push_back(sample.pendingPages); pending[1].values.push_back(sample.ioQueued); pending[2].values.push_back(sample.ioActive);
    }
    if (!last.clasEnabled) { memory.pop_back(); }
    if (ImGui::CollapsingHeader("Streaming Memory", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Include capacity in memory chart", &showBudget);
        drawHistoryPlot("Streaming memory (MiB)", frames, memory, "MiB", 200, true,
            showBudget ? (last.geometryBudgetBytes + last.clasCapacityBytes) / mib : 0.0);
    }
    if (last.textureStreaming && ImGui::CollapsingHeader("Texture Residency")) {
        ImGui::Text("Resident %.1f / %.1f MiB | Pending reserve %.2f MiB | Retiring %.2f MiB",
            last.textureResidentBytes/mib, last.textureBudgetBytes/mib, last.texturePendingBytes/mib, last.textureRetiredBytes/mib);
        ImGui::Text("Refined %u | Requested %u | In flight %u",last.textureRefinedImages,last.textureRequestedImages,last.texturePendingImages);
        ImGui::Text("Upgrades %llu | Cold downgrades %llu | Budget deferrals %llu",
            (unsigned long long)last.textureUpgrades,(unsigned long long)last.textureDowngrades,(unsigned long long)last.textureBudgetDeferrals);
        ImGui::Text("Feedback frames %llu | Uploaded %.2f MiB | Max request latency %llu frames",
            (unsigned long long)last.textureFeedbackFrames,last.textureUploadBytes/mib,(unsigned long long)last.textureMaxRequestFrames);
        if (last.textureUpload.sequence) {
            const auto& upload = last.textureUpload;
            if (upload.gpuTimingAvailable) { ImGui::Text("Last independent upload GPU %.3f ms (graphics)", upload.gpuMilliseconds); }
            else { ImGui::TextUnformatted("Last independent upload GPU: unavailable"); }
            ImGui::Text("Submit frame %llu -> observed %llu | %.2f ms incl. queue/poll | %.2f MiB",
                (unsigned long long)upload.submitFrame, (unsigned long long)upload.completionFrame,
                upload.completionObservedMilliseconds, upload.bytes/mib);
        }
        std::vector<PlotSeries> textures{{"Resident",IM_COL32(105,194,242,255),{}},
            {"Pending",IM_COL32(255,211,92,255),{}},{"Retiring",IM_COL32(246,123,123,255),{}}};
        for (const auto& sample : it->samples) {
            textures[0].values.push_back(sample.textureResidentBytes/mib);
            textures[1].values.push_back(sample.texturePendingBytes/mib);
            textures[2].values.push_back(sample.textureRetiredBytes/mib);
        }
        drawHistoryPlot("Texture allocation (MiB)",frames,textures,"MiB",180,true,last.textureBudgetBytes/mib);
        ImGui::TextDisabled("Resident/retiring are image allocations; pending is reserved capacity. Alpha/displacement stay pinned.");
    }
    if (ImGui::CollapsingHeader("Page Traffic")) {
        drawHistoryPlot("Page traffic (pages/frame)", frames, pages, "pages", 170);
    }
    if (ImGui::CollapsingHeader("Loading Speed", ImGuiTreeNodeFlags_DefaultOpen)) {
        drawHistoryPlot("Streaming throughput (MiB/s)", frames, throughput, "MiB/s", 170);
    }
    if (ImGui::CollapsingHeader("Upload Traffic")) {
        drawHistoryPlot("Upload traffic (MiB/frame)", frames, uploads, "MiB", 150);
    }
    if (last.clasEnabled && ImGui::CollapsingHeader("CLAS Streaming")) {
        drawHistoryPlot("CLAS build / backlog (pages)", frames, clasTraffic, "pages", 150);
    }
    if (ImGui::CollapsingHeader("Streaming Backlog")) {
        drawHistoryPlot("Streaming backlog (pages)", frames, pending, "pages", 150);
    }
}

void drawPieSlice(
    ImDrawList* drawList,
    const ImVec2& center,
    float radius,
    float startRadians,
    float endRadians,
    ImU32 color)
{
    constexpr int kMaxSegments = 64;
    const float angle = std::max(endRadians - startRadians, 0.0f);
    const int segments = std::clamp(static_cast<int>(angle / (2.0f * kPi) * kMaxSegments), 2, kMaxSegments);
    drawList->PathLineTo(center);
    for (int segment = 0; segment <= segments; ++segment) {
        const float t = static_cast<float>(segment) / static_cast<float>(segments);
        const float radians = startRadians + (endRadians - startRadians) * t;
        drawList->PathLineTo(ImVec2(
            center.x + std::cos(radians) * radius,
            center.y + std::sin(radians) * radius));
    }
    drawList->PathFillConvex(color);
}

void drawPieChart(const EditorProfiler::Frame& frame, const ScopeFilter& filter)
{
    if (frame.nodes.empty() || frame.nodes[0].children.empty()) {
        ImGui::TextDisabled("No profiler samples yet.");
        return;
    }

    std::vector<size_t> slices;
    if (filter.active) {
        const auto collect = [&](auto&& self, size_t index) -> void {
            if (filter.matches[index] && index) { slices.push_back(index); return; }
            for (size_t child : frame.nodes[index].children) { self(self, child); }
        };
        collect(collect, 0);
        ImGui::TextDisabled("Outermost matching scopes; shares remain relative to full frame wall time.");
    } else { slices = frame.nodes[0].children; }
    if (slices.empty()) { ImGui::TextDisabled("No matching scopes."); return; }

    const float availableWidth = ImGui::GetContentRegionAvail().x;
    const float radius = std::min(availableWidth * 0.25f, 120.0f);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const ImVec2 center(pos.x + radius + 10.0f, pos.y + radius + 10.0f);
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const double total = std::max(frame.cpuWallMilliseconds, 0.001);
    float angle = -0.5f * kPi;
    for (size_t childIndex : slices) {
        const EditorProfiler::Node& child = frame.nodes[childIndex];
        const float slice = static_cast<float>(child.cpuMilliseconds / total) * 2.0f * kPi;
        drawPieSlice(drawList, center, radius, angle, angle + slice, imguiColor(child.color));
        angle += slice;
    }
    drawList->AddCircle(center, radius, IM_COL32(100, 100, 100, 160), 64, 1.0f);
    ImGui::Dummy(ImVec2(availableWidth, radius * 2.0f + 24.0f));

    if (ImGui::BeginTable("ProfilerPieLegend", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) {
        ImGui::TableSetupColumn("Section", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("CPU ms", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthFixed, 72.0f);
        ImGui::TableHeadersRow();
        for (size_t childIndex : slices) {
            const EditorProfiler::Node& child = frame.nodes[childIndex];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(imguiColor(child.color)), "%s", filter.active ? filter.labels[childIndex].c_str() : child.name.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%.3f", child.cpuMilliseconds);
            ImGui::TableNextColumn();
            ImGui::Text("%.1f%%", child.cpuMilliseconds * 100.0 / total);
        }
        ImGui::EndTable();
    }
}

template <typename Changed>
void applyRenderGraphGpuStats(
    std::vector<EditorProfiler::Node>& nodes,
    const render::RenderGraphExecutionStats& stats,
    Changed changed)
{
    for (EditorProfiler::Node& node : nodes) {
        if (node.renderGraphExecutionId != stats.executionId) {
            continue;
        }
        const double previous = sampleValue(&node, true);
        if (node.renderGraphNodeId == UINT32_MAX) {
            node.gpuMilliseconds = stats.gpuMilliseconds;
            node.gpuTimingAvailable = stats.gpuTimingAvailable;
            changed(node, previous);
            continue;
        }

        const auto iter = std::find_if(
            stats.nodes.begin(),
            stats.nodes.end(),
            [&](const render::RenderGraphNodeExecutionStat& stat) {
                return stat.id == node.renderGraphNodeId;
            });
        if (iter != stats.nodes.end()) {
            if (node.renderGraphSectionIndex == UINT32_MAX) {
                node.gpuMilliseconds = iter->gpuMilliseconds;
                node.gpuTimingAvailable = iter->gpuTimingAvailable;
            } else if (node.renderGraphSectionIndex < iter->sections.size()) {
                const auto& section = iter->sections[node.renderGraphSectionIndex];
                node.gpuMilliseconds = section.gpuMilliseconds;
                node.gpuTimingAvailable = section.gpuTimingAvailable;
            }
            changed(node, previous);
        }
    }
}

void applyRenderGraphGpuStats(std::vector<EditorProfiler::Node>& nodes,
    const render::RenderGraphExecutionStats& stats)
{
    applyRenderGraphGpuStats(nodes, stats, [](const auto&, double) {});
}

} // namespace

void EditorProfiler::SampleAggregate::add(double value)
{
    if (!std::isfinite(value)) { return; }
    values.insert(value);
    sum += value;
}

void EditorProfiler::SampleAggregate::remove(double value)
{
    if (!std::isfinite(value)) { return; }
    const auto found = values.find(value);
    if (found == values.end()) { return; }
    values.erase(found);
    sum = values.empty() ? 0.0 : sum - value;
}

EditorProfiler::Aggregate EditorProfiler::SampleAggregate::statistics() const
{
    if (values.empty()) { return {}; }
    return {sum / double(values.size()), *values.begin(), *values.rbegin(), values.size()};
}

EditorProfiler::HistoryStatistics EditorProfiler::historyStatistics(size_t scopeId) const
{
    if (scopeId >= scopes_.size()) { return {}; }
    return {scopes_[scopeId].cpu.statistics(), scopes_[scopeId].gpu.statistics()};
}

void EditorProfiler::registerFrameScopes(std::vector<Node>& nodes)
{
    if (nodes.empty()) { return; }
    const uint64_t revision = ++scopeRevision_;
    if (scopeTree_.nodes.empty()) {
        scopeTree_.nodes.emplace_back();
        scopes_.emplace_back();
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto& node = nodes[i];
        const size_t parent = i && node.parent < i ? nodes[node.parent].scopeId : 0;
        node.scopeId = SIZE_MAX;
        if (parent >= scopes_.size()) { continue; }
        size_t target = 0;
        if (i) {
            if (scopes_[parent].children.find(node.name) == scopes_[parent].children.end() &&
                scopes_.size() >= kProfilerScopeTreeLimit) {
                scopeTree_.profilingOverflow = true;
                continue;
            }
            auto& siblings = scopes_[parent].children[node.name];
            size_t occurrence = 0;
            if (!siblings.empty()) {
                auto& first = scopes_[siblings.front()];
                if (first.occurrenceRevision != revision) {
                    first.occurrenceRevision = revision;
                    first.occurrences = 0;
                }
                occurrence = first.occurrences++;
            }
            if (occurrence >= siblings.size()) {
                if (scopes_.size() >= kProfilerScopeTreeLimit) {
                    scopeTree_.profilingOverflow = true;
                    continue;
                }
                target = scopes_.size();
                const bool first = siblings.empty();
                siblings.push_back(target);
                scopes_.emplace_back();
                scopeTree_.nodes.emplace_back();
                scopeTree_.nodes[parent].children.push_back(target);
                if (first) {
                    scopes_[target].occurrenceRevision = revision;
                    scopes_[target].occurrences = 1;
                }
            } else {
                target = siblings[occurrence];
            }
        }
        node.scopeId = target;
        auto children = std::move(scopeTree_.nodes[target].children);
        scopeTree_.nodes[target] = node;
        scopeTree_.nodes[target].parent = parent;
        scopeTree_.nodes[target].children = std::move(children);
    }
}

void EditorProfiler::addHistoryFrame(const Frame& frame)
{
    std::vector<uint64_t> executions;
    for (const auto& node : frame.nodes) {
        if (node.scopeId < scopes_.size()) {
            auto& scope = scopes_[node.scopeId];
            scope.cpu.add(node.cpuMilliseconds);
            scope.gpu.add(sampleValue(&node, true));
        }
        if (node.renderGraphExecutionId != UINT64_MAX &&
            std::find(executions.begin(), executions.end(), node.renderGraphExecutionId) == executions.end()) {
            executions.push_back(node.renderGraphExecutionId);
        }
    }
    for (uint64_t execution : executions) { historyExecutions_.emplace(execution, frame.index); }
}

void EditorProfiler::removeHistoryFrame(const Frame& frame)
{
    std::vector<uint64_t> executions;
    for (const auto& node : frame.nodes) {
        if (node.scopeId < scopes_.size()) {
            auto& scope = scopes_[node.scopeId];
            scope.cpu.remove(node.cpuMilliseconds);
            scope.gpu.remove(sampleValue(&node, true));
        }
        if (node.renderGraphExecutionId != UINT64_MAX &&
            std::find(executions.begin(), executions.end(), node.renderGraphExecutionId) == executions.end()) {
            executions.push_back(node.renderGraphExecutionId);
        }
    }
    for (uint64_t execution : executions) {
        const auto [first, last] = historyExecutions_.equal_range(execution);
        for (auto it = first; it != last;) {
            if (it->second == frame.index) { it = historyExecutions_.erase(it); }
            else { ++it; }
        }
    }
}

EditorProfiler::FrameScope::FrameScope(EditorProfiler* profiler)
    : profiler_(profiler)
{
}

EditorProfiler::FrameScope::~FrameScope()
{
    if (profiler_ != nullptr) {
        profiler_->endFrame();
    }
}

EditorProfiler::FrameScope::FrameScope(FrameScope&& other) noexcept
    : profiler_(std::exchange(other.profiler_, nullptr))
{
}

EditorProfiler::FrameScope& EditorProfiler::FrameScope::operator=(FrameScope&& other) noexcept
{
    if (this != &other) {
        if (profiler_ != nullptr) {
            profiler_->endFrame();
        }
        profiler_ = std::exchange(other.profiler_, nullptr);
    }
    return *this;
}

EditorProfiler::Scope::Scope(EditorProfiler* profiler, size_t nodeIndex)
    : profiler_(profiler)
    , nodeIndex_(nodeIndex)
{
}

EditorProfiler::Scope::~Scope()
{
    if (profiler_ != nullptr) {
        profiler_->endSection(nodeIndex_);
    }
}

EditorProfiler::Scope::Scope(Scope&& other) noexcept
    : profiler_(std::exchange(other.profiler_, nullptr))
    , nodeIndex_(other.nodeIndex_)
{
}

EditorProfiler::Scope& EditorProfiler::Scope::operator=(Scope&& other) noexcept
{
    if (this != &other) {
        if (profiler_ != nullptr) {
            profiler_->endSection(nodeIndex_);
        }
        profiler_ = std::exchange(other.profiler_, nullptr);
        nodeIndex_ = other.nodeIndex_;
    }
    return *this;
}

void EditorProfiler::beginCapture()
{
    capturedFrames_.clear();
    capturedExecutions_.clear();
    capturing_ = true;
    captureOverflow_ = false;
}

EditorProfiler::FrameScope EditorProfiler::beginFrame()
{
    if (frameActive_) {
        endFrame();
    }

    currentNodes_.clear();
    currentWorkerIntervals_.clear();
    currentRhiIntervals_.clear();
    currentStreaming_.clear();
    currentOverflow_ = false;
    stack_.clear();
    frameActive_ = true;
    beginSection("Frame", 0xffffffffu);
    if (timelineRecording_) {
        currentRhiIntervals_.reserve(kProfilerRHIIntervalLimit);
        rhiCapture_.emplace(currentRhiIntervals_);
    }
    return FrameScope(this);
}

EditorProfiler::Scope EditorProfiler::scope(std::string_view name, uint32_t color)
{
    if (!frameActive_) {
        return {};
    }
    return Scope(this, beginSection(name, color == 0 ? colorFromName(name) : color));
}

EditorProfiler::Scope EditorProfiler::idleScope(std::string_view name)
{
    if (!frameActive_) { return {}; }
    const size_t index = beginSection("Idle / " + std::string(name), kIdleColor);
    currentNodes_[index].cpuOnly = true;
    currentNodes_[index].cpuIdle = true;
    return Scope(this, index);
}

EditorProfiler::Scope EditorProfiler::editorScope(std::string_view name)
{
    if (!frameActive_) { return {}; }
    const size_t index = beginSection(name, colorFromName(name));
    currentNodes_[index].cpuOnly = true;
    currentNodes_[index].cpuEditor = true;
    return Scope(this, index);
}

void EditorProfiler::addIdleSample(std::string_view name, double milliseconds, std::optional<Clock::time_point> beginTime)
{
    if (!frameActive_ || !std::isfinite(milliseconds) || milliseconds < 0.0) { return; }
    const size_t parent = stack_.empty() ? 0 : stack_.back();
    const size_t index = addFinishedSection(parent, "Idle / " + std::string(name), kIdleColor, milliseconds);
    currentNodes_[index].cpuOnly = true;
    currentNodes_[index].cpuIdle = true;
    currentNodes_[index].beginTime = beginTime;
}

void EditorProfiler::addCpuProfile(const std::vector<render::RenderGraphProfileSection>& sections)
{
    if (!frameActive_) { return; }
    addCpuProfileSections(sections, {});
}

void EditorProfiler::addCpuProfileSections(std::span<const render::RenderGraphProfileSection> sections, std::string_view prefix)
{
    if (sections.empty()) { return; }
    const size_t parent = stack_.empty() ? 0 : stack_.back();
    const auto frameStart = *currentNodes_.front().beginTime;
    std::vector<size_t> nodes;
    nodes.reserve(sections.size());
    for (const auto& section : sections) {
        const bool nested = section.parent < nodes.size();
        const auto index = addFinishedSection(nested ? nodes[section.parent] : parent,
            nested || prefix.empty() ? section.name : std::string(prefix) + section.name,
            colorFromName(section.name), section.cpuMilliseconds);
        auto& node = currentNodes_[index];
        node.cpuOnly = true;
        node.cpuThreadProfile = section.cpuThreadProfile;
        node.cpuWork = section.cpuWork;
        if (section.cpuInterval && section.cpuInterval->begin >= frameStart) {
            node.beginTime = section.cpuInterval->begin;
        }
        nodes.push_back(index);
    }
}

void EditorProfiler::addRenderGraphStats(const render::RenderGraphExecutionStats& stats)
{
    if (!frameActive_) { return; }

    // Execute can return before replacing its previous statistics.
    const auto frameStart = *currentNodes_.front().beginTime;
    const auto inFrame = [frameStart](const auto& interval) { return interval && interval->begin >= frameStart; };
    if (!stats.subsystems.empty() && inFrame(stats.subsystems.front().cpuInterval)) {
        addCpuProfileSections(stats.subsystems, {});
    }
    if (!stats.recordingBoundaries.empty() && inFrame(stats.recordingBoundaries.front().cpuInterval)) {
        addCpuProfileSections(stats.recordingBoundaries, {});
    }
    if (stats.nodes.empty()) { return; }
    if (graphGeneration_ != stats.graphGeneration) {
        clearTimingHistory();
        latestFrame_ = {};
        graphGeneration_ = stats.graphGeneration;
    }
    currentStreaming_.insert(currentStreaming_.end(), stats.streaming.begin(), stats.streaming.end());
    if (recordingTimelineFrame()) {
        std::ranges::copy_if(stats.workerIntervals, std::back_inserter(currentWorkerIntervals_),
            [frameStart](const auto& interval) { return interval.begin >= frameStart; });
    }
    currentOverflow_ |= stats.profilingOverflow;
    const size_t parent = stack_.empty() ? 0 : stack_.back();
    addCpuProfileSections(stats.preparation, "Graph preparation / ");
    const size_t group = addFinishedSection(
        parent,
        "RenderGraph GPU envelope",
        colorFromName("RenderGraph GPU envelope"),
        stats.cpuMilliseconds);
    currentNodes_[group].gpuMilliseconds = stats.gpuMilliseconds;
    currentNodes_[group].gpuTimingAvailable = stats.gpuTimingAvailable;
    currentNodes_[group].renderGraphExecutionId = stats.executionId;
    for (const render::RenderGraphNodeExecutionStat& stat : stats.nodes) {
        const size_t nodeIndex = addFinishedSection(
            group,
            stat.name + " (" + stat.type + ")",
            colorFromName(stat.type),
            stat.cpuMilliseconds);
        currentNodes_[nodeIndex].gpuMilliseconds = stat.gpuMilliseconds;
        currentNodes_[nodeIndex].gpuTimingAvailable = stat.gpuTimingAvailable;
        currentNodes_[nodeIndex].renderGraphExecutionId = stats.executionId;
        currentNodes_[nodeIndex].renderGraphNodeId = stat.id;
        currentNodes_[nodeIndex].queue = stat.queue;
        if (inFrame(stat.cpuInterval)) { currentNodes_[nodeIndex].beginTime = stat.cpuInterval->begin; }
        const auto addStage = [&](std::string_view name, const auto& interval, std::optional<uint64_t> worker) {
            if (!inFrame(interval)) { return; }
            const auto stage = addFinishedSection(nodeIndex,
                stat.cpuInterval ? std::string(name) : stat.name + " / " + std::string(name),
                colorFromName(name), interval->milliseconds());
            currentNodes_[stage].beginTime = interval->begin;
            currentNodes_[stage].cpuOnly = true;
            currentNodes_[stage].cpuWorkerThreadId = worker;
        };
        addStage("Prepare", stat.cpuPrepareInterval, std::nullopt);
        addStage(stat.cpuInterval ? "Execute" : "Record", stat.cpuExecuteInterval, stat.cpuWorkerThreadId);
        const auto& scopeInterval = stat.cpuInterval ? stat.cpuInterval : stat.cpuExecuteInterval;
        std::vector<size_t> sectionNodes;
        sectionNodes.reserve(stat.sections.size());
        for (uint32_t i = 0; i < stat.sections.size(); ++i) {
            const auto& section = stat.sections[i];
            const size_t sectionParent = section.parent < sectionNodes.size() ? sectionNodes[section.parent] : nodeIndex;
            const size_t child = addFinishedSection(sectionParent, section.name, colorFromName(section.name), section.cpuMilliseconds);
            auto& node = currentNodes_[child];
            node.gpuMilliseconds = section.gpuMilliseconds;
            node.gpuTimingAvailable = section.gpuTimingAvailable;
            node.renderGraphExecutionId = stats.executionId;
            node.renderGraphNodeId = stat.id;
            node.renderGraphSectionIndex = i;
            node.queue = section.queue;
            node.cpuOnly = section.cpuOnly;
            node.cpuThreadProfile = section.cpuThreadProfile;
            node.cpuWork = section.cpuWork;
            if (inFrame(section.cpuInterval) && scopeInterval && section.cpuInterval->begin >= scopeInterval->begin &&
                    section.cpuInterval->end <= scopeInterval->end) {
                node.beginTime = section.cpuInterval->begin;
                node.cpuWorkerThreadId = stat.cpuWorkerThreadId;
            }
            sectionNodes.push_back(child);
        }
    }
}

void EditorProfiler::updateRenderGraphGpuStats(const render::RenderGraphExecutionStats& stats)
{
    const auto captured = capturedExecutions_.find({stats.graphGeneration, stats.executionId});
    if (captured != capturedExecutions_.end()) {
        applyRenderGraphGpuStats(capturedFrames_[captured->second].nodes, stats);
        capturedExecutions_.erase(captured);
    }
    if (stats.graphGeneration != graphGeneration_) { return; }
    applyRenderGraphGpuStats(currentNodes_, stats);
    applyRenderGraphGpuStats(latestFrame_.nodes, stats);
    const auto [first, last] = historyExecutions_.equal_range(stats.executionId);
    for (auto it = first; it != last; ++it) {
        if (history_.empty() || it->second < history_.front().index) { continue; }
        const uint64_t index = it->second - history_.front().index;
        if (index >= history_.size() || history_[index].index != it->second) { continue; }
        applyRenderGraphGpuStats(history_[index].nodes, stats, [&](const Node& node, double previous) {
            if (node.scopeId >= scopes_.size()) { return; }
            const double value = sampleValue(&node, true);
            if (value == previous || (!std::isfinite(value) && !std::isfinite(previous))) { return; }
            auto& aggregate = scopes_[node.scopeId].gpu;
            aggregate.remove(previous);
            aggregate.add(value);
        });
    }
}

const EditorProfiler::Frame& EditorProfiler::displayFrame() const
{
    if (std::none_of(latestFrame_.nodes.begin(), latestFrame_.nodes.end(), [](const auto& node) {
        return node.renderGraphExecutionId != UINT64_MAX;
    })) { return latestFrame_; }
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        if (std::any_of(it->nodes.begin(), it->nodes.end(), [](const auto& node) { return node.gpuTimingAvailable; })) { return *it; }
    }
    return latestFrame_;
}

void EditorProfiler::clearHistory()
{
    clearTimingHistory();
    timelineHistory_.clear();
    timelineSelectedIndex_ = 0;
    timelineStartMs_ = 0.0;
    timelineRangeMs_ = 0.0;
}

void EditorProfiler::clearTimingHistory()
{
    history_.clear();
    historyExecutions_.clear();
    scopeTree_ = {};
    scopes_.clear();
    scopeRevision_ = 0;
    // Clear keeps the latest raw sample for display, but it is not a new
    // history sample. Remap its identities lazily if that view is requested.
    for (auto& node : latestFrame_.nodes) { node.scopeId = SIZE_MAX; }
    for (auto& source : streamingHistory_) { source.samples.clear(); }
}

EditorProfiler::Frame EditorProfiler::presentationFrame()
{
    if (scopeTree_.nodes.empty()) { registerFrameScopes(latestFrame_.nodes); }
    const auto& displayed = displayFrame();
    Frame result = scopeTree_;
    result.index = displayed.index;
    result.cpuWallMilliseconds = displayed.cpuWallMilliseconds;
    result.cpuIdleMilliseconds = displayed.cpuIdleMilliseconds;
    result.cpuEditorMilliseconds = displayed.cpuEditorMilliseconds;
    result.profilingOverflow |= displayed.profilingOverflow;
    for (auto& node : result.nodes) {
        node.cpuMilliseconds = std::numeric_limits<double>::quiet_NaN();
        node.gpuMilliseconds = 0;
        node.gpuTimingAvailable = false;
    }
    for (const auto& node : displayed.nodes) {
        if (node.scopeId >= result.nodes.size()) { continue; }
        auto& target = result.nodes[node.scopeId];
        target.cpuMilliseconds = node.cpuMilliseconds;
        target.gpuMilliseconds = node.gpuMilliseconds;
        target.gpuTimingAvailable = node.gpuTimingAvailable;
        target.cpuOnly = node.cpuOnly;
        target.cpuIdle = node.cpuIdle;
        target.cpuEditor = node.cpuEditor;
        target.renderGraphExecutionId = node.renderGraphExecutionId;
        target.renderGraphNodeId = node.renderGraphNodeId;
        target.renderGraphSectionIndex = node.renderGraphSectionIndex;
        target.queue = node.queue;
    }
    return result;
}

bool EditorProfiler::drawWindow(bool* open, const GraphicsCaptureControls& graphicsCapture)
{
    if (open != nullptr && !*open) {
        return false;
    }

    bool captureRequested = false;
    ImGui::SetNextWindowSize(ImVec2(820.0f, 560.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Profiler", open)) {
        ImGui::End();
        return false;
    }

    ImGui::BeginDisabled(!graphicsCapture.canCapture);
    if (ImGui::Button(graphicsCapture.gpuTrace ? "Export Current View GPU Trace" : "Export View Capture + GPU Trace")) {
        captureRequested = true;
    }
    ImGui::EndDisabled();

    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
        if (!graphicsCapture.sdkCompiled) {
            ImGui::SetTooltip("Nsight Graphics SDK was not available when Metallic was built.");
        } else if (!graphicsCapture.runtimeEnabled) {
            ImGui::SetTooltip("Restart Metallic with --nsight-capture to collect a capture and its replay GPU Trace.");
        } else if (graphicsCapture.capturePending) {
            ImGui::SetTooltip("An Nsight export is already pending.");
        } else if (!graphicsCapture.canCapture) {
            ImGui::SetTooltip(
                "%s",
                graphicsCapture.statusText != nullptr && graphicsCapture.statusText[0] != '\0'
                    ? graphicsCapture.statusText
                    : "The current View is not ready for capture.");
        } else {
            ImGui::SetTooltip(
                "%s", graphicsCapture.gpuTrace
                    ? "Profile the next complete View frame in the live application."
                    : "Save the next complete View frame, then collect GPU Trace from its replay. "
                      "Metrics are automatic. Editor rendering pauses during replay profiling.");
        }
    }

    ImGui::SameLine();
    if (graphicsCapture.capturePending) {
        ImGui::TextDisabled("%s", graphicsCapture.gpuTrace ? "Capturing next full frame..."
            : "Collecting capture and replay GPU Trace; rendering will pause...");
    } else if (graphicsCapture.statusText != nullptr && graphicsCapture.statusText[0] != '\0') {
        ImGui::TextDisabled("%s", graphicsCapture.statusText);
    }

    const auto drawOpenCaptureButton = [&](const char* path) {
        ImGui::SameLine();
        ImGui::PushID(path);
        if (ImGui::SmallButton("Open in Nsight")) {
            captureOpenError_.clear();
            std::string error;
            if (!openNsightCapture(graphicsCapture.nsightInstallationRoot,
                    std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(path))), error)) {
                captureOpenError_ = "Could not open capture in Nsight: ";
                captureOpenError_ += error;
            }
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetNextWindowViewport(ImGui::GetWindowViewport()->ID);
            ImGui::SetTooltip("Open this file in the Nsight Graphics installation used for capture.");
        }
        ImGui::PopID();
    };

    if (graphicsCapture.replayTracePath != nullptr && graphicsCapture.replayTracePath[0] != '\0') {
        ImGui::TextWrapped("Replay GPU Trace: %s", graphicsCapture.replayTracePath);
        if (ImGui::SmallButton("Copy GPU Trace Path")) { ImGui::SetClipboardText(graphicsCapture.replayTracePath); }
        drawOpenCaptureButton(graphicsCapture.replayTracePath);
    }
    if (graphicsCapture.replayTraceError != nullptr && graphicsCapture.replayTraceError[0] != '\0') {
        ImGui::TextWrapped("Replay collection failed (capture preserved): %s", graphicsCapture.replayTraceError);
    }

    if (graphicsCapture.capturePath != nullptr && graphicsCapture.capturePath[0] != '\0') {
        ImGui::TextWrapped("Last capture: %s", graphicsCapture.capturePath);
        ImGui::SameLine();
        if (ImGui::SmallButton("Copy Path")) {
            ImGui::SetClipboardText(graphicsCapture.capturePath);
        }
        drawOpenCaptureButton(graphicsCapture.capturePath);
    }
    if (!captureOpenError_.empty()) {
        ImGui::TextWrapped("%s", captureOpenError_.c_str());
    }
    ImGui::Separator();

    ImGui::Checkbox("Detailed", &detailed_);
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear history")) { clearHistory(); }
    const auto frame = [&] {
        auto profileScope = scope("Presentation Frame");
        return presentationFrame();
    }();
    ImGui::SameLine();
    ImGui::TextDisabled("%zu / %zu frames", history_.size(), kProfilerHistorySize);
    const bool hasGpu = std::any_of(frame.nodes.begin(), frame.nodes.end(), [](const auto& node) { return node.gpuTimingAvailable; });
    if (hasGpu) { ImGui::TextDisabled("GPU completed: editor frame %llu (%llu frames behind)",
        static_cast<unsigned long long>(frame.index), static_cast<unsigned long long>(latestFrame_.index - frame.index)); }
    else { ImGui::TextDisabled("GPU queries pending / unavailable"); }
    ImGui::TextDisabled("GPU envelope covers RenderGraph; editor UI and presentation are outside this interval.");
    ImGui::TextDisabled("Frame CPU excludes Idle waits, pacing and Editor UI. Other CPU scopes retain inclusive wall time.");
    if (render::profiling::NsightGraphicsCapture::vulkanInjectionActive()) {
        ImGui::TextColored(ImVec4(1, .65f, .2f, 1),
            "Graphics Capture is active; live timings include capture overhead. Measure a separate baseline without injection.");
    }
    if (frame.profilingOverflow) { ImGui::TextColored(ImVec4(1, .65f, .2f, 1), "Profiler scope/display budget exceeded; some entries may be unavailable."); }
    ImGui::SetNextItemWidth(std::max(180.0f, ImGui::GetContentRegionAvail().x - 65.0f));
    ImGui::InputTextWithHint("##ProfilerFilter", "Filter scope / path / streaming asset (case-insensitive)", scopeFilter_, sizeof(scopeFilter_));
    ImGui::SameLine();
    if (ImGui::Button("Clear")) { scopeFilter_[0] = '\0'; }
    const ScopeFilter filter(frame, scopeFilter_);
    if (ImGui::BeginTabBar("ProfilerTabs")) {
        if (ImGui::BeginTabItem("Table")) {
            auto profileScope = scope("Profiler Table");
            drawProfilerTable(frame, *this, detailed_, filter);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("BarChart")) {
            drawTimingCharts(frame, *this, chartMetric_, chartPath_, false, filter);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("LineChart")) {
            drawTimingCharts(frame, *this, chartMetric_, chartPath_, true, filter);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("PieChart")) {
            ImGui::TextDisabled("CPU wall-time sections, including Idle and Editor UI; GPU intervals can overlap.");
            drawPieChart(displayFrame(), ScopeFilter(displayFrame(), scopeFilter_));
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Streaming")) {
            ImGui::BeginChild("StreamingScroll", ImVec2(0, 0));
            drawStreaming(streamingHistory_, selectedStream_, streamingShowBudget_, scopeFilter_);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("timeline chart")) {
            auto profileScope = scope("Profiler Timeline Chart");
            drawTimelineChart();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::End();
    return captureRequested;
}

void EditorProfiler::drawTimelineChart()
{
    const auto fit = [&] {
        timelineStartMs_ = 0.0;
        timelineRangeMs_ = 0.0;
    };
    if (ImGui::Button(timelineRecording_ ? "Stop Recording###TimelineRecord" : "Record###TimelineRecord")) {
        timelineRecording_ = !timelineRecording_;
        if (timelineRecording_ && !timelineHistory_.empty() && timelineSelectedIndex_ != timelineHistory_.size() - 1) {
            timelineSelectedIndex_ = timelineHistory_.size() - 1;
            fit();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Fit")) { fit(); }
    ImGui::SameLine();
    ImGui::TextDisabled("Wheel to zoom  |  Middle drag to pan and scroll  |  Shift+wheel or wheel over scrollbar to scroll");

    if (timelineHistory_.empty()) {
        ImGui::TextDisabled("%s", timelineRecording_ ? "Waiting for a completed CPU frame." : "Press Record to capture CPU frames.");
        return;
    }
    if (const auto selected = drawTimelineHistory(timelineHistory_, timelineSelectedIndex_)) {
        timelineRecording_ = false;
        timelineSelectedIndex_ = *selected;
        fit();
    }
    const auto& frame = timelineHistory_[timelineSelectedIndex_];
    ImGui::Text("Editor frame %llu", static_cast<unsigned long long>(frame.index));
    ImGui::SameLine();
    ImGui::TextDisabled("Wall %.2f ms   CPU %.2f ms", frame.cpuWallMilliseconds, frame.nodes.front().cpuMilliseconds);
    if (frame.workerIntervals.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("No render worker samples");
    }
    drawTimelineScopes(frame, timelineStartMs_, timelineRangeMs_);
}

size_t EditorProfiler::beginSection(std::string_view name, uint32_t color)
{
    const size_t parent = stack_.empty() ? 0 : stack_.back();
    const size_t nodeIndex = currentNodes_.size();
    currentNodes_.push_back(Node{
        .name = std::string(name),
        .color = color == 0 ? colorFromName(name) : color,
        .parent = parent,
        .beginTime = Clock::now(),
    });
    if (nodeIndex != parent && parent < currentNodes_.size()) {
        currentNodes_[parent].children.push_back(nodeIndex);
    }
    stack_.push_back(nodeIndex);
    return nodeIndex;
}

void EditorProfiler::endSection(size_t nodeIndex)
{
    if (!frameActive_ || nodeIndex >= currentNodes_.size()) {
        return;
    }

    const auto now = Clock::now();
    currentNodes_[nodeIndex].cpuMilliseconds =
        std::chrono::duration<double, std::milli>(now - *currentNodes_[nodeIndex].beginTime).count();
    if (!stack_.empty() && stack_.back() == nodeIndex) {
        stack_.pop_back();
    }
}

size_t EditorProfiler::addFinishedSection(
    size_t parent,
    std::string name,
    uint32_t color,
    double cpuMilliseconds)
{
    const size_t nodeIndex = currentNodes_.size();
    currentNodes_.push_back(Node{
        .name = std::move(name),
        .color = color,
        .cpuMilliseconds = cpuMilliseconds,
        .parent = parent,
    });
    if (parent < currentNodes_.size()) {
        currentNodes_[parent].children.push_back(nodeIndex);
    }
    return nodeIndex;
}

void EditorProfiler::endFrame()
{
    if (!frameActive_) {
        return;
    }

    // The UI can toggle recording mid-frame. Keep only frames captured from the start.
    const bool recordTimelineFrame = recordingTimelineFrame();
    rhiCapture_.reset();
    currentOverflow_ |= currentRhiIntervals_.size() == kProfilerRHIIntervalLimit;
    while (!stack_.empty()) {
        endSection(stack_.back());
    }

    // Excluded scopes include their descendants. Count each outermost interval once,
    // assigning mixed nesting to its outer category instead of subtracting it twice.
    double idleMilliseconds = 0.0;
    double editorMilliseconds = 0.0;
    const auto excludedTime = [&](auto&& self, size_t index) -> void {
        const Node& node = currentNodes_[index];
        if (node.cpuIdle) { idleMilliseconds += node.cpuMilliseconds; return; }
        if (node.cpuEditor) { editorMilliseconds += node.cpuMilliseconds; return; }
        for (size_t child : node.children) { self(self, child); }
    };
    const double wallMilliseconds = currentNodes_[0].cpuMilliseconds;
    excludedTime(excludedTime, 0);
    // External duration samples can exceed the local measured interval.
    currentNodes_[0].cpuMilliseconds = std::max(wallMilliseconds - idleMilliseconds - editorMilliseconds, 0.0);

    if (capturing_) {
        if (capturedFrames_.size() >= 60000) { captureOverflow_ = true; capturing_ = false; }
        else {
            const size_t index = capturedFrames_.size();
            capturedFrames_.push_back({currentNodes_, frameIndex_, currentOverflow_, currentStreaming_,
                wallMilliseconds, idleMilliseconds, editorMilliseconds});
            for (const auto& node : currentNodes_) {
                if (node.renderGraphExecutionId != UINT64_MAX) {
                    capturedExecutions_[{graphGeneration_, node.renderGraphExecutionId}] = index;
                }
            }
        }
    }
    const auto hasGraph = [](const auto& nodes) {
        return std::any_of(nodes.begin(), nodes.end(), [](const auto& node) { return node.renderGraphExecutionId != UINT64_MAX; });
    };
    if (hasGraph(latestFrame_.nodes) && !hasGraph(currentNodes_)) { clearTimingHistory(); }
    latestFrame_.index = frameIndex_++;
    latestFrame_.profilingOverflow = currentOverflow_;
    // Remove sources no longer present, including a switch to a non-streaming scene.
    std::erase_if(streamingHistory_, [&](const auto& source) {
        return std::none_of(currentStreaming_.begin(), currentStreaming_.end(), [&](const auto& sample) {
            return sample.passName == source.passName && sample.assetPath == source.assetPath && sample.generation == source.generation;
        });
    });
    for (auto& sample : currentStreaming_) {
        auto it = std::find_if(streamingHistory_.begin(), streamingHistory_.end(), [&](const auto& source) {
            return source.passName == sample.passName && source.assetPath == sample.assetPath && source.generation == sample.generation;
        });
        if (it == streamingHistory_.end()) {
            streamingHistory_.push_back({sample.passName, sample.assetPath, sample.generation, {}});
            it = std::prev(streamingHistory_.end());
        }
        auto& samples = it->samples;
        if (!samples.empty() && sample.frameIndex < samples.back().frameIndex) { samples.clear(); }
        if (!samples.empty() && sample.frameIndex == samples.back().frameIndex) { samples.back() = std::move(sample); }
        else { samples.push_back(std::move(sample)); }
        if (samples.size() > kProfilerHistorySize) { samples.erase(samples.begin()); }
    }
    latestFrame_.cpuWallMilliseconds = wallMilliseconds;
    latestFrame_.cpuIdleMilliseconds = idleMilliseconds;
    latestFrame_.cpuEditorMilliseconds = editorMilliseconds;
    latestFrame_.nodes = currentNodes_;
    if (recordTimelineFrame) {
        timelineHistory_.push_back({
            .nodes = latestFrame_.nodes,
            .index = latestFrame_.index,
            .profilingOverflow = latestFrame_.profilingOverflow,
            .cpuWallMilliseconds = wallMilliseconds,
            .cpuIdleMilliseconds = idleMilliseconds,
            .cpuEditorMilliseconds = editorMilliseconds,
            .workerIntervals = currentWorkerIntervals_,
            .rhiIntervals = currentRhiIntervals_,
        });
        if (timelineHistory_.size() > kProfilerHistorySize) { timelineHistory_.pop_front(); }
        timelineSelectedIndex_ = timelineHistory_.size() - 1;
    }
    registerFrameScopes(latestFrame_.nodes);
    addHistoryFrame(latestFrame_);
    history_.push_back(latestFrame_);
    if (history_.size() > kProfilerHistorySize) {
        removeHistoryFrame(history_.front());
        history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(history_.size() - kProfilerHistorySize));
    }

    frameActive_ = false;
    METALLIC_TRACY_FRAME_MARK();
    currentNodes_.clear();
    stack_.clear();
}

uint32_t EditorProfiler::colorFromName(std::string_view name)
{
    uint32_t hash = 2166136261u;
    for (char c : name) {
        hash ^= static_cast<uint8_t>(c);
        hash *= 16777619u;
    }

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    ImGui::ColorConvertHSVtoRGB(static_cast<float>(hash % 360u) / 360.0f, 0.58f, 0.88f, r, g, b);
    return (static_cast<uint32_t>(r * 255.0f) << 24u) |
        (static_cast<uint32_t>(g * 255.0f) << 16u) |
        (static_cast<uint32_t>(b * 255.0f) << 8u) |
        0xffu;
}

} // namespace metallic
