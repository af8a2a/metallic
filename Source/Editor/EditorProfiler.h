#pragma once

#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"

#include <chrono>
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace metallic {

class EditorProfiler {
public:
    using Clock = std::chrono::steady_clock;

    struct GraphicsCaptureControls {
        bool sdkCompiled = false;
        bool runtimeEnabled = false;
        bool canCapture = false;
        bool capturePending = false;
        bool gpuTrace = false;
        const char* statusText = "";
        const char* capturePath = "";
        const char* replayTracePath = "";
        const char* replayTraceError = "";
        std::filesystem::path nsightInstallationRoot;
    };

    struct Node {
        std::string name;
        uint32_t color = 0;
        double cpuMilliseconds = 0.0;
        double gpuMilliseconds = 0.0;
        bool gpuTimingAvailable = false;
        bool cpuOnly = false;
        bool cpuIdle = false;
        bool cpuEditor = false;
        uint64_t renderGraphExecutionId = UINT64_MAX;
        uint32_t renderGraphNodeId = UINT32_MAX;
        uint32_t renderGraphSectionIndex = UINT32_MAX;
        render::QueueType queue = render::QueueType::Graphics;
        size_t parent = 0;
        size_t scopeId = SIZE_MAX;
        std::vector<size_t> children;
        // Duration-only imports have no position on the CPU timeline.
        std::optional<Clock::time_point> beginTime;
        std::optional<uint64_t> cpuWorkerThreadId;
        std::shared_ptr<const render::CPUThreadProfile> cpuThreadProfile;
        std::vector<render::CPUProfileWorkCounter> cpuWork;
    };

    struct Frame {
        std::vector<Node> nodes;
        uint64_t index = 0;
        bool profilingOverflow = false;
        std::vector<render::SceneStreamingProfile> streaming;
        // Frame CPU excludes outermost idle/editor scopes. Other nodes remain inclusive.
        double cpuWallMilliseconds = 0.0;
        double cpuIdleMilliseconds = 0.0;
        double cpuEditorMilliseconds = 0.0;
        std::vector<render::RenderGraphWorkerInterval> workerIntervals;
        std::vector<render::profiling::RHICPUInterval> rhiIntervals;
    };

    struct StreamingHistory {
        std::string passName;
        std::string assetPath;
        uint64_t generation = 0;
        std::vector<render::SceneStreamingProfile> samples;
    };

    struct Aggregate {
        double average = 0.0;
        double minimum = 0.0;
        double maximum = 0.0;
        size_t count = 0;
    };

    struct HistoryStatistics {
        Aggregate cpu;
        Aggregate gpu;
    };

    HistoryStatistics historyStatistics(size_t scopeId) const;

    // Latest completed GPU sample keeps CPU/GPU rows on the same execution.
    const Frame& displayFrame() const;
    // Stable UI topology; absent samples are NaN, never injected into raw history/captures.
    Frame presentationFrame();
    void clearHistory();
    const std::vector<Frame>& history() const { return history_; }
    const std::deque<Frame>& timelineHistory() const { return timelineHistory_; }
    const std::vector<StreamingHistory>& streamingHistory() const { return streamingHistory_; }

    class FrameScope {
    public:
        FrameScope() = default;
        explicit FrameScope(EditorProfiler* profiler);
        ~FrameScope();

        FrameScope(FrameScope&& other) noexcept;
        FrameScope& operator=(FrameScope&& other) noexcept;

        FrameScope(const FrameScope&) = delete;
        FrameScope& operator=(const FrameScope&) = delete;

    private:
        EditorProfiler* profiler_ = nullptr;
    };

    class Scope {
    public:
        Scope() = default;
        Scope(EditorProfiler* profiler, size_t nodeIndex);
        ~Scope();

        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&& other) noexcept;

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        EditorProfiler* profiler_ = nullptr;
        size_t nodeIndex_ = 0;
    };

    // Capture is independent of the bounded UI history. Late GPU results update
    // only the matching generation/execution; never copy a previous frame's GPU time.
    void beginCapture();
    void endCapture() { capturing_ = false; }
    const std::vector<Frame>& capturedFrames() const { return capturedFrames_; }
    bool captureOverflow() const { return captureOverflow_; }
    uint64_t nextFrameIndex() const { return frameIndex_; }
    FrameScope beginFrame();
    bool recordingTimelineFrame() const { return timelineRecording_ && rhiCapture_.has_value(); }
    Scope scope(std::string_view name, uint32_t color = 0);
    // CPU wall time spent waiting; retained in inclusive parent timings.
    Scope idleScope(std::string_view name);
    // Editor UI overhead is visible separately but excluded from Frame CPU cost.
    Scope editorScope(std::string_view name);
    void addIdleSample(std::string_view name, double milliseconds, std::optional<Clock::time_point> beginTime = std::nullopt);
    void addCpuProfile(const std::vector<render::RenderGraphProfileSection>& sections);
    void addRenderGraphStats(const render::RenderGraphExecutionStats& stats);
    void updateRenderGraphGpuStats(const render::RenderGraphExecutionStats& stats);
    bool drawWindow(bool* open, const GraphicsCaptureControls& graphicsCapture);

private:
    void drawTimelineChart();
    void clearTimingHistory();
    void addCpuProfileSections(std::span<const render::RenderGraphProfileSection> sections, std::string_view prefix);
    size_t beginSection(std::string_view name, uint32_t color);
    void endSection(size_t nodeIndex);
    size_t addFinishedSection(size_t parent, std::string name, uint32_t color, double cpuMilliseconds);
    void endFrame();

    struct SampleAggregate {
        double sum = 0.0;
        std::multiset<double> values;

        void add(double value);
        void remove(double value);
        Aggregate statistics() const;
    };

    struct ScopeEntry {
        std::unordered_map<std::string, std::vector<size_t>> children;
        uint64_t occurrenceRevision = 0;
        size_t occurrences = 0;
        SampleAggregate cpu;
        SampleAggregate gpu;
    };

    void registerFrameScopes(std::vector<Node>& nodes);
    void addHistoryFrame(const Frame& frame);
    void removeHistoryFrame(const Frame& frame);

    static uint32_t colorFromName(std::string_view name);

    bool capturing_ = false, captureOverflow_ = false;
    std::vector<Frame> capturedFrames_;
    std::map<std::pair<uint64_t, uint64_t>, size_t> capturedExecutions_;
    bool frameActive_ = false;
    std::vector<Node> currentNodes_;
    std::vector<render::RenderGraphWorkerInterval> currentWorkerIntervals_;
    std::vector<render::profiling::RHICPUInterval> currentRhiIntervals_;
    std::optional<render::profiling::RHICPUProfileCapture> rhiCapture_;
    std::vector<size_t> stack_;
    Frame latestFrame_;
    Frame scopeTree_;
    std::vector<ScopeEntry> scopes_;
    uint64_t scopeRevision_ = 0;
    std::multimap<uint64_t, uint64_t> historyExecutions_;
    std::vector<Frame> history_;
    uint64_t frameIndex_ = 0;
    uint64_t graphGeneration_ = UINT64_MAX;
    bool currentOverflow_ = false;
    bool detailed_ = false;
    bool timelineRecording_ = false;
    std::deque<Frame> timelineHistory_;
    size_t timelineSelectedIndex_ = 0;
    double timelineStartMs_ = 0.0;
    double timelineRangeMs_ = 0.0;
    char scopeFilter_[256]{};
    bool streamingShowBudget_ = false;
    int chartMetric_ = 1;
    std::vector<std::string> chartPath_;
    std::string selectedStream_;
    std::string captureOpenError_;
    std::vector<render::SceneStreamingProfile> currentStreaming_;
    std::vector<StreamingHistory> streamingHistory_;
};

} // namespace metallic
