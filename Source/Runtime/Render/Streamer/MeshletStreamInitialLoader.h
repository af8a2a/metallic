#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace metallic::render {

enum class InitialLoadState : uint8_t {
    Idle = 0,
    LoadingMetadata,
    LoadingRoots,
    Cancelling,
    Cancelled,
    Ready,
    Failed,
};

struct MeshletStreamInitialLoadStats {
    uint64_t pumpCalls = 0;
    uint64_t batches = 0;
    uint64_t batchesCompleted = 0;
    uint64_t cancelledBatches = 0;
    uint64_t uploadBytes = 0;
    double pumpMilliseconds = 0.0;
    double maxStepMilliseconds = 0.0;
    double gpuWaitMilliseconds = 0.0;
};

struct MeshletStreamInitialLoadProgress {
    InitialLoadState state = InitialLoadState::Idle;
    bool metadataOnly = false;
    bool metadataReady = false;
    bool gpuBatchInFlight = false;
    bool cancelRequested = false;
    uint32_t completedResources = 0;
    uint32_t requiredResources = 0;
    uint64_t uploadedBytes = 0;
    uint64_t metadataUploadedBytes = 0;
    uint64_t metadataTotalBytes = 0;
    uint64_t batchesSubmitted = 0;
    uint64_t batchesCompleted = 0;
    uint64_t pumpCalls = 0;
    double elapsedMilliseconds = 0.0;
    double totalMainThreadMilliseconds = 0.0;
    double maxMainThreadStallMilliseconds = 0.0;
    double gpuWaitMilliseconds = 0.0;
    double fraction = 0.0;
    std::string errorMessage;
};

struct StreamLoadStageTimings {
    bool active = false;
    bool hasFirstReady = false;
    bool hasConverged = false;
    double requestToFirstReadyMilliseconds = 0.0;
    double firstReadyToConvergedMilliseconds = 0.0;
    double requestToConvergedMilliseconds = 0.0;
    double maxMainThreadStallMilliseconds = 0.0;
    uint64_t batchesSubmitted = 0;
    uint64_t batchesCompleted = 0;
    uint64_t uploadedBytes = 0;

    double loadingSeconds() const noexcept { return requestToFirstReadyMilliseconds / 1000.0; }
};

// A serial, completion-driven queue for a new stream's mandatory root resources.
// Call before graph recording starts using that stream. Interactive callers use
// step() with bounded MeshletStreamInitialLoadBatchLimits and non-blocking GPU
// polling so the main thread stays responsive, reports progress, and supports
// cancellation. Already-accepted GPU work is drained before teardown or reset.
class MeshletStreamInitialLoader {
public:
    static constexpr uint64_t kDefaultGPUWaitTimeoutNanoseconds = 30'000'000'000ull;

    MeshletStreamInitialLoader() = default;
    ~MeshletStreamInitialLoader();

    MeshletStreamInitialLoader(const MeshletStreamInitialLoader&) = delete;
    MeshletStreamInitialLoader& operator=(const MeshletStreamInitialLoader&) = delete;

    Result<> initialize(Device& device, std::string& log);
    bool initialized() const noexcept { return device_ != nullptr && commands_ != nullptr; }

    // Non-blocking / budget-bounded incremental step. Limits each recorded batch
    // with `limits`, never waits on GPU completion beyond `budgetMilliseconds`
    // (or polls non-blockingly when `waitForGpuWithinBudget` is false), and honors
    // requestCancel() by refusing new submissions while draining accepted GPU work.
    Result<> step(MeshletStreamRuntime& runtime, double budgetMilliseconds,
        bool& complete, std::string& log, bool metadataOnly = false,
        const MeshletStreamInitialLoadBatchLimits& limits = MeshletStreamInitialLoadBatchLimits::interactive(),
        bool waitForGpuWithinBudget = true);

    // Blocking-batch convenience entry point for non-interactive callers: submits
    // and awaits each batch to completion until ready or budgetMilliseconds elapses.
    // Interactive callers should use step() or StreamerSubsystem::pumpInitialLoads().
    Result<> pump(MeshletStreamRuntime& runtime, double budgetMilliseconds,
        bool& complete, std::string& log, bool metadataOnly = false);

    // Idempotent cancellation signal. Prevents any subsequent batch submission;
    // any already-accepted GPU batch finishes before transitioning to Cancelled.
    void requestCancel() noexcept;
    bool cancelRequested() const noexcept { return cancelRequested_.load(std::memory_order_acquire); }
    bool gpuBatchInFlight() const noexcept { return inFlight_; }
    InitialLoadState state() const noexcept { return state_; }

    // Cancels unsubmitted work, drains only already-accepted GPU work within
    // timeoutNanoseconds, and transitions to Cancelled.
    Result<> cancelAndDrain(std::string& log, uint64_t timeoutNanoseconds = kDefaultGPUWaitTimeoutNanoseconds);

    void setGpuWaitTimeoutNanoseconds(uint64_t timeoutNanoseconds) noexcept { gpuWaitTimeoutNanoseconds_ = timeoutNanoseconds; }
    uint64_t gpuWaitTimeoutNanoseconds() const noexcept { return gpuWaitTimeoutNanoseconds_; }
    void setExternalWait(std::optional<SemaphoreSubmitDesc> wait) noexcept { externalWait_ = wait; }

    MeshletStreamInitialLoadProgress progress(const MeshletStreamRuntime* runtime = nullptr,
        bool metadataOnly = false) const;
    Result<> reset();
    const MeshletStreamInitialLoadStats& stats() const { return stats_; }

private:
    enum class InFlightPollStatus : uint8_t {
        Completed = 0,
        StillRunning,
        TimedOut,
        DeviceLost,
    };

    Result<> recordAndSubmitBatch(MeshletStreamRuntime& runtime,
        const MeshletStreamInitialLoadBatchLimits& limits, std::string& log);
    InFlightPollStatus pollOrWaitInFlight(double waitBudgetMilliseconds, bool allowWait, std::string& log);
    Result<> retireCompletedInFlight(MeshletStreamRuntime& runtime, bool metadataOnly,
        bool& readyOut, bool& progressedOut, std::string& log);

    Device* device_ = nullptr;
    Queue* queue_ = nullptr;
    StreamingUploads uploads_;
    QueueSubmissionTracker submissions_;
    RenderFrameContext frame_;
    std::unique_ptr<CommandPool> commandPool_;
    std::unique_ptr<CommandBuffer> commands_;
    uint64_t frameIndex_ = 0;
    InitialLoadState state_ = InitialLoadState::Idle;
    std::atomic<bool> cancelRequested_{false};
    bool inFlight_ = false;
    bool loadStarted_ = false;
    std::chrono::steady_clock::time_point loadStartedAt_{};
    std::chrono::steady_clock::time_point inFlightSubmittedAt_{};
    uint64_t inFlightMetadataBytesBefore_ = 0;
    uint64_t inFlightResidencyUploadBytes_ = 0;
    uint32_t inFlightClasBuiltClusters_ = 0;
    uint32_t inFlightClasMovedClusters_ = 0;
    uint32_t inFlightCompletedPagesBefore_ = 0;
    uint64_t gpuWaitTimeoutNanoseconds_ = kDefaultGPUWaitTimeoutNanoseconds;
    std::optional<SemaphoreSubmitDesc> externalWait_;
    std::string lastError_;
    MeshletStreamInitialLoadStats stats_;
};

} // namespace metallic::render
