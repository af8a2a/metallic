#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Streamer/MeshletStreamInitialLoader.h"

#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace metallic::render {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMilliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint64_t elapsedNanoseconds(Clock::time_point start)
{
    const auto delta = Clock::now() - start;
    return delta > Clock::duration::zero()
        ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count())
        : 0ull;
}

struct AccumulatedTimer {
    double& totalMilliseconds;
    double* maxMilliseconds = nullptr;
    Clock::time_point start = Clock::now();

    ~AccumulatedTimer()
    {
        const double ms = elapsedMilliseconds(start);
        totalMilliseconds += ms;
        if (maxMilliseconds != nullptr) {
            *maxMilliseconds = std::max(*maxMilliseconds, ms);
        }
    }
};

} // namespace

MeshletStreamInitialLoader::~MeshletStreamInitialLoader()
{
    (void)reset();
}

Result<> MeshletStreamInitialLoader::initialize(Device& device, std::string& log)
{
    log.clear();
    if (device_ != nullptr) {
        if (device_ == &device && commands_ != nullptr) { return {}; }
        log = "Initial geometry loader is already initialized for another device";
        return makeError(Error::InvalidArgument);
    }
    queue_ = device.getQueue(QueueType::Graphics);
    if (queue_ == nullptr) {
        log = "Initial geometry loader requires a graphics queue";
        return makeError(Error::Unsupported);
    }
    auto result = submissions_.initialize(device, *queue_);
    if (result) {
        result = device.createCommandPool(*queue_).transform([&](auto pool) {
            commandPool_ = std::move(pool);
        });
    }
    if (result) {
        result = commandPool_->createCommandBuffer().transform([&](auto commands) {
            commands_ = std::move(commands);
        });
    }
    if (result) { result = uploads_.initialize(device, log, 1); }
    if (!result) {
        if (log.empty()) {
            log = std::string("Initial geometry loader initialization failed: ") + resultToString(result);
        }
        (void)reset();
        return result;
    }
    device_ = &device;
    return {};
}

void MeshletStreamInitialLoader::requestCancel() noexcept
{
    cancelRequested_.store(true, std::memory_order_release);
    if (inFlight_ && state_ != InitialLoadState::Failed) {
        state_ = InitialLoadState::Cancelling;
    }
}

Result<> MeshletStreamInitialLoader::recordAndSubmitBatch(MeshletStreamRuntime& runtime,
    const MeshletStreamInitialLoadBatchLimits& limits, std::string& log)
{
    const auto fail = [&](Result<> result, const char* phase) {
        uploads_.endFrame();
        frame_.cancel();
        state_ = InitialLoadState::Failed;
        log = std::string("Initial geometry loading ") + phase + " failed: " + resultToString(result);
        lastError_ = log;
        return result;
    };

    auto result = frame_.begin(++frameIndex_, gpuWaitTimeoutNanoseconds_);
    if (!result) { return fail(result, "frame begin"); }
    result = commandPool_->reset();
    if (!result) { return fail(result, "command pool reset"); }
    result = commands_->begin(frame_.submissionContext());
    if (!result) { return fail(result, "command buffer begin"); }
    result = uploads_.beginFrame(frame_);
    if (!result) { return fail(result, "upload frame begin"); }

    inFlightMetadataBytesBefore_ = runtime.immutableMetadataUploadedBytes();
    inFlightCompletedPagesBefore_ = runtime.sceneReadiness().completedPages;
    result = runtime.cmdLoadInitialResources(*commands_, *uploads_.streamer(), [&] {
        return uploads_.flush(*commands_);
    }, limits);
    if (!result) { return fail(result, "root resource recording"); }

    const auto residency = runtime.residency().stats();
    const auto clas = runtime.clasPool() ? runtime.clasPool()->stats() : MeshletStreamCLASPoolStats{};
    inFlightResidencyUploadBytes_ = residency.frameUploadBytes;
    inFlightClasBuiltClusters_ = clas.frameBuiltClusterCount;
    inFlightClasMovedClusters_ = clas.frameMovedClusterCount;

    uploads_.endFrame();
    result = commands_->end();
    if (!result) { return fail(result, "command buffer end"); }

    CommandBuffer* batch[] = {commands_.get()};
    QueueSubmitDesc submitDesc{.commandBuffers = batch};
    SemaphoreSubmitDesc waitCopy{};
    if (externalWait_ && externalWait_->semaphore != nullptr) {
        waitCopy = *externalWait_;
        submitDesc.waitSemaphores = {&waitCopy, 1};
    }
    // submit closes this frame's submission window. CLAS size readback and
    // relocation depend on its aggregate completion being published here.
    result = submissions_.submit(submitDesc, frame_);
    if (!result) { return fail(result, "queue submission"); }

    inFlight_ = true;
    inFlightSubmittedAt_ = Clock::now();
    ++stats_.batches;
    return {};
}

MeshletStreamInitialLoader::InFlightPollStatus MeshletStreamInitialLoader::pollOrWaitInFlight(
    double waitBudgetMilliseconds, bool allowWait, std::string& log)
{
    if (!inFlight_ || frame_.completion().isComplete()) {
        return InFlightPollStatus::Completed;
    }
    const uint64_t sinceSubmitNs = elapsedNanoseconds(inFlightSubmittedAt_);
    if (gpuWaitTimeoutNanoseconds_ > 0 && sinceSubmitNs >= gpuWaitTimeoutNanoseconds_) {
        log = "Initial geometry loading GPU completion timed out after " +
            std::to_string(gpuWaitTimeoutNanoseconds_ / 1'000'000ull) + " ms";
        return InFlightPollStatus::TimedOut;
    }
    if (!allowWait || waitBudgetMilliseconds <= 0.0) {
        return InFlightPollStatus::StillRunning;
    }

    uint64_t waitNs = static_cast<uint64_t>(std::max(waitBudgetMilliseconds, 0.0) * 1'000'000.0);
    if (gpuWaitTimeoutNanoseconds_ > 0) {
        const uint64_t remainingTimeoutNs = gpuWaitTimeoutNanoseconds_ - sinceSubmitNs;
        waitNs = std::min(waitNs, remainingTimeoutNs);
    }
    Result<> waitResult;
    {
        const AccumulatedTimer waitTimer{stats_.gpuWaitMilliseconds};
        waitResult = frame_.wait(waitNs);
    }
    if (waitResult) {
        return InFlightPollStatus::Completed;
    }
    if (hasError(waitResult, Error::DeviceLost)) {
        log = std::string("Initial geometry loading GPU wait failed: ") + resultToString(waitResult);
        return InFlightPollStatus::DeviceLost;
    }
    if (frame_.completion().isComplete()) {
        return InFlightPollStatus::Completed;
    }
    if (gpuWaitTimeoutNanoseconds_ > 0 && elapsedNanoseconds(inFlightSubmittedAt_) >= gpuWaitTimeoutNanoseconds_) {
        log = "Initial geometry loading GPU completion timed out after " +
            std::to_string(gpuWaitTimeoutNanoseconds_ / 1'000'000ull) + " ms";
        return InFlightPollStatus::TimedOut;
    }
    return InFlightPollStatus::StillRunning;
}

Result<> MeshletStreamInitialLoader::retireCompletedInFlight(MeshletStreamRuntime& runtime, bool metadataOnly,
    bool& readyOut, bool& progressedOut, std::string& log)
{
    readyOut = false;
    progressedOut = false;
    auto retired = frame_.reset();
    if (!retired) {
        state_ = InitialLoadState::Failed;
        log = std::string("Initial geometry loader frame retirement failed: ") + resultToString(retired);
        lastError_ = log;
        return retired;
    }
    inFlight_ = false;
    ++stats_.batchesCompleted;
    const uint64_t metadataUploadedBytes = runtime.immutableMetadataUploadedBytes() >= inFlightMetadataBytesBefore_
        ? runtime.immutableMetadataUploadedBytes() - inFlightMetadataBytesBefore_
        : 0;
    stats_.uploadBytes += inFlightResidencyUploadBytes_ + metadataUploadedBytes;

    const auto nextReadiness = runtime.sceneReadiness();
    readyOut = metadataOnly ? runtime.immutableMetadataReady() : nextReadiness.ready;
    progressedOut = metadataUploadedBytes != 0 || inFlightResidencyUploadBytes_ != 0 ||
        inFlightClasBuiltClusters_ != 0 || inFlightClasMovedClusters_ != 0 ||
        nextReadiness.completedPages != inFlightCompletedPagesBefore_;
    return {};
}

Result<> MeshletStreamInitialLoader::step(MeshletStreamRuntime& runtime,
    double budgetMilliseconds, bool& complete, std::string& log, bool metadataOnly,
    const MeshletStreamInitialLoadBatchLimits& limits, bool waitForGpuWithinBudget)
{
    log.clear();
    complete = false;
    if (!device_ || !queue_ || !commands_ || !runtime.ready() || !limits.valid() ||
        !std::isfinite(budgetMilliseconds) || budgetMilliseconds < 0.0) {
        log = "Initial geometry loader requires initialized resources, valid batch limits, and a finite non-negative budget";
        return makeError(Error::InvalidArgument);
    }
    ++stats_.pumpCalls;
    const AccumulatedTimer stepTimer{stats_.pumpMilliseconds, &stats_.maxStepMilliseconds};
    if (!loadStarted_) {
        loadStarted_ = true;
        loadStartedAt_ = stepTimer.start;
    }

    const auto finishHandoff = [&]() -> Result<> {
        auto result = frame_.reset();
        if (!result) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader frame retirement failed: ") + resultToString(result);
            lastError_ = log;
            return result;
        }
        state_ = InitialLoadState::Ready;
        complete = true;
        return {};
    };

    const auto remainingBudgetMs = [&]() {
        return std::max(0.0, budgetMilliseconds - elapsedMilliseconds(stepTimer.start));
    };

    if (cancelRequested()) {
        if (inFlight_) {
            state_ = InitialLoadState::Cancelling;
            const auto status = pollOrWaitInFlight(remainingBudgetMs(), waitForGpuWithinBudget, log);
            if (status == InFlightPollStatus::DeviceLost) {
                state_ = InitialLoadState::Failed;
                lastError_ = log;
                return makeError(Error::DeviceLost);
            }
            if (status == InFlightPollStatus::TimedOut) {
                state_ = InitialLoadState::Failed;
                lastError_ = log;
                return makeError(Error::Failure);
            }
            if (status == InFlightPollStatus::StillRunning) {
                return {};
            }
            bool ignoredReady = false;
            bool ignoredProgressed = false;
            if (auto retired = retireCompletedInFlight(runtime, metadataOnly, ignoredReady, ignoredProgressed, log); !retired) {
                return retired;
            }
            ++stats_.cancelledBatches;
        }
        if (auto resetResult = frame_.reset(); !resetResult) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader cancellation reset failed: ") + resultToString(resetResult);
            lastError_ = log;
            return resetResult;
        }
        state_ = InitialLoadState::Cancelled;
        return {};
    }

    while (true) {
        if (inFlight_) {
            const auto status = pollOrWaitInFlight(remainingBudgetMs(), waitForGpuWithinBudget, log);
            if (status == InFlightPollStatus::DeviceLost) {
                state_ = InitialLoadState::Failed;
                lastError_ = log;
                return makeError(Error::DeviceLost);
            }
            if (status == InFlightPollStatus::TimedOut) {
                state_ = InitialLoadState::Failed;
                lastError_ = log;
                return makeError(Error::Failure);
            }
            if (status == InFlightPollStatus::StillRunning) {
                state_ = runtime.immutableMetadataReady()
                    ? InitialLoadState::LoadingRoots : InitialLoadState::LoadingMetadata;
                return {};
            }
            bool ready = false;
            bool progressed = false;
            if (auto retired = retireCompletedInFlight(runtime, metadataOnly, ready, progressed, log); !retired) {
                return retired;
            }
            if (ready) {
                state_ = InitialLoadState::Ready;
                complete = true;
                return {};
            }
            if (!progressed || elapsedMilliseconds(stepTimer.start) >= budgetMilliseconds) {
                state_ = runtime.immutableMetadataReady()
                    ? InitialLoadState::LoadingRoots : InitialLoadState::LoadingMetadata;
                return {};
            }
        }

        const bool alreadyReady = metadataOnly ? runtime.immutableMetadataReady() : runtime.sceneReadiness().ready;
        if (alreadyReady) { return finishHandoff(); }
        if (cancelRequested()) {
            state_ = InitialLoadState::Cancelled;
            return {};
        }

        state_ = runtime.immutableMetadataReady()
            ? InitialLoadState::LoadingRoots : InitialLoadState::LoadingMetadata;
        if (auto submitted = recordAndSubmitBatch(runtime, limits, log); !submitted) {
            return submitted;
        }
        if (!waitForGpuWithinBudget || elapsedMilliseconds(stepTimer.start) >= budgetMilliseconds) {
            return {};
        }
    }
}

Result<> MeshletStreamInitialLoader::pump(MeshletStreamRuntime& runtime,
    double budgetMilliseconds, bool& complete, std::string& log, bool metadataOnly)
{
    log.clear();
    complete = false;
    if (!device_ || !queue_ || !commands_ || !runtime.ready() ||
        !std::isfinite(budgetMilliseconds) || budgetMilliseconds < 0.0) {
        log = "Initial geometry loader requires initialized resources and a finite non-negative budget";
        return makeError(Error::InvalidArgument);
    }
    ++stats_.pumpCalls;
    const AccumulatedTimer pumpTimer{stats_.pumpMilliseconds, &stats_.maxStepMilliseconds};
    if (!loadStarted_) {
        loadStarted_ = true;
        loadStartedAt_ = pumpTimer.start;
    }

    const auto finishHandoff = [&]() -> Result<> {
        auto result = frame_.reset();
        if (!result) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader frame retirement failed: ") + resultToString(result);
            lastError_ = log;
            return result;
        }
        state_ = InitialLoadState::Ready;
        complete = true;
        return {};
    };

    const auto waitAcceptedToCompletion = [&]() -> Result<> {
        const auto waitTimeoutMs = gpuWaitTimeoutNanoseconds_ > 0
            ? double(gpuWaitTimeoutNanoseconds_) / 1'000'000.0 : 30'000.0;
        const auto status = pollOrWaitInFlight(waitTimeoutMs, true, log);
        if (status == InFlightPollStatus::DeviceLost) {
            state_ = InitialLoadState::Failed;
            lastError_ = log;
            return makeError(Error::DeviceLost);
        }
        if (status != InFlightPollStatus::Completed) {
            state_ = InitialLoadState::Failed;
            if (log.empty()) { log = "Initial geometry loading GPU completion wait timed out"; }
            lastError_ = log;
            return makeError(Error::Failure);
        }
        return {};
    };

    if (cancelRequested()) {
        return cancelAndDrain(log, gpuWaitTimeoutNanoseconds_);
    }

    if (inFlight_) {
        if (auto waited = waitAcceptedToCompletion(); !waited) { return waited; }
        bool ready = false;
        bool progressed = false;
        if (auto retired = retireCompletedInFlight(runtime, metadataOnly, ready, progressed, log); !retired) {
            return retired;
        }
        if (ready) {
            state_ = InitialLoadState::Ready;
            complete = true;
            return {};
        }
    }

    if (metadataOnly ? runtime.immutableMetadataReady() : runtime.sceneReadiness().ready) {
        const auto result = frame_.wait(gpuWaitTimeoutNanoseconds_);
        if (!result) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader handoff wait failed: ") + resultToString(result);
            lastError_ = log;
            return result;
        }
        return finishHandoff();
    }

    const MeshletStreamInitialLoadBatchLimits fullLimits{};
    do {
        if (cancelRequested()) { return cancelAndDrain(log, gpuWaitTimeoutNanoseconds_); }
        state_ = runtime.immutableMetadataReady()
            ? InitialLoadState::LoadingRoots : InitialLoadState::LoadingMetadata;
        if (auto submitted = recordAndSubmitBatch(runtime, fullLimits, log); !submitted) {
            return submitted;
        }
        if (auto waited = waitAcceptedToCompletion(); !waited) { return waited; }
        bool ready = false;
        bool progressed = false;
        if (auto retired = retireCompletedInFlight(runtime, metadataOnly, ready, progressed, log); !retired) {
            return retired;
        }
        if (ready) {
            state_ = InitialLoadState::Ready;
            complete = true;
            return {};
        }
        if (!progressed) { break; }
    } while (elapsedMilliseconds(pumpTimer.start) < budgetMilliseconds);
    return {};
}

Result<> MeshletStreamInitialLoader::cancelAndDrain(std::string& log, uint64_t timeoutNanoseconds)
{
    log.clear();
    requestCancel();
    uploads_.endFrame();
    frame_.cancel();
    if (inFlight_) {
        state_ = InitialLoadState::Cancelling;
        Result<> waitResult;
        {
            const AccumulatedTimer waitTimer{stats_.gpuWaitMilliseconds};
            waitResult = frame_.wait(timeoutNanoseconds);
        }
        if (!waitResult) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader cancellation drain failed: ") + resultToString(waitResult);
            lastError_ = log;
            return waitResult;
        }
        auto resetResult = frame_.reset();
        if (!resetResult) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader cancellation retirement failed: ") + resultToString(resetResult);
            lastError_ = log;
            return resetResult;
        }
        inFlight_ = false;
        ++stats_.batchesCompleted;
        ++stats_.cancelledBatches;
    } else {
        auto resetResult = frame_.reset();
        if (!resetResult) {
            state_ = InitialLoadState::Failed;
            log = std::string("Initial geometry loader cancellation reset failed: ") + resultToString(resetResult);
            lastError_ = log;
            return resetResult;
        }
    }
    state_ = InitialLoadState::Cancelled;
    return {};
}

MeshletStreamInitialLoadProgress MeshletStreamInitialLoader::progress(
    const MeshletStreamRuntime* runtime, bool metadataOnly) const
{
    MeshletStreamInitialLoadProgress out{};
    out.state = state_;
    out.metadataOnly = metadataOnly;
    out.gpuBatchInFlight = inFlight_;
    out.cancelRequested = cancelRequested();
    out.uploadedBytes = stats_.uploadBytes;
    out.batchesSubmitted = stats_.batches;
    out.batchesCompleted = stats_.batchesCompleted;
    out.pumpCalls = stats_.pumpCalls;
    out.totalMainThreadMilliseconds = stats_.pumpMilliseconds;
    out.maxMainThreadStallMilliseconds = stats_.maxStepMilliseconds;
    out.gpuWaitMilliseconds = stats_.gpuWaitMilliseconds;
    out.elapsedMilliseconds = loadStarted_ ? elapsedMilliseconds(loadStartedAt_) : 0.0;
    out.errorMessage = lastError_;

    if (runtime != nullptr && runtime->ready()) {
        out.metadataReady = runtime->immutableMetadataReady();
        out.metadataUploadedBytes = runtime->immutableMetadataUploadedBytes();
        out.metadataTotalBytes = runtime->immutableMetadataTotalBytes();
        const auto readiness = runtime->sceneReadiness();
        out.completedResources = readiness.completedPages;
        out.requiredResources = readiness.requiredPages;

        if (state_ == InitialLoadState::Ready) {
            out.fraction = 1.0;
        } else if (metadataOnly) {
            out.fraction = out.metadataTotalBytes > 0
                ? std::clamp(double(out.metadataUploadedBytes) / double(out.metadataTotalBytes), 0.0, 1.0)
                : (out.metadataReady ? 1.0 : 0.0);
        } else if (out.metadataTotalBytes > 0) {
            if (!out.metadataReady) {
                const double metaFrac = std::clamp(
                    double(out.metadataUploadedBytes) / double(out.metadataTotalBytes), 0.0, 1.0);
                out.fraction = 0.2 * metaFrac;
            } else {
                const double rootFrac = out.requiredResources > 0
                    ? std::clamp(double(out.completedResources) / double(out.requiredResources), 0.0, 1.0)
                    : (readiness.ready ? 1.0 : 0.0);
                out.fraction = readiness.ready ? 1.0 : (0.2 + 0.8 * rootFrac);
            }
        } else {
            out.fraction = readiness.ready
                ? 1.0
                : (out.requiredResources > 0
                    ? std::clamp(double(out.completedResources) / double(out.requiredResources), 0.0, 1.0)
                    : 0.0);
        }
    } else if (state_ == InitialLoadState::Ready) {
        out.fraction = 1.0;
    }
    return out;
}

Result<> MeshletStreamInitialLoader::reset()
{
    uploads_.endFrame();
    // Accepted commands survive cancellation and must finish before their pool,
    // streamer staging allocations, or runtime resources may be destroyed.
    auto result = frame_.reset();
    if (!result && !hasError(result, Error::DeviceLost)) { return result; }
    const auto submitted = submissions_.reset();
    if (!submitted && !hasError(submitted, Error::DeviceLost)) { return submitted; }
    commands_.reset();
    commandPool_.reset();
    uploads_.reset();
    queue_ = nullptr;
    device_ = nullptr;
    frameIndex_ = 0;
    state_ = InitialLoadState::Idle;
    cancelRequested_.store(false, std::memory_order_release);
    inFlight_ = false;
    loadStarted_ = false;
    loadStartedAt_ = {};
    inFlightSubmittedAt_ = {};
    inFlightMetadataBytesBefore_ = 0;
    inFlightResidencyUploadBytes_ = 0;
    inFlightClasBuiltClusters_ = 0;
    inFlightClasMovedClusters_ = 0;
    inFlightCompletedPagesBefore_ = 0;
    gpuWaitTimeoutNanoseconds_ = kDefaultGPUWaitTimeoutNanoseconds;
    externalWait_.reset();
    lastError_.clear();
    stats_ = {};
    return !result ? result : submitted;
}

} // namespace metallic::render
