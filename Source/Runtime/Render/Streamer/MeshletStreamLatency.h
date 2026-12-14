#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace metallic::render {

inline uint64_t meshletStreamTimeMicroseconds()
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct MeshletStreamLatencySummary {
    uint64_t count = 0;
    double p50 = 0, p95 = 0, p99 = 0, maximum = 0, mean = 0;
};

// Cumulative, bounded memory; percentiles are upper bounds in 1 ms bins.
// The overflow bin uses the observed maximum, so long stalls stay visible.
struct MeshletStreamLatencyHistogram {
    std::array<uint64_t, 2049> bins{};
    uint64_t count = 0, totalMicroseconds = 0, maximumMicroseconds = 0;

    void observe(uint64_t microseconds)
    {
        ++bins[std::min<uint64_t>((microseconds + 999) / 1000, bins.size() - 1)];
        ++count;
        totalMicroseconds += microseconds;
        maximumMicroseconds = std::max(maximumMicroseconds, microseconds);
    }

    MeshletStreamLatencySummary summary() const
    {
        MeshletStreamLatencySummary result{.count = count};
        if (count == 0) { return result; }
        const uint64_t rank50 = (count * 50 + 99) / 100;
        const uint64_t rank95 = (count * 95 + 99) / 100;
        const uint64_t rank99 = (count * 99 + 99) / 100;
        bool have50 = false, have95 = false, have99 = false;
        uint64_t sum = 0;
        for (size_t i = 0; i < bins.size(); ++i) {
            sum += bins[i];
            if (sum < rank50) { continue; }
            const double value = i + 1 == bins.size() ? double(maximumMicroseconds) / 1000.0 : double(i);
            if (!have50) { result.p50 = value; have50 = true; }
            if (!have95 && sum >= rank95) { result.p95 = value; have95 = true; }
            if (!have99 && sum >= rank99) { result.p99 = value; have99 = true; break; }
        }
        result.maximum = double(maximumMicroseconds) / 1000.0;
        result.mean = double(totalMicroseconds) / double(count) / 1000.0;
        return result;
    }
};

enum class MeshletStreamLatencyStage : uint32_t {
    Feedback, Admission, IOQueue, Decode, ReadyToUpload, UploadToDrawable,
    DemandToDrawable, PrefetchToDrawable, Count
};

struct MeshletStreamDemandLatencySummary {
    bool enabled = false;
    MeshletStreamLatencySummary demandToDrawable;
    uint32_t pendingDemand = 0, pendingPrefetch = 0;
    uint64_t abandonedDemand = 0, abandonedPrefetch = 0;
};

struct MeshletStreamLatencySnapshot {
    bool enabled = false;
    std::array<MeshletStreamLatencySummary, size_t(MeshletStreamLatencyStage::Count)> milliseconds{};
    MeshletStreamLatencySummary demandFrames;
    uint32_t pendingDemand = 0, pendingPrefetch = 0;
    uint64_t abandonedDemand = 0, abandonedPrefetch = 0;
    double oldestPendingDemandMilliseconds = 0;
};

// Side table covers admission failures too; PageEntry only exists after admission.
// Source-frame starts approximate GPU request time by at most that frame's work.
class MeshletStreamLatencyTracker {
public:
    struct Request {
        uint64_t firstTime = 0, feedbackTime = 0, lastSeenFrame = 0;
        uint64_t demandTime = 0, demandFrame = 0;
        uint64_t admissionTime = 0, enqueueTime = 0, uploadTime = 0;
    };
    struct RequestBatchContext {
        uint64_t sourceTime = 0;
        uint64_t feedbackTime = 0;
        uint64_t cpuFrame = 0;
        uint64_t demandFrame = 0;
        uint64_t dueFrame = 0;
    };
    std::array<MeshletStreamLatencyHistogram, size_t(MeshletStreamLatencyStage::Count)> stages{};
    MeshletStreamLatencyHistogram demandFrames;
    std::array<std::array<uint64_t, 2>, 256> frameTimes{};
    uint64_t abandonedDemand = 0, abandonedPrefetch = 0;

    void observe(MeshletStreamLatencyStage stage, uint64_t start, uint64_t end)
    {
        if (start != 0 && end >= start) { stages[size_t(stage)].observe(end - start); }
    }

    explicit MeshletStreamLatencyTracker(uint64_t maxAgeFrames = 8) : maxAgeFrames_(maxAgeFrames)
    {
        expiryHeads_.fill(kInvalid);
        expiryTails_.fill(kInvalid);
    }

    Request* find(uint32_t page)
    {
        const uint32_t slot = findSlot(page);
        if (slot == kInvalid) { return nullptr; }
        requests_[slot].lastSeenFrame = hotSlots_[slot].lastSeenFrame;
        return &requests_[slot];
    }

    RequestBatchContext beginRequestBatch(uint64_t sourceFrame, uint64_t cpuFrame,
        uint64_t now = meshletStreamTimeMicroseconds()) const noexcept
    {
        const auto& stamp = frameTimes[sourceFrame % frameTimes.size()];
        const uint64_t sourceTime = stamp[0] == sourceFrame && stamp[1] != 0 ? stamp[1] : now;
        return RequestBatchContext{
            .sourceTime = sourceTime,
            .feedbackTime = now,
            .cpuFrame = cpuFrame,
            .demandFrame = std::min(sourceFrame, cpuFrame),
            .dueFrame = cpuFrame + maxAgeFrames_ + 1,
        };
    }

    // Hot steady-state path touches only the 16-byte HotSlot (one cache line) and
    // avoids vector mutations or cold Request/ExpiryNode loads for already-tracked pages.
    void requestInBatch(const RequestBatchContext& batch, uint32_t page, bool prefetch)
    {
        const uint32_t slot = findSlot(page);
        if (slot != kInvalid) [[likely]] {
            HotSlot& hot = hotSlots_[slot];
            hot.lastSeenFrame = batch.cpuFrame;
            const uint8_t needed = HotSlot::kActive | HotSlot::kScheduled |
                HotSlot::kHasFirstTime | (prefetch ? 0u : HotSlot::kHasDemandTime);
            if ((hot.flags & needed) == needed) [[likely]] {
                return;
            }
        }
        requestInBatchSlow(batch, page, prefetch, slot);
    }

    // One timestamp per feedback batch. Callers without a batch retain the old API.
    void request(uint32_t page, uint64_t sourceFrame, uint64_t cpuFrame, bool prefetch,
        uint64_t now = meshletStreamTimeMicroseconds())
    {
        requestInBatch(beginRequestBatch(sourceFrame, cpuFrame, now), page, prefetch);
    }

    // Visit only due buckets. A protected overdue request is checked next frame,
    // preserving cancellation/expiry behavior without scanning every pending ID.
    // The predicate must not mutate this tracker.
    template<class IsInFlight>
    void expire(uint64_t frame, IsInFlight&& isInFlight)
    {
        if (frame <= expiryFrame_) { return; }
        const uint64_t steps = std::min<uint64_t>(frame - expiryFrame_, kExpiryBuckets);
        for (uint64_t step = 0; step < steps; ++step) {
            const uint32_t bucket = static_cast<uint32_t>((frame - steps + 1 + step) % kExpiryBuckets);
            // Requeued entries may land in this same bucket after a wheel wrap.
            // Only process its original members, once each.
            uint32_t count = expiryCounts_[bucket];
            while (count-- != 0) {
                const uint32_t slot = expiryHeads_[bucket];
                const HotSlot& hot = hotSlots_[slot];
                const uint64_t due = std::max(expiryNodes_[slot].dueFrame, hot.lastSeenFrame + maxAgeFrames_ + 1);
                unlink(slot);
                if (due > frame) { schedule(slot, due); }
                else if (isInFlight(hot.page)) { schedule(slot, frame + 1); }
                else { abandonSlot(slot); }
            }
        }
        expiryFrame_ = frame;
    }

    void abandon(uint32_t page)
    {
        const uint32_t slot = findSlot(page);
        if (slot == kInvalid) { return; }
        abandonSlot(slot);
    }

    void complete(uint32_t page, uint64_t frame, uint64_t now = meshletStreamTimeMicroseconds())
    {
        const uint32_t slot = findSlot(page);
        if (slot == kInvalid) { return; }
        const auto& request = requests_[slot];
        observe(MeshletStreamLatencyStage::UploadToDrawable, request.uploadTime, now);
        if (request.demandTime != 0) {
            observe(MeshletStreamLatencyStage::DemandToDrawable, request.demandTime, now);
            demandFrames.observe((frame - request.demandFrame) * 1000);
            if (now >= request.demandTime) {
                recentDemand_[recentDemandCursor_] = {now, now - request.demandTime};
                recentDemandCursor_ = (recentDemandCursor_ + 1) % recentDemand_.size();
            }
        } else {
            observe(MeshletStreamLatencyStage::PrefetchToDrawable, request.firstTime, now);
        }
        retire(slot);
    }

    // Fixed-cost cumulative demand->drawable summary for per-frame telemetry export.
    // Never scans tracked slots.
    MeshletStreamDemandLatencySummary demandLatencySummary() const
    {
        return MeshletStreamDemandLatencySummary{
            .enabled = true,
            .demandToDrawable = stages[size_t(MeshletStreamLatencyStage::DemandToDrawable)].summary(),
            .pendingDemand = pendingDemandCount_,
            .pendingPrefetch = pendingPrefetchCount_,
            .abandonedDemand = abandonedDemand,
            .abandonedPrefetch = abandonedPrefetch,
        };
    }

    // Exact millisecond percentiles over the last 64 completed demand requests,
    // expiring after five seconds. Pure prefetch completion never trains demand
    // prediction; a prefetch promoted to demand starts at its first real demand.
    // Unlike snapshot(), this reads fixed storage and never scans tracked pages.
    MeshletStreamLatencySummary recentDemandLatency(uint64_t now = meshletStreamTimeMicroseconds()) const
    {
        std::array<uint64_t, 64> values{};
        size_t count = 0;
        double total = 0;
        for (const auto& sample : recentDemand_) {
            if (sample.completedTime == 0 || now < sample.completedTime ||
                now - sample.completedTime > 5'000'000) { continue; }
            values[count++] = sample.microseconds;
            total += double(sample.microseconds);
        }
        MeshletStreamLatencySummary result{.count = count};
        if (count == 0) { return result; }
        std::sort(values.begin(), values.begin() + count);
        const auto percentile = [&](size_t percent) {
            return double(values[(count * percent + 99) / 100 - 1]) / 1000.0;
        };
        result.p50 = percentile(50);
        result.p95 = percentile(95);
        result.p99 = percentile(99);
        result.maximum = double(values[count - 1]) / 1000.0;
        result.mean = total / double(count) / 1000.0;
        return result;
    }

    MeshletStreamLatencySnapshot snapshot(uint64_t now = meshletStreamTimeMicroseconds()) const
    {
        MeshletStreamLatencySnapshot result{.enabled = true};
        for (size_t i = 0; i < stages.size(); ++i) { result.milliseconds[i] = stages[i].summary(); }
        result.demandFrames = demandFrames.summary();
        result.pendingDemand = pendingDemandCount_;
        result.pendingPrefetch = pendingPrefetchCount_;
        result.abandonedDemand = abandonedDemand;
        result.abandonedPrefetch = abandonedPrefetch;
        if (pendingDemandCount_ != 0) {
            for (size_t slot = 0; slot < hotSlots_.size(); ++slot) {
                const uint8_t flags = hotSlots_[slot].flags;
                if ((flags & (HotSlot::kActive | HotSlot::kHasDemandTime)) !=
                    (HotSlot::kActive | HotSlot::kHasDemandTime)) { continue; }
                const uint64_t demandTime = requests_[slot].demandTime;
                if (now >= demandTime) {
                    result.oldestPendingDemandMilliseconds = std::max(result.oldestPendingDemandMilliseconds,
                        double(now - demandTime) / 1000.0);
                }
            }
        }
        return result;
    }

private:
    static constexpr uint32_t kInvalid = UINT32_MAX;
    static constexpr uint32_t kIndexBlockSize = 1024;
    static constexpr uint32_t kExpiryBuckets = 256;
    using IndexBlock = std::array<uint32_t, kIndexBlockSize>;
    struct HotSlot {
        static constexpr uint8_t kActive = 1u << 0;
        static constexpr uint8_t kScheduled = 1u << 1;
        static constexpr uint8_t kHasFirstTime = 1u << 2;
        static constexpr uint8_t kHasDemandTime = 1u << 3;
        uint64_t lastSeenFrame = 0;
        uint32_t page = kInvalid;
        uint8_t flags = 0;
    };
    static_assert(sizeof(HotSlot) == 16);
    struct ExpiryNode {
        uint64_t dueFrame = 0;
        uint32_t previous = kInvalid, next = kInvalid;
    };
    static_assert(sizeof(ExpiryNode) == 16);
    std::vector<std::unique_ptr<IndexBlock>> indexBlocks_;
    std::vector<HotSlot> hotSlots_;
    std::vector<ExpiryNode> expiryNodes_;
    std::vector<Request> requests_;
    std::vector<uint32_t> freeSlots_;
    std::array<uint32_t, kExpiryBuckets> expiryHeads_, expiryTails_, expiryCounts_{};
    uint64_t expiryFrame_ = 0, maxAgeFrames_ = 8;
    uint32_t pendingDemandCount_ = 0, pendingPrefetchCount_ = 0;
    struct RecentDemandSample { uint64_t completedTime = 0, microseconds = 0; };
    std::array<RecentDemandSample, 64> recentDemand_{};
    size_t recentDemandCursor_ = 0;

    uint32_t findSlot(uint32_t page) const noexcept
    {
        const size_t block = page / kIndexBlockSize;
        if (block >= indexBlocks_.size() || !indexBlocks_[block]) { return kInvalid; }
        return (*indexBlocks_[block])[page % kIndexBlockSize];
    }

    void requestInBatchSlow(const RequestBatchContext& batch, uint32_t page, bool prefetch, uint32_t slot)
    {
        if (slot == kInvalid) {
            const size_t block = page / kIndexBlockSize;
            if (block >= indexBlocks_.size()) { indexBlocks_.resize(block + 1); }
            if (!indexBlocks_[block]) {
                indexBlocks_[block] = std::make_unique<IndexBlock>();
                indexBlocks_[block]->fill(kInvalid);
            }
            if (freeSlots_.empty()) {
                slot = static_cast<uint32_t>(hotSlots_.size());
                hotSlots_.emplace_back();
                expiryNodes_.emplace_back();
                requests_.emplace_back();
            } else {
                slot = freeSlots_.back();
                freeSlots_.pop_back();
                hotSlots_[slot] = {};
                expiryNodes_[slot] = {};
                requests_[slot] = {};
            }
            hotSlots_[slot].page = page;
            hotSlots_[slot].flags = HotSlot::kActive;
            (*indexBlocks_[block])[page % kIndexBlockSize] = slot;
            ++pendingPrefetchCount_;
        }
        HotSlot& hot = hotSlots_[slot];
        Request& request = requests_[slot];
        if ((hot.flags & HotSlot::kHasFirstTime) == 0) {
            request.firstTime = batch.sourceTime;
            request.feedbackTime = batch.feedbackTime;
            if (batch.sourceTime != 0) { hot.flags |= HotSlot::kHasFirstTime; }
            observe(MeshletStreamLatencyStage::Feedback, batch.sourceTime, batch.feedbackTime);
        }
        hot.lastSeenFrame = batch.cpuFrame;
        request.lastSeenFrame = batch.cpuFrame;
        if (!prefetch && (hot.flags & HotSlot::kHasDemandTime) == 0) {
            request.demandTime = batch.sourceTime;
            request.demandFrame = batch.demandFrame;
            if (batch.sourceTime != 0) {
                hot.flags |= HotSlot::kHasDemandTime;
                --pendingPrefetchCount_;
                ++pendingDemandCount_;
            }
        }
        // Renew lazily when the existing event becomes due; repeated demand only
        // updates lastSeenFrame instead of relinking thousands of entries per frame.
        if ((hot.flags & HotSlot::kScheduled) == 0) { schedule(slot, batch.dueFrame); }
    }

    void unlink(uint32_t slot)
    {
        HotSlot& hot = hotSlots_[slot];
        if ((hot.flags & HotSlot::kScheduled) == 0) { return; }
        ExpiryNode& node = expiryNodes_[slot];
        const uint32_t bucket = static_cast<uint32_t>(node.dueFrame % kExpiryBuckets);
        if (node.previous != kInvalid) { expiryNodes_[node.previous].next = node.next; }
        else { expiryHeads_[bucket] = node.next; }
        if (node.next != kInvalid) { expiryNodes_[node.next].previous = node.previous; }
        else { expiryTails_[bucket] = node.previous; }
        --expiryCounts_[bucket];
        node.previous = node.next = kInvalid;
        hot.flags &= ~HotSlot::kScheduled;
    }

    void schedule(uint32_t slot, uint64_t due)
    {
        unlink(slot);
        ExpiryNode& node = expiryNodes_[slot];
        const uint32_t bucket = static_cast<uint32_t>(due % kExpiryBuckets);
        node.dueFrame = due;
        node.previous = expiryTails_[bucket];
        if (node.previous != kInvalid) { expiryNodes_[node.previous].next = slot; }
        else { expiryHeads_[bucket] = slot; }
        expiryTails_[bucket] = slot;
        ++expiryCounts_[bucket];
        hotSlots_[slot].flags |= HotSlot::kScheduled;
    }

    void abandonSlot(uint32_t slot)
    {
        if ((hotSlots_[slot].flags & HotSlot::kHasDemandTime) != 0) { ++abandonedDemand; }
        else { ++abandonedPrefetch; }
        retire(slot);
    }

    void retire(uint32_t slot)
    {
        HotSlot& hot = hotSlots_[slot];
        // Intrusive removal cancels the only expiry event before slot reuse.
        // No stale event can address a subsequent request at this slot/page ID.
        unlink(slot);
        if ((hot.flags & HotSlot::kHasDemandTime) != 0) { --pendingDemandCount_; }
        else { --pendingPrefetchCount_; }
        (*indexBlocks_[hot.page / kIndexBlockSize])[hot.page % kIndexBlockSize] = kInvalid;
        hot.flags = 0;
        freeSlots_.push_back(slot);
    }

};

} // namespace metallic::render
