#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Profiling/RenderGraphProfile.h"
#include "Runtime/Render/Streamer/MeshletStreamLatency.h"
#include "Runtime/Render/Streamer/MeshletStreamPageLoader.h"
#include "Runtime/Render/Streamer/MeshletStreamThroughput.h"
#include "Runtime/Render/Streamer/StreamingTaskQueue.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metallic::render {

struct CPUProfileRecorder;

inline constexpr uint32_t kInvalidStreamDeviceOffsetBytes = UINT32_MAX;
inline constexpr uint64_t kMeshletStreamStorageAlignment = 256;

enum class MeshletStreamPageResidencyState : uint8_t {
    Unloaded,
    PendingUpload,
    Resident,
    LockedFallback,
    PendingUnload,
};

inline constexpr uint32_t kStreamPageStateMask = 0x00000007u;
inline constexpr uint32_t kStreamPageDeviceOffsetMask = ~kStreamPageStateMask;
inline constexpr uint64_t kStreamPageTableOffsetAlignment = kStreamPageStateMask + 1u;

struct StreamPageTableEntry {
    uint32_t deviceOffsetAndState = 0;
    uint32_t lastRequestFrame = 0;
};

inline constexpr uint32_t packStreamPageTableEntry(
    uint32_t deviceOffsetBytes,
    MeshletStreamPageResidencyState state)
{
    return (state == MeshletStreamPageResidencyState::Unloaded
            ? 0u
            : deviceOffsetBytes & kStreamPageDeviceOffsetMask) |
        static_cast<uint32_t>(state);
}

inline constexpr uint32_t streamPageTableDeviceOffset(const StreamPageTableEntry& entry)
{
    return (entry.deviceOffsetAndState & kStreamPageStateMask) ==
            static_cast<uint32_t>(MeshletStreamPageResidencyState::Unloaded)
        ? kInvalidStreamDeviceOffsetBytes
        : entry.deviceOffsetAndState & kStreamPageDeviceOffsetMask;
}

inline constexpr MeshletStreamPageResidencyState streamPageTableState(const StreamPageTableEntry& entry)
{
    return static_cast<MeshletStreamPageResidencyState>(
        entry.deviceOffsetAndState & kStreamPageStateMask);
}

struct StreamPageTablePatch {
    uint32_t pageId = 0;
    uint32_t deviceOffsetAndState = 0;
};

inline constexpr uint32_t streamPageTablePatchDeviceOffset(const StreamPageTablePatch& patch)
{
    const StreamPageTableEntry entry{.deviceOffsetAndState = patch.deviceOffsetAndState};
    return streamPageTableDeviceOffset(entry);
}

inline constexpr MeshletStreamPageResidencyState streamPageTablePatchState(
    const StreamPageTablePatch& patch)
{
    const StreamPageTableEntry entry{.deviceOffsetAndState = patch.deviceOffsetAndState};
    return streamPageTableState(entry);
}

inline constexpr uint32_t kStreamRequestHeaderWordCount = 16;
inline constexpr uint32_t kStreamPrefetchPageTag = 1u << 31;
inline constexpr uint32_t kStreamUpdateHeaderWordCount = 16;

struct StreamRequestBufferHeader {
    uint32_t maxLoadRequests = 0;
    uint32_t maxUnloadRequests = 0;
    uint32_t loadCounter = 0;
    uint32_t unloadCounter = 0;
    uint32_t frameIndex = 0;
    uint32_t loadOverflowCounter = 0;
    uint32_t unloadOverflowCounter = 0;
    uint32_t invalidPageCounter = 0;
    uint32_t lastLoadOverflowFrame = 0;
    uint32_t lastUnloadOverflowFrame = 0;
    uint32_t lastInvalidPageFrame = 0;
    uint32_t loadPriorityOffset = 0; // Word offsets; zero preserves the legacy request ABI.
    uint32_t priorityTableOffset = 0;
    uint32_t prefetchRequestLimit = 0;
    uint32_t prefetchRequestCounter = 0;
    uint32_t prefetchDroppedCounter = 0;
};

struct StreamUpdateBufferHeader {
    uint32_t patchUnloadPageCount = 0;
    uint32_t patchPageCount = 0;
    uint32_t frameIndex = 0;
    uint32_t patchOverflowCounter = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
    uint32_t padding2 = 0;
    uint32_t padding3 = 0;
    uint32_t padding4 = 0;
    uint32_t padding5 = 0;
    uint32_t padding6 = 0;
    uint32_t padding7 = 0;
    uint32_t padding8 = 0;
    uint32_t padding9 = 0;
    uint32_t padding10 = 0;
    uint32_t padding11 = 0;
};

static_assert(sizeof(StreamPageTableEntry) == 8);
static_assert(sizeof(StreamPageTablePatch) == 8);
static_assert(sizeof(StreamRequestBufferHeader) == kStreamRequestHeaderWordCount * sizeof(uint32_t));
static_assert(sizeof(StreamUpdateBufferHeader) == kStreamUpdateHeaderWordCount * sizeof(uint32_t));

struct StreamGPURequestBatch {
    std::span<const uint32_t> loadPageIds;
    std::span<const uint32_t> unloadPageIds;
    uint32_t loadRequestCounter = 0;
    uint32_t unloadRequestCounter = 0;
    uint32_t loadOverflowCounter = 0;
    uint32_t unloadOverflowCounter = 0;
    uint32_t invalidPageCounter = 0;
    uint32_t frameIndex = 0;
    // The unload list enumerates resident pages unused by this GPU view. Keep
    // them cached and use the feedback for budget eviction, not eager unload.
    bool residentDemandFeedback = false;
    std::span<const float> loadPriorities; // Maximum screen benefit across instances, before byte cost.
    bool taggedPrefetchRequests = false;
};

struct MeshletStreamStorageAllocation {
    uint64_t offset = UINT64_MAX;
    uint64_t requestedSize = 0;
    uint64_t allocatedSize = 0;

    bool valid() const { return offset != UINT64_MAX && allocatedSize != 0; }
};

class MeshletStreamStorage {
public:
    bool initialize(
        uint64_t capacityBytes,
        uint64_t alignmentBytes,
        std::string& reason,
        uint64_t maxCapacityBytes = UINT32_MAX);
    void reset();

    MeshletStreamStorageAllocation allocate(uint64_t byteSize, bool bestFit = false);
    void release(const MeshletStreamStorageAllocation& allocation);

    uint64_t allocationSize(uint64_t byteSize) const;
    bool canAllocate(uint64_t byteSize) const;

    uint64_t capacityBytes() const { return capacityBytes_; }
    uint64_t usedBytes() const { return usedBytes_; }
    uint64_t freeBytes() const { return capacityBytes_ >= usedBytes_ ? capacityBytes_ - usedBytes_ : 0; }
    uint64_t largestFreeBlockBytes() const;
    uint64_t alignmentBytes() const { return alignmentBytes_; }
    uint32_t allocationCount() const { return allocationCount_; }
    uint32_t freeBlockCount() const { return static_cast<uint32_t>(freeBlocks_.size()); }

private:
    struct FreeBlock {
        uint64_t offset = 0;
        uint64_t size = 0;
    };
    void updateFreeBlockBounds() const;

    uint64_t capacityBytes_ = 0;
    uint64_t alignmentBytes_ = kMeshletStreamStorageAlignment;
    uint64_t usedBytes_ = 0;
    uint32_t allocationCount_ = 0;
    std::vector<FreeBlock> freeBlocks_;
    mutable bool freeBlockBoundsValid_ = false;
    mutable uint64_t largestFreeBlockBytes_ = 0;
    mutable uint64_t largestAllocatableBytes_ = 0;
};

struct MeshletStreamDevicePageSizes {
    uint64_t largest = 0;
    uint64_t smallestRefinement = 0; // Zero if every page belongs to the terminal cut.
};

MeshletStreamDevicePageSizes meshletStreamDevicePageSizes(const scene::MeshletStreamAsset& asset);

struct MeshletStreamResidencyDesc {
    const scene::MeshletStreamAsset* asset = nullptr;
    uint64_t maxResidentBytes = 0;
    uint32_t maxResidentPages = 0;
    uint32_t queuedFrameCount = 3;
    uint64_t pageStride = 0;
    uint64_t storageAlignment = kMeshletStreamStorageAlignment;
    uint32_t unloadDelayFrames = 1;
    uint32_t evictionAgeThresholdFrames = 1;
    uint32_t pageLoadConcurrency = 0;
    uint32_t maxPageLoadsInFlight = 0;
    bool measurePageLatency = false;
    bool immediateGpuRequests = false;
    bool completionDrivenUploads = true;
    bool gpuDecompression = false;
    uint64_t gpuDecompressionMinBatchBytes = 1024 * 1024; // Zero forces GPU for every eligible page.
    uint64_t prefetchReserveBytes = 0; // Zero preserves the legacy 75% admission watermark.
    uint32_t maxPageEvictionsPerFrame = 256;
    uint64_t maxEvictionBytesPerFrame = 0; // Zero leaves only the page-count limit.
};

struct MeshletStreamResidencyStats {
    StreamCPUWorkCounters cpuWork;
    uint64_t frameIndex = 0;
    uint32_t pageCount = 0;
    uint32_t trackedPageCount = 0;
    uint32_t maxResidentPages = 0;
    uint64_t maxResidentBytes = 0;
    uint64_t usedResidentBytes = 0;
    uint64_t freeResidentBytes = 0;
    uint64_t largestFreeBlockBytes = 0;
    uint32_t storageAllocationCount = 0;
    uint32_t storageFreeBlockCount = 0;
    uint32_t usedSlotCount = 0;
    uint32_t freeSlotCount = 0;
    uint32_t activePageCount = 0;
    uint32_t residentPageCount = 0;
    uint32_t pendingPageCount = 0;
    uint32_t queuedUploadCount = 0;
    uint32_t pageLoadConcurrency = 0;
    uint32_t pendingPageLoadCount = 0;
    uint32_t activePageLoadCount = 0;
    uint32_t completedPageLoadCount = 0;
    uint32_t preparedPageLoadCount = 0;
    uint32_t queuedRequestTaskCount = 0;
    uint32_t availableRequestTaskCount = 0;
    uint32_t queuedStorageTaskCount = 0;
    uint32_t availableStorageTaskCount = 0;
    uint32_t queuedUnloadTaskCount = 0;
    uint32_t availableUnloadTaskCount = 0;
    uint32_t queuedUpdateTaskCount = 0;
    uint32_t availableUpdateTaskCount = 0;
    uint32_t pendingPatchCount = 0;
    uint32_t frameGpuRequestCount = 0;
    uint32_t frameUniqueGpuRequestCount = 0;
    uint32_t frameGpuUnloadRequestCount = 0;
    uint32_t frameUniqueGpuUnloadRequestCount = 0;
    uint32_t frameScheduledRequestTaskCount = 0;
    uint32_t frameCompletedRequestTaskCount = 0;
    uint32_t frameDroppedRequestTaskCount = 0;
    uint32_t frameRequestTaskFailureCount = 0;
    uint32_t frameConsumedGpuRequestCount = 0;
    uint32_t frameConsumedGpuUnloadRequestCount = 0;
    uint32_t frameGpuRequestOverflowCount = 0;
    uint32_t frameGpuUnloadRequestOverflowCount = 0;
    uint32_t frameGpuInvalidRequestCount = 0;
    uint32_t frameQueuedUploadCount = 0;
    uint32_t frameScheduledUploadCount = 0;
    uint32_t frameCompletedStorageTaskCount = 0;
    uint32_t frameScheduledUpdateCount = 0;
    uint32_t frameCompletedUpdateCount = 0;
    uint32_t frameCompletedUploadCount = 0;
    uint32_t frameStorageTaskFailureCount = 0;
    uint32_t frameUpdateTaskFailureCount = 0;
    uint32_t frameScheduledUnloadCount = 0;
    uint32_t frameCompletedUnloadCount = 0;
    uint32_t frameUnloadTaskFailureCount = 0;
    uint32_t frameDelayedFreeCount = 0;
    uint32_t frameEvictionAgeRejectedCount = 0;
    uint32_t frameResidentBudgetFailureCount = 0;
    uint32_t frameTransferBudgetFailureCount = 0;
    uint32_t frameEvictedPageCount = 0;
    uint64_t frameColdResidentBytes = 0;
    uint64_t framePendingFreeBytes = 0;
    uint64_t frameEvictedGeometryBytes = 0;
    uint32_t frameEvictedPrefetchPages = 0;
    uint32_t frameAllocationFailureCount = 0;
    // The four counters below partition frameAllocationFailureCount.
    uint32_t frameAllocationBudgetDeferralCount = 0; // Under pressure, no eviction candidate was selected.
    uint32_t frameAllocationEvictionSchedulingFailureCount = 0;
    uint32_t frameAllocationStorageFailureCount = 0;
    uint32_t frameAllocationAddressRangeOverflowCount = 0;
    // Partition the no-candidate bucket by the blocking resource, page cap first.
    uint32_t frameAllocationPageLimitCount = 0;
    uint32_t frameAllocationByteLimitCount = 0;
    uint32_t frameAllocationFragmentationCount = 0;
    uint32_t framePrefetchMemoryDeferrals = 0;
    uint32_t framePrefetchQueueDeferrals = 0;
    uint32_t frameEvictionScanCount = 0;
    uint32_t frameEvictionCandidateTests = 0;
    uint32_t frameAllocationDeferredCount = 0;
    uint32_t frameCachedUnusedPageCount = 0;
    uint32_t frameResidentDemandTransitionCount = 0;
    uint64_t frameUploadBytes = 0;
    uint64_t frameStoredUploadBytes = 0;
    uint64_t totalStoredUploadBytes = 0;
    uint32_t frameGpuDecompressedPages = 0;
    uint64_t totalGpuDecompressedPages = 0;
    uint64_t totalUploadBytes = 0;
    uint32_t frameAdmissionDeferredCount = 0;
    uint32_t frameCancelledQueuedLoadCount = 0;
    uint64_t totalCancelledQueuedLoadCount = 0;
    uint32_t frameScheduledPageLoadCount = 0;
    uint32_t frameCompletedPageLoadCount = 0;
    uint32_t framePageLoadFailureCount = 0;
    uint64_t totalGpuRequestCount = 0;
    uint64_t totalUniqueGpuRequestCount = 0;
    uint64_t totalGpuUnloadRequestCount = 0;
    uint64_t totalUniqueGpuUnloadRequestCount = 0;
    uint64_t totalScheduledRequestTaskCount = 0;
    uint64_t totalCompletedRequestTaskCount = 0;
    uint64_t totalDroppedRequestTaskCount = 0;
    uint64_t totalRequestTaskFailureCount = 0;
    uint64_t totalConsumedGpuRequestCount = 0;
    uint64_t totalConsumedGpuUnloadRequestCount = 0;
    uint64_t totalGpuRequestOverflowCount = 0;
    uint64_t totalGpuUnloadRequestOverflowCount = 0;
    uint64_t totalGpuInvalidRequestCount = 0;
    uint64_t totalQueuedUploadCount = 0;
    uint64_t totalScheduledUploadCount = 0;
    uint64_t totalCompletedStorageTaskCount = 0;
    uint64_t totalScheduledUpdateCount = 0;
    uint64_t totalCompletedUpdateCount = 0;
    uint64_t totalCompletedUploadCount = 0;
    uint64_t totalStorageTaskFailureCount = 0;
    uint64_t totalUpdateTaskFailureCount = 0;
    uint64_t totalScheduledUnloadCount = 0;
    uint64_t totalCompletedUnloadCount = 0;
    uint64_t totalUnloadTaskFailureCount = 0;
    uint64_t totalDelayedFreeCount = 0;
    uint64_t totalEvictionAgeRejectedCount = 0;
    uint64_t totalResidentBudgetFailureCount = 0;
    uint64_t totalTransferBudgetFailureCount = 0;
    uint64_t totalEvictedPageCount = 0;
    uint64_t totalAllocationFailureCount = 0;
    uint64_t totalScheduledPageLoadCount = 0;
    uint64_t totalCompletedPageLoadCount = 0;
    uint64_t totalPageLoadFailureCount = 0;
    uint64_t oldestActiveAge = 0;
    uint64_t oldestResidentAge = 0;
    uint64_t oldestPendingAge = 0;
    uint64_t totalPrefetchAdmitted = 0;
    uint64_t totalPrefetchUsed = 0;
    uint64_t totalPrefetchDeferred = 0;
    uint64_t totalCancelledUploads = 0;
    uint64_t totalCompletionDrivenUploads = 0;
};

struct MeshletStreamColdPageReclaimDesc {
    uint64_t clasUsedBytes = 0;
    uint64_t clasCapacityBytes = 0;
    uint64_t clasRetiringBytes = 0;
    uint32_t retentionFrames = 120;
    uint32_t pressureAgeFrames = 16;
    uint32_t maxPages = 256;
    uint64_t geometryReserveBytes = 0;
    uint64_t geometryPressureReserveBytes = 0; // Zero preserves the legacy 85% / 70% watermarks.
    bool retainDemandCache = false;
    std::function<uint64_t(uint32_t)> clasPageBytes;
};

class MeshletStreamResidencyManager {
public:
    bool initialize(const MeshletStreamResidencyDesc& desc, std::string& reason);
    void reset();

    void beginFrame(CPUProfileRecorder* profiler = nullptr);
    // Register before recording geometry consumers. An unload snapshots all
    // outstanding readers; frame age alone must never recycle their page ranges.
    void trackGeometryUse(const GPUCompletionPoint& completion);
    Result<bool> quiesceGeometryUses();
    bool lockFallbackPages(std::span<const uint32_t> pageIndices, std::string& reason);
    bool tryPinFallbackPage(uint32_t pageIndex);
    void unpinFallbackPage(uint32_t pageIndex);
    void setPageAdmissionMask(std::span<const uint8_t> mask) { pageAdmissionMask_ = mask; }
    void prioritizeFallbackPins(bool enabled) { prioritizeFallbackPins_ = enabled; }
    bool requestPage(uint32_t pageIndex);
    bool unloadPage(uint32_t pageIndex);
    uint32_t consumeGpuRequests(std::span<const uint32_t> pageIds);
    uint32_t consumeGpuRequests(const StreamGPURequestBatch& requests, CPUProfileRecorder* profiler = nullptr);
    void refreshQuiescentDemand(uint64_t sourceFrame);
    // Called once after an upload is admitted, before the decoded payload is released.
    using UploadObserver = std::function<void(uint32_t, std::span<const uint8_t>)>;
    using GPUUploadObserver = std::function<void(uint32_t, const scene::MeshletStreamGPUPage&)>;
    uint32_t processUploads(Streamer& streamer, Buffer& destination, uint32_t maxUploads,
        const UploadObserver& observer = {}, CPUProfileRecorder* profiler = nullptr,
        uint64_t maxUploadBytesPerFrame = 0, const GPUUploadObserver& gpuObserver = {});

    // Uses confirmed unused feedback; geometry and its CLAS share one victim list.
    uint32_t reclaimColdPages(const MeshletStreamColdPageReclaimDesc& desc, CPUProfileRecorder* profiler = nullptr);

    void buildInitialPageTable(std::span<StreamPageTableEntry> outEntries) const;
    std::span<const StreamPageTablePatch> pendingPatches() const { return patches_; }
    void clearPendingPatches() { patches_.clear(); }
    void rebuildPendingPatches();
    // GPU visibility only: CPU residency and allocation retirement still wait
    // for completion. Never use these patches in a different recording.
    uint32_t buildOrderedUploadPatches(const CommandBuffer& commands,
        std::vector<StreamPageTablePatch>& outPatches) const;

    MeshletStreamPageResidencyState pageState(uint32_t pageIndex) const;
    uint64_t deviceOffsetForPage(uint32_t pageIndex) const;
    uint32_t deviceSizeForPage(uint32_t pageIndex) const;
    uint64_t allocationBytesForPage(uint32_t pageIndex) const;
    bool pageAllocated(uint32_t pageIndex) const;
    bool pageResident(uint32_t pageIndex) const;
    uint64_t pageAge(uint32_t pageIndex) const;

    uint32_t maxResidentPages() const { return maxResidentPages_; }
    uint64_t maxResidentBytes() const { return storage_.capacityBytes(); }
    uint32_t residentPageCount() const;
    uint32_t pendingPageCount() const;
    uint32_t queuedUploadCount() const;
    uint32_t trackedPageCount() const { return static_cast<uint32_t>(pages_.size()); }
    uint64_t pageBufferSize() const { return storage_.capacityBytes(); }
    std::span<const uint32_t> requestedPages() const { return requestedPages_; }
    std::span<const uint32_t> unloadRequestedPages() const { return unloadRequestedPages_; }
    std::span<const uint32_t> activePages() const { return activePages_; }
    std::span<const uint32_t> residentPages() const { return residentPages_; }
    std::span<const uint32_t> pendingPages() const { return pendingPages_; }
    std::span<const uint32_t> newlyResidentPages() const { return newlyResidentPages_; }
    std::span<const uint32_t> newlyUnloadedPages() const { return newlyUnloadedPages_; }
    const MeshletStreamStorage& storage() const { return storage_; }
    // Detailed mode scans page ages and allocator free blocks.
    MeshletStreamResidencyStats stats(bool detailed = true) const;
    MeshletStreamLatencySnapshot latencySnapshot() const { return latency_ ? latency_->snapshot() : MeshletStreamLatencySnapshot{}; }
    MeshletStreamDemandLatencySummary demandLatencySummary() const
    {
        return latency_ ? latency_->demandLatencySummary() : MeshletStreamDemandLatencySummary{};
    }
    MeshletStreamLatencySummary recentDemandLatency(uint64_t now = meshletStreamTimeMicroseconds()) const
    {
        return latency_ ? latency_->recentDemandLatency(now) : MeshletStreamLatencySummary{};
    }
    bool verifyPageStatusBitsInvariant() const;
    MeshletStreamThroughput throughputSnapshot() const { return throughput_.snapshot(meshletStreamTimeMicroseconds(), traffic_); }
    uint64_t gpuDecompressionMinBatchBytes() const { return gpuDecompressionMinBatchBytes_; }
    // Admission uses real allocator space; scheduled frees are not available yet.
    bool canPrefetchPage(uint64_t devicePayloadBytes) const;
    uint32_t availablePrefetchRequests() const
    {
        const uint32_t limit = pageLoader_.ready() ? std::max(maxPageLoadsInFlight_ / 4u, 1u) : 32u;
        const uint32_t queued = queuedUploadCount();
        return queued < limit ? limit - queued : 0u;
    }

private:
    bool pageAdmissionAllowed(uint32_t pageIndex) const
    {
        return pageAdmissionMask_.empty() || pageAdmissionMask_[pageIndex] != 0;
    }

    struct PageRequest {
        uint32_t pageIndex;
        float screenBenefit = -1.0f;
        double schedulingPriority = 0.0;
        bool prefetch = false;
        bool needsAllocation = true;
        uint64_t payloadBytes = 0;
        uint32_t prefetchLod = 0;
        uint32_t priorityAge = 0;
    };

    struct PageEntry {
        uint64_t lastUsedFrame = 0;
        uint64_t firstRequestFrame = 0;
        uint64_t residentSinceFrame = 0;
        uint64_t demandBlockedThroughEpoch = 0;
        uint32_t deviceOffsetBytes = kInvalidStreamDeviceOffsetBytes;
        uint32_t allocationBytes = 0;
        uint32_t deviceSizeBytes = 0;
        uint32_t taskIndex = kInvalidStreamingTaskIndex;
        uint32_t activeTablePosition = UINT32_MAX;
        uint32_t stateTablePosition = UINT32_MAX;
        bool lockedFallback = false;
        bool queued = false;
        MeshletStreamPageResidencyState state = MeshletStreamPageResidencyState::Unloaded;
        bool gpuUnused = false;
        float screenBenefit = -1.0f;
        bool prefetch = false;
    };
    static_assert(sizeof(PageEntry) == 72);

    uint64_t effectiveLastUsedFrame(const PageEntry& page) const;

    using PagePositionMember = uint32_t PageEntry::*;

    size_t prepareEvictionCandidates(CPUProfileRecorder* profiler = nullptr, uint32_t minimumAge = 0);
    bool allocatePageStorage(uint32_t pageIndex);
    bool evictionBudgetAvailable(uint64_t allocationBytes) const;
    bool scheduleUnload(uint32_t pageIndex, bool eviction);
    void completeUnloadTask(uint32_t taskIndex);
    void completeUploadPages(std::span<const uint32_t> pageIndices, uint32_t taskIndex);
    void releasePageStorage(uint32_t pageIndex);
    static bool testPageBit(const std::vector<uint64_t>& bits, uint32_t pageIndex) noexcept
    {
        return (bits[pageIndex >> 6] & (uint64_t(1) << (pageIndex & 63u))) != 0;
    }
    static void setPageBit(std::vector<uint64_t>& bits, uint32_t pageIndex, bool value) noexcept
    {
        uint64_t& word = bits[pageIndex >> 6];
        const uint64_t mask = uint64_t(1) << (pageIndex & 63u);
        if (value) { word |= mask; }
        else { word &= ~mask; }
    }
    void setPageState(uint32_t pageIndex, MeshletStreamPageResidencyState state);
    void updatePageStatusBits(uint32_t pageIndex, const PageEntry& page) noexcept;
    void clearPageStatusBits(uint32_t pageIndex) noexcept;
    void queueUpload(uint32_t pageIndex);
    void recordPatch(uint32_t pageIndex);
    void addToTable(std::vector<uint32_t>& table, PagePositionMember positionMember, uint32_t pageIndex);
    void removeFromTable(std::vector<uint32_t>& table, PagePositionMember positionMember, uint32_t pageIndex);
    void updateStateTables(
        uint32_t pageIndex,
        MeshletStreamPageResidencyState oldState,
        MeshletStreamPageResidencyState newState);
    uint64_t oldestAge(std::span<const uint32_t> pageIndices) const;
    void resetFrameStats();
    void consumeReadyRequestTasks(CPUProfileRecorder* profiler = nullptr);

    const scene::MeshletStreamAsset* asset_ = nullptr;
    MeshletStreamStorage storage_;
    std::unordered_map<uint32_t, PageEntry> pages_;
    std::span<const uint8_t> pageAdmissionMask_;
    bool prioritizeFallbackPins_ = false;
    std::deque<uint32_t> uploadQueue_;
    MeshletStreamPageLoader pageLoader_;
    std::unique_ptr<MeshletStreamLatencyTracker> latency_;
    // Dense 1-bit/page residency status tables maintained at every map/state/pin/queue transition.
    // Separate 1-bit arrays keep each hot loop at 512 pages per 64-byte cache line with zero
    // PageEntry pointers or batch-lifetime residency snapshots escaping into requests.
    // Missing, budget-blocked and in-flight pages remain eligible for latency tracking.
    std::vector<uint64_t> latencyExcludedPages_; // residentState || lockedFallback (when latency_ enabled)
    std::vector<uint64_t> trackedPages_;         // pages_.contains(page)
    std::vector<uint64_t> residentStatePages_;   // pages_.contains(page) && residentState(state)
    std::vector<uint64_t> inFlightPages_;        // pages_.contains(page) && (queued || state == PendingUpload)
    std::deque<MeshletStreamPageLoadResult> preparedPageLoads_;
    StreamingTaskQueue requestTaskQueue_;
    std::array<std::vector<PageRequest>, kStreamingMaxActiveTasks> requestTaskPages_;
    std::array<std::vector<uint32_t>, kStreamingMaxActiveTasks> requestTaskUnloadPages_;
    StreamingTaskQueue storageTaskQueue_;
    std::array<std::vector<uint32_t>, kStreamingMaxActiveTasks> storageTaskPages_;
    std::array<std::shared_ptr<StreamUploadCompletion>, kStreamingMaxActiveTasks> storageCompletions_;
    StreamingTaskQueue unloadTaskQueue_;
    std::array<std::vector<uint32_t>, kStreamingMaxActiveTasks> unloadTaskPages_;
    std::vector<GPUCompletionPoint> geometryUses_;
    std::array<std::vector<GPUCompletionPoint>, kStreamingMaxActiveTasks> unloadTaskUses_;
    StreamingTaskQueue updateTaskQueue_;
    std::array<std::vector<uint32_t>, kStreamingMaxActiveTasks> updateTaskPages_;
    std::vector<uint32_t> requestedPages_;
    std::vector<uint32_t> unloadRequestedPages_;
    std::vector<uint32_t> activePages_;
    std::vector<uint32_t> residentPages_;
    // unordered_map nodes survive rehash; remove these pointers before erasing a page.
    std::vector<PageEntry*> residentPageEntries_;
    std::vector<uint32_t> pendingPages_;
    std::vector<uint32_t> newlyResidentPages_;
    std::vector<uint32_t> newlyUnloadedPages_;
    struct EvictionCandidate {
        uint64_t lastUsedFrame;
        uint32_t pageIndex;
        bool prefetch;
    };
    std::vector<EvictionCandidate> evictionCandidates_;
    size_t evictionCandidateCursor_ = 0;
    size_t evictionSortedCount_ = 0;
    uint64_t evictionSortedMinimumAge_ = UINT64_MAX;
    bool evictionCandidatesBuilt_ = false;
    bool evictionAgeRejected_ = false;
    // Capacity gate only; smaller pages and completed frees still pass.
    bool budgetAdmissionExhausted_ = false;
    bool residentDemandFeedback_ = false;
    // Only transitions and pending prefetch hits need per-page writes. Hot pages
    // inherit the most recent complete feedback lazily until becoming unused.
    std::unordered_set<uint32_t> unusedResidentPages_;
    std::unordered_set<uint32_t> prefetchedResidentPages_;
    uint64_t demandEpoch_ = 0;
    uint64_t completeDemandEpoch_ = 0;
    uint64_t completeDemandFrame_ = 0;
    uint64_t completeDemandSourceFrame_ = 0;
    uint64_t latestDemandSourceFrame_ = 0;
    bool geometryReclaimPressure_ = false;
    bool clasReclaimPressure_ = false;
    uint32_t frameUnloadTaskIndex_ = kInvalidStreamingTaskIndex;
    // Lazily allocate 4 KiB index blocks. A slot is valid only if the current
    // scratch vector still has that page at the stored index; no epoch wrap or
    // full-table clear is needed between batches or dropped request tasks.
    static constexpr uint32_t kRequestIndexBlockSize = 1024;
    using RequestIndexBlock = std::array<uint32_t, kRequestIndexBlockSize>;
    std::vector<std::unique_ptr<RequestIndexBlock>> requestIndexBlocks_;
    struct RequestPriority {
        float benefit = -2.0f;
        uint32_t age = 0;
        double value = 0.0;
    };
    // Immutable asset payload sizes are implicit in this cache's lifetime.
    // Allocate only for blocks with executable candidates, not all feedback.
    using RequestPriorityBlock = std::array<RequestPriority, kRequestIndexBlockSize>;
    std::vector<std::unique_ptr<RequestPriorityBlock>> requestPriorityBlocks_;
    std::vector<PageRequest> requestScratch_;
    // One bit per logical page; clear only words touched by the previous batch.
    std::vector<uint64_t> unloadRequestBits_;
    std::vector<uint32_t> unloadRequestTouchedWords_;
    std::vector<StreamPageTablePatch> patches_;
    MeshletStreamResidencyStats stats_;
    uint64_t frameIndex_ = 0;
    uint32_t pageCount_ = 0;
    uint32_t maxResidentPages_ = 0;
    uint32_t queuedFrameCount_ = 3;
    uint32_t unloadDelayFrames_ = 1;
    uint32_t evictionAgeThresholdFrames_ = 1;
    uint32_t maxPageLoadsInFlight_ = 0;
    uint64_t prefetchReserveBytes_ = 0;
    uint32_t maxPageEvictionsPerFrame_ = 256;
    uint64_t maxEvictionBytesPerFrame_ = 0;
    bool immediateGpuRequests_ = false;
    bool completionDrivenUploads_ = true;
    bool gpuDecompression_ = false;
    uint64_t gpuDecompressionMinBatchBytes_ = 0;
    MeshletStreamTraffic traffic_;
    MeshletStreamThroughputTracker throughput_;
};

} // namespace metallic::render
