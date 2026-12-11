#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"
#include <memory>
#include <optional>
#include "Runtime/Task/TaskSystem.h"
#include "TerrainVirtualTextureResidency.h"

namespace metallic::render::builtin_pass {

namespace terrain_virtual_texture {

struct TerrainVirtualTexturePlanningWork {
    static constexpr uint32_t kMinPagesPerPartition = 64;
    static constexpr uint32_t kMaxPartitions =
        (TerrainVirtualTextureResidency::kFirstPinnedPage + kMinPagesPerPartition - 1) / kMinPagesPerPartition;

    TerrainVirtualTexturePlanningWork(const TerrainVirtualTextureResidency& current,
        std::span<const TerrainVirtualTextureDemand> demand, uint32_t pageBudget, uint32_t workerCount,
        TerrainVirtualTextureProtectedSlots slotsInFlight)
        : residency(current), protectedSlots(slotsInFlight),
          demandCount(static_cast<uint32_t>(prepareTerrainVirtualTextureDemand(current, demand, requests).size())),
          budget(pageBudget), partitionSize(std::max(kMinPagesPerPartition, (demandCount + workerCount - 1) / workerCount)),
          partitionCount(std::max(1u, (demandCount + partitionSize - 1) / partitionSize))
    {
    }

    std::span<TerrainVirtualTextureDemand> partition(uint32_t index)
    {
        const uint32_t first = index * partitionSize;
        return std::span(requests).subspan(first, std::min(partitionSize, demandCount - first));
    }

    void rankPartition(uint32_t index)
    {
        std::ranges::sort(partition(index), TerrainVirtualTextureDemandOrder{residency});
    }

    void finish()
    {
        const auto demand = std::span(requests).first(demandCount);
        const uint32_t desiredCount = std::min(demandCount, TerrainVirtualTextureResidency::kStreamedSlotCount);
        if (partitionCount == 1) {
            update = planTerrainVirtualTextureSlots(residency, demand, demand.first(desiredCount), budget, protectedSlots);
            finished = true;
            return;
        }

        // Only merge the desired prefix. The complete packet still supplies
        // demand counts for the eviction candidates outside that prefix.
        std::array<std::span<const TerrainVirtualTextureDemand>, kMaxPartitions> remaining;
        for (uint32_t i = 0; i < partitionCount; ++i) { remaining[i] = partition(i); }
        std::array<TerrainVirtualTextureDemand, TerrainVirtualTextureResidency::kStreamedSlotCount> desired;
        const TerrainVirtualTextureDemandOrder before{residency};
        for (uint32_t i = 0; i < desiredCount; ++i) {
            uint32_t best = partitionCount;
            for (uint32_t j = 0; j < partitionCount; ++j) {
                if (remaining[j].empty()) { continue; }
                if (best == partitionCount || before(remaining[j].front(), remaining[best].front())) { best = j; }
            }
            assert(best != partitionCount);
            desired[i] = remaining[best].front();
            remaining[best] = remaining[best].subspan(1);
        }
        update = planTerrainVirtualTextureSlots(residency, demand, std::span(desired).first(desiredCount), budget, protectedSlots);
        finished = true;
    }

    const TerrainVirtualTextureResidency residency;
    const TerrainVirtualTextureProtectedSlots protectedSlots;
    std::array<TerrainVirtualTextureDemand, TerrainVirtualTextureResidency::kFirstPinnedPage> requests;
    const uint32_t demandCount;
    const uint32_t budget;
    const uint32_t partitionSize;
    const uint32_t partitionCount;
    std::optional<TerrainVirtualTextureUpdate> update;
    bool finished = false;
};

} // namespace terrain_virtual_texture

class TerrainVirtualTexturePlanningJob {
public:
    TerrainVirtualTexturePlanningJob(std::shared_ptr<terrain_virtual_texture::TerrainVirtualTexturePlanningWork> work,
        task::TaskGraphRun run = {})
        : work_(std::move(work)), run_(std::move(run))
    {
    }

    bool isComplete() const
    {
        return work_ && (!run_.valid() || run_.isComplete());
    }

    uint32_t partitionCount() const
    {
        return work_ && run_.valid() ? work_->partitionCount : 0;
    }

    Result<std::optional<TerrainVirtualTextureUpdate>> takeResult()
    {
        if (!isComplete()) { return makeError(Error::InvalidArgument); }
        // TaskGraph completion publishes the final worker's writes. A
        // cancelled or failed graph may complete without a planning result.
        auto work = std::move(work_);
        if (!work->finished) { return makeError(Error::Failure); }
        return std::move(work->update);
    }

private:
    std::shared_ptr<terrain_virtual_texture::TerrainVirtualTexturePlanningWork> work_;
    task::TaskGraphRun run_;
};

inline Result<std::optional<TerrainVirtualTexturePlanningJob>> scheduleTerrainVirtualTexturePlan(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    uint32_t budget,
    TerrainVirtualTextureProtectedSlots protectedSlots = {})
{
    if (budget == 0 || !terrain_virtual_texture::terrainVirtualTextureHasMissingPages(current, demand)) {
        return std::nullopt;
    }

    const auto system = task::detail::tryAcquireTaskSystem();
    const bool useWorkers = system && system->acceptingTasks();
    using Work = terrain_virtual_texture::TerrainVirtualTexturePlanningWork;
    auto work = std::make_shared<Work>(current, demand, budget, useWorkers ? system->workerCount() : 1u, protectedSlots);
    if (!useWorkers) {
        work->rankPartition(0);
        work->finish();
        return std::optional<TerrainVirtualTexturePlanningJob>(std::in_place, std::move(work));
    }

    task::TaskGraph graph("Plan terrain VT update");
    std::array<task::TaskNodeHandle, Work::kMaxPartitions> partitions;
    for (uint32_t i = 0; i < work->partitionCount; ++i) {
        partitions[i] = graph.addTask({.name = "Rank terrain VT feedback", .category = "Render preparation", .userTag = i},
            [work, i] {
                work->rankPartition(i);
                if (work->partitionCount == 1) { work->finish(); }
            });
    }
    if (work->partitionCount > 1) {
        const auto merge = graph.addTask({.name = "Plan terrain VT slots", .category = "Render preparation"},
            [work] { work->finish(); });
        for (const auto partition : std::span(partitions).first(work->partitionCount)) {
            if (!graph.addDependency(partition, merge)) { return makeError(Error::Failure); }
        }
    }

    auto run = system->submit(std::move(graph));
    if (!run) { return makeError(Error::Failure); }
    return std::optional<TerrainVirtualTexturePlanningJob>(std::in_place, std::move(work), std::move(*run));
}

} // namespace metallic::render::builtin_pass
