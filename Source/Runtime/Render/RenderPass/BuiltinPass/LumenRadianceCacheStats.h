#pragma once

#include <cstddef>
#include <cstdint>

namespace metallic::render::builtin_pass {

inline constexpr uint32_t kLumenRadianceCacheStatsWordCount = 8u;

inline constexpr uint32_t kLumenRadianceCacheStatsAllocatedProbes = 0u;
inline constexpr uint32_t kLumenRadianceCacheStatsMaxNumProbes = 1u;
inline constexpr uint32_t kLumenRadianceCacheStatsTracedProbes = 2u;
inline constexpr uint32_t kLumenRadianceCacheStatsTraceBudget = 3u;
inline constexpr uint32_t kLumenRadianceCacheStatsMinNewProbeTraceCost = 4u;
inline constexpr uint32_t kLumenRadianceCacheStatsMaxProbesToTrace = 5u;
inline constexpr uint32_t kLumenRadianceCacheStatsPriorityBucket = 6u;
inline constexpr uint32_t kLumenRadianceCacheStatsFlags = 7u;

inline constexpr uint32_t kLumenRadianceCacheStatsFlagHistoryValid = 1u << 0u;
inline constexpr uint32_t kLumenRadianceCacheStatsFlagGlobalLightingChanged = 1u << 1u;
inline constexpr uint32_t kLumenRadianceCacheStatsFlagAtlasSaturated = 1u << 2u;
inline constexpr uint32_t kLumenRadianceCacheStatsFlagBudgetPressured = 1u << 3u;

struct LumenRadianceCacheUpdateStats {
    uint32_t allocatedProbes = 0u;
    uint32_t maxNumProbes = 0u;
    uint32_t tracedProbes = 0u;
    uint32_t traceBudget = 0u;
    uint32_t minNewProbeTraceCost = 0u;
    uint32_t maxProbesToTrace = 0u;
    uint32_t priorityBucket = 0u;
    uint32_t flags = 0u;

    bool historyValid() const { return (flags & kLumenRadianceCacheStatsFlagHistoryValid) != 0u; }
    bool globalLightingChanged() const { return (flags & kLumenRadianceCacheStatsFlagGlobalLightingChanged) != 0u; }
    bool atlasSaturated() const { return (flags & kLumenRadianceCacheStatsFlagAtlasSaturated) != 0u; }
    bool budgetPressured() const { return (flags & kLumenRadianceCacheStatsFlagBudgetPressured) != 0u; }
};

static_assert(sizeof(LumenRadianceCacheUpdateStats) == kLumenRadianceCacheStatsWordCount * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, allocatedProbes) == kLumenRadianceCacheStatsAllocatedProbes * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, maxNumProbes) == kLumenRadianceCacheStatsMaxNumProbes * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, tracedProbes) == kLumenRadianceCacheStatsTracedProbes * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, traceBudget) == kLumenRadianceCacheStatsTraceBudget * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, minNewProbeTraceCost) == kLumenRadianceCacheStatsMinNewProbeTraceCost * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, maxProbesToTrace) == kLumenRadianceCacheStatsMaxProbesToTrace * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, priorityBucket) == kLumenRadianceCacheStatsPriorityBucket * sizeof(uint32_t));
static_assert(offsetof(LumenRadianceCacheUpdateStats, flags) == kLumenRadianceCacheStatsFlags * sizeof(uint32_t));

} // namespace metallic::render::builtin_pass
