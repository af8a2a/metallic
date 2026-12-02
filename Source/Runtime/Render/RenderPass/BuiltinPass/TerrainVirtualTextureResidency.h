#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <span>
#include <tuple>

namespace metallic::render::builtin_pass {

struct TerrainVirtualTextureResidency {
    static constexpr uint32_t kVirtualPageCount = 32 * 32;
    static constexpr uint32_t kPhysicalSlotCount = 11 * 15;
    static constexpr uint32_t kDefaultPageBudget = 4;

    // Zero denotes a miss. Resident entries store the slot plus one.
    std::array<uint32_t, kVirtualPageCount> virtualToSlot{};
};

struct TerrainVirtualTexturePageWrite {
    uint32_t virtualPage = 0;
    uint32_t physicalSlot = 0;
};

struct TerrainVirtualTextureUpdate {
    TerrainVirtualTextureResidency residency;
    std::array<TerrainVirtualTexturePageWrite, TerrainVirtualTextureResidency::kPhysicalSlotCount> writes{};
    uint32_t writeCount = 0;
};

inline TerrainVirtualTextureUpdate planTerrainVirtualTextureUpdate(
    const TerrainVirtualTextureResidency& current,
    std::span<const uint32_t, TerrainVirtualTextureResidency::kVirtualPageCount> demand,
    uint32_t budget)
{
    using Residency = TerrainVirtualTextureResidency;
    TerrainVirtualTextureUpdate update{.residency = current};
    if (budget == 0) { return update; }

    std::array<uint32_t, Residency::kVirtualPageCount> requested;
    uint32_t requestedCount = 0;
    bool hasMiss = false;
    for (uint32_t page = 0; page < Residency::kVirtualPageCount; ++page) {
        if (demand[page] == 0) { continue; }
        requested[requestedCount++] = page;
        hasMiss |= current.virtualToSlot[page] == 0;
    }
    if (!hasMiss) { return update; }

    const auto ranked = std::span(requested).first(requestedCount);
    const auto resident = [&](uint32_t page) { return current.virtualToSlot[page] != 0; };
    std::ranges::sort(ranked, [&](uint32_t a, uint32_t b) {
        if (demand[a] != demand[b]) { return demand[a] > demand[b]; }
        if (resident(a) != resident(b)) { return resident(a); }
        return a < b;
    });
    const auto desired = ranked.first(std::min(requestedCount, Residency::kPhysicalSlotCount));
    if (std::ranges::all_of(desired, resident)) { return update; }

    std::bitset<Residency::kVirtualPageCount> keep;
    for (const uint32_t page : desired) { keep.set(page); }

    // The inverse map uses page plus one so an empty slot needs no special page ID.
    std::array<uint32_t, Residency::kPhysicalSlotCount> slotOwner{};
    for (uint32_t page = 0; page < Residency::kVirtualPageCount; ++page) {
        if (const uint32_t entry = current.virtualToSlot[page]) { slotOwner[entry - 1] = page + 1; }
    }
    std::array<uint32_t, Residency::kPhysicalSlotCount> available;
    uint32_t availableCount = 0;
    for (uint32_t slot = 0; slot < Residency::kPhysicalSlotCount; ++slot) {
        const uint32_t owner = slotOwner[slot];
        if (owner == 0 || !keep.test(owner - 1)) { available[availableCount++] = slot; }
    }
    std::ranges::sort(std::span(available).first(availableCount), {}, [&](uint32_t slot) {
        const uint32_t owner = slotOwner[slot];
        return std::tuple{owner != 0, owner == 0 ? 0u : demand[owner - 1], slot};
    });

    for (const uint32_t page : desired) {
        if (update.writeCount == budget) { break; }
        if (resident(page)) { continue; }
        assert(update.writeCount < availableCount);
        const uint32_t slot = available[update.writeCount];
        if (const uint32_t owner = slotOwner[slot]) { update.residency.virtualToSlot[owner - 1] = 0; }
        update.residency.virtualToSlot[page] = slot + 1;
        update.writes[update.writeCount++] = {page, slot};
    }
    return update;
}

} // namespace metallic::render::builtin_pass
