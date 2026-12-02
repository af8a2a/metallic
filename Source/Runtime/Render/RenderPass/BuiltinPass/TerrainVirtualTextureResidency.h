#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <optional>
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

struct TerrainVirtualTextureDemand {
    uint32_t virtualPage;
    uint32_t count;
};

struct TerrainVirtualTextureUpdate {
    TerrainVirtualTextureResidency residency;
    std::array<TerrainVirtualTexturePageWrite, TerrainVirtualTextureResidency::kPhysicalSlotCount> writes{};
    uint32_t writeCount = 0;
};

// The feedback packet contains one nonzero count per requested virtual page.
inline std::optional<TerrainVirtualTextureUpdate> planTerrainVirtualTextureUpdate(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    uint32_t budget)
{
    using Residency = TerrainVirtualTextureResidency;
    const auto resident = [&](uint32_t page) { return current.virtualToSlot[page] != 0; };
    if (budget == 0 || std::ranges::all_of(demand, resident, &TerrainVirtualTextureDemand::virtualPage)) {
        return std::nullopt;
    }

    std::array<TerrainVirtualTextureDemand, Residency::kVirtualPageCount> requested;
    const auto ranked = std::span(requested).first(demand.size());
    std::ranges::copy(demand, ranked.begin());
    std::ranges::sort(ranked, [&](const TerrainVirtualTextureDemand& a, const TerrainVirtualTextureDemand& b) {
        if (a.count != b.count) { return a.count > b.count; }
        if (resident(a.virtualPage) != resident(b.virtualPage)) { return resident(a.virtualPage); }
        return a.virtualPage < b.virtualPage;
    });
    const auto desired = ranked.first(std::min(ranked.size(), size_t(Residency::kPhysicalSlotCount)));
    if (std::ranges::all_of(desired, resident, &TerrainVirtualTextureDemand::virtualPage)) { return std::nullopt; }

    std::bitset<Residency::kVirtualPageCount> keep;
    for (const auto& request : desired) { keep.set(request.virtualPage); }

    // The inverse map uses page plus one so an empty slot needs no special page ID.
    std::array<uint32_t, Residency::kPhysicalSlotCount> slotOwner{};
    for (uint32_t page = 0; page < Residency::kVirtualPageCount; ++page) {
        if (const uint32_t entry = current.virtualToSlot[page]) { slotOwner[entry - 1] = page + 1; }
    }
    std::array<uint32_t, Residency::kPhysicalSlotCount> slotDemand{};
    for (const auto& request : demand) {
        if (const uint32_t entry = current.virtualToSlot[request.virtualPage]) {
            slotDemand[entry - 1] = request.count;
        }
    }
    std::array<uint32_t, Residency::kPhysicalSlotCount> available;
    uint32_t availableCount = 0;
    for (uint32_t slot = 0; slot < Residency::kPhysicalSlotCount; ++slot) {
        const uint32_t owner = slotOwner[slot];
        if (owner == 0 || !keep.test(owner - 1)) { available[availableCount++] = slot; }
    }
    std::ranges::sort(std::span(available).first(availableCount), {}, [&](uint32_t slot) {
        return std::tuple{slotOwner[slot] != 0, slotDemand[slot], slot};
    });

    TerrainVirtualTextureUpdate update{.residency = current};
    for (const auto& request : desired) {
        if (update.writeCount == budget) { break; }
        const uint32_t page = request.virtualPage;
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
