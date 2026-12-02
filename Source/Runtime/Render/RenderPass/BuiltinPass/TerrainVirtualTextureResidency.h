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

namespace terrain_virtual_texture {

inline bool terrainVirtualTextureHasMissingPages(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand)
{
    return std::ranges::any_of(demand, [&](const auto& request) {
        return current.virtualToSlot[request.virtualPage] == 0;
    });
}

struct TerrainVirtualTextureDemandOrder {
    const TerrainVirtualTextureResidency& residency;

    bool operator()(const TerrainVirtualTextureDemand& a, const TerrainVirtualTextureDemand& b) const
    {
        if (a.count != b.count) { return a.count > b.count; }
        const bool aResident = residency.virtualToSlot[a.virtualPage] != 0;
        const bool bResident = residency.virtualToSlot[b.virtualPage] != 0;
        if (aResident != bResident) { return aResident; }
        return a.virtualPage < b.virtualPage;
    }
};

inline std::optional<TerrainVirtualTextureUpdate> planTerrainVirtualTextureSlots(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    std::span<const TerrainVirtualTextureDemand> desired,
    uint32_t budget)
{
    using Residency = TerrainVirtualTextureResidency;
    if (!terrainVirtualTextureHasMissingPages(current, desired)) { return std::nullopt; }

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
        if (current.virtualToSlot[page] != 0) { continue; }
        assert(update.writeCount < availableCount);
        const uint32_t slot = available[update.writeCount];
        if (const uint32_t owner = slotOwner[slot]) { update.residency.virtualToSlot[owner - 1] = 0; }
        update.residency.virtualToSlot[page] = slot + 1;
        update.writes[update.writeCount++] = {page, slot};
    }
    return update;
}

} // namespace terrain_virtual_texture

// The feedback packet contains one nonzero count per requested virtual page.
inline std::optional<TerrainVirtualTextureUpdate> planTerrainVirtualTextureUpdate(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    uint32_t budget)
{
    if (budget == 0 || !terrain_virtual_texture::terrainVirtualTextureHasMissingPages(current, demand)) {
        return std::nullopt;
    }

    using Residency = TerrainVirtualTextureResidency;
    std::array<TerrainVirtualTextureDemand, Residency::kVirtualPageCount> requested;
    const auto ranked = std::span(requested).first(demand.size());
    std::ranges::copy(demand, ranked.begin());
    std::ranges::sort(ranked, terrain_virtual_texture::TerrainVirtualTextureDemandOrder{current});
    return terrain_virtual_texture::planTerrainVirtualTextureSlots(current, demand,
        ranked.first(std::min(ranked.size(), size_t(Residency::kPhysicalSlotCount))), budget);
}

} // namespace metallic::render::builtin_pass
