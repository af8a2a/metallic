#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>

namespace metallic::render::builtin_pass {

struct TerrainVirtualTextureResidency {
    static constexpr uint32_t kMip0Pages = 32;
    static constexpr uint32_t kMipCount = std::bit_width(kMip0Pages);
    static constexpr uint32_t kLastMip = kMipCount - 1;
    static constexpr uint32_t kVirtualPageCount = (4 * kMip0Pages * kMip0Pages - 1) / 3;
    static constexpr uint32_t kRootPage = kVirtualPageCount - 1;
    static constexpr uint32_t kFirstPinnedMip = kLastMip - 1;
    static constexpr uint32_t kPinnedPageCount = 2 * 2 + 1;
    static constexpr uint32_t kFirstPinnedPage = kVirtualPageCount - kPinnedPageCount;
    static constexpr uint32_t kPhysicalSlotCount = 11 * 15;
    static constexpr uint32_t kStreamedSlotCount = kPhysicalSlotCount - kPinnedPageCount;
    static constexpr uint32_t kDefaultPageBudget = 4;
    static constexpr uint32_t kResolvedMipShift = 8;
    static constexpr uint32_t kSlotMask = (1u << kResolvedMipShift) - 1;
    static_assert(kPhysicalSlotCount <= kSlotMask);

    static constexpr uint32_t mipPages(uint32_t mip) { return kMip0Pages >> mip; }

    static constexpr uint32_t mipOffset(uint32_t mip)
    {
        const uint32_t pages = mipPages(mip);
        return (kMip0Pages * kMip0Pages - pages * pages) * 4 / 3;
    }

    static constexpr uint32_t pageMip(uint32_t page)
    {
        uint32_t mip = 0;
        while (mip < kLastMip && page >= mipOffset(mip + 1)) { ++mip; }
        return mip;
    }

    // Exact residency for feedback and eviction. Zero denotes an unoccupied page.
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
    // Each entry resolves to the nearest resident mip and its slot plus one.
    std::array<uint32_t, TerrainVirtualTextureResidency::kVirtualPageCount> resolvedPageTable{};
    std::array<TerrainVirtualTexturePageWrite, TerrainVirtualTextureResidency::kPhysicalSlotCount> writes{};
    uint32_t writeCount = 0;
};

namespace terrain_virtual_texture {

inline std::span<TerrainVirtualTextureDemand> copyTerrainVirtualTextureStreamedDemand(
    std::span<const TerrainVirtualTextureDemand> demand,
    std::span<TerrainVirtualTextureDemand> output)
{
    const auto copied = std::ranges::copy_if(demand, output.begin(), [](const auto& request) {
        return request.virtualPage < TerrainVirtualTextureResidency::kFirstPinnedPage;
    });
    return output.first(copied.out - output.begin());
}

inline bool terrainVirtualTextureHasMissingPages(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand)
{
    using Residency = TerrainVirtualTextureResidency;
    const auto pinned = std::span(current.virtualToSlot).subspan(Residency::kFirstPinnedPage);
    return std::ranges::find(pinned, 0u) != pinned.end() ||
        std::ranges::any_of(demand, [&](const auto& request) { return current.virtualToSlot[request.virtualPage] == 0; });
}

inline void resolveTerrainVirtualTexturePageTable(TerrainVirtualTextureUpdate& update)
{
    using Residency = TerrainVirtualTextureResidency;
    const auto& slots = update.residency.virtualToSlot;
    auto& table = update.resolvedPageTable;
    assert(slots[Residency::kRootPage] != 0);
    table[Residency::kRootPage] = (Residency::kLastMip << Residency::kResolvedMipShift) | slots[Residency::kRootPage];
    for (uint32_t mip = Residency::kLastMip; mip > 0;) {
        --mip;
        const uint32_t pages = Residency::mipPages(mip);
        const uint32_t first = Residency::mipOffset(mip);
        const uint32_t parentFirst = Residency::mipOffset(mip + 1);
        for (uint32_t y = 0; y < pages; ++y) {
            for (uint32_t x = 0; x < pages; ++x) {
                const uint32_t page = first + y * pages + x;
                const uint32_t parent = parentFirst + (y / 2) * (pages / 2) + x / 2;
                table[page] = slots[page] != 0 ? (mip << Residency::kResolvedMipShift) | slots[page] : table[parent];
            }
        }
    }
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
    for (uint32_t page = Residency::kFirstPinnedPage; page < Residency::kVirtualPageCount; ++page) { keep.set(page); }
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
    const auto assignPage = [&](uint32_t page) {
        if (current.virtualToSlot[page] != 0 || update.writeCount == budget) { return; }
        assert(update.writeCount < availableCount);
        const uint32_t slot = available[update.writeCount];
        if (const uint32_t owner = slotOwner[slot]) { update.residency.virtualToSlot[owner - 1] = 0; }
        update.residency.virtualToSlot[page] = slot + 1;
        update.writes[update.writeCount++] = {page, slot};
    };

    // Guarantee a fallback for the entire terrain in the first submitted batch.
    assignPage(Residency::kRootPage);
    for (uint32_t page = Residency::kFirstPinnedPage; page < Residency::kRootPage; ++page) { assignPage(page); }
    for (const auto& request : desired) {
        if (update.writeCount == budget) { break; }
        assignPage(request.virtualPage);
    }
    resolveTerrainVirtualTexturePageTable(update);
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
    std::array<TerrainVirtualTextureDemand, Residency::kFirstPinnedPage> requested;
    const auto ranked = terrain_virtual_texture::copyTerrainVirtualTextureStreamedDemand(demand, requested);
    std::ranges::sort(ranked, terrain_virtual_texture::TerrainVirtualTextureDemandOrder{current});
    return terrain_virtual_texture::planTerrainVirtualTextureSlots(current, ranked,
        ranked.first(std::min(ranked.size(), size_t(Residency::kStreamedSlotCount))), budget);
}

} // namespace metallic::render::builtin_pass
