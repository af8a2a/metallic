#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <limits>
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

    static constexpr uint32_t parentPage(uint32_t page)
    {
        const uint32_t mip = pageMip(page);
        assert(mip < kLastMip);
        const uint32_t pages = mipPages(mip);
        const uint32_t local = page - mipOffset(mip);
        return mipOffset(mip + 1) + (local / pages / 2) * (pages / 2) + (local % pages / 2);
    }

    // Exact residency for feedback and eviction. Zero denotes an unoccupied page.
    std::array<uint32_t, kVirtualPageCount> virtualToSlot{};
};

using TerrainVirtualTextureProtectedSlots = std::bitset<TerrainVirtualTextureResidency::kPhysicalSlotCount>;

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
    TerrainVirtualTextureProtectedSlots evictedSlots;
};

namespace terrain_virtual_texture {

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
        const uint32_t aMip = TerrainVirtualTextureResidency::pageMip(a.virtualPage);
        const uint32_t bMip = TerrainVirtualTextureResidency::pageMip(b.virtualPage);
        if (aMip != bMip) { return aMip > bMip; }
        return a.virtualPage < b.virtualPage;
    }
};

inline std::span<TerrainVirtualTextureDemand> prepareTerrainVirtualTextureDemand(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    std::span<TerrainVirtualTextureDemand> output)
{
    using Residency = TerrainVirtualTextureResidency;
    constexpr uint32_t firstParent = Residency::mipOffset(1);
    constexpr uint32_t parentCount = Residency::kFirstPinnedPage - firstParent;
    std::array<uint32_t, parentCount> childCoverage{};
    std::bitset<Residency::kFirstPinnedPage> requested;
    uint32_t count = 0;
    for (const auto& request : demand) {
        if (request.virtualPage >= Residency::kFirstPinnedPage) { continue; }
        output[count++] = request;
        requested.set(request.virtualPage);
        if (current.virtualToSlot[request.virtualPage] != 0) { continue; }
        const uint32_t parent = Residency::parentPage(request.virtualPage);
        if (parent < Residency::kFirstPinnedPage) {
            auto& coverage = childCoverage[parent - firstParent];
            coverage += std::min(request.count, std::numeric_limits<uint32_t>::max() - coverage);
        }
    }

    std::array<TerrainVirtualTextureDemand, parentCount> inferred;
    uint32_t inferredCount = 0;
    for (uint32_t i = 0; i < parentCount; ++i) {
        if (childCoverage[i] == 0) { continue; }
        const uint32_t page = i + firstParent;
        if (!requested.test(page)) {
            inferred[inferredCount++] = {page, childCoverage[i]};
        }
    }
    for (auto& request : output.first(count)) {
        if (request.virtualPage < firstParent) { continue; }
        // Adjacent-mip feedback may already count the child's pixels here.
        request.count = std::max(request.count, childCoverage[request.virtualPage - firstParent]);
    }

    // Keep capacity for all explicit requests before adding speculative parents.
    if (count < Residency::kStreamedSlotCount && inferredCount != 0) {
        const uint32_t additional = std::min(Residency::kStreamedSlotCount - count, inferredCount);
        auto parents = std::span(inferred).first(inferredCount);
        std::ranges::partial_sort(parents, parents.begin() + additional, TerrainVirtualTextureDemandOrder{current});
        std::ranges::copy(parents.first(additional), output.begin() + count);
        count += additional;
    }
    return output.first(count);
}

inline std::optional<TerrainVirtualTextureUpdate> planTerrainVirtualTextureSlots(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    std::span<const TerrainVirtualTextureDemand> desired,
    uint32_t budget,
    const TerrainVirtualTextureProtectedSlots& protectedSlots)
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
    std::array<uint32_t, Residency::kPhysicalSlotCount> writable;
    std::array<uint32_t, Residency::kPhysicalSlotCount> victims;
    uint32_t writableCount = 0;
    uint32_t victimCount = 0;
    uint32_t retiringCount = 0;
    for (uint32_t slot = 0; slot < Residency::kPhysicalSlotCount; ++slot) {
        const uint32_t owner = slotOwner[slot];
        if (owner == 0) {
            if (protectedSlots.test(slot)) { ++retiringCount; }
            else { writable[writableCount++] = slot; }
        } else if (!keep.test(owner - 1)) {
            victims[victimCount++] = slot;
        }
    }

    TerrainVirtualTextureUpdate update{.residency = current};
    uint32_t queued = 0;
    const auto assignPage = [&](uint32_t page) {
        if (current.virtualToSlot[page] != 0 || queued == budget) { return; }
        ++queued;
        if (update.writeCount == writableCount) { return; }
        // A pending planner can still be running after the current table is
        // submitted again. No later submission can read an unmapped slot.
        const uint32_t slot = writable[update.writeCount];
        update.residency.virtualToSlot[page] = slot + 1;
        update.writes[update.writeCount++] = {page, slot};
    };

    // Guarantee a fallback for the entire terrain in the first submitted batch.
    assignPage(Residency::kRootPage);
    for (uint32_t page = Residency::kFirstPinnedPage; page < Residency::kRootPage; ++page) { assignPage(page); }
    for (const auto& request : desired) {
        if (queued == budget) { break; }
        assignPage(request.virtualPage);
    }

    const uint32_t waiting = queued - update.writeCount;
    const uint32_t retireCount = std::min(waiting - std::min(waiting, retiringCount), victimCount);
    if (retireCount != 0) {
        auto candidates = std::span(victims).first(victimCount);
        std::ranges::partial_sort(candidates, candidates.begin() + retireCount, {}, [&](uint32_t slot) {
            return std::tuple{slotDemand[slot], slot};
        });
        for (const uint32_t slot : candidates.first(retireCount)) {
            update.residency.virtualToSlot[slotOwner[slot] - 1] = 0;
            update.evictedSlots.set(slot);
        }
    }
    if (update.writeCount == 0 && update.evictedSlots.none()) { return std::nullopt; }
    resolveTerrainVirtualTexturePageTable(update);
    return update;
}

} // namespace terrain_virtual_texture

// The feedback packet contains one nonzero count per requested virtual page.
inline std::optional<TerrainVirtualTextureUpdate> planTerrainVirtualTextureUpdate(
    const TerrainVirtualTextureResidency& current,
    std::span<const TerrainVirtualTextureDemand> demand,
    uint32_t budget,
    TerrainVirtualTextureProtectedSlots protectedSlots = {})
{
    if (budget == 0 || !terrain_virtual_texture::terrainVirtualTextureHasMissingPages(current, demand)) {
        return std::nullopt;
    }

    using Residency = TerrainVirtualTextureResidency;
    std::array<TerrainVirtualTextureDemand, Residency::kFirstPinnedPage> requested;
    const auto ranked = terrain_virtual_texture::prepareTerrainVirtualTextureDemand(current, demand, requested);
    std::ranges::sort(ranked, terrain_virtual_texture::TerrainVirtualTextureDemandOrder{current});
    return terrain_virtual_texture::planTerrainVirtualTextureSlots(current, ranked,
        ranked.first(std::min(ranked.size(), size_t(Residency::kStreamedSlotCount))), budget, protectedSlots);
}

} // namespace metallic::render::builtin_pass
