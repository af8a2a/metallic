#pragma once

#include "TerrainVirtualTextureJobs.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Scene/TerrainHeightField.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstring>
#include <spdlog/spdlog.h>
#include <vector>

namespace metallic::render::builtin_pass {

struct TerrainVirtualTextureCache {
    static constexpr uint32_t kVirtualPages = TerrainVirtualTextureResidency::kMip0Pages;
    static constexpr uint32_t kSlotSize = 136;
    static constexpr uint32_t kAtlasColumns = 11;
    static constexpr uint32_t kAtlasRows = 15;
    static constexpr uint32_t kPageCount = kAtlasColumns * kAtlasRows;
    static constexpr uint32_t kAtlasWidth = kAtlasColumns * kSlotSize;
    static constexpr uint32_t kAtlasHeight = kAtlasRows * kSlotSize;
    static constexpr uint32_t kHeaderWords = 12;
    static constexpr uint32_t kVirtualPageCount = TerrainVirtualTextureResidency::kVirtualPageCount;
    static constexpr uint32_t kPageBudget = TerrainVirtualTextureResidency::kDefaultPageBudget;
    static constexpr uint32_t kFeedbackBytes = kVirtualPageCount * sizeof(uint32_t);
    static constexpr uint32_t kFeedbackHeaderBytes = 2 * sizeof(uint32_t);
    static constexpr uint32_t kFeedbackReadbackBytes =
        kFeedbackHeaderBytes + kVirtualPageCount * sizeof(TerrainVirtualTextureDemand);
    static_assert(kSlotSize % 4 == 0);
    static_assert(kPageCount == TerrainVirtualTextureResidency::kPhysicalSlotCount);
    static_assert(sizeof(TerrainVirtualTextureDemand) == 2 * sizeof(uint32_t));

    struct FeedbackSlot {
        std::unique_ptr<Buffer> readback;
        GPUCompletionPoint completion;
        std::shared_ptr<SubmissionTransaction> submission;
        uint64_t frame = 0;
    };

    // Each submitted table is immutable until all its consuming commands retire.
    std::shared_ptr<Buffer> table;
    std::array<uint32_t, kHeaderWords> tableHeader{};
    TerrainVirtualTextureResidency residency;
    std::unique_ptr<Buffer> zeroFeedback;
    std::unique_ptr<Buffer> feedback;
    std::array<FeedbackSlot, 4> feedbackSlots;
    std::array<TerrainVirtualTextureDemand, kVirtualPageCount> demand;
    uint32_t demandCount = 0;
    uint64_t lastFeedbackFrame = 0;
    std::unique_ptr<Buffer> heightfield;
    std::unique_ptr<Texture> color;
    std::unique_ptr<Texture> normalRoughness;
    std::unique_ptr<TextureView> colorView;
    std::unique_ptr<TextureView> normalRoughnessView;
    uint64_t sceneIdentity = 0;
    uint64_t materialRevision = 0;
    uint64_t textureRevision = 0;
    bool initialized = false;

    Result<> beginFeedbackFrame()
    {
        auto collected = collectFeedback();
        if (!collected || pendingPlan_) { return collected; }
        const auto protectedSlots = collectRetiredSlots();
        auto plan = scheduleTerrainVirtualTexturePlan(residency, std::span(demand).first(demandCount), pageBudget_, protectedSlots);
        if (!plan) { return makeError(plan.error()); }
        pendingPlan_ = std::move(*plan);
        if (pendingPlan_) {
            spdlog::debug("[Terrain VT] feedback frame={} requests={} planningPartitions={} protected={}",
                lastFeedbackFrame, demandCount, pendingPlan_->partitionCount(), protectedSlots.count());
        }
        return {};
    }

    Result<std::optional<TerrainVirtualTextureUpdate>> takePageUpdate(uint32_t pageBudget)
    {
        if (pageBudget_ != pageBudget) {
            // The old budget was captured by the worker's immutable job.
            pageBudget_ = pageBudget;
            pendingPlan_.reset();
        }
        if (!pendingPlan_ && residency.virtualToSlot[TerrainVirtualTextureResidency::kRootPage] == 0) {
            // The first use precedes its frame-head hook. Bake coarse pages before the first lookup.
            return planTerrainVirtualTextureUpdate(residency, {}, pageBudget);
        }
        if (!pendingPlan_ || !pendingPlan_->isComplete()) { return std::optional<TerrainVirtualTextureUpdate>{}; }
        auto plan = pendingPlan_->takeResult();
        pendingPlan_.reset();
        return plan;
    }

    void reserveSlotRetirement(const TerrainVirtualTextureProtectedSlots& evictedSlots)
    {
        if (evictedSlots.any() && lastTableReader_.valid()) { retiredSlots_.reserve(retiredSlots_.size() + 1); }
    }

    void acceptPageTable(std::shared_ptr<Buffer> nextTable, const TerrainVirtualTextureResidency& nextResidency,
        const TerrainVirtualTextureProtectedSlots& evictedSlots, const GPUCompletionPoint& reader) noexcept
    {
        if (evictedSlots.any() && lastTableReader_.valid()) {
            assert(retiredSlots_.size() < retiredSlots_.capacity());
            retiredSlots_.push_back({evictedSlots, lastTableReader_});
        }
        table = std::move(nextTable);
        residency = nextResidency;
        initialized = true;
        acceptTableReader(reader);
    }

    void acceptTableReader(const GPUCompletionPoint& reader) noexcept
    {
        // The latest accepted graphics reader also orders earlier readers of this table.
        lastTableReader_ = reader;
    }

    TerrainVirtualTextureProtectedSlots collectRetiredSlots()
    {
        std::erase_if(retiredSlots_, [](const RetiredSlots& retired) {
            if (!retired.completion.isComplete()) { return false; }
            spdlog::debug("[Terrain VT] released {} physical slots", retired.slots.count());
            return true;
        });
        TerrainVirtualTextureProtectedSlots protectedSlots;
        for (const auto& retired : retiredSlots_) { protectedSlots |= retired.slots; }
        return protectedSlots;
    }

private:
    struct RetiredSlots {
        TerrainVirtualTextureProtectedSlots slots;
        GPUCompletionPoint completion;
    };

    Result<> collectFeedback()
    {
        FeedbackSlot* newest = nullptr;
        for (auto& slot : feedbackSlots) {
            if (!slot.submission) { continue; }
            const bool cancelled = slot.completion.isCancelled() || slot.submission->cancelled();
            if (!cancelled) {
                if (!slot.submission->resolved() || !slot.completion.isComplete()) { continue; }
                if (slot.frame >= lastFeedbackFrame && (!newest || slot.frame > newest->frame)) {
                    newest = &slot;
                }
            }
            slot.submission.reset();
            slot.completion = {};
        }
        if (!newest) { return {}; }

        const auto* words = static_cast<const uint32_t*>(newest->readback->map());
        if (!words) { return makeError(Error::Failure); }
        newest->readback->invalidate();
        const uint32_t count = words[0];
        if (count > kVirtualPageCount) {
            newest->readback->unmap();
            return makeError(Error::Failure);
        }
        std::memcpy(demand.data(), words + kFeedbackHeaderBytes / sizeof(uint32_t),
            count * sizeof(TerrainVirtualTextureDemand));
        newest->readback->unmap();
        demandCount = count;
        lastFeedbackFrame = newest->frame;
        return {};
    }

    uint32_t pageBudget_ = kPageBudget;
    std::optional<TerrainVirtualTexturePlanningJob> pendingPlan_;
    GPUCompletionPoint lastTableReader_;
    std::vector<RetiredSlots> retiredSlots_;
};

inline Result<std::shared_ptr<Buffer>> makeTerrainVirtualTextureTable(Device& device,
    const TerrainVirtualTextureCache& cache, const TerrainVirtualTextureUpdate& update)
{
    using Cache = TerrainVirtualTextureCache;
    // Keep the header, resolved page map and the current producer batch at
    // fixed offsets shared with TerrainVirtualTexture.slang.
    std::array<uint32_t, Cache::kHeaderWords + Cache::kVirtualPageCount + 2 * Cache::kPageBudget> words{};
    std::ranges::copy(cache.tableHeader, words.begin());
    std::ranges::copy(update.resolvedPageTable, words.begin() + Cache::kHeaderWords);
    for (uint32_t i = 0; i < update.writeCount; ++i) {
        const auto& write = update.writes[i];
        const auto index = Cache::kHeaderWords + Cache::kVirtualPageCount + i * 2;
        words[index] = write.virtualPage;
        words[index + 1] = write.physicalSlot;
    }
    auto buffer = device.createBuffer({.size = sizeof(words), .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload});
    if (!buffer) { return makeError(buffer.error()); }
    auto* mapped = (*buffer)->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, words.data(), sizeof(words));
    (*buffer)->flush();
    (*buffer)->unmap();
    return std::shared_ptr<Buffer>(std::move(*buffer));
}

inline Result<> initializeTerrainVirtualTexture(Device& device, const scene::TerrainHeightField& heightfield,
    uint32_t sourceMaterial, bool compressed, TerrainVirtualTextureCache& cache)
{
    using Cache = TerrainVirtualTextureCache;
    const auto xs = heightfield.xCoordinates();
    const auto zs = heightfield.zCoordinates();
    const auto heights = heightfield.heights();
    const auto normals = heightfield.normals();
    cache.tableHeader = {
        Cache::kVirtualPages, Cache::kAtlasColumns, uint32_t(compressed), sourceMaterial,
        uint32_t(xs.size()), uint32_t(zs.size()), std::bit_cast<uint32_t>(xs.front()),
        std::bit_cast<uint32_t>(zs.front()), std::bit_cast<uint32_t>(xs.back() - xs.front()),
        std::bit_cast<uint32_t>(zs.back() - zs.front()), Cache::kAtlasWidth, Cache::kAtlasHeight,
    };
    auto table = makeTerrainVirtualTextureTable(device, cache, {});
    if (!table) { return makeError(table.error()); }
    cache.table = std::move(*table);

    auto zero = device.createBuffer({.size = Cache::kFeedbackBytes, .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload});
    if (!zero) { return makeError(zero.error()); }
    auto* zeroData = (*zero)->map();
    if (!zeroData) { return makeError(Error::Failure); }
    std::memset(zeroData, 0, Cache::kFeedbackBytes);
    (*zero)->flush();
    (*zero)->unmap();
    cache.zeroFeedback = std::move(*zero);

    auto feedback = device.createBuffer({.size = Cache::kFeedbackBytes,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination});
    if (!feedback) { return makeError(feedback.error()); }
    cache.feedback = std::move(*feedback);
    for (auto& slot : cache.feedbackSlots) {
        auto readback = device.createBuffer({.size = Cache::kFeedbackReadbackBytes, .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostReadback});
        if (!readback) { return makeError(readback.error()); }
        slot.readback = std::move(*readback);
    }

    const uint64_t heightBytes = heights.size() * sizeof(std::array<float, 4>);
    auto heightBuffer = device.createBuffer({.size = heightBytes, .structureStride = 16,
        .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
    if (!heightBuffer) { return makeError(heightBuffer.error()); }
    auto* heightData = static_cast<std::array<float, 4>*>((*heightBuffer)->map());
    if (!heightData) { return makeError(Error::Failure); }
    for (size_t i = 0; i < heights.size(); ++i) {
        heightData[i] = {heights[i], normals[i].x, normals[i].y, normals[i].z};
    }
    (*heightBuffer)->flush({0, heightBytes});
    (*heightBuffer)->unmap();
    cache.heightfield = std::move(*heightBuffer);

    const auto usage = TextureUsageBits::Sampled |
        (compressed ? TextureUsageBits::TransferDestination : TextureUsageBits::Storage);
    const auto createAtlas = [&](Format format, std::unique_ptr<Texture>& texture,
                                 std::unique_ptr<TextureView>& view) -> Result<> {
        auto atlas = device.createTexture({.usage = usage, .format = format,
            .width = Cache::kAtlasWidth, .height = Cache::kAtlasHeight});
        if (!atlas) { return makeError(atlas.error()); }
        auto atlasView = device.createTextureView(**atlas, {.format = format});
        if (!atlasView) { return makeError(atlasView.error()); }
        texture = std::move(*atlas);
        view = std::move(*atlasView);
        return {};
    };
    // Hardware BC1 sRGB view performs sRGB->linear decode inside the TMU before bilinear filtering.
    auto color = createAtlas(compressed ? Format::BC1sRGB : Format::RGBA16Sfloat, cache.color, cache.colorView);
    if (!color) { return color; }
    return createAtlas(compressed ? Format::BC3Unorm : Format::RGBA16Sfloat, cache.normalRoughness, cache.normalRoughnessView);
}

} // namespace metallic::render::builtin_pass
