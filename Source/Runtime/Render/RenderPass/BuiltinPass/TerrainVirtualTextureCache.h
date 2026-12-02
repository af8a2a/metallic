#pragma once

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Scene/TerrainHeightField.h"

#include <array>
#include <bit>
#include <cstring>

namespace metallic::render::builtin_pass {

// The first prototype pre-fills the virtual pages covering the Daylight canyon camera.
// Other pages keep the live material path. Use the same layout in TerrainVirtualTexture.slang.
struct TerrainVirtualTextureCache {
    static constexpr uint32_t kVirtualPages = 32;
    static constexpr uint32_t kSlotSize = 136;
    static constexpr uint32_t kFirstPageX = 11;
    static constexpr uint32_t kFirstPageZ = 10;
    static constexpr uint32_t kAtlasColumns = 11;
    static constexpr uint32_t kAtlasRows = 15;
    static constexpr uint32_t kPageCount = kAtlasColumns * kAtlasRows;
    static constexpr uint32_t kAtlasWidth = kAtlasColumns * kSlotSize;
    static constexpr uint32_t kAtlasHeight = kAtlasRows * kSlotSize;
    static_assert(kSlotSize % 4 == 0);

    std::unique_ptr<Buffer> table;
    std::unique_ptr<Buffer> heightfield;
    std::unique_ptr<Texture> color;
    std::unique_ptr<Texture> normalRoughness;
    std::unique_ptr<TextureView> colorView;
    std::unique_ptr<TextureView> normalRoughnessView;
    uint64_t sceneIdentity = 0;
    uint64_t materialRevision = 0;
    uint64_t textureRevision = 0;
    bool initialized = false;
};

inline Result<> initializeTerrainVirtualTexture(Device& device, const scene::TerrainHeightField& heightfield,
    uint32_t sourceMaterial, bool compressed, TerrainVirtualTextureCache& cache)
{
    using Cache = TerrainVirtualTextureCache;
    const auto xs = heightfield.xCoordinates();
    const auto zs = heightfield.zCoordinates();
    const auto heights = heightfield.heights();
    const auto normals = heightfield.normals();
    std::array<uint32_t, 12 + Cache::kVirtualPages * Cache::kVirtualPages + Cache::kPageCount> table{
        Cache::kVirtualPages, Cache::kAtlasColumns, uint32_t(compressed), sourceMaterial,
        uint32_t(xs.size()), uint32_t(zs.size()), std::bit_cast<uint32_t>(xs.front()),
        std::bit_cast<uint32_t>(zs.front()), std::bit_cast<uint32_t>(xs.back() - xs.front()),
        std::bit_cast<uint32_t>(zs.back() - zs.front()), 0, 0,
    };
    for (uint32_t z = 0; z < Cache::kAtlasRows; ++z) {
        for (uint32_t x = 0; x < Cache::kAtlasColumns; ++x) {
            const uint32_t slot = z * Cache::kAtlasColumns + x;
            const uint32_t virtualPage = (z + Cache::kFirstPageZ) * Cache::kVirtualPages + x + Cache::kFirstPageX;
            table[12 + virtualPage] = slot + 1;
            table[12 + Cache::kVirtualPages * Cache::kVirtualPages + slot] = virtualPage;
        }
    }

    auto tableBuffer = device.createBuffer({.size = sizeof(table), .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload});
    if (!tableBuffer) { return makeError(tableBuffer.error()); }
    auto* tableData = (*tableBuffer)->map();
    if (!tableData) { return makeError(Error::Failure); }
    std::memcpy(tableData, table.data(), sizeof(table));
    (*tableBuffer)->flush({0, sizeof(table)});
    (*tableBuffer)->unmap();
    cache.table = std::move(*tableBuffer);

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
    auto color = createAtlas(compressed ? Format::BC1Unorm : Format::RGBA16Sfloat, cache.color, cache.colorView);
    if (!color) { return color; }
    return createAtlas(compressed ? Format::BC3Unorm : Format::RGBA16Sfloat, cache.normalRoughness, cache.normalRoughnessView);
}

} // namespace metallic::render::builtin_pass
