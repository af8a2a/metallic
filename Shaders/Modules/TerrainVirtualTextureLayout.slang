#language slang 2026
module TerrainVirtualTextureLayout;

namespace Metallic.TerrainVT
{
public static const uint kTerrainVTPageTexels = 128u;
public static const uint kTerrainVTGutter = 4u;
public static const uint kTerrainVTPhysicalTexels = kTerrainVTPageTexels + 2u * kTerrainVTGutter;
public static const uint kTerrainVTHeaderWords = 12u;
public static const uint kTerrainVTBlockTexels = 4u;
public static const uint kTerrainVTFinestPages = 32u;
public static const uint kTerrainVTMaxMip = 5u;
public static const uint kTerrainVTFirstPinnedMip = 4u;
public static const uint kTerrainVTSlotBits = 8u;
public static const uint kTerrainVTSlotMask = (1u << kTerrainVTSlotBits) - 1u;

public uint terrainVTMipPages(uint mip)
{
    return kTerrainVTFinestPages >> mip;
}

public uint terrainVTMipOffset(uint mipPages)
{
    // Levels follow each other from finest to coarsest in the flat table.
    return (4u * (kTerrainVTFinestPages * kTerrainVTFinestPages - mipPages * mipPages)) / 3u;
}

public static const uint kTerrainVTVirtualPageCount =
    (4u * kTerrainVTFinestPages * kTerrainVTFinestPages - 1u) / 3u;

public uint terrainVTMipForPage(uint pageIndex)
{
    uint mip = 0u;
    [unroll]
    for (uint level = 1u; level <= kTerrainVTMaxMip; ++level) {
        mip += uint(pageIndex >= terrainVTMipOffset(terrainVTMipPages(level)));
    }
    return mip;
}

public uint2 terrainVTPageCoordinates(uint index, uint columns)
{
    return uint2(index % columns, index / columns);
}
} // namespace Metallic.TerrainVT
