module LumenRadianceCache;

namespace Metallic.Lumen
{

public static const uint kLumenRadianceInvalidProbe = 0xffffffffu;
public static const uint kLumenRadianceUsedProbe = 0xfffffffeu;
public static const uint kLumenRadianceResetDirectionHistory = 1u << 30u;

// UE6 LumenRadianceCacheInterpolation.ush:207-246, R16_UINT depth + orientation metadata.
public struct LumenProbeDepth
{
    public float hitDistance;
    public bool hit;
    public bool frontface;
    public bool twoSided;
};

public uint encodeLumenProbeDepth(LumenProbeDepth depth)
{
    if (!depth.hit) {
        return 0xffffu;
    }
    float clamped = clamp(depth.hitDistance, 0.0f, 65503.0f);
    uint encoded = packHalf2x16(float2(clamped, 0.0f)) & 0x7ffeu;
    encoded |= depth.frontface ? 0x8000u : 0u;
    encoded |= depth.twoSided ? 0x1u : 0u;
    return encoded;
}

public LumenProbeDepth decodeLumenProbeDepth(uint encoded)
{
    LumenProbeDepth depth;
    depth.hit = encoded != 0xffffu;
    depth.frontface = (encoded & 0x8000u) != 0u;
    depth.twoSided = (encoded & 0x1u) != 0u;
    depth.hitDistance = depth.hit ? unpackHalf2x16ToFloat(encoded & 0x7ffeu).x : 65503.0f;
    return depth;
}

// UE6 LumenRadianceCacheUpdate.ush, FAllocatedProbeData packed into uint2 per atlas slot.
public struct LumenAllocatedProbeData
{
    public uint3 probeCoord;
    public uint clipmapIndex;
    public uint priorityBucketIndex;
    public uint probeTraceCost;
    public bool valid;
};

public uint2 encodeLumenAllocatedProbeData(LumenAllocatedProbeData data)
{
    uint word0 = (data.probeCoord.x & 0xffu) | ((data.probeCoord.y & 0xffu) << 8u) |
        ((data.probeCoord.z & 0xffu) << 16u) | ((data.clipmapIndex & 0x7u) << 24u) |
        (data.valid ? (1u << 31u) : 0u);
    uint costBit = data.probeTraceCost == 1u ? 0u : 1u;
    uint word1 = (data.priorityBucketIndex & 0xfu) | (costBit << 4u);
    return uint2(word0, word1);
}

public LumenAllocatedProbeData decodeLumenAllocatedProbeData(uint2 packed)
{
    LumenAllocatedProbeData data;
    data.probeCoord = uint3(packed.x & 0xffu, (packed.x >> 8u) & 0xffu, (packed.x >> 16u) & 0xffu);
    data.clipmapIndex = (packed.x >> 24u) & 0x7u;
    data.valid = (packed.x & (1u << 31u)) != 0u;
    data.priorityBucketIndex = packed.y & 0xfu;
    data.probeTraceCost = ((packed.y >> 4u) & 0x1u) == 0u ? 1u : 4u;
    return data;
}

public struct LumenRadianceCacheClipmap
{
    public float4 cornerAndCellSize;
    // Minimum ray distance, reciprocal fade size, reprojection radius scale, atlas probes along Y (0 falls back to layout.w).
    public float4 traceSettings;
    // Grid resolution, clipmap count, trace resolution, power-of-two atlas probes along X.
    public uint4 layout;
};

public uint lumenRadianceAtlasProbesY(LumenRadianceCacheClipmap clipmap)
{
    return clipmap.traceSettings.w > 0.5f ? uint(clipmap.traceSettings.w) : clipmap.layout.w;
}

public uint lumenRadianceMaxProbes(LumenRadianceCacheClipmap clipmap)
{
    return clipmap.layout.w * lumenRadianceAtlasProbesY(clipmap);
}

public uint2 lumenRadianceProbeAtlasCoord(uint probeIndex, uint atlasProbesX)
{
    return uint2(probeIndex & (atlasProbesX - 1u), probeIndex >> uint(firstbithigh(atlasProbesX)));
}

// UE 5.7.4 LumenRadianceCacheInterpolation.ush, world coordinates in meters.
public float3 lumenRadianceProbeCoordFloat(float3 world, LumenRadianceCacheClipmap clipmap)
{
    return (world - clipmap.cornerAndCellSize.xyz) / clipmap.cornerAndCellSize.w;
}

public float3 lumenRadianceProbeWorldPosition(uint3 cell, LumenRadianceCacheClipmap clipmap)
{
    const float3 cornerToProbe = (float3(cell) + 0.5f) * clipmap.cornerAndCellSize.w;
    return clipmap.cornerAndCellSize.xyz + cornerToProbe;
}

// The StructuredBuffer retains UE's X-packed Texture3D ordering.
public uint lumenRadianceIndirectionAddress(uint3 cell, uint clipmap, uint gridResolution, uint clipmapCount)
{
    return cell.x + clipmap * gridResolution + (cell.y + cell.z * gridResolution) * gridResolution * clipmapCount;
}

public uint lumenRadianceClipmapForPosition(float3 world, StructuredBuffer<LumenRadianceCacheClipmap> clipmaps,
    float dither)
{
    const uint count = clipmaps[0].layout.y;
    for (uint index = 0; index < count; ++index) {
        LumenRadianceCacheClipmap clipmap = clipmaps[index];
        float3 cell = lumenRadianceProbeCoordFloat(world, clipmap);
        float3 bottomEdgeFades = saturate((cell - 0.5f) * clipmap.traceSettings.y);
        float3 topEdgeFades = saturate((float(clipmap.layout.x) - 0.5f - cell) * clipmap.traceSettings.y);
        float edgeFade = min(min(bottomEdgeFades.x, min(bottomEdgeFades.y, bottomEdgeFades.z)),
            min(topEdgeFades.x, min(topEdgeFades.y, topEdgeFades.z)));
        if (edgeFade > dither) {
            return index;
        }
    }
    return count;
}

} // namespace Metallic.Lumen
