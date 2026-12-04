#language slang 2026
module TerrainVirtualTexture;

import Core;
import MaterialProgram;
import SceneSurface;
import TerrainVirtualTextureLayout;

namespace Metallic.TerrainVT
{
using Metallic;
using Metallic.Material;

// The BC1 color atlas uses a hardware sRGB view (BC1sRGB) so the TMU decodes
// sRGB->linear directly during sampling without per-tap shader pow().
float terrainVTLinearToSrgbChannel(float color)
{
    if (color < 0.00313067f) { return color * 12.92f; }
    return pow(color, 1.0f / 2.4f) * 1.055f - 0.055f;
}

public float3 encodeTerrainVTBaseColor(float3 color)
{
    return saturate(float3(terrainVTLinearToSrgbChannel(color.r),
        terrainVTLinearToSrgbChannel(color.g), terrainVTLinearToSrgbChannel(color.b)));
}

public float3 encodeTerrainVTNormalRoughness(float3 normal, float roughness)
{
    float3 packedNormal = normalize(normal) * (127.0f / 255.0f) + (127.0f / 255.0f);
    return saturate(float3(packedNormal.x, roughness, packedNormal.y));
}

float4 decodeTerrainVTNormalRoughness(float4 packed)
{
    float2 normalXY = packed.xz * (255.0f / 127.0f) - 1.0f;
    float normalZ = sqrt(saturate(1.0f - dot(normalXY, normalXY)));
    return float4(normalXY, normalZ, packed.y);
}

void emitCoalescedFeedback(RWByteAddressBuffer counts, bool active, uint page)
{
    // Each 8x4 binned wave32 has at most two 4x4 phase-matched lanes; coalesce the common
    // same-page pair without a general ballot loop to keep VGPR and instruction count minimal.
    uint mask = WaveActiveBallot(active).x;
    if (mask == 0u) { return; }
    uint firstLane = firstbitlow(mask);
    uint firstPage = WaveReadLaneAt(page, firstLane);
    uint sameMask = WaveActiveBallot(active && page == firstPage).x;
    uint lane = WaveGetLaneIndex();
    if (lane == firstLane) {
        counts.InterlockedAdd(firstPage * sizeof(uint), countbits(sameMask));
    } else if (active && page != firstPage) {
        counts.InterlockedAdd(page * sizeof(uint), 1u);
    }
}

void recordTerrainVTFeedback(uint lowerPage, uint upperPage, uint lowerMip, bool sampleUpper, uint2 pixel, uint sampleFrame)
{
    // Rotate the sampled pixel in each 4x4 group so thin visible pages can request a slot.
    uint phase = (pixel.x & 3u) | ((pixel.y & 3u) << 2u);
    bool activeLower = phase == (sampleFrame & 15u) && lowerMip < kTerrainVTFirstPinnedMip;
    if (WaveActiveBallot(activeLower).x == 0u) { return; }

    let feedbackHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTFeedbackOffset);
    if (feedbackHandle.index != 0xffffffffu) {
        let counts = resolveUniform(feedbackHandle);
        emitCoalescedFeedback(counts, activeLower, lowerPage);
        bool activeUpper = activeLower && sampleUpper && lowerMip + 1u < kTerrainVTFirstPinnedMip;
        emitCoalescedFeedback(counts, activeUpper, upperPage);
    }
}

public struct TerrainVTProjection
{
    public float3 stepX;
    public float3 stepY;
};

struct TerrainVTFilter
{
    float lod;
    float2 spanInFinestTexels;
};

TerrainVTFilter terrainVTSampleFilter(ByteAddressBuffer table, TextureFootprint footprint,
    TerrainVTProjection projection, float3 normal, float3 rayDirection)
{
    const float finestTexels = float(kTerrainVTFinestPages * kTerrainVTPageTexels);
    float2 dx = footprint.uv0Dx;
    float2 dy = footprint.uv0Dy;
    if ((footprint.flags & kTextureFootprintGradients0) == 0u) {
        float facing = dot(normal, rayDirection);
        if (abs(facing) < 1e-5f) {
            return {clamp(footprint.isotropicLod0 + log2(finestTexels), 0.0f, float(kTerrainVTMaxMip)), float2(0.0f)};
        }
        // Intersect the screen-space ray differential with the hit plane. UV0
        // in this heightfield is the affine XZ chart over the full terrain bounds.
        float2 invWorldSize = 1.0f / asfloat(table.Load2(8u * sizeof(uint)));
        float2 rayXZOverFacing = rayDirection.xz / facing;
        dx = (projection.stepX.xz - rayXZOverFacing * dot(normal, projection.stepX)) * invWorldSize;
        dy = (projection.stepY.xz - rayXZOverFacing * dot(normal, projection.stepY)) * invWorldSize;
    }
    dx *= finestTexels;
    dy *= finestTexels;
    float2 x = float2(dx.x, dy.x);
    float2 y = float2(dx.y, dy.y);
    float xx = dot(x, x), yy = dot(y, y), xy = dot(x, y);
    float majorVariance = 0.5f * (xx + yy) + length(float2(0.5f * (xx - yy), xy));
    float major = sqrt(max(majorVariance, 1e-8f));
    float minor = abs(dx.x * dy.y - dx.y * dy.x) / major;
    float width = max(1.0f, max(minor, major * 0.25f));
    // Increase the tap separation continuously as the ellipse stretches.
    float span = max(major - 1.25f * width, 0.0f);
    TerrainVTFilter filter = {min(log2(width), float(kTerrainVTMaxMip)), float2(0.0f)};
    if (span > 0.0f) {
        float2 majorAxis = xx >= yy ? float2(majorVariance - yy, xy) : float2(xy, majorVariance - xx);
        filter.spanInFinestTexels = normalize(majorAxis) * span;
    }
    return filter;
}

uint terrainVTVirtualPageIndex(float2 uv, uint mip)
{
    uint pages = terrainVTMipPages(mip);
    uint2 page = min(uint2(uv * float(pages)), uint2(pages - 1u));
    return terrainVTMipOffset(pages) + page.y * pages + page.x;
}

float2 terrainVTAtlasUv(float2 uv, uint entry, uint columns, float2 invAtlasSize)
{
    uint resolvedPages = terrainVTMipPages(entry >> kTerrainVTSlotBits);
    float2 virtualPosition = uv * float(resolvedPages);
    uint2 page = min(uint2(virtualPosition), uint2(resolvedPages - 1u));
    uint2 origin = terrainVTPageCoordinates((entry & kTerrainVTSlotMask) - 1u, columns) * kTerrainVTPhysicalTexels;
    // The gutter contains adjacent-world texels at the resolved mip, so
    // adjacent slots sample the same surface at their common edge.
    float2 texel = float2(origin + kTerrainVTGutter) + (virtualPosition - float2(page)) * float(kTerrainVTPageTexels);
    return texel * invAtlasSize;
}

void sampleTerrainVTAtlases(Texture2D<float4> colorAtlas, Texture2D<float4> normalRoughnessAtlas,
    SamplerState sampler, float2 atlasUv, out float3 baseColor, out float4 normalRoughness)
{
    baseColor = colorAtlas.SampleLevel(sampler, atlasUv, 0.0f).rgb;
    normalRoughness = normalRoughnessAtlas.SampleLevel(sampler, atlasUv, 0.0f);
}

void sampleTerrainVTPage(Texture2D<float4> colorAtlas, Texture2D<float4> normalRoughnessAtlas,
    SamplerState sampler, float2 uv, uint entry, uint columns, float2 invAtlasSize,
    float2 spanInFinestTexels, out float3 baseColor, out float4 normalRoughness)
{
    float2 atlasUv = terrainVTAtlasUv(uv, entry, columns, invAtlasSize);
    if (!any(spanInFinestTexels != 0.0f)) {
        sampleTerrainVTAtlases(colorAtlas, normalRoughnessAtlas, sampler, atlasUv, baseColor, normalRoughness);
        return;
    }

    // Scale the offsets by the actual resident level, including parent hits.
    // Reserve one texel of the gutter for the bilinear filter support.
    float2 span = spanInFinestTexels * exp2(-float(entry >> kTerrainVTSlotBits));
    float limit = 2.0f * float(kTerrainVTGutter - 1u);
    span *= min(1.0f, limit / max(abs(span.x), abs(span.y)));
    float2 atlasSpan = span * invAtlasSize;
    baseColor = float3(0.0f);
    normalRoughness = float4(0.0f);
    [unroll]
    for (uint tap = 0u; tap < 4u; ++tap) {
        float3 color;
        float4 normal;
        float2 tapUv = atlasUv + (float(tap) / 3.0f - 0.5f) * atlasSpan;
        sampleTerrainVTAtlases(colorAtlas, normalRoughnessAtlas, sampler, tapUv, color, normal);
        baseColor += color;
        normalRoughness += normal;
    }
    baseColor *= 0.25f;
    normalRoughness *= 0.25f;
}

public bool sampleTerrainVirtualTexture(float2 uv, TextureFootprint footprint, TerrainVTProjection projection,
    float3 geometryNormal, float3 rayDirection, uint2 pixel, uint sampleFrame,
    out float3 baseColor, out float4 normalRoughness)
{
    baseColor = float3(0.0f);
    normalRoughness = float4(0.0f);
    let tableHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset);
    if (tableHandle.index == 0xffffffffu || any(uv < 0.0f) || any(uv > 1.0f)) { return false; }

    let table = resolveUniform(tableHandle);
    TerrainVTFilter filter = terrainVTSampleFilter(table, footprint, projection, geometryNormal, rayDirection);
    float lod = filter.lod;
    uint lowerMip = uint(lod);
    float blend = lod - float(lowerMip);
    bool sampleUpper = blend > 0.0f;
    uint lowerPage = terrainVTVirtualPageIndex(uv, lowerMip);
    uint lowerEntry = table.Load((kTerrainVTHeaderWords + lowerPage) * sizeof(uint));
    uint upperPage = lowerPage;
    uint upperEntry = lowerEntry;
    if (sampleUpper) {
        upperPage = terrainVTVirtualPageIndex(uv, lowerMip + 1u);
        upperEntry = table.Load((kTerrainVTHeaderWords + upperPage) * sizeof(uint));
    }
    if (lowerEntry == 0u) { lowerEntry = upperEntry; }
    // Emit wave-coalesced feedback once for both miss and resident lookups.
    recordTerrainVTFeedback(lowerPage, upperPage, lowerMip, sampleUpper, pixel, sampleFrame);
    if (lowerEntry == 0u) { return false; }

    uint2 layout = table.Load2(sizeof(uint));
    float2 invAtlasSize = 1.0f / float2(table.Load2(10u * sizeof(uint)));
    let colorAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTColorOffset));
    let normalRoughnessAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTNormalRoughnessOffset));
    let sampler = Metallic.SceneSurface::sceneMaterialSampler();
    bool compressed = layout.y == 1u;
    sampleTerrainVTPage(colorAtlas, normalRoughnessAtlas, sampler, uv, lowerEntry, layout.x, invAtlasSize,
        filter.spanInFinestTexels, baseColor, normalRoughness);
    // Both levels can resolve to the same resident ancestor.
    if (upperEntry != 0u && upperEntry != lowerEntry) {
        float3 upperColor;
        float4 upperNormalRoughness;
        sampleTerrainVTPage(colorAtlas, normalRoughnessAtlas, sampler, uv, upperEntry, layout.x, invAtlasSize,
            filter.spanInFinestTexels, upperColor, upperNormalRoughness);
        baseColor = lerp(baseColor, upperColor, blend);
        normalRoughness = lerp(normalRoughness, upperNormalRoughness, blend);
    }
    // Packed normal XY and roughness are linear in BC3, so decode once after filtering.
    if (compressed) {
        normalRoughness = decodeTerrainVTNormalRoughness(normalRoughness);
    }
    return true;
}
} // namespace Metallic.TerrainVT
