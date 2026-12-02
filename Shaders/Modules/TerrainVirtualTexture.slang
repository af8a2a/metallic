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

// The BC1 texture uses a linear UNORM view so filtering precedes the decode.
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

float3 decodeTerrainVTBaseColor(float3 color)
{
    return select(color > 0.04045f, pow(abs(color) * (1.0f / 1.055f) + 0.0521327f, 2.4f),
        color * (1.0f / 12.92f));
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

void recordTerrainVTFeedback(uint lowerPage, uint upperPage, uint lowerMip, bool sampleUpper, uint2 pixel, uint sampleFrame)
{
    // Rotate the sampled pixel in each 4x4 group so thin visible pages can request a slot.
    uint phase = (pixel.x & 3u) | ((pixel.y & 3u) << 2u);
    if (phase != (sampleFrame & 15u) || lowerMip >= kTerrainVTFirstPinnedMip) { return; }

    let feedbackHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTFeedbackOffset);
    if (feedbackHandle.index != 0xffffffffu) {
        let counts = resolveUniform(feedbackHandle);
        counts.InterlockedAdd(lowerPage * sizeof(uint), 1u);
        if (sampleUpper && lowerMip + 1u < kTerrainVTFirstPinnedMip) {
            counts.InterlockedAdd(upperPage * sizeof(uint), 1u);
        }
    }
}

float terrainVTSampleLod(TextureFootprint footprint)
{
    const float finestTexels = float(kTerrainVTFinestPages * kTerrainVTPageTexels);
    float lod = footprint.isotropicLod0 + log2(finestTexels);
    if ((footprint.flags & kTextureFootprintGradients0) != 0u) {
        float footprintSquared = max(dot(footprint.uv0Dx, footprint.uv0Dx), dot(footprint.uv0Dy, footprint.uv0Dy));
        lod = 0.5f * log2(max(footprintSquared * finestTexels * finestTexels, 1.0f));
    }
    return clamp(lod, 0.0f, float(kTerrainVTMaxMip));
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
    SamplerState sampler, float2 atlasUv, bool compressed, out float3 baseColor, out float4 normalRoughness)
{
    baseColor = colorAtlas.SampleLevel(sampler, atlasUv, 0.0f).rgb;
    normalRoughness = normalRoughnessAtlas.SampleLevel(sampler, atlasUv, 0.0f);
    if (compressed) {
        baseColor = decodeTerrainVTBaseColor(baseColor);
        normalRoughness = decodeTerrainVTNormalRoughness(normalRoughness);
    }
}

public bool sampleTerrainVirtualTexture(float2 uv, TextureFootprint footprint, uint2 pixel, uint sampleFrame,
    out float3 baseColor, out float4 normalRoughness)
{
    baseColor = float3(0.0f);
    normalRoughness = float4(0.0f);
    let tableHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset);
    if (tableHandle.index == 0xffffffffu || any(uv < 0.0f) || any(uv > 1.0f)) { return false; }

    let table = resolveUniform(tableHandle);
    float lod = terrainVTSampleLod(footprint);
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
    // Feedback uses the requested mip addresses from this Deferred lookup,
    // including when either atlas sample will resolve to a resident ancestor.
    recordTerrainVTFeedback(lowerPage, upperPage, lowerMip, sampleUpper, pixel, sampleFrame);
    if (lowerEntry == 0u) { lowerEntry = upperEntry; }
    if (lowerEntry == 0u) { return false; }

    uint2 layout = table.Load2(sizeof(uint));
    float2 invAtlasSize = 1.0f / float2(table.Load2(10u * sizeof(uint)));
    let colorAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTColorOffset));
    let normalRoughnessAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTNormalRoughnessOffset));
    let sampler = Metallic.SceneSurface::sceneMaterialSampler();
    bool compressed = layout.y == 1u;
    float2 atlasUv = terrainVTAtlasUv(uv, lowerEntry, layout.x, invAtlasSize);
    sampleTerrainVTAtlases(colorAtlas, normalRoughnessAtlas, sampler, atlasUv, compressed, baseColor, normalRoughness);
    // Both levels can resolve to the same resident ancestor.
    if (upperEntry != 0u && upperEntry != lowerEntry) {
        float3 upperColor;
        float4 upperNormalRoughness;
        float2 upperUv = terrainVTAtlasUv(uv, upperEntry, layout.x, invAtlasSize);
        sampleTerrainVTAtlases(colorAtlas, normalRoughnessAtlas, sampler, upperUv, compressed, upperColor, upperNormalRoughness);
        baseColor = lerp(baseColor, upperColor, blend);
        normalRoughness = lerp(normalRoughness, upperNormalRoughness, blend);
    }
    return true;
}
} // namespace Metallic.TerrainVT
