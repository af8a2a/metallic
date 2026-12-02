#language slang 2026
module TerrainVirtualTexture;

import Core;
import SceneSurface;

namespace Metallic.TerrainVT
{
using Metallic;

public static const uint kTerrainVTPageTexels = 128u;
public static const uint kTerrainVTGutter = 4u;
public static const uint kTerrainVTPhysicalTexels = kTerrainVTPageTexels + 2u * kTerrainVTGutter;
public static const uint kTerrainVTHeaderWords = 12u;
public static const uint kTerrainVTBlockTexels = 4u;

public uint2 terrainVTPageCoordinates(uint index, uint columns)
{
    return uint2(index % columns, index / columns);
}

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

void recordTerrainVTFeedback(uint virtualIndex, uint2 pixel, uint sampleFrame)
{
    // Rotate the sampled pixel in each 4x4 group so thin visible pages can request a slot.
    uint phase = (pixel.x & 3u) | ((pixel.y & 3u) << 2u);
    if (phase != (sampleFrame & 15u)) { return; }

    let feedbackHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTFeedbackOffset);
    if (feedbackHandle.index != 0xffffffffu) {
        resolveUniform(feedbackHandle).InterlockedAdd(virtualIndex * sizeof(uint), 1u);
    }
}

public bool sampleTerrainVirtualTexture(float2 uv, uint2 pixel, uint sampleFrame,
    out float3 baseColor, out float4 normalRoughness)
{
    baseColor = float3(0.0f);
    normalRoughness = float4(0.0f);
    let tableHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset);
    if (tableHandle.index == 0xffffffffu || any(uv < 0.0f) || any(uv > 1.0f)) { return false; }

    let table = resolveUniform(tableHandle);
    uint3 layout = table.Load3(0u);

    float2 virtualPosition = uv * float(layout.x);
    uint2 page = min(uint2(virtualPosition), uint2(layout.x - 1u));
    uint virtualIndex = page.y * layout.x + page.x;
    recordTerrainVTFeedback(virtualIndex, pixel, sampleFrame);
    uint slot = table.Load((kTerrainVTHeaderWords + virtualIndex) * sizeof(uint));
    if (slot == 0u) { return false; }

    uint2 origin = terrainVTPageCoordinates(slot - 1u, layout.y) * kTerrainVTPhysicalTexels;
    // The gutter contains adjacent-world texels, so linear sampling at a page
    // edge never reads another slot and gives the same result from both pages.
    float2 texel = float2(origin + kTerrainVTGutter) + (virtualPosition - float2(page)) * float(kTerrainVTPageTexels);
    let colorAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTColorOffset));
    let normalRoughnessAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float4>>>(
        kSceneTerrainVTNormalRoughnessOffset));
    uint width, height;
    colorAtlas.GetDimensions(width, height);
    float2 atlasUv = texel / float2(width, height);
    let sampler = Metallic.SceneSurface::sceneMaterialSampler();
    baseColor = colorAtlas.SampleLevel(sampler, atlasUv, 0.0f).rgb;
    normalRoughness = normalRoughnessAtlas.SampleLevel(sampler, atlasUv, 0.0f);
    if (layout.z == 1u) {
        baseColor = decodeTerrainVTBaseColor(baseColor);
        normalRoughness = decodeTerrainVTNormalRoughness(normalRoughness);
    }
    return true;
}
} // namespace Metallic.TerrainVT
