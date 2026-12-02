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

public uint2 terrainVTPageCoordinates(uint index, uint columns)
{
    return uint2(index % columns, index / columns);
}

public bool sampleTerrainVirtualTexture(float2 uv, out float3 baseColor, out float4 normalRoughness)
{
    baseColor = float3(0.0f);
    normalRoughness = float4(0.0f);
    let tableHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset);
    if (tableHandle.index == 0xffffffffu || any(uv < 0.0f) || any(uv > 1.0f)) { return false; }

    let table = resolveUniform(tableHandle);
    uint2 layout = table.Load2(0u);

    float2 virtualPosition = uv * float(layout.x);
    uint2 page = min(uint2(virtualPosition), uint2(layout.x - 1u));
    uint virtualIndex = page.y * layout.x + page.x;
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
    return true;
}
} // namespace Metallic.TerrainVT
