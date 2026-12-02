#language slang 2026
module TerrainVirtualTextureBake;

import Core;
import MaterialProgram;
import OpenPBRSurface;
import ScenePathTypes;
import SceneSurface;
import TerrainVirtualTexture;

using Metallic;
using Metallic.Material;
using Metallic.SceneOpenPBR;
using Metallic.SceneSurface;
using Metallic.TerrainVT;

static const float3 kTerrainVTBakeDirection = float3(0.0f, -1.0f, 0.0f);

HitInfo terrainVTBakeSurface(BufferSpan<float4> heightfield, uint2 gridSize, float4 bounds,
    float2 uv, ScenePathTracePush push)
{
    uint2 gridCells = gridSize - 1u;
    float2 grid = uv * float2(gridCells);
    uint2 cell = min(uint2(grid), gridCells - 1u);
    float2 fraction = grid - float2(cell);
    uint start = cell.y * gridSize.x + cell.x;
    float4 origin;
    float4 alongX;
    float4 alongZ;
    float orientation;
    // Match the diagonal used by the authored terrain grid and its CPU queries.
    if (fraction.x + fraction.y <= 1.0f) {
        origin = heightfield.load(start);
        alongX = heightfield.load(start + 1u);
        alongZ = heightfield.load(start + gridSize.x);
        orientation = 1.0f;
    } else {
        origin = heightfield.load(start + gridSize.x + 1u);
        alongX = heightfield.load(start + gridSize.x);
        alongZ = heightfield.load(start + 1u);
        fraction = 1.0f - fraction;
        orientation = -1.0f;
    }

    float4 surface = origin + (alongX - origin) * fraction.x + (alongZ - origin) * fraction.y;
    float2 slope = orientation * (float2(alongX.x, alongZ.x) - origin.xx) / (bounds.zw / float2(gridCells));
    float2 positionXZ = bounds.xy + uv * bounds.zw;
    HitInfo hit = {};
    hit.position = float3(positionXZ.x, surface.x, positionXZ.y);
    hit.geometryNormal = normalize(float3(-slope.x, 1.0f, -slope.y));
    hit.normal = Metallic.SceneSurface::safeNormalize(surface.yzw, hit.geometryNormal);
    float3 tangent = float3(1.0f, slope.x, 0.0f);
    tangent = normalize(tangent - hit.normal * dot(tangent, hit.normal));
    // The +Z terrain V axis gives the XZ chart negative handedness.
    hit.tangent = float4(tangent, -push.bitangentFlip);
    hit.bitangent = cross(hit.normal, tangent) * hit.tangent.w;
    hit.texcoord = uv;
    hit.frontFace = true;
    return hit;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void terrainVirtualTextureBakeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    let table = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset));
    uint4 layout = table.Load4(0u);
    uint2 gridSize = table.Load2(4u * sizeof(uint));
    float4 bounds = asfloat(table.Load4(6u * sizeof(uint)));
    uint virtualIndex = table.Load((kTerrainVTHeaderWords + layout.x * layout.x + dispatchId.z) * sizeof(uint));
    uint2 page = terrainVTPageCoordinates(virtualIndex, layout.x);
    float virtualTexels = float(layout.x * kTerrainVTPageTexels);
    float2 texel = float2(page * kTerrainVTPageTexels + dispatchId.xy) - float(kTerrainVTGutter) + 0.5f;
    float2 uv = saturate(texel / virtualTexels);

    let heightfieldWords = getResourceParameterField<SceneRealtimeResourceParameters, BufferSpan<uint>>(
        kSceneTerrainVTHeightfieldOffset);
    BufferSpan<float4> heightfield = {heightfieldWords.resource, heightfieldWords.byteOffset,
        heightfieldWords.count / (sizeof(float4) / sizeof(uint))};
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    push.textureFeedbackEnabled = 0u;
    HitInfo hit = terrainVTBakeSurface(heightfield, gridSize, bounds, uv, push);
    TextureFootprint footprint = {};
    footprint.flags = kTextureFootprintIsotropic0;
    footprint.isotropicLod0 = -log2(virtualTexels);
    RayCone cone = {sqrt(bounds.z * bounds.w) / virtualTexels, 0.0f};

    let material = loadSceneOpenPBRMaterial(layout.w);
    SceneMaterialTextureSource source;
    uint seed = 0u;
    let surface = evaluateTerrainLayerSurface(sceneMaterialBuffer(), material.terrainLayerOffset,
        hit, push, cone, kTerrainVTBakeDirection, footprint, source, seed);
    uint2 atlasTexel = terrainVTPageCoordinates(dispatchId.z, layout.y) * kTerrainVTPhysicalTexels + dispatchId.xy;
    let colorAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(
        kSceneTerrainVTColorWriteOffset));
    let normalRoughnessAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(
        kSceneTerrainVTNormalRoughnessWriteOffset));
    colorAtlas[atlasTexel] = float4(surface.baseColor, 1.0f);
    normalRoughnessAtlas[atlasTexel] = float4(surface.normalTS, surface.roughness);
}
