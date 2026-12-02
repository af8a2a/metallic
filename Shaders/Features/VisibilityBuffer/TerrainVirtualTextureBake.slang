#language slang 2026
module TerrainVirtualTextureBake;

#if METALLIC_TERRAIN_VT_BC
import BlockCompression;
#endif
import Core;
import MaterialProgram;
import OpenPBRSurface;
import ScenePathTypes;
import SceneSurface;
import TerrainVirtualTexture;
import TerrainVirtualTextureLayout;

using Metallic;
using Metallic.Material;
using Metallic.SceneOpenPBR;
using Metallic.SceneSurface;
using Metallic.TerrainVT;

static const float3 kTerrainVTBakeDirection = float3(0.0f, -1.0f, 0.0f);
static const uint kTerrainVTBakeGroupSize = 8u;

#if METALLIC_TERRAIN_VT_BC
groupshared float3 terrainVTGroupColors[kTerrainVTBakeGroupSize * kTerrainVTBakeGroupSize];
groupshared float3 terrainVTGroupNormalRoughness[kTerrainVTBakeGroupSize * kTerrainVTBakeGroupSize];

void writeTerrainVTBlocks(uint2 localTexel, uint3 dispatchId, TerrainLayerSurfaceValues surface)
{
    uint threadIndex = localTexel.y * kTerrainVTBakeGroupSize + localTexel.x;
    terrainVTGroupColors[threadIndex] = encodeTerrainVTBaseColor(surface.baseColor);
    terrainVTGroupNormalRoughness[threadIndex] = encodeTerrainVTNormalRoughness(surface.normalTS, surface.roughness);
    GroupMemoryBarrierWithGroupSync();
    // Each aligned 4x4 block has one writer and shares its baked texels.
    if (any(localTexel % kTerrainVTBlockTexels != 0u)) { return; }

    float3 colors[16];
    float3 normalsRoughness[16];
    float alpha[16];
    [unroll]
    for (uint index = 0; index < 16u; ++index) {
        uint2 texel = localTexel + terrainVTPageCoordinates(index, kTerrainVTBlockTexels);
        uint sharedIndex = texel.y * kTerrainVTBakeGroupSize + texel.x;
        colors[index] = terrainVTGroupColors[sharedIndex];
        normalsRoughness[index] = terrainVTGroupNormalRoughness[sharedIndex];
        alpha[index] = 1.0f;
    }

    uint2 block = dispatchId.xy / kTerrainVTBlockTexels;
    uint blocksPerRow = kTerrainVTPhysicalTexels / kTerrainVTBlockTexels;
    // Each dispatch plane produces one tightly packed page for the atlas upload.
    uint blockIndex = (dispatchId.z * blocksPerRow + block.y) * blocksPerRow + block.x;
    let colorBlocks = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTColorBlocksOffset));
    let normalRoughnessBlocks = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWByteAddressBuffer>>(
        kSceneTerrainVTNormalRoughnessBlocksOffset));
    colorBlocks.Store2(blockIndex * sizeof(uint2), Metallic.BlockCompression::CompressBC1Block(colors));
    normalRoughnessBlocks.Store4(blockIndex * sizeof(uint4), Metallic.BlockCompression::CompressBC3Block(normalsRoughness, alpha));
}
#endif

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
[numthreads(kTerrainVTBakeGroupSize, kTerrainVTBakeGroupSize, 1)]
void terrainVirtualTextureBakeMain(uint3 dispatchId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID)
{
    let table = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneTerrainVTTableOffset));
    uint4 layout = table.Load4(0u);
    uint2 gridSize = table.Load2(4u * sizeof(uint));
    float4 bounds = asfloat(table.Load4(6u * sizeof(uint)));
    uint updateOffset = kTerrainVTHeaderWords + kTerrainVTVirtualPageCount + 2u * dispatchId.z;
    uint2 update = table.Load2(updateOffset * sizeof(uint));
    uint virtualPages = terrainVTMipPages(terrainVTMipForPage(update.x));
    uint2 page = terrainVTPageCoordinates(update.x - terrainVTMipOffset(virtualPages), virtualPages);
    float virtualTexels = float(virtualPages * kTerrainVTPageTexels);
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
#if METALLIC_TERRAIN_VT_BC
    writeTerrainVTBlocks(groupThreadId.xy, dispatchId, surface);
#else
    uint2 atlasTexel = terrainVTPageCoordinates(update.y, layout.y) * kTerrainVTPhysicalTexels + dispatchId.xy;
    let colorAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(
        kSceneTerrainVTColorWriteOffset));
    let normalRoughnessAtlas = resolveUniform(getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(
        kSceneTerrainVTNormalRoughnessWriteOffset));
    colorAtlas[atlasTexel] = float4(surface.baseColor, 1.0f);
    normalRoughnessAtlas[atlasTexel] = float4(surface.normalTS, surface.roughness);
#endif
}
