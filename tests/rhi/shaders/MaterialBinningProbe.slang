module MaterialBinningProbe;

#ifdef PROBE_STATIC_PROGRAM
import ProgramBinningShading;
#endif

import Core;
using Metallic;
#include "TestResourceParameters.h"
import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;

#define gVisibility resolveUniform(getResourceParameters<MaterialBinningProbeResources>().visibility)
#define gRecords resolveBuffer<RWStructuredBuffer<CompactStreamVisibleRecord>>(getResourceParameters<MaterialBinningProbeResources>().records)
#define gGroups resolveBuffer<RWStructuredBuffer<StreamActiveGroup>>(getResourceParameters<MaterialBinningProbeResources>().groups)
#define gInstances resolveBuffer<RWStructuredBuffer<GPUDrivenPreviewInstance>>(getResourceParameters<MaterialBinningProbeResources>().instances)
#define gMaterials resolveBuffer<RWStructuredBuffer<GPUDrivenPreviewMaterial>>(getResourceParameters<MaterialBinningProbeResources>().materials)
#define gShadingMaterials resolveBuffer<RWStructuredBuffer<SceneMaterialData>>(getResourceParameters<MaterialBinningProbeResources>().shadingMaterials)
#if defined(PROBE_TYPED)
import ParameterRoot;
struct MaterialProbeParams {
    RWBufferSpan<MaterialBin> bins;
    RWBufferSpan<MaterialTile> tiles;
    RWBufferSpan<uint> arguments;
    RWBufferSpan<uint> output;
    uint width; uint height; uint binCount; uint bin;
};
#define gBins getParameters<MaterialProbeParams>().bins
#define gTiles getParameters<MaterialProbeParams>().tiles
#define gArguments getParameters<MaterialProbeParams>().arguments
#define gResult getParameters<MaterialProbeParams>().output
#else
#define gBins resolveBuffer<StructuredBuffer<MaterialBin>>(getResourceParameters<MaterialBinningProbeResources>().bins)
#define gTiles resolveBuffer<StructuredBuffer<MaterialTile>>(getResourceParameters<MaterialBinningProbeResources>().tiles)
#define gArguments resolveBuffer<StructuredBuffer<uint>>(getResourceParameters<MaterialBinningProbeResources>().arguments)
#define gResult resolveBuffer<RWStructuredBuffer<uint>>(getResourceParameters<MaterialBinningProbeResources>().output)
#endif

void storeResult(uint index, uint value)
{
#if defined(PROBE_TYPED)
    gResult.store(index, value);
#else
    gResult[index] = value;
#endif
}
void addResult(uint index, uint value)
{
#if defined(PROBE_TYPED)
    resolveUniform(gResult.resource).InterlockedAdd(gResult.byteOffset + index * 4u, value);
#else
    InterlockedAdd(gResult[index], value);
#endif
}

struct ProbePush { uint width; uint height; uint binCount; uint bin; };
ProbePush probePush()
{
#if defined(PROBE_TYPED)
    MaterialProbeParams params = getParameters<MaterialProbeParams>();
    return {params.width, params.height, params.binCount, params.bin};
#else
    return getConstants<ProbePush>();
#endif
}
#ifndef PROBE_MATERIAL_COUNT
#define PROBE_MATERIAL_COUNT 257
#endif
#ifndef PROBE_BIN_COUNT
#define PROBE_BIN_COUNT 5
#endif
#ifndef PROBE_VALID_VISIBILITY
#define PROBE_VALID_VISIBILITY 0
#endif
#ifndef PROBE_PIXEL_MODE
#define PROBE_PIXEL_MODE 0
#endif
static const uint kProbeHeader = PROBE_BIN_COUNT * 5u + 2u;

[shader("compute")]
[numthreads(64, 1, 1)]
void materialFixtureMain(uint3 id : SV_DispatchThreadID)
{
    ProbePush push = probePush();
    uint i = id.y * kMaterialBinMaxGroupsX * 64u + id.x;
    if (i < (PROBE_MATERIAL_COUNT + 3u)) {
        CompactStreamVisibleRecord record = packStreamVisibleRecord(i, 0u, 0u);
        if (i == PROBE_MATERIAL_COUNT) { record = (CompactStreamVisibleRecord)0; }
        gRecords[i] = record;
        StreamActiveGroup group = (StreamActiveGroup)0;
        group.gpuSceneInstanceIndex = i == (PROBE_MATERIAL_COUNT + 1u) ? 10000u : i;
        gGroups[i] = group;
        GPUDrivenPreviewInstance instance = {};
        instance.identity.y = i == (PROBE_MATERIAL_COUNT + 2u) ? 10000u : (i * 17u) % PROBE_MATERIAL_COUNT;
        gInstances[i] = instance;
    }
    if (i < PROBE_MATERIAL_COUNT) {
        GPUDrivenPreviewMaterial material = {};
        material.identity.z = (i * 73u) % PROBE_MATERIAL_COUNT;
#if !PROBE_VALID_VISIBILITY
        if (i == 0u) { material.identity.z = 10000u; }
#endif
        gMaterials[i] = material;
        // Change executable features while keeping source material IDs stable.
        uint type = 1u + (i + push.bin) % 4u;
        SceneMaterialData shading = {};
        shading.params.x = type == 1u ? 0.0 : (type == 2u ? 1.0 : 0.5);
        shading.glassParams.x = type == 4u ? 1.0 : 0.0;
        shading.metallicRoughnessTexture.textureIndex = 0xffffffffu;
        if (i == 1u || i == 2u) {
            shading.params.x = 1.0;
            shading.glassParams.x = 0.0;
            if (i == 1u) { shading.metallicRoughnessTexture.textureIndex = 7u; }
            else { shading.metallicRoughnessTexture.textureIndex = 8u; }
        }
        gShadingMaterials[i] = shading;
    }
    if (i < push.width * push.height) {
#if PROBE_VALID_VISIBILITY
        // Valid hits and background within the same edge tiles; change their
        // masks across frames to exercise reuse without malformed hit records.
        uint kind = (i + push.bin) % 5u == 4u ? PROBE_MATERIAL_COUNT : i % PROBE_MATERIAL_COUNT;
#else
        uint kind = i % (PROBE_MATERIAL_COUNT + 5u);
        // A dense tile list crosses Vulkan's guaranteed 65535-group X limit.
        if (push.width > 4096u) { kind = 0u; }
#endif
        uint record = kind < PROBE_MATERIAL_COUNT ? kind : kind - 2u;
        uint visibility = ((record + 1u) << 7u) | (i % 127u);
        if (kind == PROBE_MATERIAL_COUNT || push.width == 8u) { visibility = 0u; }
        if (kind == (PROBE_MATERIAL_COUNT + 1u)) { visibility = 10001u << 7u; }
        gVisibility[uint2(i % push.width, i / push.width)] = visibility;
    }
}

public void dispatchMaterialReadbackReset(uint3 id)
{
    ProbePush push = probePush();
    uint i = id.y * kMaterialBinMaxGroupsX * 64u + id.x;
    if (i == 0u) { storeResult(kProbeHeader - 2u, push.bin); storeResult(kProbeHeader - 1u, 0u); }
    if (i < push.binCount) {
        storeResult(i * 5u, gBins[i].offset);
        storeResult(i * 5u + 1u, gBins[i].count);
        for (uint c = 0u; c < 3u; ++c) { storeResult(i * 5u + 2u + c, gArguments[i * 3u + c]); }
    }
    if (i < push.width * push.height) {
        storeResult(kProbeHeader + i * 3u, 0xffffffffu);
        storeResult(kProbeHeader + i * 3u + 1u, 0u);
        storeResult(kProbeHeader + i * 3u + 2u, 0u);
    }
}

public void dispatchMaterialIndirectProbe(uint3 group)
{
    ProbePush push = probePush();
    MaterialBin bin = gBins[push.bin];
    uint index = group.y * kMaterialBinMaxGroupsX + group.x;
    uint lane = WaveGetLaneIndex();
#if PROBE_PIXEL_MODE
    uint elemIndex = index * kMaterialBinGroupSize + lane;
    if (elemIndex >= bin.count) { return; }
    uint packedPixel = resolveBuffer<StructuredBuffer<uint>>(getResourceParameters<MaterialBinningProbeResources>().tiles)[bin.offset + elemIndex];
    uint2 pixel = uint2(packedPixel & 0xffffu, packedPixel >> 16u);
    if (any(pixel >= uint2(push.width, push.height))) { addResult(kProbeHeader - 1u, 1u); return; }
#else
    if (index >= bin.count) { return; }
    MaterialTile tile = gTiles[bin.offset + index];
    uint columns = (push.width + 7u) / 8u, rows = (push.height + 3u) / 4u;
    if (tile.tileIndex >= columns * rows || tile.laneMask == 0u) {
        if (WaveIsFirstLane()) { addResult(kProbeHeader - 1u, 1u); }
        return;
    }
    if ((tile.laneMask & (1u << lane)) == 0u) { return; }
    uint2 pixel = materialTilePixel(tile, lane, push.width);
    if (any(pixel >= uint2(push.width, push.height))) { addResult(kProbeHeader - 1u, 1u); return; }
#endif
    uint result = kProbeHeader + (pixel.y * push.width + pixel.x) * 3u;
#ifdef PROBE_STATIC_PROGRAM
    storeResult(result, PROBE_STATIC_PROGRAM);
#else
    storeResult(result, push.bin);
#endif
    addResult(result + 1u, 1u);
#ifdef PROBE_STATIC_PROGRAM
    storeResult(result + 2u, asuint(shadeProgramProbe(pixel.y * push.width + pixel.x)));
#else
    storeResult(result + 2u, WaveGetLaneCount());
#endif
#if PROBE_ALTERNATE
    // Detect ignored permutation switches as well as the actual subgroup width.
    addResult(result + 2u, 100u);
#endif
}

[shader("compute")]
[numthreads(32, 1, 1)]
void materialIndirectProbeMain(uint3 group : SV_GroupID)
{
    dispatchMaterialIndirectProbe(group);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void materialReadbackResetMain(uint3 id : SV_DispatchThreadID)
{
    dispatchMaterialReadbackReset(id);
}
