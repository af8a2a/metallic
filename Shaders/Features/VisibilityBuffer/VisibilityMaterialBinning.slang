module VisibilityMaterialBinning;

import Core;
import ParameterRoot;
using Metallic;
import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;


#ifndef METALLIC_MATERIAL_BINNING_MODE
#define METALLIC_MATERIAL_BINNING_MODE 0
#endif

// Wire layout matches MaterialBinningParams.h, verified by GPU producer/consumer tests.
struct MaterialBinningParams
{
    ResourceHandle<Texture2D<uint>> visibility;
    RWBufferSpan<GPUDrivenPreviewInstance> instances;
    RWBufferSpan<GPUDrivenPreviewMaterial> materials;
    RWBufferSpan<SceneMaterialData> shadingMaterials;
    RWBufferSpan<MaterialBin> bins;
    RWBufferSpan<MaterialTile> tiles;
    RWBufferSpan<uint> arguments;
    RWBufferSpan<CompactStreamVisibleRecord> streamRecords;
    RWBufferSpan<StreamActiveGroup> streamGroups;
    uint width;
    uint height;
    uint tileCount;
    BufferSpan<uint> materialProgramBins;
    uint programBinCount;
    RWBufferSpan<uint> tileSummaries;
    RWBufferSpan<uint> tilePixelBins;
    RWBufferSpan<StreamVoxelVisibleBrick> voxelVisibleBricks;
};

uint materialClassFromRecord(uint recordIndex, MaterialBinningParams push)
{
    if (isStreamVoxelRecord(recordIndex)) {
        uint vbIdx = streamVoxelVisibleBrickIndex(recordIndex);
        if (vbIdx >= push.voxelVisibleBricks.length()) { return kMaterialClassBackground; }
        uint shadingCount = push.shadingMaterials.length();
        if (shadingCount == 0u) { return kMaterialClassBackground; }
#if METALLIC_MATERIAL_BINNING_MODE == 2
        return 1u;
#elif METALLIC_MATERIAL_BINNING_MODE == 1 || METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 5 || METALLIC_MATERIAL_BINNING_MODE == 6 || METALLIC_MATERIAL_BINNING_MODE == 7
        uint sourceMaterial = push.voxelVisibleBricks[vbIdx].materialIndex;
        sourceMaterial = sourceMaterial < shadingCount ? sourceMaterial : 0u;
        uint bin = push.materialProgramBins.load(sourceMaterial);
#if METALLIC_MATERIAL_BINNING_MODE == 7
        bin += (push.programBinCount - 1u) >> 1u;
#endif
        return bin;
#else
        uint sourceMaterial = push.voxelVisibleBricks[vbIdx].materialIndex;
        sourceMaterial = sourceMaterial < shadingCount ? sourceMaterial : 0u;
        return classifyDeferredMaterial(push.shadingMaterials[sourceMaterial]);
#endif
    }
    uint count = push.streamRecords.length();
    if (recordIndex >= count) { return kMaterialClassBackground; }
    VisibleClusterRecord record = unpackStreamVisibleRecord(push.streamRecords[recordIndex]);
    if (record.dataIndex >= push.streamGroups.length()) { return kMaterialClassBackground; }
    StreamActiveGroup activeGroup = push.streamGroups[record.dataIndex];
    bool isAssemblyPart = (activeGroup.flags & kStreamAssemblyGroupFlagPart) != 0u;
    count = push.shadingMaterials.length();
    if (count == 0u) { return kMaterialClassBackground; }
#if METALLIC_MATERIAL_BINNING_MODE == 2
    // Single active foreground program bin: CPU validation guarantees every
    // valid shading material maps to bin 1.
    if (!isAssemblyPart) {
        uint instIdx = activeGroup.gpuSceneInstanceIndex;
        if (instIdx >= push.instances.length()) { return kMaterialClassBackground; }
        uint material = push.instances[instIdx].identity.y;
        if (material >= push.materials.length()) { return kMaterialClassBackground; }
    }
    return 1u;
#else
    uint sourceMaterial;
    if (isAssemblyPart) {
        sourceMaterial = activeGroup.materialIndex;
    } else {
        uint instIdx = activeGroup.gpuSceneInstanceIndex;
        if (instIdx >= push.instances.length()) { return kMaterialClassBackground; }
        uint material = push.instances[instIdx].identity.y;
        if (material >= push.materials.length()) { return kMaterialClassBackground; }
        sourceMaterial = push.materials[material].identity.z;
    }
    // Match the deferred reconstruction's fallback material exactly.
    sourceMaterial = sourceMaterial < count ? sourceMaterial : 0u;
#if METALLIC_MATERIAL_BINNING_MODE == 1 || METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 5 || METALLIC_MATERIAL_BINNING_MODE == 6 || METALLIC_MATERIAL_BINNING_MODE == 7
    // MaterialBinning::record validates every entry before uploading the table.
    return push.materialProgramBins.load(sourceMaterial);
#else
    return classifyDeferredMaterial(push.shadingMaterials[sourceMaterial]);
#endif
#endif
}

uint materialClassForPixel(uint2 pixel)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    uint recordIndex, triangleIndex;
    if (!unpackVisibilityId(resolveUniform(push.visibility).Load(int3(pixel, 0)), recordIndex, triangleIndex)) { return kMaterialClassBackground; }
    return materialClassFromRecord(recordIndex, push);
}

static const uint kMaterialBinSmemLimit = 512u;
groupshared uint gsMaterialBinCounts[kMaterialBinSmemLimit];

uint addMaterialBinCount(RWBufferSpan<MaterialBin> bins, uint bin, uint delta = 1u)
{
    uint slot;
    resolveUniform(bins.resource).InterlockedAdd(bins.byteOffset + bin * sizeof(MaterialBin) + 4u, delta, slot);
    return slot;
}

void storePackedPixelCoord(RWBufferSpan<MaterialTile> tiles, uint index, uint packedPixel)
{
    if (index < tiles.count * 2u) {
        resolveUniform(tiles.resource).Store(tiles.byteOffset + index * 4u, packedPixel);
    }
}

void emitAllocatedMaterialBinTile(RWBufferSpan<MaterialBin> bins, RWBufferSpan<uint> binOffsets, RWBufferSpan<MaterialTile> tiles, uint bin, uint mask, MaterialTile tile)
{
    if (WaveIsFirstLane() && mask != 0u) {
        uint slot = addMaterialBinCount(bins, bin);
        tile.laneMask = mask;
        tiles.store(binOffsets.load(bin) + slot, tile);
    }
}

struct MaterialBinningWaveTile
{
    uint tileIndex;
    uint2 pixel;
    bool valid;
    uint validMask;
};

MaterialBinningWaveTile loadMaterialBinningWaveTile(uint3 group, uint tid, uint lane, MaterialBinningParams push)
{
    uint waveIdx = tid >> 5u;
    uint columns = (push.width + kMaterialTileWidth - 1u) / kMaterialTileWidth;
    uint rows = (push.height + kMaterialTileHeight - 1u) / kMaterialTileHeight;
    uint tileCol = group.x * 4u + (waveIdx & 3u);
    uint tileRow = group.y * 2u + (waveIdx >> 2u);
    bool inBounds = (tileCol < columns) && (tileRow < rows);
    uint2 pixel = uint2(tileCol * kMaterialTileWidth + (lane & 7u), tileRow * kMaterialTileHeight + (lane >> 3u));
    bool valid = inBounds && all(pixel < uint2(push.width, push.height));
    MaterialBinningWaveTile tile;
    tile.tileIndex = tileRow * columns + tileCol;
    tile.pixel = pixel;
    tile.valid = valid;
    tile.validMask = WaveActiveBallot(valid).x;
    return tile;
}

void storePackedTilePixelBins(RWBufferSpan<uint> tilePixelBins, uint programBinCount, uint tileIndex, uint lane, uint materialClass, bool valid)
{
    uint laneBin = valid ? materialClass : 0u;
    if (programBinCount <= 16u) {
        uint packed = (laneBin & 0xfu) << ((lane & 7u) * 4u);
        packed |= WaveReadLaneAt(packed, lane ^ 1u);
        packed |= WaveReadLaneAt(packed, lane ^ 2u);
        packed |= WaveReadLaneAt(packed, lane ^ 4u);
        if ((lane & 7u) == 0u) {
            tilePixelBins.store(tileIndex * 4u + (lane >> 3u), packed);
        }
    } else if (programBinCount <= 256u) {
        uint packed = (laneBin & 0xffu) << ((lane & 3u) * 8u);
        packed |= WaveReadLaneAt(packed, lane ^ 1u);
        packed |= WaveReadLaneAt(packed, lane ^ 2u);
        if ((lane & 3u) == 0u) {
            tilePixelBins.store(tileIndex * 8u + (lane >> 2u), packed);
        }
    } else {
        uint oddBin = WaveReadLaneAt(laneBin, lane | 1u);
        if ((lane & 1u) == 0u) {
            tilePixelBins.store(tileIndex * 16u + (lane >> 1u), (laneBin & 0xffffu) | (oddBin << 16u));
        }
    }
}

uint loadPackedTilePixelBin(RWBufferSpan<uint> tilePixelBins, uint programBinCount, uint tileIndex, uint lane)
{
    if (programBinCount <= 16u) {
        uint packed = tilePixelBins.load(tileIndex * 4u + (lane >> 3u));
        return (packed >> ((lane & 7u) * 4u)) & 0xfu;
    }
    if (programBinCount <= 256u) {
        uint packed = tilePixelBins.load(tileIndex * 8u + (lane >> 2u));
        return (packed >> ((lane & 3u) * 8u)) & 0xffu;
    }
    uint packed = tilePixelBins.load(tileIndex * 16u + (lane >> 1u));
    return (lane & 1u) == 0u ? (packed & 0xffffu) : (packed >> 16u);
}

uint resolveWaveMaterialClass(uint2 pixel, bool valid, uint lane, MaterialBinningParams push)
{
    uint recordIndex = 0u;
    uint triangleIndex = 0u;
    bool hasSurface = valid && unpackVisibilityId(resolveUniform(push.visibility).Load(int3(pixel, 0)), recordIndex, triangleIndex);
#if METALLIC_MATERIAL_BINNING_MODE == 8
    // Trusted 3-bin voxel/triangle split (0=background, 1=triangle, 2=voxel):
    // CPU validation guarantees every valid shading material maps to bin 1.
    return hasSurface ? (isStreamVoxelRecord(recordIndex) ? 2u : 1u) : kMaterialClassBackground;
#else
    uint surfaceMask = WaveActiveBallot(hasSurface).x;
    if (surfaceMask == 0u) { return kMaterialClassBackground; }

    uint firstRec = WaveReadLaneAt(recordIndex, firstbitlow(surfaceMask));
    if (WaveActiveBallot(hasSurface && recordIndex == firstRec).x == surfaceMask) {
        uint uniformClass = materialClassFromRecord(firstRec, push);
        return hasSurface ? uniformClass : kMaterialClassBackground;
    }
    return hasSurface ? materialClassFromRecord(recordIndex, push) : kMaterialClassBackground;
#endif
}

#if METALLIC_MATERIAL_BINNING_MODE == 6
uint resolveWaveMaterialClassAndVoxel(uint2 pixel, bool valid, uint lane, MaterialBinningParams push, out bool outIsVoxel)
{
    uint recordIndex = 0u;
    uint triangleIndex = 0u;
    bool hasSurface = valid && unpackVisibilityId(resolveUniform(push.visibility).Load(int3(pixel, 0)), recordIndex, triangleIndex);
    outIsVoxel = hasSurface && isStreamVoxelRecord(recordIndex);
    uint surfaceMask = WaveActiveBallot(hasSurface).x;
    if (surfaceMask == 0u) { return kMaterialClassBackground; }

    uint firstRec = WaveReadLaneAt(recordIndex, firstbitlow(surfaceMask));
    if (WaveActiveBallot(hasSurface && recordIndex == firstRec).x == surfaceMask) {
        uint uniformClass = materialClassFromRecord(firstRec, push);
        return hasSurface ? uniformClass : kMaterialClassBackground;
    }
    return hasSurface ? materialClassFromRecord(recordIndex, push) : kMaterialClassBackground;
}
#endif

[shader("compute")]
[numthreads(32, 1, 1)]
void materialBinningResetMain(uint3 id : SV_DispatchThreadID)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    RWBufferSpan<MaterialBin> bins = push.bins;
    uint lane = id.x;
    if (bins.contains(lane)) {
        bool directOffsets = push.tileSummaries.length() == 0u;
        MaterialBin bin = {directOffsets ? lane * push.tileCount : 0u, 0u};
        bins.store(lane, bin);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void materialBinningCountMain(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    RWBufferSpan<MaterialBin> bins = push.bins;
    RWBufferSpan<uint> tileSummaries = push.tileSummaries;
    RWBufferSpan<uint> tilePixelBins = push.tilePixelBins;
    uint smemLimit = min(push.programBinCount, kMaterialBinSmemLimit);
    for (uint b = tid; b < smemLimit; b += 256u) {
        gsMaterialBinCounts[b] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint lane = WaveGetLaneIndex();
    MaterialBinningWaveTile waveTile = loadMaterialBinningWaveTile(group, tid, lane, push);
    if (waveTile.validMask != 0u) {
        uint materialClass = resolveWaveMaterialClass(waveTile.pixel, waveTile.valid, lane, push);
        uint firstType = WaveReadLaneAt(materialClass, firstbitlow(waveTile.validMask));
        uint firstMask = WaveActiveBallot(waveTile.valid && materialClass == firstType).x;
        if (firstMask == waveTile.validMask) {
#if METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 7 || METALLIC_MATERIAL_BINNING_MODE == 8
            uint delta = countbits(firstMask);
#else
            uint delta = 1u;
#endif
            if (WaveIsFirstLane()) {
                if (firstType < smemLimit) {
                    InterlockedAdd(gsMaterialBinCounts[firstType], delta);
                } else {
                    addMaterialBinCount(bins, firstType, delta);
                }
                tileSummaries.store(waveTile.tileIndex, (firstType << 1u) | 1u);
            }
        } else {
#if METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 7 || METALLIC_MATERIAL_BINNING_MODE == 8
            uint firstDelta = countbits(firstMask);
#else
            uint firstDelta = 1u;
#endif
            if (WaveIsFirstLane()) {
                if (firstType < smemLimit) {
                    InterlockedAdd(gsMaterialBinCounts[firstType], firstDelta);
                } else {
                    addMaterialBinCount(bins, firstType, firstDelta);
                }
                tileSummaries.store(waveTile.tileIndex, 0u);
            }
            uint remaining = waveTile.validMask & ~firstMask;
            while (remaining != 0u) {
                uint type = WaveReadLaneAt(materialClass, firstbitlow(remaining));
                uint mask = WaveActiveBallot(waveTile.valid && materialClass == type).x;
#if METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 7 || METALLIC_MATERIAL_BINNING_MODE == 8
                uint delta = countbits(mask);
#else
                uint delta = 1u;
#endif
                if (WaveIsFirstLane()) {
                    if (type < smemLimit) {
                        InterlockedAdd(gsMaterialBinCounts[type], delta);
                    } else {
                        addMaterialBinCount(bins, type, delta);
                    }
                }
                remaining &= ~mask;
            }
            storePackedTilePixelBins(tilePixelBins, push.programBinCount, waveTile.tileIndex, lane, materialClass, waveTile.valid);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint b = tid; b < smemLimit; b += 256u) {
        uint count = gsMaterialBinCounts[b];
        if (count != 0u) {
            uint ignoredSlot;
            resolveUniform(bins.resource).InterlockedAdd(bins.byteOffset + b * sizeof(MaterialBin) + 4u, count, ignoredSlot);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void materialBinningAllocateMain(uint tid : SV_GroupIndex)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    RWBufferSpan<MaterialBin> bins = push.bins;
    RWBufferSpan<uint> arguments = push.arguments;
    uint waveIdx = tid >> 5u;
    uint lane = WaveGetLaneIndex();
    uint runningBase = 0u;
    for (uint base = 0u; base < push.programBinCount; base += 256u) {
        uint bin = base + tid;
        uint count = bin < push.programBinCount ? bins[bin].count : 0u;
        uint wavePrefix = WavePrefixSum(count);
        if (lane == 31u) {
            gsMaterialBinCounts[waveIdx] = wavePrefix + count;
        }
        GroupMemoryBarrierWithGroupSync();
        if (waveIdx == 0u) {
            uint ws = lane < 8u ? gsMaterialBinCounts[lane] : 0u;
            uint wp = WavePrefixSum(ws);
            if (lane < 8u) {
                gsMaterialBinCounts[lane] = wp;
            }
            if (lane == 7u) {
                gsMaterialBinCounts[8u] = wp + ws;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (bin < push.programBinCount) {
            uint offset = runningBase + gsMaterialBinCounts[waveIdx] + wavePrefix;
            MaterialBin allocated = {offset, 0u};
            bins.store(bin, allocated);
            // Reuse the unused indirect-argument buffer during Classify so bin offset reads
            // do not contend with InterlockedAdd updates on bins[bin].count.
            arguments.store(bin, offset);
        }
        runningBase += gsMaterialBinCounts[8u];
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void materialBinningClassifyMain(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    RWBufferSpan<MaterialBin> bins = push.bins;
    RWBufferSpan<MaterialTile> tiles = push.tiles;
#if METALLIC_MATERIAL_BINNING_MODE == 1 || METALLIC_MATERIAL_BINNING_MODE == 4 || METALLIC_MATERIAL_BINNING_MODE == 5 || METALLIC_MATERIAL_BINNING_MODE == 6
    uint flushBinCount = min(push.programBinCount, kMaterialBinSmemLimit);
#elif METALLIC_MATERIAL_BINNING_MODE == 0
    uint flushBinCount = kMaterialClassCount;
#else
    uint flushBinCount = 2u;
#endif
    for (uint b = tid; b < flushBinCount; b += 256u) {
        gsMaterialBinCounts[b] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint lane = WaveGetLaneIndex();
    MaterialBinningWaveTile waveTile = loadMaterialBinningWaveTile(group, tid, lane, push);
    bool myEmit = false;
    uint myBin = 0u;
    uint myMask = 0u;
    uint myLocalSlot = 0u;
#if METALLIC_MATERIAL_BINNING_MODE == 4
    RWBufferSpan<uint> binOffsets = push.arguments;
    uint packedPixel = (waveTile.pixel.x & 0xffffu) | ((waveTile.pixel.y & 0xffffu) << 16u);
    if (waveTile.validMask != 0u) {
        uint summary = WaveReadLaneFirst(WaveIsFirstLane() ? push.tileSummaries.load(waveTile.tileIndex) : 0u);
        if ((summary & 1u) != 0u) {
            uint uniformBin = summary >> 1u;
            uint pixelCount = countbits(waveTile.validMask);
            uint laneRank = countbits(waveTile.validMask & ((1u << lane) - 1u));
            if (uniformBin < flushBinCount) {
                uint waveBase = 0u;
                if (WaveIsFirstLane()) {
                    InterlockedAdd(gsMaterialBinCounts[uniformBin], pixelCount, waveBase);
                }
                waveBase = WaveReadLaneFirst(waveBase);
                if (waveTile.valid) {
                    myEmit = true;
                    myBin = uniformBin;
                    myLocalSlot = waveBase + laneRank;
                }
            } else {
                uint globalBase = 0u;
                if (WaveIsFirstLane()) {
                    globalBase = binOffsets.load(uniformBin) + addMaterialBinCount(bins, uniformBin, pixelCount);
                }
                globalBase = WaveReadLaneFirst(globalBase);
                if (waveTile.valid) {
                    storePackedPixelCoord(tiles, globalBase + laneRank, packedPixel);
                }
            }
        } else {
            uint materialClass = loadPackedTilePixelBin(push.tilePixelBins, push.programBinCount, waveTile.tileIndex, lane);
            uint remaining = waveTile.validMask;
            while (remaining != 0u) {
                uint leaderLane = firstbitlow(remaining);
                uint type = WaveReadLaneAt(materialClass, leaderLane);
                uint mask = WaveActiveBallot(waveTile.valid && materialClass == type).x;
                uint pixelCount = countbits(mask);
                uint laneRank = countbits(mask & ((1u << lane) - 1u));
                if (type < flushBinCount) {
                    uint waveBase = 0u;
                    if (lane == leaderLane) {
                        InterlockedAdd(gsMaterialBinCounts[type], pixelCount, waveBase);
                    }
                    waveBase = WaveReadLaneAt(waveBase, leaderLane);
                    if ((mask & (1u << lane)) != 0u) {
                        myEmit = true;
                        myBin = type;
                        myLocalSlot = waveBase + laneRank;
                    }
                } else {
                    uint globalBase = 0u;
                    if (lane == leaderLane) {
                        globalBase = binOffsets.load(type) + addMaterialBinCount(bins, type, pixelCount);
                    }
                    globalBase = WaveReadLaneAt(globalBase, leaderLane);
                    if ((mask & (1u << lane)) != 0u) {
                        storePackedPixelCoord(tiles, globalBase + laneRank, packedPixel);
                    }
                }
                remaining &= ~mask;
            }
        }
    }
#elif METALLIC_MATERIAL_BINNING_MODE == 1
    RWBufferSpan<uint> binOffsets = push.arguments;
    if (waveTile.validMask != 0u) {
        uint summary = WaveReadLaneFirst(WaveIsFirstLane() ? push.tileSummaries.load(waveTile.tileIndex) : 0u);
        if ((summary & 1u) != 0u) {
            uint uniformBin = summary >> 1u;
            if (uniformBin < flushBinCount) {
                if (WaveIsFirstLane()) {
                    InterlockedAdd(gsMaterialBinCounts[uniformBin], 1u, myLocalSlot);
                    myEmit = true;
                    myBin = uniformBin;
                    myMask = waveTile.validMask;
                }
            } else {
                MaterialTile tile = {waveTile.tileIndex, 0u};
                emitAllocatedMaterialBinTile(bins, binOffsets, tiles, uniformBin, waveTile.validMask, tile);
            }
        } else {
            uint materialClass = loadPackedTilePixelBin(push.tilePixelBins, push.programBinCount, waveTile.tileIndex, lane);
            uint remaining = waveTile.validMask;
            while (remaining != 0u) {
                uint leaderLane = firstbitlow(remaining);
                uint type = WaveReadLaneAt(materialClass, leaderLane);
                uint mask = WaveActiveBallot(waveTile.valid && materialClass == type).x;
                if (type < flushBinCount) {
                    if (lane == leaderLane) {
                        InterlockedAdd(gsMaterialBinCounts[type], 1u, myLocalSlot);
                        myEmit = true;
                        myBin = type;
                        myMask = mask;
                    }
                } else {
                    MaterialTile tile = {waveTile.tileIndex, 0u};
                    emitAllocatedMaterialBinTile(bins, binOffsets, tiles, type, mask, tile);
                }
                remaining &= ~mask;
            }
        }
    }
#elif METALLIC_MATERIAL_BINNING_MODE == 6
    // Single-pass 3-way tile split (1 + 3 * fgCount bins):
    //   [1..fgCount]               : pure-triangle 8x4 tiles -> fastPathTriPrograms_
    //   [fgCount+1..2*fgCount]     : pure-voxel 8x4 tiles    -> fastPathVoxelPrograms_
    //   [2*fgCount+1..3*fgCount]   : mixed tri+voxel tiles   -> fastPathClassifiedPrograms_ (1 tile, zero double-dispatch)
    if (waveTile.validMask != 0u) {
        bool isVoxel = false;
        uint materialClass = resolveWaveMaterialClassAndVoxel(waveTile.pixel, waveTile.valid, lane, push, isVoxel);
        uint fgCount = (push.programBinCount - 1u) / 3u;
        uint remaining = waveTile.validMask;
        while (remaining != 0u) {
            uint leaderLane = firstbitlow(remaining);
            uint baseType = WaveReadLaneAt(materialClass, leaderLane);
            uint mask = WaveActiveBallot(waveTile.valid && materialClass == baseType).x;
            uint emitBin = baseType;
            if (baseType != 0u) {
                uint voxMask = WaveActiveBallot(waveTile.valid && materialClass == baseType && isVoxel).x;
                if (voxMask == mask) {
                    emitBin = baseType + fgCount;
                } else if (voxMask != 0u) {
                    emitBin = baseType + fgCount * 2u;
                }
            }
            if (lane == leaderLane) {
                InterlockedAdd(gsMaterialBinCounts[emitBin], 1u, myLocalSlot);
                myEmit = true;
                myBin = emitBin;
                myMask = mask;
            }
            remaining &= ~mask;
        }
    }
#elif METALLIC_MATERIAL_BINNING_MODE == 5
    if (waveTile.validMask != 0u) {
        uint materialClass = resolveWaveMaterialClass(waveTile.pixel, waveTile.valid, lane, push);
        uint remaining = waveTile.validMask;
        while (remaining != 0u) {
            uint leaderLane = firstbitlow(remaining);
            uint type = WaveReadLaneAt(materialClass, leaderLane);
            uint mask = WaveActiveBallot(waveTile.valid && materialClass == type).x;
            if (lane == leaderLane) {
                InterlockedAdd(gsMaterialBinCounts[type], 1u, myLocalSlot);
                myEmit = true;
                myBin = type;
                myMask = mask;
            }
            remaining &= ~mask;
        }
    }
#elif METALLIC_MATERIAL_BINNING_MODE == 0
    if (waveTile.validMask != 0u) {
        uint materialClass = resolveWaveMaterialClass(waveTile.pixel, waveTile.valid, lane, push);
        // Keep edge lanes participating in all ballots. Each class gets at most
        // one task per spatial tile, with a disjoint mask, regardless of material IDs.
        [unroll]
        for (uint type = 0u; type < kMaterialClassCount; ++type) {
            uint mask = WaveActiveBallot(waveTile.valid && materialClass == type).x;
            if (mask != 0u && lane == type) {
                InterlockedAdd(gsMaterialBinCounts[type], 1u, myLocalSlot);
                myEmit = true;
                myBin = type;
                myMask = mask;
            }
        }
    }
#else
    if (waveTile.validMask != 0u) {
#if METALLIC_MATERIAL_BINNING_MODE == 3
        uint recordIndex = 0u;
        uint triangleIndex = 0u;
        bool hasSurface = waveTile.valid &&
            unpackVisibilityId(resolveUniform(push.visibility).Load(int3(waveTile.pixel, 0)), recordIndex, triangleIndex);
        uint fgMask = WaveActiveBallot(hasSurface).x;
#else
        uint materialClass = resolveWaveMaterialClass(waveTile.pixel, waveTile.valid, lane, push);
        uint fgMask = WaveActiveBallot(waveTile.valid && materialClass != 0u).x;
#endif
        uint bgMask = waveTile.validMask & ~fgMask;
        uint mask = lane == 0u ? bgMask : fgMask;
        if (lane < 2u && mask != 0u) {
            InterlockedAdd(gsMaterialBinCounts[lane], 1u, myLocalSlot);
            myEmit = true;
            myBin = lane;
            myMask = mask;
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    for (uint b = tid; b < flushBinCount; b += 256u) {
        uint count = gsMaterialBinCounts[b];
        if (count != 0u) {
            uint globalSlot;
            resolveUniform(bins.resource).InterlockedAdd(bins.byteOffset + b * sizeof(MaterialBin) + 4u, count, globalSlot);
#if METALLIC_MATERIAL_BINNING_MODE == 1 || METALLIC_MATERIAL_BINNING_MODE == 4
            gsMaterialBinCounts[b] = binOffsets.load(b) + globalSlot;
#else
            gsMaterialBinCounts[b] = b * push.tileCount + globalSlot;
#endif
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (myEmit) {
#if METALLIC_MATERIAL_BINNING_MODE == 4
        storePackedPixelCoord(tiles, gsMaterialBinCounts[myBin] + myLocalSlot, packedPixel);
#else
        MaterialTile outTile = {waveTile.tileIndex, myMask};
        tiles.store(gsMaterialBinCounts[myBin] + myLocalSlot, outTile);
#endif
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void materialBinningArgumentsMain(uint3 id : SV_DispatchThreadID)
{
    MaterialBinningParams push = getParameters<MaterialBinningParams>();
    RWBufferSpan<MaterialBin> bins = push.bins;
    RWBufferSpan<uint> arguments = push.arguments;
    uint lane = id.x;
    if (bins.contains(lane)) {
        // The producer allocates three argument words per bin and enough task
        // slots for every emitted task, including sparse program bins.
        uint count = bins[lane].count;
#if METALLIC_MATERIAL_BINNING_MODE == 4
        uint groups = (count + kMaterialBinGroupSize - 1u) / kMaterialBinGroupSize;
#else
        uint groups = count;
#endif
        arguments.store(lane * 3u, min(groups, kMaterialBinMaxGroupsX));
        arguments.store(lane * 3u + 1u, groups / kMaterialBinMaxGroupsX + uint(groups % kMaterialBinMaxGroupsX != 0u));
        arguments.store(lane * 3u + 2u, 1u);
    }
}

struct MaterialDGCTemplate
{
    uint execSetIndex;
    uint binIndex;
    uint pushWords[6];
};

struct MaterialDGCBuildParams
{
    BufferSpan<uint> arguments;
    BufferSpan<MaterialDGCTemplate> templates;
    RWBufferSpan<uint> outCommands;
    RWBufferSpan<uint> outCount;
    uint sequenceCount;
    uint pushWordCount;
};

[shader("compute")]
[numthreads(256, 1, 1)]
void materialBinningBuildDGCMain(uint tid : SV_GroupIndex)
{
    MaterialDGCBuildParams push = getParameters<MaterialDGCBuildParams>();
    uint waveIdx = tid >> 5u;
    uint lane = WaveGetLaneIndex();
    uint strideWords = 4u + push.pushWordCount;
    uint runningCount = 0u;
    for (uint base = 0u; base < push.sequenceCount; base += 256u) {
        uint slot = base + tid;
        MaterialDGCTemplate tpl = {};
        uint gx = 0u, gy = 0u, gz = 0u;
        bool active = false;
        if (slot < push.sequenceCount) {
            tpl = push.templates.load(slot);
            uint argBase = tpl.binIndex * 3u;
            gx = push.arguments.load(argBase);
            gy = push.arguments.load(argBase + 1u);
            gz = push.arguments.load(argBase + 2u);
            active = gx != 0u && gy != 0u && gz != 0u;
        }
        uint waveMask = WaveActiveBallot(active).x;
        uint waveRank = countbits(waveMask & ((1u << lane) - 1u));
        if (lane == 31u) {
            gsMaterialBinCounts[waveIdx] = countbits(waveMask);
        }
        GroupMemoryBarrierWithGroupSync();
        if (waveIdx == 0u) {
            uint ws = lane < 8u ? gsMaterialBinCounts[lane] : 0u;
            uint wp = WavePrefixSum(ws);
            if (lane < 8u) {
                gsMaterialBinCounts[lane] = wp;
            }
            if (lane == 7u) {
                gsMaterialBinCounts[8u] = wp + ws;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            uint outSlot = runningCount + gsMaterialBinCounts[waveIdx] + waveRank;
            uint dst = outSlot * strideWords;
            push.outCommands.store(dst++, tpl.execSetIndex);
            for (uint w = 0u; w < push.pushWordCount && w < 6u; ++w) {
                push.outCommands.store(dst++, tpl.pushWords[w]);
            }
            push.outCommands.store(dst++, gx);
            push.outCommands.store(dst++, gy);
            push.outCommands.store(dst++, gz);
        }
        runningCount += gsMaterialBinCounts[8u];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        push.outCount.store(0u, runningCount);
    }
}
