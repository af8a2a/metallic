module LumenReflectionSchedule;

import ShaderCore;
import ParameterRoot;
import LumenReflectionSampling;

using Metallic;
using Metallic.Lumen;

struct LumenReflectionScheduleParams
{
    ResourceHandle<Texture2D<float4>> position, specular, rayData;
    ResourceHandle<Texture2D<float>> rayHitDistance;
    ResourceHandle<Texture2D<float4>> trace;
    ResourceHandle<RWStructuredBuffer<uint>> tileMask, activeTiles, clearTiles, workCounts, rayList, indirectArgs;
    uint width, height, maxDispatchX;
    float maxRoughness, meshSDFTraceDistance, cardTraceEndDistance, maxTraceDistance;
    ResourceHandle<Texture2D<float>> traceDepth;
    ResourceHandle<Texture2D<float>> sceneDepth;
    uint useSceneDepth, frameGen, fastStateWords;
    ResourceHandle<RWStructuredBuffer<uint>> fastState, traceActiveTiles;
    ResourceHandle<RWTexture2D<float4>> outputBilateralReflections, outputCurrentLighting;
    ResourceHandle<RWTexture2D<float>> outputCurrentDepth;
};

static const uint kReflectionTileSize = 8u;
static const uint kReflectionTilePixels = kReflectionTileSize * kReflectionTileSize;
static const uint kReflectionTileBit = 0x08u;
static const uint kActiveTileCount = 0u;
static const uint kClearTileCount = 1u;
static const uint kDetailRayCount = 2u;
static const uint kGDFRayCount = 3u;
static const uint kActiveTileArgs = 0u;
static const uint kClearTileArgs = 1u;
static const uint kCompactRayArgs = 2u;
static const uint kDetailRayArgs = 3u;
static const uint kGDFRayArgs = 4u;

#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
static const uint kReflectionDownsampleFactor = 2u;
#else
static const uint kReflectionDownsampleFactor = 1u;
#endif

#if !defined(METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE)
#define METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE 0
#endif

// 4 tiles (256 threads) per compaction group on Wave32/Wave64 maximizes SM occupancy
// and shrinks workgroup barrier synchronization domains; 1 tile (64 threads) for non-wave-ops fallback.
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
static const uint kTilesPerCompactionGroup = 4u;
#else
static const uint kTilesPerCompactionGroup = 1u;
#endif
static const uint kCompactionGroupThreads = kTilesPerCompactionGroup * kReflectionTilePixels;

// UE Common.ush ZOrder2D(Index, log2(8)), for tile batches and pixels within each tile.
uint2 reflectionScheduleZOrder2D(uint index)
{
    uint2 coord = 0u;
    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        coord.x |= ((index >> (2u * i + 0u)) & 0x1u) << i;
        coord.y |= ((index >> (2u * i + 1u)) & 0x1u) << i;
    }
    return coord;
}

uint packReflectionTile(uint2 tile)
{
    return (tile.x & 0xfffu) | ((tile.y & 0xfffu) << 12u);
}

uint2 unpackReflectionTile(uint tile)
{
    return uint2(tile & 0xfffu, (tile >> 12u) & 0xfffu);
}

uint packReflectionTraceTexel(uint2 pixel)
{
    return (pixel.x & 0x3fffu) | ((pixel.y & 0x3fffu) << 14u);
}

void writeReflectionScheduleArgs(RWStructuredBuffer<uint> args, uint index, uint groups, uint maxDispatchX)
{
    const uint offset = index * 3u;
    args[offset] = min(groups, maxDispatchX);
    args[offset + 1u] = max(1u, (groups + maxDispatchX - 1u) / maxDispatchX);
    args[offset + 2u] = 1u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionInitWorkMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let workCounts = resolveUniform(params.workCounts);
    workCounts[kActiveTileCount] = 0u;
    workCounts[kClearTileCount] = 0u;
    workCounts[kDetailRayCount] = 0u;
    workCounts[kGDFRayCount] = 0u;
}

#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE < 64
groupshared uint sharedReflectionTileMask;
#endif
#else
groupshared uint sharedReflectionTileMask[kReflectionTilePixels];
#endif

// Opaque, single-closure reflection bit from UE StochasticLightingTileClassificationMarkCS.
[shader("compute")]
[numthreads(kReflectionTileSize, kReflectionTileSize, 1)]
void lumenReflectionMarkTilesMain(uint3 group : SV_GroupID, uint3 thread : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    let params = getParameters<LumenReflectionScheduleParams>();
    uint reflectionBit = 0u;
    if (all(thread.xy < uint2(params.width, params.height))) {
        const float4 specular = resolveUniform(params.specular).Load(int3(thread.xy, 0));
        // Match the existing Metallic full-resolution ray generation material adapter;
        // check specular/roughness before loading the 16-byte RGBA32F world position.
        const float fadeAlpha = saturate((params.maxRoughness - specular.w) * (1.0f / 0.1f));
        if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
            const float depthVal = params.useSceneDepth != 0u
                ? resolveUniform(params.sceneDepth).Load(int3(thread.xy, 0))
                : resolveUniform(params.position).Load(int3(thread.xy, 0)).w;
            if (depthVal > 0.0f) {
                reflectionBit = kReflectionTileBit;
            }
        }
    }
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    reflectionBit = WaveActiveBitOr(reflectionBit);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE < 64
    if (WaveGetLaneCount() < kReflectionTilePixels) {
        if (index == 0u) { sharedReflectionTileMask = 0u; }
        GroupMemoryBarrierWithGroupSync();
        if (WaveIsFirstLane()) { InterlockedOr(sharedReflectionTileMask, reflectionBit); }
        GroupMemoryBarrierWithGroupSync();
        reflectionBit = sharedReflectionTileMask;
    }
#endif
#else
    sharedReflectionTileMask[index] = reflectionBit;
    [unroll]
    for (uint offset = kReflectionTilePixels / 2u; offset > 0u; offset >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (index < offset) {
            sharedReflectionTileMask[index] |= sharedReflectionTileMask[index + offset];
        }
    }
    if (index == 0u) { reflectionBit = sharedReflectionTileMask[0]; }
#endif
    if (index == 0u) {
        const uint tilesX = (params.width + kReflectionTileSize - 1u) / kReflectionTileSize;
        resolveUniform(params.tileMask)[group.y * tilesX + group.x] = reflectionBit;
    }
}

#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE == 0
groupshared uint sharedNumTiles;
groupshared uint sharedNumClearTiles;
groupshared uint sharedTileData[kReflectionTilePixels];
groupshared uint sharedGlobalTileOffset;
groupshared uint sharedGlobalClearTileOffset;
#endif

// UE ReflectionTileClassificationBuildListsCS, full resolution and no overflow closures.
bool reflectionTileUsed(RWStructuredBuffer<uint> tileMask, uint2 tile, uint2 resolveTileDimensions)
{
#if defined(METALLIC_LUMEN_REFLECTION_TRACE_TILE_LIST)
    // UE ReflectionTileClassificationBuildListsCS, SUPPORT_DOWNSAMPLE_FACTOR.
    uint tileUsed = 0u;
    [unroll]
    for (uint y = 0u; y < 2u; ++y) {
        [unroll]
        for (uint x = 0u; x < 2u; ++x) {
            const uint2 resolveTile = tile * 2u + uint2(x, y);
            if (all(resolveTile < resolveTileDimensions)) {
                if ((tileMask[resolveTile.y * resolveTileDimensions.x + resolveTile.x] & kReflectionTileBit) != 0u) {
                    tileUsed = 1u;
                }
            }
        }
    }
    return tileUsed != 0u;
#else
    return (tileMask[tile.y * resolveTileDimensions.x + tile.x] & kReflectionTileBit) != 0u;
#endif
}

[shader("compute")]
[numthreads(kReflectionTileSize, kReflectionTileSize, 1)]
void lumenReflectionBuildTileListsMain(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let tileMask = resolveUniform(params.tileMask);
    let workCounts = resolveUniform(params.workCounts);
    let activeTiles = resolveUniform(params.activeTiles);
    let clearTiles = resolveUniform(params.clearTiles);
    const uint2 resolveTileDimensions = (uint2(params.width, params.height) + kReflectionTileSize - 1u) / kReflectionTileSize;
#if defined(METALLIC_LUMEN_REFLECTION_TRACE_TILE_LIST)
    const uint2 tileDimensions = (resolveTileDimensions + 1u) / 2u;
#else
    const uint2 tileDimensions = resolveTileDimensions;
#endif
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    const uint2 tile = group.xy * kReflectionTileSize + reflectionScheduleZOrder2D(index);
    const bool inBounds = all(tile < tileDimensions);
    bool tileUsed = false;
    if (inBounds) {
        tileUsed = reflectionTileUsed(tileMask, tile, resolveTileDimensions);
    }
    const bool validUsed = tileUsed;
    const bool validClear = inBounds && !tileUsed;

    // Keep all subgroup operations in uniform control flow across all 32/64 lanes.
    const uint activeInWave = WaveActiveCountBits(validUsed);
    const uint activeOffsetInWave = WavePrefixCountBits(validUsed);
    uint globalTileOffset = 0u;
    if (WaveIsFirstLane() && activeInWave > 0u) {
        InterlockedAdd(workCounts[kActiveTileCount], activeInWave, globalTileOffset);
    }
    globalTileOffset = WaveReadLaneFirst(globalTileOffset);
    if (validUsed) {
        activeTiles[globalTileOffset + activeOffsetInWave] = packReflectionTile(tile);
    }

    const uint clearInWave = WaveActiveCountBits(validClear);
    const uint clearOffsetInWave = WavePrefixCountBits(validClear);
    uint globalClearTileOffset = 0u;
    if (WaveIsFirstLane() && clearInWave > 0u) {
        InterlockedAdd(workCounts[kClearTileCount], clearInWave, globalClearTileOffset);
    }
    globalClearTileOffset = WaveReadLaneFirst(globalClearTileOffset);
    if (validClear) {
        clearTiles[globalClearTileOffset + clearOffsetInWave] = packReflectionTile(tile);
    }
#else
    if (index == 0u) {
        sharedNumTiles = 0u;
        sharedNumClearTiles = 0u;
        for (uint x = 0u; x < kReflectionTilePixels; ++x) {
            const uint2 tile = group.xy * kReflectionTileSize + reflectionScheduleZOrder2D(x);
            if (all(tile < tileDimensions)) {
                const bool tileUsed = reflectionTileUsed(tileMask, tile, resolveTileDimensions);
                if (tileUsed) {
                    sharedTileData[sharedNumTiles] = packReflectionTile(tile);
                    sharedNumTiles += 1u;
                } else {
                    sharedTileData[kReflectionTilePixels - 1u - sharedNumClearTiles] = packReflectionTile(tile);
                    sharedNumClearTiles += 1u;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (index == 0u && sharedNumTiles > 0u) {
        InterlockedAdd(workCounts[kActiveTileCount], sharedNumTiles, sharedGlobalTileOffset);
    }
    if (index == 0u && sharedNumClearTiles > 0u) {
        InterlockedAdd(workCounts[kClearTileCount], sharedNumClearTiles, sharedGlobalClearTileOffset);
    }
    GroupMemoryBarrierWithGroupSync();
    if (index < sharedNumTiles) {
        activeTiles[sharedGlobalTileOffset + index] = sharedTileData[index];
    } else {
        const uint localIndex = index - sharedNumTiles;
        if (localIndex < sharedNumClearTiles) {
            clearTiles[sharedGlobalClearTileOffset + localIndex] = sharedTileData[kReflectionTilePixels - 1u - localIndex];
        }
    }
#endif
}

// UE keeps the real list length in the allocators. The Vulkan records may span two dimensions.
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionSetupTileArgsMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let counts = resolveUniform(params.workCounts);
    let args = resolveUniform(params.indirectArgs);
    const uint active = counts[kActiveTileCount];
    writeReflectionScheduleArgs(args, kActiveTileArgs, active, params.maxDispatchX);
    writeReflectionScheduleArgs(args, kClearTileArgs, counts[kClearTileCount], params.maxDispatchX);
    writeReflectionScheduleArgs(args, kCompactRayArgs,
        (active + kTilesPerCompactionGroup - 1u) / kTilesPerCompactionGroup, params.maxDispatchX);
    writeReflectionScheduleArgs(args, kDetailRayArgs, 0u, params.maxDispatchX);
    writeReflectionScheduleArgs(args, kGDFRayArgs, 0u, params.maxDispatchX);
}

groupshared uint sharedGlobalTraceTexelStartOffset;
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
groupshared uint sharedGroupSum;
#else
groupshared uint sharedTraceTexelAllocator;
groupshared uint sharedTraceTexels[kCompactionGroupThreads];
#endif

// UE6 ReflectionCompactTracesCS default software mode (WAVE_OP_WAVE_SIZE = 0 | 32 | 64).
[shader("compute")]
[numthreads(kCompactionGroupThreads, 1, 1)]
void lumenReflectionCompactRaysMain(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let counts = resolveUniform(params.workCounts);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    if (index == 0u) { sharedGroupSum = 0u; }
#else
    if (index == 0u) { sharedTraceTexelAllocator = 0u; }
    GroupMemoryBarrierWithGroupSync();
#endif

    const uint active = counts[kActiveTileCount];
    const uint compactGroups = (active + kTilesPerCompactionGroup - 1u) / kTilesPerCompactionGroup;
    const uint linearGroup = group.y * min(compactGroups, params.maxDispatchX) + group.x;
    const uint tileIndex = linearGroup * kTilesPerCompactionGroup + index / kReflectionTilePixels;
    uint traceTexel = 0u;
    bool traceValid = false;
    if (tileIndex < active) {
        const uint2 tile = unpackReflectionTile(resolveUniform(params.activeTiles)[tileIndex]);
        const uint2 pixel = tile * kReflectionTileSize + reflectionScheduleZOrder2D(index % kReflectionTilePixels);
        if (all(pixel < (uint2(params.width, params.height) + kReflectionDownsampleFactor - 1u) / kReflectionDownsampleFactor)) {
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
            const float sceneDepth = resolveUniform(params.traceDepth).Load(int3(pixel, 0));
#else
            const float sceneDepth = params.useSceneDepth != 0u
                ? resolveUniform(params.sceneDepth).Load(int3(pixel, 0))
                : resolveUniform(params.position).Load(int3(pixel, 0)).w;
#endif
#if defined(METALLIC_LUMEN_REFLECTION_COMPACT_DETAIL)
            if (sceneDepth > 0.0f && sceneDepth < params.cardTraceEndDistance) {
                const float rayCone = resolveUniform(params.rayData).Load(int3(pixel, 0)).w;
                if (rayCone > 0.0f) {
                    // Screen/MeshSDF hits store strictly negative rayHitDistance (< 0); misses store >= 0.
                    const float traceHitDistanceCm = resolveUniform(params.rayHitDistance).Load(int3(pixel, 0));
                    traceValid = traceHitDistanceCm >= 0.0f && traceHitDistanceCm * 0.01f <= params.meshSDFTraceDistance;
                }
            }
#else
            if (sceneDepth > 0.0f) {
                const float rayCone = resolveUniform(params.rayData).Load(int3(pixel, 0)).w;
                if (rayCone > 0.0f) {
                    // Ray generation also caps and quantizes the tracing extent in centimeters.
                    const float maxTraceDistanceCm = f16tof32(f32tof16(min(params.maxTraceDistance * 100.0f, 65504.0f)) & 0x7fffu);
                    const float traceHitDistanceCm = resolveUniform(params.rayHitDistance).Load(int3(pixel, 0));
                    traceValid = traceHitDistanceCm >= 0.0f && traceHitDistanceCm <= maxTraceDistanceCm;
                }
            }
#endif
            if (traceValid) {
                traceTexel = packReflectionTraceTexel(pixel);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE == 0
                uint sharedOffset;
                InterlockedAdd(sharedTraceTexelAllocator, 1u, sharedOffset);
                sharedTraceTexels[sharedOffset] = traceTexel;
#endif
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

#if defined(METALLIC_LUMEN_REFLECTION_COMPACT_DETAIL)
    const uint countIndex = kDetailRayCount;
#else
    const uint countIndex = kGDFRayCount;
#endif
    let rayList = resolveUniform(params.rayList);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    const uint lastLane = WaveGetLaneCount() - 1u;
    const uint lane = WaveGetLaneIndex();
    const uint offsetInWave = WavePrefixCountBits(traceValid);
    uint offsetInGroup = 0u;
    if (lane == lastLane) {
        const uint waveSum = offsetInWave + (traceValid ? 1u : 0u);
        if (waveSum > 0u) {
            InterlockedAdd(sharedGroupSum, waveSum, offsetInGroup);
        }
    }
    offsetInGroup = WaveReadLaneAt(offsetInGroup, lastLane) + offsetInWave;
    GroupMemoryBarrierWithGroupSync();
    if (index == 0u && sharedGroupSum > 0u) {
        InterlockedAdd(counts[countIndex], sharedGroupSum, sharedGlobalTraceTexelStartOffset);
    }
    GroupMemoryBarrierWithGroupSync();
    if (traceValid) {
        rayList[sharedGlobalTraceTexelStartOffset + offsetInGroup] = traceTexel;
    }
#else
    if (index == 0u && sharedTraceTexelAllocator > 0u) {
        InterlockedAdd(counts[countIndex], sharedTraceTexelAllocator, sharedGlobalTraceTexelStartOffset);
    }
    GroupMemoryBarrierWithGroupSync();
    if (index < sharedTraceTexelAllocator) {
        rayList[sharedGlobalTraceTexelStartOffset + index] = sharedTraceTexels[index];
    }
#endif
}

// UE SetupCompactedTracesIndirectArgsCS, the 64-thread software ray worker variant.
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionSetupDetailArgsMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    const uint rays = resolveUniform(params.workCounts)[kDetailRayCount];
    writeReflectionScheduleArgs(resolveUniform(params.indirectArgs), kDetailRayArgs, (rays + 63u) / 64u, params.maxDispatchX);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionSetupGDFArgsMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    const uint rays = resolveUniform(params.workCounts)[kGDFRayCount];
    writeReflectionScheduleArgs(resolveUniform(params.indirectArgs), kGDFRayArgs, (rays + 63u) / 64u, params.maxDispatchX);
}

// Wave F3: One-time initialization of each 4-slot fastState ring buffer (frames 0..3 only).
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReflectionFastInitMain(uint3 thread : SV_DispatchThreadID)
{
    let params = getParameters<LumenReflectionScheduleParams>();
    if (thread.x < params.fastStateWords) {
        resolveUniform(params.fastState)[thread.x] = 0u;
    }
}

// Wave F3: Single-pass tile classification + half-res trace tile claim + in-place inactive clear.
[shader("compute")]
[numthreads(kReflectionTileSize, kReflectionTileSize, 1)]
void lumenReflectionClassifyFastMain(uint3 group : SV_GroupID, uint3 thread : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    let params = getParameters<LumenReflectionScheduleParams>();
    const uint2 extent = uint2(params.width, params.height);
    const bool inBounds = all(thread.xy < extent);
    uint reflectionBit = 0u;
    if (inBounds) {
        const float4 specular = resolveUniform(params.specular).Load(int3(thread.xy, 0));
        const float fadeAlpha = saturate((params.maxRoughness - specular.w) * (1.0f / 0.1f));
        if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
            const float depthVal = params.useSceneDepth != 0u
                ? resolveUniform(params.sceneDepth).Load(int3(thread.xy, 0))
                : resolveUniform(params.position).Load(int3(thread.xy, 0)).w;
            if (depthVal > 0.0f) {
                reflectionBit = kReflectionTileBit;
            }
        }
    }
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    reflectionBit = WaveActiveBitOr(reflectionBit);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE < 64
    if (WaveGetLaneCount() < kReflectionTilePixels) {
        if (index == 0u) { sharedReflectionTileMask = 0u; }
        GroupMemoryBarrierWithGroupSync();
        if (WaveIsFirstLane()) { InterlockedOr(sharedReflectionTileMask, reflectionBit); }
        GroupMemoryBarrierWithGroupSync();
        reflectionBit = sharedReflectionTileMask;
    }
#endif
#else
    sharedReflectionTileMask[index] = reflectionBit;
    [unroll]
    for (uint offset = kReflectionTilePixels / 2u; offset > 0u; offset >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (index < offset) {
            sharedReflectionTileMask[index] |= sharedReflectionTileMask[index + offset];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    reflectionBit = sharedReflectionTileMask[0];
#endif
    const uint tilesX = (params.width + kReflectionTileSize - 1u) / kReflectionTileSize;
    if (index == 0u) {
        resolveUniform(params.tileMask)[group.y * tilesX + group.x] = reflectionBit;
        if (reflectionBit != 0u) {
            let fastState = resolveUniform(params.fastState);
            uint fullSlot = 0u;
            InterlockedAdd(fastState[0u], 1u, fullSlot);
            resolveUniform(params.activeTiles)[fullSlot] = packReflectionTile(group.xy);
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
            const uint2 traceTile = group.xy >> 1u;
            const uint traceTilesX = (tilesX + 1u) >> 1u;
            uint prevGen = 0u;
            InterlockedExchange(fastState[3u + traceTile.y * traceTilesX + traceTile.x], params.frameGen, prevGen);
            if (prevGen != params.frameGen) {
                uint traceSlot = 0u;
                InterlockedAdd(fastState[1u], 1u, traceSlot);
                resolveUniform(params.traceActiveTiles)[traceSlot] = packReflectionTile(traceTile);
            }
#endif
        }
    }
    if (reflectionBit == 0u && inBounds) {
        const float4 invalid = float4(kInvalidReflectionLighting, 0.0f);
        resolveUniform(params.outputBilateralReflections)[thread.xy] = invalid;
        resolveUniform(params.outputCurrentLighting)[thread.xy] = invalid;
        resolveUniform(params.outputCurrentDepth)[thread.xy] = 0.0f;
    }
}

// Wave F3: Build full-res and trace indirect args + persist counts, and self-reset fastState[0..2].
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionSetupFastArgsMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let fastState = resolveUniform(params.fastState);
    let args = resolveUniform(params.indirectArgs);
    let counts = resolveUniform(params.workCounts);
    const uint fullCount = fastState[0u];
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
    const uint traceCount = fastState[1u];
#else
    const uint traceCount = fullCount;
#endif
    writeReflectionScheduleArgs(args, 0u, fullCount, params.maxDispatchX);
    writeReflectionScheduleArgs(args, 1u, traceCount, params.maxDispatchX);
    counts[0u] = fullCount;
    counts[1u] = traceCount;
    fastState[0u] = 0u;
    fastState[1u] = 0u;
    fastState[2u] = 0u;
}

// Wave F3: Build compacted HWRT indirect args from inline screen-trace miss counter fastState[2].
[shader("compute")]
[numthreads(1, 1, 1)]
void lumenReflectionSetupFastHWRTArgsMain()
{
    let params = getParameters<LumenReflectionScheduleParams>();
    let fastState = resolveUniform(params.fastState);
    let args = resolveUniform(params.indirectArgs);
    let counts = resolveUniform(params.workCounts);
    const uint missRays = fastState[2u];
    writeReflectionScheduleArgs(args, 2u, (missRays + 63u) / 64u, params.maxDispatchX);
    counts[2u] = missRays;
    fastState[2u] = 0u;
}
