module LumenScreenTraceSetup;

import ShaderCore;
import ParameterRoot;
import LumenScreenTrace;

using Metallic;
using Metallic.Lumen;

#ifndef HZB_SPD_WAVE_OPS
#define HZB_SPD_WAVE_OPS 1
#endif

typealias ScreenTraceDepthImage = _Texture<float, __Shape2D, 0, 0, 0, 1, 0, 0, 6>;
typealias ScreenTraceColorImage = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 1>;
typealias ScreenTraceHistoryColorImage = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 5>;

struct LumenScreenTraceSnapshotParams
{
    LumenScreenTraceView traceView;
    ResourceHandle<Texture2D<float>> depth;
    ResourceHandle<Texture2D<float>> extraDepth;
    ResourceHandle<Texture2D<float4>> color;
    ResourceHandle<Texture2D<float>> historyDepth;
    ResourceHandle<Texture2D<float4>> historyColor;
    ResourceHandle<ScreenTraceDepthImage> previousDepth;
    ResourceHandle<ScreenTraceColorImage> previousColor;
    ResourceHandle<ScreenTraceDepthImage> currentDepth;
    ResourceHandle<ScreenTraceHistoryColorImage> currentColor;
    uint writeCurrentHistory;
    uint hasExtraDepth;
    uint padding0;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenScreenTraceSnapshotMain(uint3 dispatch : SV_DispatchThreadID)
{
    LumenScreenTraceSnapshotParams params = getParameters<LumenScreenTraceSnapshotParams>();
    uint2 extent = uint2(params.traceView.cameras.current.viewport.yz);
    if (any(dispatch.xy >= extent)) {
        return;
    }

    int3 pixel = int3(dispatch.xy, 0);
    float previousDepth = 0.0f;
    float4 previousColor = 0.0f;
    if (params.traceView.state.x != 0u) {
        previousDepth = resolveUniform(params.historyDepth).Load(pixel);
        previousColor = resolveUniform(params.historyColor).Load(pixel);
    }

    resolveUniform(params.previousDepth)[dispatch.xy] = previousDepth;
    resolveUniform(params.previousColor)[dispatch.xy] = previousColor;
    if (params.writeCurrentHistory != 0u) {
        float depth = resolveUniform(params.depth).Load(pixel);
        if (params.hasExtraDepth != 0u) {
            depth = max(depth, resolveUniform(params.extraDepth).Load(pixel));
        }
        resolveUniform(params.currentDepth)[dispatch.xy] = depth;
        const float4 curColor = resolveUniform(params.color).Load(pixel);
        resolveUniform(params.currentColor)[dispatch.xy] = float4(clamp(curColor.rgb, 0.0f, 65000.0f), 0.0f);
    }
}

struct LumenClosestHZBSpdParams
{
    LumenScreenTraceView traceView;
    ResourceHandle<Texture2D<float>> depth;
    ResourceHandle<Texture2D<float>> extraDepth;
    SamplerHandle pointSampler;
    uint mipCount;
    ResourceHandle<RWStructuredBuffer<Atomic<uint>>> spdScratch;
    ResourceHandle<RWStructuredBuffer<LumenScreenTraceView>> view;
    uint flags; // bit 0: hasExtraDepth, bit 1: runInlineTail
    uint pad0;
    ResourceHandle<RWTexture2D<float>> hzbMip0;
    ResourceHandle<RWTexture2D<float>> hzbMip1;
    ResourceHandle<RWTexture2D<float>> hzbMip2;
    ResourceHandle<RWTexture2D<float>> hzbMip3;
    ResourceHandle<RWTexture2D<float>> hzbMip4;
    ResourceHandle<RWTexture2D<float>> hzbMip5;
    ResourceHandle<RWTexture2D<float>> hzbMip6;
    ResourceHandle<RWTexture2D<float>> hzbMip7;
    ResourceHandle<RWTexture2D<float>> hzbMip8;
    ResourceHandle<RWTexture2D<float>> hzbMip9;
    ResourceHandle<RWTexture2D<float>> hzbMip10;
    ResourceHandle<RWTexture2D<float>> hzbMip11;
    uint2 depthExtent;
    uint2 activeMip0;
    uint2 tileCount;
    float2 invDepthExtent;
};

#if HZB_SPD_WAVE_OPS
groupshared float spdIntermediate[16];

uint spdInvocationIndex()
{
    uint wave = spirv_asm {
        OpCapability GroupNonUniform;
        result:$$uint = OpLoad builtin(SubgroupId:uint);
    };
    return wave * WaveGetLaneCount() + WaveGetLaneIndex();
}

uint2 spdMortonPixel(uint index)
{
    uint2 bits = uint2(index, index >> 1u) & 0x55u;
    bits = (bits | (bits >> 1u)) & 0x33u;
    return (bits | (bits >> 2u)) & 0x0fu;
}

float spdWaveMax4(float value, uint stride)
{
    uint lane = WaveGetLaneIndex();
    return max(max(value, WaveReadLaneAt(value, lane ^ stride)),
        max(WaveReadLaneAt(value, lane ^ (stride * 2u)),
            WaveReadLaneAt(value, lane ^ (stride * 3u))));
}
#else
groupshared float spdIntermediate[256];
#endif
groupshared uint spdCompletedGroups;

float roundUpClosestHZB(float deviceZ)
{
    return deviceZ > 0.0f ? roundUpScreenTraceDepth(deviceZ) : 0.0f;
}

uint2 activeMipSize(uint2 activeMip0, uint mip)
{
    return max((activeMip0 + ((1u << mip) - 1u)) >> mip, 1u);
}

void storeHzbMip(ResourceHandle<RWTexture2D<float>> dst, uint2 mipSize, uint2 pixel, float maxDeviceZ)
{
    if (all(pixel < mipSize)) {
        resolveUniform(dst)[pixel] = roundUpClosestHZB(maxDeviceZ);
    }
}

float loadFullDepthMax2x2(LumenClosestHZBSpdParams params, uint2 mip0Pixel)
{
    // Hardware 2x2 GatherRed (point + ClampToEdge) replaces 4 scalar texel loads per mip-0 output.
    SamplerState pointSampler = resolveUniform(params.pointSampler);
    float2 uv = min((float2(mip0Pixel * 2u) + 1.0f) * params.invDepthExtent, 1.0f);
    float4 depths = resolveUniform(params.depth).GatherRed(pointSampler, uv);
    if ((params.flags & 1u) != 0u) {
        depths = max(depths, resolveUniform(params.extraDepth).GatherRed(pointSampler, uv));
    }
    float m = max(max(depths.x, depths.y), max(depths.z, depths.w));
    return isfinite(m) ? saturate(m) : 0.0f;
}

float loadScratchMax2x2(RWStructuredBuffer<Atomic<uint>> scratch, uint2 mip5Size, uint2 mip6Pixel)
{
    uint2 s0 = min(mip6Pixel * 2u, mip5Size - 1u);
    uint2 s1 = min(mip6Pixel * 2u + 1u, mip5Size - 1u);
    uint row0 = 1u + s0.y * mip5Size.x;
    uint row1 = 1u + s1.y * mip5Size.x;
    float d00 = asfloat(scratch[row0 + s0.x].load(MemoryOrder.Acquire));
    float d10 = asfloat(scratch[row0 + s1.x].load(MemoryOrder.Acquire));
    float d01 = asfloat(scratch[row1 + s0.x].load(MemoryOrder.Acquire));
    float d11 = asfloat(scratch[row1 + s1.x].load(MemoryOrder.Acquire));
    return max(max(d00, d10), max(d01, d11));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void lumenClosestHZBSpdMain(uint3 group : SV_GroupID, uint localIndex : SV_GroupIndex)
{
    LumenClosestHZBSpdParams params = getParameters<LumenClosestHZBSpdParams>();
#if HZB_SPD_WAVE_OPS
    uint lane = spdInvocationIndex();
    uint2 xy = spdMortonPixel(lane);
#else
    uint lane = localIndex;
    uint2 xy = uint2(lane & 15u, lane >> 4u);
#endif
    if (all(group.xy == 0u) && lane == 0u) {
        resolveUniform(params.view)[0] = params.traceView;
    }

    // Phase 1: Reduce full-resolution depth into HZB mips 0..5 (32x32 mip-0 tile per workgroup).
    float reduced[4];
    [unroll]
    for (uint quadrant = 0u; quadrant < 4u; ++quadrant) {
        uint2 mip0Pixel = group.xy * 32u + xy * 2u + uint2(quadrant & 1u, quadrant >> 1u);
        reduced[quadrant] = loadFullDepthMax2x2(params, mip0Pixel);
        storeHzbMip(params.hzbMip0, params.activeMip0, mip0Pixel, reduced[quadrant]);
    }
    if (params.mipCount <= 1u) { return; }

    float value = max(max(reduced[0], reduced[1]), max(reduced[2], reduced[3]));
    storeHzbMip(params.hzbMip1, activeMipSize(params.activeMip0, 1u), group.xy * 16u + xy, value);
    if (params.mipCount <= 2u) { return; }

#if HZB_SPD_WAVE_OPS
    value = spdWaveMax4(value, 1u);
    if ((lane & 3u) == 0u) {
        storeHzbMip(params.hzbMip2, activeMipSize(params.activeMip0, 2u), group.xy * 8u + (xy >> 1u), value);
    }
    if (params.mipCount <= 3u) { return; }

    value = spdWaveMax4(value, 4u);
    if ((lane & 15u) == 0u) {
        storeHzbMip(params.hzbMip3, activeMipSize(params.activeMip0, 3u), group.xy * 4u + (xy >> 2u), value);
        spdIntermediate[lane >> 4u] = value;
    }
    if (params.mipCount <= 4u) { return; }

    GroupMemoryBarrierWithGroupSync();
    if (lane < 16u) {
        value = spdIntermediate[lane];
        value = spdWaveMax4(value, 1u);
        if ((lane & 3u) == 0u) {
            storeHzbMip(params.hzbMip4, activeMipSize(params.activeMip0, 4u), group.xy * 2u + (spdMortonPixel(lane) >> 1u), value);
        }
        if (params.mipCount > 5u) {
            value = spdWaveMax4(value, 4u);
            if (lane == 0u) {
                storeHzbMip(params.hzbMip5, params.tileCount, group.xy, value);
                if (params.mipCount > 6u) {
                    resolveUniform(params.spdScratch)[1u + group.y * params.tileCount.x + group.x]
                        .store(asuint(value), MemoryOrder.Release);
                }
            }
        }
    }
#else
    spdIntermediate[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    // Mip 2: 8x8
    {
        if (lane < 64u) {
            uint2 pixel = uint2(lane & 7u, lane >> 3u);
            uint base = pixel.y * 32u + pixel.x * 2u;
            value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
            storeHzbMip(params.hzbMip2, activeMipSize(params.activeMip0, 2u), group.xy * 8u + pixel, value);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 64u) {
            uint2 pixel = uint2(lane & 7u, lane >> 3u);
            spdIntermediate[pixel.y * 16u + pixel.x] = value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (params.mipCount <= 3u) { return; }
    // Mip 3: 4x4
    {
        if (lane < 16u) {
            uint2 pixel = uint2(lane & 3u, lane >> 2u);
            uint base = pixel.y * 32u + pixel.x * 2u;
            value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
            storeHzbMip(params.hzbMip3, activeMipSize(params.activeMip0, 3u), group.xy * 4u + pixel, value);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16u) {
            uint2 pixel = uint2(lane & 3u, lane >> 2u);
            spdIntermediate[pixel.y * 16u + pixel.x] = value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (params.mipCount <= 4u) { return; }
    // Mip 4: 2x2
    {
        if (lane < 4u) {
            uint2 pixel = uint2(lane & 1u, lane >> 1u);
            uint base = pixel.y * 32u + pixel.x * 2u;
            value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
            storeHzbMip(params.hzbMip4, activeMipSize(params.activeMip0, 4u), group.xy * 2u + pixel, value);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane < 4u) {
            uint2 pixel = uint2(lane & 1u, lane >> 1u);
            spdIntermediate[pixel.y * 16u + pixel.x] = value;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (params.mipCount <= 5u) { return; }
    // Mip 5: 1x1
    {
        if (lane == 0u) {
            value = max(max(spdIntermediate[0], spdIntermediate[1]),
                max(spdIntermediate[16], spdIntermediate[17]));
            storeHzbMip(params.hzbMip5, params.tileCount, group.xy, value);
            if (params.mipCount > 6u) {
                resolveUniform(params.spdScratch)[1u + group.y * params.tileCount.x + group.x]
                    .store(asuint(value), MemoryOrder.Release);
            }
        }
    }
#endif

    if (params.mipCount <= 6u || (params.flags & 2u) == 0u) { return; }

    // Phase 2: Last-arriving workgroup reduces mip 5 (<= 64x64) into mips 6..11.
    RWStructuredBuffer<Atomic<uint>> scratch = resolveUniform(params.spdScratch);
    if (lane == 0u) {
        spdCompletedGroups = scratch[0].add(1u, MemoryOrder.AcquireRelease);
    }
    DeviceMemoryBarrierWithGroupSync();
    if (spdCompletedGroups + 1u != params.tileCount.x * params.tileCount.y) { return; }

    [unroll]
    for (uint quadrant = 0u; quadrant < 4u; ++quadrant) {
        uint2 mip6Pixel = xy * 2u + uint2(quadrant & 1u, quadrant >> 1u);
        reduced[quadrant] = loadScratchMax2x2(scratch, params.tileCount, mip6Pixel);
        storeHzbMip(params.hzbMip6, activeMipSize(params.activeMip0, 6u), mip6Pixel, reduced[quadrant]);
    }

    if (params.mipCount > 7u) {
        value = max(max(reduced[0], reduced[1]), max(reduced[2], reduced[3]));
        storeHzbMip(params.hzbMip7, activeMipSize(params.activeMip0, 7u), xy, value);

        if (params.mipCount > 8u) {
#if HZB_SPD_WAVE_OPS
            value = spdWaveMax4(value, 1u);
            if ((lane & 3u) == 0u) {
                storeHzbMip(params.hzbMip8, activeMipSize(params.activeMip0, 8u), xy >> 1u, value);
            }
            if (params.mipCount > 9u) {
                value = spdWaveMax4(value, 4u);
                if ((lane & 15u) == 0u) {
                    storeHzbMip(params.hzbMip9, activeMipSize(params.activeMip0, 9u), xy >> 2u, value);
                    spdIntermediate[lane >> 4u] = value;
                }
                if (params.mipCount > 10u) {
                    GroupMemoryBarrierWithGroupSync();
                    if (lane < 16u) {
                        value = spdIntermediate[lane];
                        value = spdWaveMax4(value, 1u);
                        if ((lane & 3u) == 0u) {
                            storeHzbMip(params.hzbMip10, activeMipSize(params.activeMip0, 10u), spdMortonPixel(lane) >> 1u, value);
                        }
                        if (params.mipCount > 11u) {
                            value = spdWaveMax4(value, 4u);
                            if (lane == 0u) {
                                storeHzbMip(params.hzbMip11, activeMipSize(params.activeMip0, 11u), uint2(0, 0), value);
                            }
                        }
                    }
                }
            }
#else
            spdIntermediate[lane] = value;
            GroupMemoryBarrierWithGroupSync();
            // Mip 8: 8x8
            if (lane < 64u) {
                uint2 pixel = uint2(lane & 7u, lane >> 3u);
                uint base = pixel.y * 32u + pixel.x * 2u;
                value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                    max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
                storeHzbMip(params.hzbMip8, activeMipSize(params.activeMip0, 8u), pixel, value);
            }
            GroupMemoryBarrierWithGroupSync();
            if (lane < 64u) {
                uint2 pixel = uint2(lane & 7u, lane >> 3u);
                spdIntermediate[pixel.y * 16u + pixel.x] = value;
            }
            GroupMemoryBarrierWithGroupSync();
            if (params.mipCount > 9u) {
                if (lane < 16u) {
                    uint2 pixel = uint2(lane & 3u, lane >> 2u);
                    uint base = pixel.y * 32u + pixel.x * 2u;
                    value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                        max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
                    storeHzbMip(params.hzbMip9, activeMipSize(params.activeMip0, 9u), pixel, value);
                }
                GroupMemoryBarrierWithGroupSync();
                if (lane < 16u) {
                    uint2 pixel = uint2(lane & 3u, lane >> 2u);
                    spdIntermediate[pixel.y * 16u + pixel.x] = value;
                }
                GroupMemoryBarrierWithGroupSync();
                if (params.mipCount > 10u) {
                    if (lane < 4u) {
                        uint2 pixel = uint2(lane & 1u, lane >> 1u);
                        uint base = pixel.y * 32u + pixel.x * 2u;
                        value = max(max(spdIntermediate[base], spdIntermediate[base + 1u]),
                            max(spdIntermediate[base + 16u], spdIntermediate[base + 17u]));
                        storeHzbMip(params.hzbMip10, activeMipSize(params.activeMip0, 10u), pixel, value);
                    }
                    GroupMemoryBarrierWithGroupSync();
                    if (lane < 4u) {
                        uint2 pixel = uint2(lane & 1u, lane >> 1u);
                        spdIntermediate[pixel.y * 16u + pixel.x] = value;
                    }
                    GroupMemoryBarrierWithGroupSync();
                    if (params.mipCount > 11u && lane == 0u) {
                        value = max(max(spdIntermediate[0], spdIntermediate[1]),
                            max(spdIntermediate[16], spdIntermediate[17]));
                        storeHzbMip(params.hzbMip11, activeMipSize(params.activeMip0, 11u), uint2(0, 0), value);
                    }
                }
            }
#endif
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        scratch[0].store(0u, MemoryOrder.Release);
    }
}

struct LumenClosestHZBBufferReduceParams
{
    ResourceHandle<RWStructuredBuffer<Atomic<uint>>> scratch;
    ResourceHandle<RWTexture2D<float>> destination;
    uint2 sourceExtent;
    uint2 destinationExtent;
    uint sourceOffset;
    uint destinationOffset;
    uint writeScratch;
    uint pad0;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenClosestHZBBufferReduceMain(uint3 dispatch : SV_DispatchThreadID)
{
    LumenClosestHZBBufferReduceParams params = getParameters<LumenClosestHZBBufferReduceParams>();
    if (any(dispatch.xy >= params.destinationExtent)) {
        return;
    }

    uint2 s0 = min(dispatch.xy * 2u, params.sourceExtent - 1u);
    uint2 s1 = min(dispatch.xy * 2u + 1u, params.sourceExtent - 1u);
    RWStructuredBuffer<Atomic<uint>> scratch = resolveUniform(params.scratch);
    uint row0 = params.sourceOffset + s0.y * params.sourceExtent.x;
    uint row1 = params.sourceOffset + s1.y * params.sourceExtent.x;
    float d00 = asfloat(scratch[row0 + s0.x].load(MemoryOrder.Acquire));
    float d10 = asfloat(scratch[row0 + s1.x].load(MemoryOrder.Acquire));
    float d01 = asfloat(scratch[row1 + s0.x].load(MemoryOrder.Acquire));
    float d11 = asfloat(scratch[row1 + s1.x].load(MemoryOrder.Acquire));
    float m = max(max(d00, d10), max(d01, d11));
    resolveUniform(params.destination)[dispatch.xy] = roundUpClosestHZB(m);
    if (params.writeScratch != 0u) {
        scratch[params.destinationOffset + dispatch.y * params.destinationExtent.x + dispatch.x]
            .store(asuint(m), MemoryOrder.Release);
    }
}
