#language slang 2026
module OpenPBRWavefrontState;

import Core;
import Lighting;
import Material;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import StreamRayGeometry;
import SceneRayTraversal;
import OpenPBRSurface;
import OpenPBRGuidesCore;
#if METALLIC_PT_WAVEFRONT_COMPLEX
import OpenPBRShadowTransmittance;
#endif

namespace Metallic.OpenPBRWavefront
{
#include "../Interop/MeshletStreamBLAS.h"

using Metallic;
using Metallic.Lighting;
using Metallic.Material;
using Metallic.ScenePath;
using Metallic.SceneSurface;
using Metallic.StreamGeometry;
using Metallic.ScenePathTracing;
using Metallic.SceneOpenPBR;
using Metallic.OpenPBRPathTracing;

public static const uint kWavefrontPrimaryRayIndex = 0xffffffffu;
public static const uint kWavefrontInvalidStackSlot = 0xffffffffu;

public static const uint kWavefrontDepthMask = 0x3fu;
public static const uint kWavefrontAlphaShift = 6u;
public static const uint kWavefrontAlphaMask = 0x1fu;
public static const uint kWavefrontStackCountShift = 11u;
public static const uint kWavefrontStackCountMask = 0xfu;
public static const uint kWavefrontFlagPrevDelta = 1u << 16u;
public static const uint kWavefrontFlagCaptureSpecHit = 1u << 17u;
public static const uint kWavefrontFlagPrimarySurface = 1u << 18u;

public uint packWavefrontPixel(uint2 pixel)
{
    return (pixel.x & 0xffffu) | ((pixel.y & 0xffffu) << 16u);
}

public uint2 unpackWavefrontPixel(uint packed)
{
    return uint2(packed & 0xffffu, packed >> 16u);
}

public uint packWavefrontFlags(uint depth, uint alphaLayers, uint interiorStackCount,
    bool previousScatterDelta, bool captureSpecularHitDistance, bool primarySurface)
{
    return (depth & kWavefrontDepthMask) |
        ((alphaLayers & kWavefrontAlphaMask) << kWavefrontAlphaShift) |
        ((interiorStackCount & kWavefrontStackCountMask) << kWavefrontStackCountShift) |
        (previousScatterDelta ? kWavefrontFlagPrevDelta : 0u) |
        (captureSpecularHitDistance ? kWavefrontFlagCaptureSpecHit : 0u) |
        (primarySurface ? kWavefrontFlagPrimarySurface : 0u);
}

public uint wavefrontDepth(uint flags) { return flags & kWavefrontDepthMask; }
public uint wavefrontAlphaLayers(uint flags) { return (flags >> kWavefrontAlphaShift) & kWavefrontAlphaMask; }
public uint wavefrontStackCount(uint flags) { return (flags >> kWavefrontStackCountShift) & kWavefrontStackCountMask; }
public bool wavefrontPrevDelta(uint flags) { return (flags & kWavefrontFlagPrevDelta) != 0u; }
public bool wavefrontCaptureSpecHit(uint flags) { return (flags & kWavefrontFlagCaptureSpecHit) != 0u; }
public bool wavefrontPrimarySurface(uint flags) { return (flags & kWavefrontFlagPrimarySurface) != 0u; }

public struct WavefrontRayRecord
{
    public uint2 pixel;
    public Ray ray;
    public uint flags;
};

public struct WavefrontPathState
{
    public float3 radiance;
    public uint seed;
    public float3 throughput;
    public float previousBsdfPdf;
    public float3 primaryEndpoint;
    public float specularHitDistance;
    public RayCone rayCone;
    public uint flags;
    public uint interiorStackSlot;
};

// Material classifier for FastOpaque vs Complex wavefront binning.
// Soundness guarantee: any material classified as FastOpaque has zero
// transmission, zero terrain layers, non-fiber domain, non-alpha-blend mode,
// standard OpenPBR family, no custom material value program, and no bound
// transmission texture (preserving identical STF RNG consumption).
public bool isOpenPbrFastOpaqueMaterial(SceneMaterialData transport, ScenePathTracePush push, uint materialIndex)
{
    return push.debugView == kOpenPBRDebugViewFinal &&
        materialDomain(transport) != kMaterialDomainFiber &&
        transport.textureParams.w <= 1.5 &&
        transport.terrainLayerBinding.x == 0u &&
        transport.glassParams.x <= 0.0 &&
        transport.attenuationColor.w <= 0.5 &&
        !hasMaterialTexture(transport.transmissionTexture, push) &&
        sceneSurfaceMaterialFamily(materialIndex) == 0u;
}

internal RWByteAddressBuffer wavefrontRWBuffer(uint fieldOffset)
{
    let handle = getResourceParameterField<SceneWavefrontResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(fieldOffset);
    return resolveBuffer<RWByteAddressBuffer>(handle);
}

internal ByteAddressBuffer wavefrontROBuffer(uint fieldOffset)
{
    let handle = getResourceParameterField<SceneWavefrontResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(fieldOffset);
    return resolveBuffer<ByteAddressBuffer>(handle);
}

internal bool reserveWavefrontQueueSlot(RWByteAddressBuffer buffer, bool active, out uint slot)
{
    slot = 0u;
    uint waveCount = WaveActiveCountBits(active);
    if (waveCount == 0u) { return false; }

    uint baseIndex = 0u;
    if (WaveIsFirstLane()) {
        buffer.InterlockedAdd(12u, waveCount, baseIndex);
        uint groups = (baseIndex + waveCount + (kOpenPBRWavefrontGroupSize - 1u)) / kOpenPBRWavefrontGroupSize;
        buffer.InterlockedMax(0u, groups);
    }
    baseIndex = WaveReadLaneFirst(baseIndex);
    if (!active) { return false; }

    slot = baseIndex + WavePrefixCountBits(active);
    return true;
}

public void appendWavefrontHitToQueue(uint queueFieldOffset, bool active, uint2 pixel, StreamRawHit rawHit, uint rayIndex)
{
    RWByteAddressBuffer buffer = wavefrontRWBuffer(queueFieldOffset);
    uint slot;
    if (!reserveWavefrontQueueSlot(buffer, active, slot)) { return; }

    uint offset = kOpenPBRWavefrontQueueHeaderBytes + slot * kOpenPBRWavefrontHitStride;
    buffer.Store4(offset, uint4(packWavefrontPixel(pixel), rawHit.instanceId, rawHit.clusterId, rawHit.primitiveId));
    buffer.Store4(offset + 16u, uint4(asuint(rawHit.barycentrics.x), asuint(rawHit.barycentrics.y), asuint(rawHit.t), rayIndex));
}

public void appendWavefrontRayOut(bool active, uint2 pixel, Ray ray, uint flags)
{
    RWByteAddressBuffer buffer = wavefrontRWBuffer(kSceneWavefrontRayQueueOutOffset);
    uint slot;
    if (!reserveWavefrontQueueSlot(buffer, active, slot)) { return; }

    uint offset = kOpenPBRWavefrontQueueHeaderBytes + slot * kOpenPBRWavefrontRayStride;
    buffer.Store4(offset, uint4(asuint(ray.origin.x), asuint(ray.origin.y), asuint(ray.origin.z), packWavefrontPixel(pixel)));
    buffer.Store4(offset + 16u, uint4(asuint(ray.direction.x), asuint(ray.direction.y), asuint(ray.direction.z), flags));
}

public uint loadWavefrontQueueCount(uint queueFieldOffset)
{
    return wavefrontROBuffer(queueFieldOffset).Load(12u);
}

public WavefrontRayRecord loadWavefrontRayIn(uint rayIndex)
{
    ByteAddressBuffer buffer = wavefrontROBuffer(kSceneWavefrontRayQueueInOffset);
    uint offset = kOpenPBRWavefrontQueueHeaderBytes + rayIndex * kOpenPBRWavefrontRayStride;
    uint4 a = buffer.Load4(offset);
    uint4 b = buffer.Load4(offset + 16u);
    WavefrontRayRecord record;
    record.ray.origin = asfloat(a.xyz);
    record.pixel = unpackWavefrontPixel(a.w);
    record.ray.direction = asfloat(b.xyz);
    record.flags = b.w;
    return record;
}

public bool loadWavefrontHitFromQueue(uint queueFieldOffset, uint hitIndex, ScenePathTracePush push,
    out uint2 pixel, out Ray ray, out uint rayIndex, out uint rayFlags, out HitInfo hit)
{
    ByteAddressBuffer buffer = wavefrontROBuffer(queueFieldOffset);
    uint offset = kOpenPBRWavefrontQueueHeaderBytes + hitIndex * kOpenPBRWavefrontHitStride;
    uint4 a = buffer.Load4(offset);
    uint4 b = buffer.Load4(offset + 16u);
    pixel = unpackWavefrontPixel(a.x);
    rayIndex = b.w;

    if (rayIndex == kWavefrontPrimaryRayIndex) {
        ViewConstants view = sceneView();
        float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
        float2 samplePixel = float2(pixel) + jitter;
        ray.origin = rayOriginFromPixel(samplePixel, view);
        ray.direction = rayDirectionFromPixel(samplePixel, view);
        rayFlags = packWavefrontFlags(0u, 0u, 0u, true, false, false);
    } else {
        WavefrontRayRecord rayRec = loadWavefrontRayIn(rayIndex);
        ray = rayRec.ray;
        rayFlags = rayRec.flags;
    }

#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
    if ((a.y & kGroomRayInstanceIdBit) != 0u) {
        return Metallic.ScenePathTracing.decodeGroomRayHit(a.w, ray, asfloat(b.z), hit);
    }
#endif
    return streamRaySurface(a.y, a.z, a.w, asfloat(b.xy), ray, asfloat(b.z),
        push.bitangentFlip, hit, false, METALLIC_STREAM_CLAS_CLUSTER_STRIDE, true);
}

public WavefrontPathState loadWavefrontPathState(uint2 pixel, uint width)
{
    ByteAddressBuffer buffer = wavefrontROBuffer(kSceneWavefrontPathStatesOffset);
    uint offset = (pixel.y * width + pixel.x) * kOpenPBRWavefrontPathStateStride;
    uint4 s0 = buffer.Load4(offset);
    uint4 s1 = buffer.Load4(offset + 16u);
    uint4 s2 = buffer.Load4(offset + 32u);
    uint4 s3 = buffer.Load4(offset + 48u);
    WavefrontPathState state;
    state.radiance = asfloat(s0.xyz);
    state.seed = s0.w;
    state.throughput = asfloat(s1.xyz);
    state.previousBsdfPdf = asfloat(s1.w);
    state.primaryEndpoint = asfloat(s2.xyz);
    state.specularHitDistance = asfloat(s2.w);
    state.rayCone.width = asfloat(s3.x);
    state.rayCone.spreadAngle = asfloat(s3.y);
    state.flags = s3.z;
    state.interiorStackSlot = s3.w;
    return state;
}

public void storeWavefrontPathState(uint2 pixel, uint width, WavefrontPathState state)
{
    RWByteAddressBuffer buffer = wavefrontRWBuffer(kSceneWavefrontPathStatesOffset);
    uint offset = (pixel.y * width + pixel.x) * kOpenPBRWavefrontPathStateStride;
    buffer.Store4(offset, uint4(asuint(state.radiance.x), asuint(state.radiance.y), asuint(state.radiance.z), state.seed));
    buffer.Store4(offset + 16u, uint4(asuint(state.throughput.x), asuint(state.throughput.y), asuint(state.throughput.z), asuint(state.previousBsdfPdf)));
    buffer.Store4(offset + 32u, uint4(asuint(state.primaryEndpoint.x), asuint(state.primaryEndpoint.y), asuint(state.primaryEndpoint.z), asuint(state.specularHitDistance)));
    buffer.Store4(offset + 48u, uint4(asuint(state.rayCone.width), asuint(state.rayCone.spreadAngle), state.flags, state.interiorStackSlot));
}

public void storeWavefrontSpecularHitDistance(uint2 pixel, uint width, float specularHitDistance)
{
    RWByteAddressBuffer buffer = wavefrontRWBuffer(kSceneWavefrontPathStatesOffset);
    uint offset = (pixel.y * width + pixel.x) * kOpenPBRWavefrontPathStateStride + 44u;
    buffer.Store(offset, asuint(specularHitDistance));
}

public WavefrontPathState beginWavefrontShadeState(bool primaryHit, uint2 pixel, uint rayFlags,
    float3 primaryEndpointDefault, bool primarySurfaceDefault, ScenePathTracePush push,
    out bool previousScatterDelta, out bool primarySurface, out bool captureSpecularHitDistance)
{
    WavefrontPathState state;
    if (primaryHit) {
        ViewConstants view = sceneView();
        state.rayCone = primaryRayConeFromPixel(float2(pixel) + float2(0.5, 0.5) + view.jitter.xy, view);
        state.radiance = float3(0.0);
        state.throughput = float3(1.0);
        state.seed = hash(pixel.x + pixel.y * push.width + (push.sampleFrame + 1u) * 0x9e3779b9u);
        state.previousBsdfPdf = 0.0;
        state.primaryEndpoint = primaryEndpointDefault;
        state.specularHitDistance = 0.0;
        state.flags = rayFlags;
        state.interiorStackSlot = kWavefrontInvalidStackSlot;
        previousScatterDelta = true;
        primarySurface = primarySurfaceDefault;
        captureSpecularHitDistance = false;
    } else {
        state = loadWavefrontPathState(pixel, push.width);
        previousScatterDelta = wavefrontPrevDelta(rayFlags);
        primarySurface = wavefrontPrimarySurface(rayFlags);
        captureSpecularHitDistance = wavefrontCaptureSpecHit(rayFlags);
    }
    return state;
}

#if METALLIC_PT_WAVEFRONT_COMPLEX
public OpenPBRInteriorStack loadWavefrontInteriorStack(uint slot, uint count)
{
    OpenPBRInteriorStack stack = makeOpenPBRInteriorStack();
    if (count == 0u || slot == kWavefrontInvalidStackSlot) { return stack; }
    ByteAddressBuffer buffer = wavefrontROBuffer(kSceneWavefrontInteriorStacksOffset);
    uint capacity = buffer.Load(4u);
    if (slot >= capacity) { return stack; }
    uint offset = kOpenPBRWavefrontInteriorStackHeaderBytes + slot * kOpenPBRWavefrontInteriorStackStride;
    stack.count = min(count, kOpenPBRInteriorStackCapacity);
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint4 q = buffer.Load4(offset + i * 16u);
        stack.entries[2u * i + 0u].materialIndex = q.x;
        stack.entries[2u * i + 0u].ior = asfloat(q.y);
        stack.entries[2u * i + 1u].materialIndex = q.z;
        stack.entries[2u * i + 1u].ior = asfloat(q.w);
    }
    return stack;
}

public void storeWavefrontInteriorStack(inout uint slot, OpenPBRInteriorStack stack)
{
    if (stack.count == 0u) { return; }
    RWByteAddressBuffer buffer = wavefrontRWBuffer(kSceneWavefrontInteriorStacksOffset);
    uint capacity = buffer.Load(4u);
    if (slot == kWavefrontInvalidStackSlot) {
        uint allocated = 0u;
        buffer.InterlockedAdd(0u, 1u, allocated);
        if (allocated >= capacity) { return; }
        slot = allocated;
    }
    if (slot >= capacity) { return; }
    uint offset = kOpenPBRWavefrontInteriorStackHeaderBytes + slot * kOpenPBRWavefrontInteriorStackStride;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        buffer.Store4(offset + i * 16u, uint4(
            stack.entries[2u * i + 0u].materialIndex, asuint(stack.entries[2u * i + 0u].ior),
            stack.entries[2u * i + 1u].materialIndex, asuint(stack.entries[2u * i + 1u].ior)));
    }
}
#endif

public float3 primaryOriginForPixel(uint2 pixel, ScenePathTracePush push)
{
    ViewConstants view = sceneView();
    float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
    return rayOriginFromPixel(float2(pixel) + jitter, view);
}

#if !SHARC_UPDATE
public void finishWavefrontPath(uint2 pixel, float3 radiance, float specularHitDistance,
    bool primarySurface, float3 primaryEndpoint, ScenePathTracePush push, bool applyAerial = true)
{
    float3 finalColor = (applyAerial && primarySurface && push.debugView == kOpenPBRDebugViewFinal)
        ? applyPrimaryAerialPerspective(radiance, primaryEndpoint, primaryOriginForPixel(pixel, push))
        : radiance;
    writeOpenPbrPathColor(pixel, finalColor, push);
    writeGuideSpecularHitDistance(pixel, specularHitDistance);
}
#endif

} // namespace Metallic.OpenPBRWavefront
