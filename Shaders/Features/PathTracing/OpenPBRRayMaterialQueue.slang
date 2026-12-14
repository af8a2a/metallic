#language slang 2026
module OpenPBRRayMaterialQueue;

import Core;
import Lighting;
import Material;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import StreamRayGeometry;
import SceneRayTraversal;
import OpenPBRSurface;
import OpenPBRShadowTransmittance;
import SceneFiberPath;
import OpenPBRPathTracing;
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif

#include "../../Interop/MeshletStreamBLAS.h"

using Metallic;
using Metallic.Lighting;
using Metallic.Material;
using Metallic.ScenePath;
using Metallic.SceneSurface;
using Metallic.StreamGeometry;
using Metallic.ScenePathTracing;
using Metallic.SceneOpenPBR;
using Metallic.OpenPBRPathTracing;

static const uint kRayMaterialFlagActive = 1u << 0u;
static const uint kRayMaterialFlagPrevDelta = 1u << 1u;
static const uint kRayMaterialFlagCaptureSpecHit = 1u << 2u;
static const uint kRayMaterialFlagPrimarySurface = 1u << 3u;
static const uint kRayMaterialStackCountShift = 4u;
static const uint kRayMaterialStackCountMask = 0xfu;

struct RayMaterialDispatchParams
{
    uint hitCount;
    uint programCount;
    uint capacity;
    uint materialCount;
    uint generationLo;
    uint generationHi;
};

struct RayMaterialPathState
{
    float3 radiance;
    uint seed;
    float3 throughput;
    float previousBsdfPdf;
    float3 primaryEndpoint;
    float specularHitDistance;
    float3 primaryOrigin;
    uint flags;
    RayCone rayCone;
    uint alphaLayers;
};

struct RayMaterialRayRecord
{
    Ray ray;
    uint flags;
    uint alphaLayers;
};

RWByteAddressBuffer rayMaterialRWBuffer(uint fieldOffset)
{
    let handle = getResourceParameterField<SceneRayMaterialResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(fieldOffset);
    return resolveBuffer<RWByteAddressBuffer>(handle);
}

ByteAddressBuffer rayMaterialROBuffer(uint fieldOffset)
{
    let handle = getResourceParameterField<SceneRayMaterialResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(fieldOffset);
    return resolveBuffer<ByteAddressBuffer>(handle);
}

uint packRayMaterialFlags(bool active, uint interiorStackCount,
    bool previousScatterDelta, bool captureSpecularHitDistance, bool primarySurface)
{
    return (active ? kRayMaterialFlagActive : 0u) |
        (previousScatterDelta ? kRayMaterialFlagPrevDelta : 0u) |
        (captureSpecularHitDistance ? kRayMaterialFlagCaptureSpecHit : 0u) |
        (primarySurface ? kRayMaterialFlagPrimarySurface : 0u) |
        ((interiorStackCount & kRayMaterialStackCountMask) << kRayMaterialStackCountShift);
}

bool rayMaterialActive(uint flags) { return (flags & kRayMaterialFlagActive) != 0u; }
bool rayMaterialPrevDelta(uint flags) { return (flags & kRayMaterialFlagPrevDelta) != 0u; }
bool rayMaterialCaptureSpecHit(uint flags) { return (flags & kRayMaterialFlagCaptureSpecHit) != 0u; }
bool rayMaterialPrimarySurface(uint flags) { return (flags & kRayMaterialFlagPrimarySurface) != 0u; }
uint rayMaterialStackCount(uint flags) { return (flags >> kRayMaterialStackCountShift) & kRayMaterialStackCountMask; }

uint rayMaterialBounce(ScenePathTracePush push) { return push.deferredSettings & 0xffu; }
uint rayMaterialSampleIndex(ScenePathTracePush push) { return (push.deferredSettings >> 8u) & 0xffu; }

RayMaterialDispatchParams loadRayMaterialParams()
{
    ByteAddressBuffer buffer = rayMaterialROBuffer(kSceneRayMaterialParamsOffset);
    uint4 a = buffer.Load4(0u);
    uint4 b = buffer.Load4(16u);
    RayMaterialDispatchParams params;
    params.hitCount = a.x;
    params.programCount = a.y;
    params.capacity = a.z;
    params.materialCount = a.w;
    params.generationLo = b.x;
    params.generationHi = b.y;
    return params;
}

RayMaterialPathState loadRayMaterialPathState(uint pathIndex)
{
    ByteAddressBuffer buffer = rayMaterialROBuffer(kSceneRayMaterialPathStatesOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialPathStateStride;
    uint4 s0 = buffer.Load4(offset);
    uint4 s1 = buffer.Load4(offset + 16u);
    uint4 s2 = buffer.Load4(offset + 32u);
    uint4 s3 = buffer.Load4(offset + 48u);
    uint4 s4 = buffer.Load4(offset + 64u);
    RayMaterialPathState state;
    state.radiance = asfloat(s0.xyz);
    state.seed = s0.w;
    state.throughput = asfloat(s1.xyz);
    state.previousBsdfPdf = asfloat(s1.w);
    state.primaryEndpoint = asfloat(s2.xyz);
    state.specularHitDistance = asfloat(s2.w);
    state.primaryOrigin = asfloat(s3.xyz);
    state.flags = s3.w;
    state.rayCone.width = asfloat(s4.x);
    state.rayCone.spreadAngle = asfloat(s4.y);
    state.alphaLayers = s4.z;
    return state;
}

void storeRayMaterialPathState(uint pathIndex, RayMaterialPathState state)
{
    RWByteAddressBuffer buffer = rayMaterialRWBuffer(kSceneRayMaterialPathStatesOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialPathStateStride;
    buffer.Store4(offset, uint4(asuint(state.radiance.x), asuint(state.radiance.y), asuint(state.radiance.z), state.seed));
    buffer.Store4(offset + 16u, uint4(asuint(state.throughput.x), asuint(state.throughput.y), asuint(state.throughput.z), asuint(state.previousBsdfPdf)));
    buffer.Store4(offset + 32u, uint4(asuint(state.primaryEndpoint.x), asuint(state.primaryEndpoint.y), asuint(state.primaryEndpoint.z), asuint(state.specularHitDistance)));
    buffer.Store4(offset + 48u, uint4(asuint(state.primaryOrigin.x), asuint(state.primaryOrigin.y), asuint(state.primaryOrigin.z), state.flags));
    buffer.Store4(offset + 64u, uint4(asuint(state.rayCone.width), asuint(state.rayCone.spreadAngle), state.alphaLayers, 0u));
}

RayMaterialRayRecord loadRayMaterialRay(uint pathIndex)
{
    ByteAddressBuffer buffer = rayMaterialROBuffer(kSceneRayMaterialRaysOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialRayStride;
    uint4 a = buffer.Load4(offset);
    uint4 b = buffer.Load4(offset + 16u);
    RayMaterialRayRecord record;
    record.ray.origin = asfloat(a.xyz);
    record.flags = a.w;
    record.ray.direction = asfloat(b.xyz);
    record.alphaLayers = b.w;
    return record;
}

void storeRayMaterialRay(uint pathIndex, Ray ray, uint flags, uint alphaLayers)
{
    RWByteAddressBuffer buffer = rayMaterialRWBuffer(kSceneRayMaterialRaysOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialRayStride;
    buffer.Store4(offset, uint4(asuint(ray.origin.x), asuint(ray.origin.y), asuint(ray.origin.z), flags));
    buffer.Store4(offset + 16u, uint4(asuint(ray.direction.x), asuint(ray.direction.y), asuint(ray.direction.z), alphaLayers));
}

OpenPBRInteriorStack loadRayMaterialInteriorStack(uint pathIndex, uint count)
{
    OpenPBRInteriorStack stack = makeOpenPBRInteriorStack();
    if (count == 0u) { return stack; }
    ByteAddressBuffer buffer = rayMaterialROBuffer(kSceneRayMaterialInteriorStacksOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialInteriorStackStride;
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

void storeRayMaterialInteriorStack(uint pathIndex, OpenPBRInteriorStack stack)
{
    if (stack.count == 0u) { return; }
    RWByteAddressBuffer buffer = rayMaterialRWBuffer(kSceneRayMaterialInteriorStacksOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialInteriorStackStride;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        buffer.Store4(offset + i * 16u, uint4(
            stack.entries[2u * i + 0u].materialIndex, asuint(stack.entries[2u * i + 0u].ior),
            stack.entries[2u * i + 1u].materialIndex, asuint(stack.entries[2u * i + 1u].ior)));
    }
}

void storeRayMaterialHitKey(uint pathIndex, uint materialIndex, uint generationLo, uint generationHi)
{
    RWByteAddressBuffer buffer = rayMaterialRWBuffer(kSceneRayMaterialHitsOffset);
    buffer.Store4(pathIndex * kOpenPBRRayMaterialHitStride,
        uint4(materialIndex, pathIndex, generationLo, generationHi));
}

void storeRayMaterialRawHit(uint pathIndex, StreamRawHit rawHit, uint materialIndex)
{
    RWByteAddressBuffer buffer = rayMaterialRWBuffer(kSceneRayMaterialRawHitsOffset);
    uint offset = pathIndex * kOpenPBRRayMaterialRawHitStride;
    buffer.Store4(offset, uint4(rawHit.instanceId, rawHit.clusterId, rawHit.primitiveId, materialIndex));
    buffer.Store4(offset + 16u, uint4(asuint(rawHit.barycentrics.x), asuint(rawHit.barycentrics.y), asuint(rawHit.t), 0u));
}

void writeRayMaterialOutput(uint2 pixel, float3 color, ScenePathTracePush push)
{
    if (push.outputLinear == 0u) {
        color = Metallic.WorkingColor::toLinearRec709(color);
        color *= lightingExposure(sceneLights());
        color = color / (color + float3(1.0, 1.0, 1.0));
        color = pow(max(color, float3(0.0, 0.0, 0.0)), 1.0 / 2.2);
        color = saturate(color);
    }
    if (push.enableAccumulation != 0u) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }
    sceneOutput()[pixel] = float4(color, 1.0);
}

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(8, 8, 1)]
void openPbrRayMaterialPrimaryMain(uint3 id : SV_DispatchThreadID)
{
    ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
    uint2 pixel = id.xy;
    if (pixel.x >= basePush.width || pixel.y >= basePush.height) {
        return;
    }

    uint sampleIndex = rayMaterialSampleIndex(basePush);
    RayMaterialDispatchParams params = loadRayMaterialParams();
    if (sampleIndex == 0u && pixel.x == 0u && pixel.y == 0u) {
        RWByteAddressBuffer frameStatus = rayMaterialRWBuffer(kSceneRayMaterialFrameStatusOffset);
        frameStatus.Store4(0u, uint4(0u, 0u, 0u, 0u));
        frameStatus.Store4(16u, uint4(0u, 0u, params.capacity, 0xffffffffu));
        frameStatus.Store4(32u, uint4(params.generationLo, params.generationHi, 1u, 0u));
    }

    uint pathIndex = pixel.y * basePush.width + pixel.x;
    if (sampleIndex > 0u) {
        uint4 frameErr = rayMaterialROBuffer(kSceneRayMaterialFrameStatusOffset).Load4(0u);
        if ((frameErr.y | frameErr.z | frameErr.w) != 0u) {
            Ray zeroRay = (Ray)0;
            storeRayMaterialRay(pathIndex, zeroRay, 0u, 0u);
            return;
        }
    }

    ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
    uint samples = clamp(push.samples, 1u, 16u);
    uint maxDepth = clamp(push.maxDepth, 1u, 32u);
    ViewConstants view = sceneView();

    float3 colorAccum = float3(0.0, 0.0, 0.0);
    uint seed = 0u;
    if (sampleIndex == 0u) {
        seed = hash(pixel.x + pixel.y * push.width + (push.sampleFrame + 1u) * 0x9e3779b9u);
    } else {
        uint4 prevAccum = rayMaterialROBuffer(kSceneRayMaterialSampleAccumOffset).Load4(
            pathIndex * kOpenPBRRayMaterialSampleAccumStride);
        colorAccum = asfloat(prevAccum.xyz);
        RayMaterialPathState prevState = loadRayMaterialPathState(pathIndex);
        float3 prevSample = rayMaterialPrimarySurface(prevState.flags)
            ? applyPrimaryAerialPerspective(prevState.radiance, prevState.primaryEndpoint, prevState.primaryOrigin)
            : prevState.radiance;
        colorAccum += prevSample;
        seed = prevState.seed;
    }
    rayMaterialRWBuffer(kSceneRayMaterialSampleAccumOffset).Store4(
        pathIndex * kOpenPBRRayMaterialSampleAccumStride,
        uint4(asuint(colorAccum.x), asuint(colorAccum.y), asuint(colorAccum.z), seed));

    float2 jitter = view.frame.z != 0u
        ? float2(0.5, 0.5) + view.jitter.xy
        : (samples == 1u ? float2(0.5, 0.5) : float2(rand(seed), rand(seed)));
    float2 samplePixel = float2(pixel) + jitter;
    Ray ray;
    ray.origin = rayOriginFromPixel(samplePixel, view);
    ray.direction = rayDirectionFromPixel(samplePixel, view);
    RayCone rayCone = primaryRayConeFromPixel(samplePixel, view);

    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 throughput = float3(1.0, 1.0, 1.0);
    float previousBsdfPdf = 0.0;
    bool previousScatterDelta = true;
    OpenPBRInteriorStack interiorStack = makeOpenPBRInteriorStack();
    float specularHitDistance = 0.0;
    bool captureSpecularHitDistance = false;
    uint alphaLayers = 0u;
    float3 primaryEndpoint = float3(0.0, 0.0, 0.0);
    float3 primaryOrigin = ray.origin;
    bool primarySurface = false;
    bool active = false;
    uint depth = 0u;

    [loop]
    while (depth == 0u) {
        HitInfo hit;
        bool found = (alphaLayers == 0u)
            ? traceClosest(ray, push, hit)
            : traceClosest(ray, 1.0e-5, view.current.clipOrtho.y, push, hit);
        let control = shadeOpenPBRPathVertex(found, hit, push,
            ray, rayCone, seed, depth, radiance, throughput,
            previousBsdfPdf, previousScatterDelta, interiorStack,
            specularHitDistance, captureSpecularHitDistance,
            alphaLayers, primaryEndpoint, primaryOrigin, primarySurface);
        if (control == OpenPBRPathControl.Return || control == OpenPBRPathControl.Stop) {
            active = false;
            break;
        }
        ++depth;
        if (depth == 1u) {
            active = (1u < maxDepth);
        }
    }

    RayMaterialPathState state;
    state.radiance = radiance;
    state.seed = seed;
    state.throughput = throughput;
    state.previousBsdfPdf = previousBsdfPdf;
    state.primaryEndpoint = primaryEndpoint;
    state.specularHitDistance = specularHitDistance;
    state.primaryOrigin = primaryOrigin;
    state.flags = packRayMaterialFlags(active, interiorStack.count,
        previousScatterDelta, captureSpecularHitDistance, primarySurface);
    state.rayCone = rayCone;
    state.alphaLayers = alphaLayers;
    storeRayMaterialPathState(pathIndex, state);
    storeRayMaterialRay(pathIndex, ray, state.flags, alphaLayers);
    if (active && interiorStack.count > 0u) {
        storeRayMaterialInteriorStack(pathIndex, interiorStack);
    }
}

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void openPbrRayMaterialTraceMain(uint3 id : SV_DispatchThreadID)
{
    uint pathIndex = id.x;
    RayMaterialDispatchParams params = loadRayMaterialParams();
    if (pathIndex >= params.hitCount) {
        return;
    }

    uint4 frameErr = rayMaterialROBuffer(kSceneRayMaterialFrameStatusOffset).Load4(0u);
    if ((frameErr.y | frameErr.z | frameErr.w) != 0u) {
        storeRayMaterialHitKey(pathIndex, 0xffffffffu, params.generationLo, params.generationHi);
        return;
    }

    RayMaterialRayRecord rayRec = loadRayMaterialRay(pathIndex);
    if (!rayMaterialActive(rayRec.flags)) {
        storeRayMaterialHitKey(pathIndex, 0xffffffffu, params.generationLo, params.generationHi);
        return;
    }

    ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
    uint2 pixel = uint2(pathIndex % basePush.width, pathIndex / basePush.width);
    ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
    uint bounce = rayMaterialBounce(basePush);

    RayMaterialPathState state = loadRayMaterialPathState(pathIndex);
    Ray ray = rayRec.ray;
    uint alphaLayers = state.alphaLayers;
    bool previousScatterDelta = rayMaterialPrevDelta(state.flags);
    bool captureSpecularHitDistance = rayMaterialCaptureSpecHit(state.flags);
    bool primarySurface = rayMaterialPrimarySurface(state.flags);
    uint stackCount = rayMaterialStackCount(state.flags);
    OpenPBRInteriorStack interiorStack = loadRayMaterialInteriorStack(pathIndex, stackCount);

    HitInfo hit;
    StreamRawHit rawHit = (StreamRawHit)0;
    bool queued = false;
    [loop]
    while (true) {
        bool found = traceClosestWithRawHit(ray, 1.0e-5, sceneView().current.clipOrtho.y, push, hit, rawHit);
        if (!found) {
            if (captureSpecularHitDistance) {
                state.specularHitDistance = 65504.0;
                captureSpecularHitDistance = false;
            }
            float3 missRadiance = openPbrComputeMissRadiance(
                ray, bounce, state.previousBsdfPdf, previousScatterDelta, state.primaryOrigin, push);
            state.radiance += state.throughput * missRadiance;
            break;
        }
        if (captureSpecularHitDistance) {
            state.specularHitDistance = hit.t;
            captureSpecularHitDistance = false;
        }
        state.rayCone = propagateRayCone(state.rayCone, hit.t);
#if !METALLIC_PT_OPAQUE_ONLY
        if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
            float3 volumeTransmittance = openPbrVolumeTransmittance(interiorStack, hit.t);
            state.throughput *= volumeTransmittance;
        }
#endif
        if (luminanceMax(state.throughput) <= 0.000001) {
            break;
        }
#if !METALLIC_PT_OPAQUE_ONLY && !(defined(METALLIC_SCENE_NO_ALPHA_COVERAGE) && METALLIC_SCENE_NO_ALPHA_COVERAGE)
        SceneMaterialData transport = loadSceneMaterial(hit.materialIndex);
#if !defined(METALLIC_SCENE_HAS_FIBER) || METALLIC_SCENE_HAS_FIBER
        if (materialDomain(transport) != kMaterialDomainFiber)
#endif
        {
            if (transport.textureParams.w > 1.5 && push.debugView == kOpenPBRDebugViewFinal) {
                float alpha = evaluateSceneCoverage(hit.materialIndex,
                    sceneMaterialCoverageParameters(transport), hit.texcoord, push).opacity;
                if (rand(state.seed) >= alpha) {
                    if (++alphaLayers >= 16u) { break; }
                    ray.origin = offsetRay(hit.position, openPbrRayOffsetNormal(ray.direction, hit.geometryNormal));
                    continue;
                }
            }
        }
#endif
        queued = true;
        break;
    }

    state.alphaLayers = alphaLayers;
    // Shade re-activates paths that produce a next-bounce ray; leaving active=false
    // ensures unshaded paths never re-trace stale rays on subsequent bounces.
    state.flags = packRayMaterialFlags(false, stackCount,
        previousScatterDelta, captureSpecularHitDistance, primarySurface);
    storeRayMaterialPathState(pathIndex, state);
    storeRayMaterialRay(pathIndex, ray, state.flags, alphaLayers);

    if (queued) {
        storeRayMaterialHitKey(pathIndex, hit.materialIndex, params.generationLo, params.generationHi);
        storeRayMaterialRawHit(pathIndex, rawHit, hit.materialIndex);
    } else {
        storeRayMaterialHitKey(pathIndex, 0xffffffffu, params.generationLo, params.generationHi);
    }
}

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(64, 1, 1)]
void openPbrRayMaterialShadeMain(uint3 id : SV_DispatchThreadID)
{
    ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
    RayMaterialDispatchParams params = loadRayMaterialParams();
    uint bounce = rayMaterialBounce(basePush);

    ByteAddressBuffer statusBuf = rayMaterialROBuffer(kSceneRayMaterialStatusOffset);
    uint4 status = statusBuf.Load4(0u);
    if (id.x == 0u) {
        uint accepted = 0u;
        uint attempted = 0u;
        ByteAddressBuffer binsBuf = rayMaterialROBuffer(kSceneRayMaterialBinsOffset);
        for (uint p = 0u; p < params.programCount; ++p) {
            uint4 bin = binsBuf.Load4(p * 16u);
            accepted += bin.y;
            attempted += bin.z;
        }
        RWByteAddressBuffer frameStatusBuf = rayMaterialRWBuffer(kSceneRayMaterialFrameStatusOffset);
        uint4 prevA = frameStatusBuf.Load4(0u);
        uint4 prevB = frameStatusBuf.Load4(16u);
        prevA += status;
        prevB.x += accepted;
        prevB.y = max(prevB.y, attempted);
        prevB.z = params.capacity;
        if ((status.y | status.z | status.w) != 0u && prevB.w == 0xffffffffu) {
            prevB.w = bounce;
        }
        frameStatusBuf.Store4(0u, prevA);
        frameStatusBuf.Store4(16u, prevB);
    }

    // Refuse to shade any bounce with invalid, stale, or overflowed queue state.
    if ((status.y | status.z | status.w) != 0u || id.x >= params.capacity) {
        return;
    }

    uint pathIndex = rayMaterialROBuffer(kSceneRayMaterialIndicesOffset).Load(id.x * 4u);
    if (pathIndex == 0xffffffffu || pathIndex >= params.hitCount) {
        return;
    }

    uint2 pixel = uint2(pathIndex % basePush.width, pathIndex / basePush.width);
    ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
    uint maxDepth = clamp(push.maxDepth, 1u, 32u);

    RayMaterialRayRecord rayRec = loadRayMaterialRay(pathIndex);
    Ray ray = rayRec.ray;
    ByteAddressBuffer rawHitsBuf = rayMaterialROBuffer(kSceneRayMaterialRawHitsOffset);
    uint rawOffset = pathIndex * kOpenPBRRayMaterialRawHitStride;
    uint4 rawA = rawHitsBuf.Load4(rawOffset);
    uint4 rawB = rawHitsBuf.Load4(rawOffset + 16u);

    HitInfo hit;
    if (!streamRaySurface(rawA.x, rawA.y, rawA.z, asfloat(rawB.xy), ray, asfloat(rawB.z),
        push.bitangentFlip, hit, false, METALLIC_STREAM_CLAS_CLUSTER_STRIDE, true)) {
        return;
    }

    RayMaterialPathState state = loadRayMaterialPathState(pathIndex);
    bool previousScatterDelta = rayMaterialPrevDelta(state.flags);
    bool captureSpecularHitDistance = rayMaterialCaptureSpecHit(state.flags);
    bool primarySurface = rayMaterialPrimarySurface(state.flags);
    OpenPBRInteriorStack interiorStack = loadRayMaterialInteriorStack(pathIndex, rayMaterialStackCount(state.flags));

    OpenPBRPathControl control = OpenPBRPathControl.Stop;
#if !defined(METALLIC_SCENE_HAS_FIBER) || METALLIC_SCENE_HAS_FIBER
    SceneMaterialData transport = loadSceneMaterial(hit.materialIndex);
    if (materialDomain(transport) == kMaterialDomainFiber) {
        const float3 stableNormal = hit.normal;
        if (dot(hit.normal, ray.direction) > 0) { hit.normal = -hit.normal; }
        bool continued = shadeSceneFiber(sceneFiberParameters(transport), hit, stableNormal, push, bounce,
            ray, state.rayCone, state.seed, state.throughput, state.radiance, state.previousBsdfPdf, previousScatterDelta);
        control = continued ? OpenPBRPathControl.Next : OpenPBRPathControl.Stop;
    } else
#endif
    {
#if METALLIC_CUSTOM_MATERIALS
        uint family = sceneSurfaceMaterialFamily(hit.materialIndex);
        if (family != 0u) {
            var material = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, state.rayCone, ray.direction, state.seed, true, true);
            control = shadeSlabSurfacePathVertex(material, hit, push, ray, state.rayCone, state.seed, bounce,
                state.radiance, state.throughput, state.previousBsdfPdf, previousScatterDelta,
                interiorStack, captureSpecularHitDistance);
        } else
#endif
        {
            control = shadeOpenPBRSurfacePathVertex(hit, push,
                ray, state.rayCone, state.seed, bounce, state.radiance, state.throughput, state.previousBsdfPdf,
                previousScatterDelta, interiorStack, captureSpecularHitDistance);
        }
    }

    bool continueActive = (control == OpenPBRPathControl.Next) && ((bounce + 1u) < maxDepth);
    state.flags = packRayMaterialFlags(continueActive, interiorStack.count,
        previousScatterDelta, captureSpecularHitDistance, primarySurface);
    storeRayMaterialPathState(pathIndex, state);
    storeRayMaterialRay(pathIndex, ray, state.flags, state.alphaLayers);
    if (continueActive && interiorStack.count > 0u) {
        storeRayMaterialInteriorStack(pathIndex, interiorStack);
    }
}

#if METALLIC_TEXTURE_FEEDBACK_WAVE
[MaximallyReconverges]
#endif
[shader("compute")]
[numthreads(8, 8, 1)]
void openPbrRayMaterialResolveMain(uint3 id : SV_DispatchThreadID)
{
    ScenePathTracePush basePush = getConstants<ScenePathTracePush>();
    uint2 pixel = id.xy;
    if (pixel.x >= basePush.width || pixel.y >= basePush.height) {
        return;
    }

    uint4 frameErr = rayMaterialROBuffer(kSceneRayMaterialFrameStatusOffset).Load4(0u);
    if ((frameErr.y | frameErr.z | frameErr.w) != 0u) {
        // Never emit a partial frame when the queue reported overflow, stale generation, or invalid hits.
        sceneOutput()[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    ScenePathTracePush push = withTextureFeedbackSampling(basePush, pixel);
    uint samples = clamp(push.samples, 1u, 16u);
    uint pathIndex = pixel.y * push.width + pixel.x;
    uint4 prevAccum = rayMaterialROBuffer(kSceneRayMaterialSampleAccumOffset).Load4(
        pathIndex * kOpenPBRRayMaterialSampleAccumStride);
    float3 colorAccum = asfloat(prevAccum.xyz);
    RayMaterialPathState state = loadRayMaterialPathState(pathIndex);
    float3 lastSample = rayMaterialPrimarySurface(state.flags)
        ? applyPrimaryAerialPerspective(state.radiance, state.primaryEndpoint, state.primaryOrigin)
        : state.radiance;
    float3 color = (colorAccum + lastSample) / float(samples);
    writeRayMaterialOutput(pixel, color, push);
}
