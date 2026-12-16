module LumenProbeImportance;

import ShaderCore;
import ScenePathMath;
import LumenProbeMath;

using Metallic;

namespace Metallic.Lumen
{
static const uint kScreenDataGroupSize = 8u;
static const uint kScreenDataElementCount = kScreenDataGroupSize * kScreenDataGroupSize;
#if defined(METALLIC_LUMEN_TRACE_RESOLUTION_16)
static const uint kImportanceTraceResolution = 16u;
#else
static const uint kImportanceTraceResolution = 8u;
#endif
static const uint kImportanceTraceCount = kImportanceTraceResolution * kImportanceTraceResolution;
static const uint kImportanceUniformLevel = 1u;
static const float kImportanceMinPDFToTrace = 0.1f;
static const float kSpatialFilterDisocclusionMaxFrames = 4.0f;
static const float kSpatialFilterDisocclusionFraction = 0.4f;

#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
// UE6 1x LDS in-place power-of-two reduction (64 slots instead of 128).
groupshared ThreeBandSHVector brdfSphericalHarmonics[kScreenDataElementCount];
#endif
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
groupshared float sharedDisocclusionPixels[kScreenDataElementCount];
#endif
groupshared uint numSphericalHarmonics;
groupshared uint2 raysToRefine[kImportanceTraceCount * 2u];
groupshared uint numRaysToSubdivide;

// UE 5.7.4 LumenScreenProbeTracingCommon.ush, PF_R16_UINT ray info.
uint packProbeRayInfo(uint2 texelCoord, uint level)
{
    return (texelCoord.x & 0x3fu) | ((texelCoord.y & 0x3fu) << 6u) | ((level & 0xfu) << 12u);
}

public void lumenUnpackProbeRayInfo(uint rayInfo, out uint2 texelCoord, out uint level)
{
    texelCoord.x = rayInfo & 0x3fu;
    texelCoord.y = (rayInfo >> 6u) & 0x3fu;
    level = (rayInfo >> 12u) & 0xfu;
}

public uint lumenProbeRayMipSize(uint level)
{
    return (kImportanceTraceResolution << kImportanceUniformLevel) >> level;
}

ThreeBandSHVector addProbeSH(ThreeBandSHVector a, ThreeBandSHVector b)
{
    a.v0 += b.v0;
    a.v1 += b.v1;
    a.v2 += b.v2;
    return a;
}

uint roundUpToPowerOfTwo(uint value)
{
    return value <= 1u ? 1u : (1u << (uint(firstbithigh(value - 1u)) + 1u));
}

// UE GetWorldPositionFromScreenUV. Metallic's position guide already stores linear view depth.
float3 probeWorldPositionAtUV(ViewCameraConstants camera, float2 jitter, float2 screenUV, float sceneDepth)
{
    float3 forward = ScenePath.cameraForwardFrom(camera.eye, camera.center);
    float3 right = ScenePath.cameraRightFrom(forward, camera.upProjection.xyz);
    float3 up = ScenePath.cameraUpFrom(forward, right);
    bool orthographic = camera.upProjection.w > 0.5f;
    float halfHeight = orthographic ? camera.clipOrtho.z * 0.5f : tan(camera.viewport.w * 0.5f);
    float2 halfExtent = float2(camera.viewport.x * halfHeight, halfHeight);
    float2 screen = (screenUV - 0.5f) * float2(2.0f, -2.0f);
    float2 unjitteredScreen = screen + jitter / camera.viewport.yz * float2(2.0f, -2.0f);
    float2 offset = unjitteredScreen * halfExtent * (orthographic ? 1.0f : sceneDepth);
    return camera.eye.xyz + forward * sceneDepth + right * offset.x + up * offset.y;
}

#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
float4 getFootprintBilinearCustomWeights(float2 fraction, float4 customWeights)
{
    float4 weights;
    weights.x = (1.0f - fraction.x) * (1.0f - fraction.y);
    weights.y = fraction.x * (1.0f - fraction.y);
    weights.z = (1.0f - fraction.x) * fraction.y;
    weights.w = fraction.x * fraction.y;
    return weights * customWeights;
}

bool isProbeFootprintPixelDisoccluded(ViewConstants view, uint2 extent, uint2 pixel, float3 pixelWorldPosition,
    float3 worldNormal, ResourceHandle<Texture2D<float4>> previousPositionHandle, uint hasPreviousPosition,
    ResourceHandle<Texture2D<float>> previousTemporalStateHandle,
    ResourceHandle<Texture2D<float4>> previousTemporalGeometryHandle, uint disocclusionHistoryValid)
{
    if (disocclusionHistoryValid == 0u) {
        return true;
    }
    float3 previousWorldPosition = pixelWorldPosition;
    if (hasPreviousPosition != 0u) {
        float4 prevSurface = resolveUniform(previousPositionHandle).Load(int3(pixel, 0));
        if (prevSurface.w <= 0.0f) {
            return true;
        }
        previousWorldPosition = prevSurface.xyz;
    }
    ViewCameraConstants previousCamera = view.previous;
    float3 previousForward = ScenePath.cameraForwardFrom(previousCamera.eye, previousCamera.center);
    float reprojectedSceneDepth = dot(previousWorldPosition - previousCamera.eye.xyz, previousForward);
    float2 historyScreenUV;
    if (reprojectedSceneDepth < previousCamera.clipOrtho.x || reprojectedSceneDepth > previousCamera.clipOrtho.y
        || !ScenePath.projectWorldToUv(previousWorldPosition, previousCamera.eye, previousCamera.center,
            previousCamera.upProjection, previousCamera.viewport, previousCamera.clipOrtho, historyScreenUV)) {
        return true;
    }
    historyScreenUV -= view.jitter.zw / float2(extent);
    if (any(historyScreenUV < 0.0f) || any(historyScreenUV > 1.0f)) {
        return true;
    }
    float2 historyCoord = clamp(historyScreenUV * float2(extent) - 0.5f, float2(0.0f), float2(extent - 1u));
    int2 p00 = int2(floor(historyCoord));
    int2 maxCoord = int2(extent) - 1;
    int2 p10 = min(p00 + int2(1, 0), maxCoord);
    int2 p01 = min(p00 + int2(0, 1), maxCoord);
    int2 p11 = min(p00 + int2(1, 1), maxCoord);
    float2 fraction = frac(historyCoord);

    Texture2D<float4> previousTemporalGeometry = resolveUniform(previousTemporalGeometryHandle);
    float4 geometry00 = previousTemporalGeometry.Load(int3(p00, 0));
    float4 geometry10 = previousTemporalGeometry.Load(int3(p10, 0));
    float4 geometry01 = previousTemporalGeometry.Load(int3(p01, 0));
    float4 geometry11 = previousTemporalGeometry.Load(int3(p11, 0));
    float4 historyDepths = float4(geometry00.w, geometry10.w, geometry01.w, geometry11.w);
    float4 depthDiff = abs(historyDepths - reprojectedSceneDepth);
    float3 viewDir = normalize(view.current.eye.xyz - pixelWorldPosition);
    float depthThreshold = 0.01f / clamp(saturate(dot(viewDir, worldNormal)), 0.1f, 1.0f);
    float4 depthWeights = select(historyDepths > 0.0f && depthDiff < reprojectedSceneDepth * depthThreshold, 1.0f, 0.0f);
    float4 normalWeights = select(float4(dot(geometry00.xyz, worldNormal), dot(geometry10.xyz, worldNormal),
        dot(geometry01.xyz, worldNormal), dot(geometry11.xyz, worldNormal)) < 0.7071067811865476f, 0.0f, 1.0f);
    float4 historyWeights = getFootprintBilinearCustomWeights(fraction, depthWeights) * normalWeights;
    float4 visibilityWeights = select(historyWeights > 0.01f, 1.0f, 0.0f);
    if (!any(visibilityWeights > 0.0f)) {
        return true;
    }
    float4 finalWeights = getFootprintBilinearCustomWeights(fraction, visibilityWeights);
    Texture2D<float> previousTemporalState = resolveUniform(previousTemporalStateHandle);
    float4 prevAges = float4(
        previousTemporalState.Load(int3(p00, 0)),
        previousTemporalState.Load(int3(p10, 0)),
        previousTemporalState.Load(int3(p01, 0)),
        previousTemporalState.Load(int3(p11, 0)));
    float numFramesAccumulated = dot(prevAges + 1.0f, finalWeights) / max(dot(finalWeights, 1.0f), 0.00001f);
    return numFramesAccumulated < kSpatialFilterDisocclusionMaxFrames;
}
#endif

// UE6 ScreenProbeGatherScreenDataCS, opaque hemispherical receivers with 1x LDS reduction and optional disocclusion.
// A full 8x8 workgroup calls this for one valid probe.
public void lumenEvaluateProbeBrdfPdf(Texture2D<float4> position, Texture2D<float4> normal,
    ViewConstants view, uint2 extent, uint2 probePixel, uint2 lane, uint downsampleFactor,
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
    ResourceHandle<Texture2D<float4>> previousPosition, ResourceHandle<Texture2D<float>> previousTemporalState,
    ResourceHandle<Texture2D<float4>> previousTemporalGeometry, uint hasPreviousPosition,
    uint disocclusionHistoryValid, out float outProbeDisocclusion,
#endif
    out ThreeBandSHVector brdfPdf)
{
    uint threadIndex = lane.y * kScreenDataGroupSize + lane.x;
    if (threadIndex == 0u) {
        numSphericalHarmonics = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    float2 invExtent = 1.0f / float2(extent);
    float2 screenUV = (float2(probePixel) + 0.5f) * invExtent;
    float2 threadOffset = ((float2(lane) + 0.5f) / float(kScreenDataGroupSize) * 2.0f - 1.0f) * float(downsampleFactor);
    bool centerSample = all(lane == kScreenDataGroupSize / 2u);
    if (centerSample) {
        threadOffset = 0.0f;
    }

    float2 pixelScreenUV = screenUV + threadOffset * invExtent;
    pixelScreenUV = clamp(pixelScreenUV, float2(0.0f), float2(extent - 1u) * invExtent);
    // Keep the known-valid center pixel when the viewport-edge UV rounds down on conversion.
    uint2 pixel = centerSample ? probePixel : uint2(pixelScreenUV * float2(extent));
    float4 pixelSurface = position.Load(int3(pixel, 0));
    float pixelSceneDepth = pixelSurface.w;
    // Metallic clears the receiver guide where there is no opaque surface.
    if (pixelSceneDepth > 0.0f) {
        float3 worldNormal = normalize(normal.Load(int3(pixel, 0)).xyz);
        float3 pixelPosition = probeWorldPositionAtUV(view.current, view.jitter.xy, pixelScreenUV, pixelSceneDepth);
        float4 pixelPlane = float4(worldNormal, dot(worldNormal, pixelPosition));
        float probeSceneDepth = position.Load(int3(probePixel, 0)).w;
        float3 probeWorldPosition = probeWorldPositionAtUV(view.current, view.jitter.xy, screenUV, probeSceneDepth);

        float planeDistance = abs(dot(float4(probeWorldPosition, -1.0f), pixelPlane));
        float relativeDepthDifference = planeDistance / probeSceneDepth;
        float depthWeight = exp2(-10000.0f * (relativeDepthDifference * relativeDepthDifference));
        if (depthWeight > 0.01f || centerSample) {
            uint index;
            InterlockedAdd(numSphericalHarmonics, 1u, index);
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
            brdfSphericalHarmonics[index] = calcDiffuseTransferSH3(worldNormal, 1.0f);
#endif
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
            bool disoccluded = isProbeFootprintPixelDisoccluded(view, extent, pixel, pixelSurface.xyz, worldNormal,
                previousPosition, hasPreviousPosition, previousTemporalState, previousTemporalGeometry,
                disocclusionHistoryValid);
            sharedDisocclusionPixels[index] = disoccluded ? 1.0f : 0.0f;
#endif
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint numElementsToAccumulate = roundUpToPowerOfTwo(numSphericalHarmonics);
    while (numElementsToAccumulate > 1u) {
        numElementsToAccumulate >>= 1u;
        if (threadIndex < numElementsToAccumulate && threadIndex + numElementsToAccumulate < numSphericalHarmonics) {
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
            brdfSphericalHarmonics[threadIndex] = addProbeSH(
                brdfSphericalHarmonics[threadIndex],
                brdfSphericalHarmonics[threadIndex + numElementsToAccumulate]);
#endif
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
            sharedDisocclusionPixels[threadIndex] += sharedDisocclusionPixels[threadIndex + numElementsToAccumulate];
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }

    brdfPdf = (ThreeBandSHVector)0;
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
    float normalizeWeight = numSphericalHarmonics > 0u ? (1.0f / float(numSphericalHarmonics)) : 0.0f;
    ThreeBandSHVector pdf = numSphericalHarmonics > 0u ? brdfSphericalHarmonics[0] : (ThreeBandSHVector)0;
    // Preserve UE's PF_R16F BRDF buffer precision with Metallic's structured buffer.
    brdfPdf.v0 = f16tof32(f32tof16(pdf.v0 * normalizeWeight));
    brdfPdf.v1 = f16tof32(f32tof16(pdf.v1 * normalizeWeight));
    brdfPdf.v2 = f16tof32(f32tof16(pdf.v2 * normalizeWeight));
#endif
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
    outProbeDisocclusion = (numSphericalHarmonics > 0u &&
        sharedDisocclusionPixels[0] >= float(numSphericalHarmonics) * kSpatialFilterDisocclusionFraction) ? 1.0f : 0.0f;
#endif
}

uint2 packRaySortInfo(uint2 texelCoord, uint level, float pdf)
{
    return uint2((texelCoord.x & 0xffu) | ((texelCoord.y & 0xffu) << 8u) | ((level & 0xffu) << 16u), asuint(pdf));
}

void unpackRaySortInfo(uint2 raySortInfo, out uint2 texelCoord, out uint level, out float pdf)
{
    texelCoord.x = raySortInfo.x & 0xffu;
    texelCoord.y = (raySortInfo.x >> 8u) & 0xffu;
    level = (raySortInfo.x >> 16u) & 0xffu;
    pdf = asfloat(raySortInfo.y);
}

// UE 5.7.4 ScreenProbeGenerateRaysCS, default parallel path with one subdivision level.
// Lighting PDF has already passed through the reference PF_R16F storage precision.
public uint lumenGenerateProbeRay(uint2 lane, ThreeBandSHVector brdfPdf, float lightingPdf)
{
    uint threadIndex = lane.y * kImportanceTraceResolution + lane.x;
    float2 probeUV = (float2(lane) + 0.5f) / float(kImportanceTraceResolution);
    float3 worldConeDirection = lumenEquiAreaSphericalMapping(probeUV);
    ThreeBandSHVector directionSH = shBasisFunction3(worldConeDirection);
    float pdf = dot(brdfPdf.v0, directionSH.v0);
    pdf += dot(brdfPdf.v1, directionSH.v1);
    pdf += brdfPdf.v2 * directionSH.v2;
    pdf = max(pdf, 0.0f);

    bool notCulledByBrdf = pdf >= kImportanceMinPDFToTrace;
    float lightingPdfScale = lightingPdf * float(kImportanceTraceCount);
    pdf *= lightingPdfScale;
    if (notCulledByBrdf) {
        pdf = max(pdf, kImportanceMinPDFToTrace);
    }
    raysToRefine[threadIndex] = packRaySortInfo(lane, kImportanceUniformLevel, pdf);
    if (threadIndex == 0u) {
        numRaysToSubdivide = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint sortedOffset = kImportanceTraceCount;
    uint2 rayTexelCoord;
    uint rayLevel;
    float sortKey;
    unpackRaySortInfo(raysToRefine[threadIndex], rayTexelCoord, rayLevel, sortKey);

    uint numSmaller = 0u;
    for (uint otherRayIndex = 0u; otherRayIndex < kImportanceTraceCount; ++otherRayIndex) {
        uint2 otherRayTexelCoord;
        uint otherRayLevel;
        float otherSortKey;
        unpackRaySortInfo(raysToRefine[otherRayIndex], otherRayTexelCoord, otherRayLevel, otherSortKey);
        if (otherSortKey < sortKey || (otherSortKey == sortKey && otherRayIndex > threadIndex)) {
            ++numSmaller;
        }
    }
    raysToRefine[sortedOffset + numSmaller] = raysToRefine[threadIndex];
    GroupMemoryBarrierWithGroupSync();

    uint mergeThreadIndex = threadIndex % 3u;
    uint mergeIndex = threadIndex / 3u;
    uint rayIndexToRefine = uint(max(int(kImportanceTraceCount) - int(mergeIndex) - 1, 0));
    uint rayIndexToMerge2 = mergeIndex * 3u + 2u;
    bool reassignRay = false;
    uint2 subdividedRay = 0u;
    if (rayIndexToMerge2 < rayIndexToRefine) {
        uint2 rayTexelCoord2;
        uint rayLevel2;
        float pdf2;
        unpackRaySortInfo(raysToRefine[sortedOffset + rayIndexToMerge2], rayTexelCoord2, rayLevel2, pdf2);
        if (pdf2 < kImportanceMinPDFToTrace) {
            uint2 originalRayTexelCoord;
            uint originalRayLevel;
            float originalPdf;
            unpackRaySortInfo(raysToRefine[sortedOffset + rayIndexToRefine], originalRayTexelCoord, originalRayLevel, originalPdf);
            subdividedRay = packRaySortInfo(originalRayTexelCoord * 2u + uint2((mergeThreadIndex + 1u) % 2u,
                (mergeThreadIndex + 1u) / 2u), originalRayLevel - 1u, 0.0f);
            reassignRay = true;
        }
    }
    // A low-PDF packet can straddle waves. Finish reading its original entries before overwriting them.
    GroupMemoryBarrierWithGroupSync();
    if (reassignRay) {
        raysToRefine[sortedOffset + threadIndex] = subdividedRay;
        if (mergeThreadIndex == 0u) {
            InterlockedAdd(numRaysToSubdivide, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex < numRaysToSubdivide) {
        uint rayIndexToSubdivide = kImportanceTraceCount - threadIndex - 1u;
        uint2 originalRayTexelCoord;
        uint originalRayLevel;
        float originalPdf;
        unpackRaySortInfo(raysToRefine[sortedOffset + rayIndexToSubdivide], originalRayTexelCoord, originalRayLevel, originalPdf);
        raysToRefine[sortedOffset + rayIndexToSubdivide] = packRaySortInfo(originalRayTexelCoord * 2u, originalRayLevel - 1u, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    float rayPdf;
    unpackRaySortInfo(raysToRefine[sortedOffset + threadIndex], rayTexelCoord, rayLevel, rayPdf);
    return packProbeRayInfo(rayTexelCoord, rayLevel);
}
} // namespace Metallic.Lumen
