module LumenTranslucencyVolume;

import ShaderCore;
import Core;
import ParameterRoot;
import ScenePathMath;
import GlobalDistanceField;
import LumenGlobalRay;
#if defined(METALLIC_LUMEN_TRANSLUCENCY_HWRT) && METALLIC_LUMEN_TRANSLUCENCY_HWRT
import LumenHardwareRayTracing;
#endif
import LumenProbeMath;
import LumenRadianceCache;
import LumenRadianceCacheInterpolation;
import LumenSky;
import LumenTranslucencyVolumeEncoding;
using Metallic;
using Metallic.DistanceField;
using Metallic.Lumen;
using Metallic.ScenePath;

#include "../../../Source/Runtime/Render/RenderPass/BuiltinPass/LumenTranslucencyVolumeParameters.h"

// UE6 LumenTranslucencyVolumeLighting{,Shared}.ush/usf.
// B and the resulting view depth are in centimeters.
static const float3 kFp16QuantizationError = float3(1.0f / 1024.0f);

float computeDepthFromZSlice(float z)
{
    return (exp2(z / 4.0f) - 1.0f) / 0.01f;
}

float viewDepthCm(float deviceZ, ViewCameraConstants camera)
{
    float n = camera.clipOrtho.x, f = camera.clipOrtho.y;
    return 100.0f * (camera.upProjection.w > 0.5f ? f - deviceZ * (f - n) :
        n * f / (n + deviceZ * (f - n)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reduceVisibleDepth(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<LumenTranslucencyVolumeParameters>();
    if (any(id.xy >= p.grid.xy)) { return; }
    let depth = resolveUniform(p.depth);
    uint2 size;
    depth.GetDimensions(size.x, size.y);
    // Reduce the leaves of the same point-sampled furthest-HZB texel.
    uint pixelShift = uint(firstbithigh(p.grid.w));
    uint footprint = 1u << (max(int(pixelShift) - 1, 0) + 2);
    uint2 center = min(uint2((float2(id.xy) + 0.5f) * (1u << pixelShift)), size - 1u);
    uint2 low = (center / footprint) * footprint;
    uint2 high = min(low + footprint, size);
    float furthest = 1.0f;
    for (uint y = low.y; y < high.y; ++y) {
        for (uint x = low.x; x < high.x; ++x) {
            furthest = min(furthest, depth.Load(int3(x, y, 0)));
        }
    }
    resolveUniform(p.maxVisibleDepthOut)[id.xy] = viewDepthCm(furthest, p.camera);
}

bool isFroxelVisible(uint3 cell, LumenTranslucencyVolumeParameters p)
{
    return computeDepthFromZSlice(max(float(cell.z) - 1.0f, 0.0f)) <
        resolveUniform(p.maxVisibleDepth).Load(int3(cell.xy, 0));
}

float3 unjitteredFroxelWorldPosition(uint3 cell, LumenTranslucencyVolumeParameters p)
{
    float2 uv = (float2(cell.xy) + 0.5f) / float2(p.grid.xy);
    float depthM = computeDepthFromZSlice(float(cell.z) + 0.5f) * 0.01f;
    float2 ndc = (uv * 2.0f - 1.0f) * float2(1.0f, -1.0f);
    float3 forward = cameraForwardFrom(p.camera.eye, p.camera.center);
    float3 right = cameraRightFrom(forward, p.camera.upProjection.xyz);
    float3 up = cameraUpFrom(forward, right);
    float halfHeight = p.camera.upProjection.w > 0.5f ? p.camera.clipOrtho.z * 0.5f :
        depthM * tan(p.camera.viewport.w * 0.5f);
    return p.camera.eye.xyz + forward * depthM + (right * (ndc.x * p.camera.viewport.x) + up * ndc.y) * halfHeight;
}

float3 froxelWorldPosition(uint3 cell, LumenTranslucencyVolumeParameters p)
{
    float3 offset = p.frameJitter;
    float2 uv = (float2(cell.xy) + offset.xy) / float2(p.grid.xy);
    let depth = resolveUniform(p.depth);
    uint2 size;
    depth.GetDimensions(size.x, size.y);
    // The GI grid is unjittered. VisibilityBuffer's projection subtracts
    // its pixel jitter (published in the camera W lanes) from raster XY.
    float2 rasterPixel = uv * float2(size) - float2(p.camera.eye.w, p.camera.center.w);
    float rawDepth = depth.Load(int3(clamp(int2(floor(rasterPixel)), int2(0), int2(size) - 1), 0));
    float depthGrid = log2(viewDepthCm(rawDepth, p.camera) * 0.01f + 1.0f) * 4.0f - 0.5f;
    float difference = depthGrid - (float(cell.z) + offset.z);
    if (difference < 0.0f && -difference < 1.0f) { offset.z += difference; }
    float depthM = computeDepthFromZSlice(float(cell.z) + offset.z) * 0.01f;
    float2 ndc = (uv * 2.0f - 1.0f) * float2(1.0f, -1.0f);
    float3 forward = cameraForwardFrom(p.camera.eye, p.camera.center);
    float3 right = cameraRightFrom(forward, p.camera.upProjection.xyz);
    float3 up = cameraUpFrom(forward, right);
    float halfHeight = p.camera.upProjection.w > 0.5f ? p.camera.clipOrtho.z * 0.5f :
        depthM * tan(p.camera.viewport.w * 0.5f);
    return p.camera.eye.xyz + forward * depthM + (right * (ndc.x * p.camera.viewport.x) + up * ndc.y) * halfHeight;
}

// Store each octahedral tile (full 3x3 or 3-frame Latin-square subset) in adjacent Z slices of the same XY froxel.
static const uint kOctResolution = 3u;
static const uint kRayCount = kOctResolution * kOctResolution;

uint2 translucencyOctTexel(uint slot, uint raysPerFroxel, uint phase)
{
    if (raysPerFroxel < kRayCount) {
        return uint2((slot + phase) % kOctResolution, slot);
    }
    return uint2(slot % kOctResolution, slot / kOctResolution);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void traceVolume(uint3 id : SV_DispatchThreadID)
{
#if defined(METALLIC_LUMEN_TRANSLUCENCY_HWRT) && METALLIC_LUMEN_TRANSLUCENCY_HWRT
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    let hwP = getParameters<LumenTranslucencyVolumeHardwareMaterialParameters>();
#else
    let hwP = getParameters<LumenTranslucencyVolumeHardwareParameters>();
#endif
    let p = hwP.volume;
#else
    let p = getParameters<LumenTranslucencyVolumeParameters>();
#endif
    uint raysPerFroxel = max(p.traceAmortization.x, 1u);
    uint3 cell = uint3(id.xy, id.z / raysPerFroxel);
    if (any(id.xy >= p.grid.xy) || cell.z >= p.tracing.z) { return; }
    float3 radiance = 0.0f;
    if (cell.z < p.grid.z && isFroxelVisible(cell, p)) {
        uint slot = id.z % raysPerFroxel;
        uint2 texel = translucencyOctTexel(slot, raysPerFroxel, p.traceAmortization.y);
        uint oct = texel.y * kOctResolution + texel.x;
        float2 center = lumenProbeBlueNoiseVec2(resolveUniform(p.blueNoise), cell.xy, p.tracing.y);
        float3 dirUE = lumenEquiAreaSphericalMapping((float2(texel) + center) / float(kOctResolution));
        float3 direction = float3(dirUE.y, dirUE.z, -dirUE.x);
        float3 worldPosition = froxelWorldPosition(cell, p);
        float traceDistance = p.traceBounds.x;
        LumenRadianceCacheCoverage coverage = {};
        coverage.valid = false;
        if (p.wrcConfig.x != 0u) {
            LumenRadianceCacheInputs cacheInputs = {
                resolveUniform(p.cacheIndirection),
                resolveUniform(p.cacheClipmaps),
                resolveUniform(p.cacheRadiance),
                resolveUniform(p.cacheSampler)
            };
            coverage = getLumenRadianceCacheCoverageWithClipmapBias(cacheInputs, worldPosition, p.wrcConfig.y);
            if (coverage.valid) {
                traceDistance = min(traceDistance, coverage.minTraceDistance);
            }
        }
#if defined(METALLIC_LUMEN_TRANSLUCENCY_HWRT) && METALLIC_LUMEN_TRANSLUCENCY_HWRT
        bool opaqueHit = false;
        float traceHitDistance = traceDistance;
        if (traceDistance > 0.02f) {
            LumenHardwareRayInput rayInput;
            rayInput.origin = worldPosition;
            rayInput.tMin = 0.02f;
            rayInput.direction = direction;
            rayInput.tMax = traceDistance;
            rayInput.surfaceCacheBias = 0.0f;
            rayInput.minSurfaceCacheDistance = 0.02f;
            rayInput.instanceMask = kLumenHWRTMaskOpaqueAndMasked;
            rayInput.avoidSelfIntersections = true;
            rayInput.sampleSurfaceCache = true;
            rayInput.forceHitLighting = false;
            LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(hwP.hwScene);
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
            LumenHardwareMaterialScene hwMat = resolveLumenHardwareMaterialScene(hwP.hwMaterial);
            let hit = traceLumenHardwareRaySurfaceCache(hwScene, hwMat, rayInput);
#else
            let hit = traceLumenHardwareRaySurfaceCache(hwScene, rayInput);
#endif
            opaqueHit = hit.bHit;
            if (opaqueHit) {
                traceHitDistance = hit.hitDistance;
                radiance = hit.radiance;
            }
        }
        if (!opaqueHit) {
            if (coverage.valid) {
                LumenRadianceCacheInputs cacheInputs = {
                    resolveUniform(p.cacheIndirection),
                    resolveUniform(p.cacheClipmaps),
                    resolveUniform(p.cacheRadiance),
                    resolveUniform(p.cacheSampler)
                };
                radiance = sampleLumenRadianceCache(cacheInputs, coverage, worldPosition, direction);
            } else {
                radiance = sampleLumenSky(p.sky, direction, float(kOctResolution));
            }
        }
#else
        LumenGlobalTraceRay ray = {float4(worldPosition, 0.0f), float4(direction, traceDistance)};
        let hit = traceLumenGlobalRay(resolveLumenGlobalTraceScene(p.scene, p.tracing.x), ray);
        bool opaqueHit = hit.state.x == kGlobalDistanceFieldHit;
        float traceHitDistance = opaqueHit ? hit.metrics.x : traceDistance;
        if (opaqueHit) {
            radiance = hit.radiance.rgb;
        } else if (coverage.valid) {
            LumenRadianceCacheInputs cacheInputs = {
                resolveUniform(p.cacheIndirection),
                resolveUniform(p.cacheClipmaps),
                resolveUniform(p.cacheRadiance),
                resolveUniform(p.cacheSampler)
            };
            radiance = sampleLumenRadianceCache(cacheInputs, coverage, worldPosition, direction);
        } else {
            radiance = sampleLumenSky(p.sky, direction, float(kOctResolution));
        }
#endif
        // TV-3: UE6 GetSkylightLeaking attenuated by hit distance.
        if (p.lightingTemporal.x > 0.0f && (opaqueHit || coverage.valid)) {
            float leakFactor = saturate(traceHitDistance * p.lightingTemporal.y);
            radiance += sampleLumenSky(p.sky, direction, float(kOctResolution)) * (p.lightingTemporal.x * leakFactor);
        }
        float maxLighting = max(radiance.r, max(radiance.g, radiance.b));
        if (maxLighting > p.maxRayIntensity) { radiance *= p.maxRayIntensity / maxLighting; }
        int3 noiseCoord = int3(id.xy, int((cell.z * kRayCount + oct) * 8u + p.tracing.y));
        radiance = lumenQuantizeForFloatRenderTarget(radiance, noiseCoord, kFp16QuantizationError);
    }
    resolveUniform(p.traceOut)[id] = float4(radiance, 0.0f);
}

void filterAxis(uint3 id, int3 direction, bool readFirst)
{
    let p = getParameters<LumenTranslucencyVolumeParameters>();
    uint raysPerFroxel = max(p.traceAmortization.x, 1u);
    int3 cell = int3(id.xy, int(id.z / raysPerFroxel));
    if (any(id.xy >= p.grid.xy) || uint(cell.z) >= p.tracing.z) { return; }
    float3 filteredRadiance = 0.0f;
    float totalWeight = 0.0f;
    int slot = int(id.z % raysPerFroxel);
    for (int offset = -3; offset <= 3; ++offset) {
        int3 neighbor = cell + direction * offset;
        if (all(neighbor >= 0) && all(neighbor < int3(p.grid.xyz))) {
            int4 coord = int4(neighbor.xy, neighbor.z * int(raysPerFroxel) + slot, 0);
            float3 radiance = readFirst ? resolveUniform(p.trace).Load(coord).rgb : resolveUniform(p.filtered).Load(coord).rgb;
            const float invSigmaSqrt2Pi = 1.0f / (5.0f * sqrt(2.0f * kLumenProbePi));
            float weight = invSigmaSqrt2Pi * exp(-float(offset) * float(offset) * (1.0f / 50.0f));
            filteredRadiance += radiance * weight;
            totalWeight += weight;
        }
    }
    float3 result = filteredRadiance / max(totalWeight, 0.00001f);
    uint filterPassIndex = uint(direction.y) + 2u * uint(direction.z);
    int3 noiseCoord = int3(id.xy, int((id.z * 3u + filterPassIndex) * 8u + p.tracing.y));
    result = lumenQuantizeForFloatRenderTarget(result, noiseCoord, kFp16QuantizationError);
    float4 value = float4(result, 0.0f);
    if (readFirst) { resolveUniform(p.filteredOut)[id] = value; }
    else { resolveUniform(p.traceOut)[id] = value; }
}

[shader("compute")] [numthreads(4, 4, 4)]
void filterX(uint3 id : SV_DispatchThreadID) { filterAxis(id, int3(1, 0, 0), true); }
[shader("compute")] [numthreads(4, 4, 4)]
void filterY(uint3 id : SV_DispatchThreadID) { filterAxis(id, int3(0, 1, 0), false); }
[shader("compute")] [numthreads(4, 4, 4)]
void filterZ(uint3 id : SV_DispatchThreadID) { filterAxis(id, int3(0, 0, 1), true); }

[shader("compute")]
[numthreads(4, 4, 4)]
void integrateVolume(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<LumenTranslucencyVolumeParameters>();
    if (any(id.xy >= p.grid.xy) || id.z >= p.tracing.z) { return; }
    float4 r = 0.0f, g = 0.0f, b = 0.0f;
    bool newLightingValid = false;
    if (id.z < p.grid.z && isFroxelVisible(id, p)) {
        uint raysPerFroxel = max(p.traceAmortization.x, 1u);
        uint phase = p.traceAmortization.y;
        for (uint slot = 0u; slot < raysPerFroxel; ++slot) {
            uint2 texel = translucencyOctTexel(slot, raysPerFroxel, phase);
            int4 coord = int4(id.xy, int(id.z * raysPerFroxel + slot), 0);
            float3 radiance = p.tracing.w != 0u ? resolveUniform(p.filtered).Load(coord).rgb :
                resolveUniform(p.trace).Load(coord).rgb;
            float2 uv = (float2(texel) + 0.5f) * (1.0f / float(kOctResolution));
            float4 basis = shBasisFunction3(lumenEquiAreaSphericalMapping(uv)).v0;
            r += basis * radiance.r;
            g += basis * radiance.g;
            b += basis * radiance.b;
        }
        float normalizeFactor = kLumenProbePi / float(raysPerFroxel);
        r *= normalizeFactor;
        g *= normalizeFactor;
        b *= normalizeFactor;
        newLightingValid = true;
    }

    float3 unfilteredAmbient;
    float3 unfilteredDirectional;
    encodeLumenTranslucencyVolumeSH(r, g, b, unfilteredAmbient, unfilteredDirectional);
    int3 noiseCoord = int3(id.xy, int(id.z * 8u + p.tracing.y));

    if (p.wrcConfig.z != 0u) {
        resolveUniform(p.ambientUnfilteredOut)[id] = float4(unfilteredAmbient, 0.0f);
        resolveUniform(p.directionalUnfilteredOut)[id] = float4(unfilteredDirectional, 0.0f);

        float4 histR = r;
        float4 histG = g;
        float4 histB = b;
        if (p.wrcConfig.w != 0u && id.z < p.grid.z) {
            float3 worldPosition = unjitteredFroxelWorldPosition(id, p);
            float3 prevTranslated = worldPosition - p.previousCamera.eye.xyz;
            float3 prevForward = cameraForwardFrom(p.previousCamera.eye, p.previousCamera.center);
            float3 prevRight = cameraRightFrom(prevForward, p.previousCamera.upProjection.xyz);
            float3 prevUp = cameraUpFrom(prevForward, prevRight);
            float prevViewZ = dot(prevTranslated, prevForward);
            if (prevViewZ > 0.0f) {
                float prevHalfHeight = p.previousCamera.upProjection.w > 0.5f
                    ? p.previousCamera.clipOrtho.z * 0.5f
                    : prevViewZ * tan(p.previousCamera.viewport.w * 0.5f);
                float2 prevNdc = float2(
                    dot(prevTranslated, prevRight) / max(prevHalfHeight * p.previousCamera.viewport.x, 1e-5f),
                    dot(prevTranslated, prevUp) / max(prevHalfHeight, 1e-5f));
                float2 prevUV = prevNdc * float2(0.5f, -0.5f) + 0.5f;
                float prevSlice = log2(prevViewZ + 1.0f) * 4.0f;
                float prevActiveSlices = max(p.lightingTemporal.w, 1.0f);
                float3 prevScreenUV = float3(prevUV, prevSlice / prevActiveSlices);
                float historyAlpha = newLightingValid ? p.lightingTemporal.z : 1.0f;
                if (any(prevScreenUV < 0.0f) || any(prevScreenUV >= 1.0f)) {
                    historyAlpha = 0.0f;
                }
                if (historyAlpha > 0.0f) {
                    float clampedSlice = clamp(prevSlice, 0.5f, max(prevActiveSlices - 0.5f, 0.5f));
                    float3 sampleUV = float3(prevUV, clampedSlice / float(p.tracing.z));
                    let sampler = resolveUniform(p.historySampler);
                    float3 prevAmbient = resolveUniform(p.ambientHistory).SampleLevel(sampler, sampleUV, 0.0f).rgb;
                    float3 prevDirectional = resolveUniform(p.directionalHistory).SampleLevel(sampler, sampleUV, 0.0f).rgb;
                    if (all(isfinite(prevAmbient)) && all(isfinite(prevDirectional))) {
                        LumenTranslucencyVolumeSH prevSH = decodeLumenTranslucencyVolumeSH(prevAmbient, prevDirectional);
                        histR = lerp(r, prevSH.red, historyAlpha);
                        histG = lerp(g, prevSH.green, historyAlpha);
                        histB = lerp(b, prevSH.blue, historyAlpha);
                    }
                }
            }
        }
        float3 outAmbient;
        float3 outDirectional;
        encodeLumenTranslucencyVolumeSH(histR, histG, histB, outAmbient, outDirectional);
        outAmbient = lumenQuantizeForFloatRenderTarget(outAmbient, noiseCoord, kFp16QuantizationError);
        resolveUniform(p.ambientOut)[id] = float4(outAmbient, 0.0f);
        resolveUniform(p.directionalOut)[id] = float4(outDirectional, 0.0f);
        resolveUniform(p.ambientHistoryOut)[id] = float4(outAmbient, 0.0f);
        resolveUniform(p.directionalHistoryOut)[id] = float4(outDirectional, 0.0f);
    } else {
        unfilteredAmbient = lumenQuantizeForFloatRenderTarget(unfilteredAmbient, noiseCoord, kFp16QuantizationError);
        resolveUniform(p.ambientOut)[id] = float4(unfilteredAmbient, 0.0f);
        resolveUniform(p.directionalOut)[id] = float4(unfilteredDirectional, 0.0f);
    }
}
