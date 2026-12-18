module LumenReflection;

import ShaderCore;
import ParameterRoot;
import ScenePathMath;
import GlobalDistanceField;
import GlobalDistanceFieldPages;
import LumenGlobalRay;
#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
import LumenHardwareRayTracing;
import LumenSky;
#endif
import LumenHeightFog;
import LumenMeshSDFGrid;
import LumenMeshSDFTrace;
import LumenProbeMath;
import LumenReflectionSampling;
import LumenScreenTrace;
import MeshDistanceField;

using Metallic;
using Metallic.DistanceField;
using Metallic.Lumen;

struct LumenReflectionScreenBindings
{
    ResourceHandle<Texture2D<float>> closestHZB;
    ResourceHandle<Texture2D<float>> previousDepth;
    ResourceHandle<Texture2D<float4>> previousColor;
    ResourceHandle<StructuredBuffer<LumenScreenTraceView>> traceView;
};

struct LumenReflectionMeshSDFBindings
{
    ResourceHandle<StructuredBuffer<MeshDistanceFieldMip>> mips;
    ResourceHandle<StructuredBuffer<uint>> indirection;
    ResourceHandle<Texture3D<float>> atlas;
    SamplerHandle atlasSampler;
    ResourceHandle<StructuredBuffer<MeshDistanceFieldInstance>> instances;
    ResourceHandle<StructuredBuffer<uint2>> gridCells;
    ResourceHandle<StructuredBuffer<uint>> gridIndices;
    uint4 grid;
    float3 cameraPosition;
    float maxMeshSDFTraceDistance;
    float cardTraceEndDistance;
    uint bricksPerAxis;
};

struct LumenReflectionParams
{
    LumenGlobalTraceBindings scene;
    ResourceHandle<Texture2D<float4>> position, normal, specular, sceneColor;
    ResourceHandle<Texture2D<float2>> blueNoise;
    ResourceHandle<RWTexture2D<float4>> outputReflections, trace;
    float maxRayIntensity;
    ResourceHandle<Texture2D<float4>> reflections;
    ViewCameraConstants camera;
    uint width, height, clipmapCount, frameIndex;
    float maxTraceDistance, maxRoughness;
    ResourceHandle<RWTexture2D<float4>> outputRayData;
    ResourceHandle<RWTexture2D<float>> outputRayHitDistance;
    ResourceHandle<RWTexture2D<float4>> outputResolvedReflections;
    ResourceHandle<RWTexture2D<float>> outputResolvedHitDistance;
    ResourceHandle<Texture2D<float4>> rayData;
    ResourceHandle<Texture2D<float>> rayHitDistance;
    ResourceHandle<Texture2D<float4>> bilateralReflections;
    LumenReflectionScreenBindings screen;
    LumenReflectionMeshSDFBindings detail;
    ResourceHandle<RWTexture2D<float>> outputTraceDepth;
    ResourceHandle<Texture2D<float>> traceDepth;
    LumenHeightFogParams heightFog;
    ResourceHandle<RWTexture2D<float4>> outputDedicatedReflectionRays;
    ResourceHandle<Texture2D<float>> sceneDepth;
    uint hasSceneDepth, padding2;
    float2 currentJitter;
    uint fastFlags; // bit 0: useSceneDepthForPosition, bit 1: fastHardwarePath
    uint frameGen;
#if defined(METALLIC_LUMEN_REFLECTION_TILED_TRACING)
    ResourceHandle<StructuredBuffer<uint>> activeTiles, clearTiles, workCounts;
#if defined(METALLIC_LUMEN_REFLECTION_FAST_SCREEN_TRACE)
    ResourceHandle<RWStructuredBuffer<uint>> rayList;
#else
    ResourceHandle<StructuredBuffer<uint>> rayList;
#endif
    uint maxDispatchX;
    ResourceHandle<RWTexture2D<float4>> outputTemporalReflections;
    ResourceHandle<RWTexture2D<float2>> outputTemporalState;
    ResourceHandle<RWTexture2D<float4>> outputCurrentLighting;
    ResourceHandle<RWTexture2D<float>> outputCurrentDepth;
    ResourceHandle<RWTexture2D<float>> outputCurrentAge;
    ResourceHandle<RWTexture2D<float4>> outputBilateralReflections;
#if defined(METALLIC_LUMEN_REFLECTION_FAST_SCREEN_TRACE)
    ResourceHandle<RWStructuredBuffer<uint>> fastState;
#else
    ResourceHandle<StructuredBuffer<uint>> fastState;
#endif
#endif
};

#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
struct LumenReflectionHardwareParams
{
    LumenHardwareTraceBindings hwScene;
    LumenSkyParameters sky;
#if defined(METALLIC_LUMEN_REFLECTION_HWRT_MATERIAL)
    LumenHardwareMaterialBindings hwMaterial;
    float hitLightingRoughnessThreshold;
    uint materialPad0, materialPad1, materialPad2;
#endif
    LumenReflectionParams base;
};
#endif

static const float kGGXSamplingBias = 0.1f;
static const float kMinReflectionConeAngle = 0.00001f;
static const float kSurfaceBias = 0.05f; // UE SurfaceBias defaults to 5 cm.
static const float kHardwareSurfaceBias = 0.005f;
static const float kHardwareMinSurfaceCacheDistance = 0.02f;
static const float kHardwareScreenTracePullback = 0.10f;
static const uint kReflectionScreenHit = 5u;
static const uint kReflectionMeshSDFHit = 9u;
static const uint kReflectionHardwareHit = 10u;
static const uint kReflectionCacheSceneMismatch = 4u;
static const uint kReflectionHitLighting = 5u;
static const uint kReflectionFlagUseSceneDepth = 1u << 0u;
static const uint kReflectionFlagFastPath = 1u << 1u;
static const float4 kEmptyReflectionTrace = float4(-1.0f, float(kGlobalDistanceFieldEmpty), -1.0f, 0.0f);

float4 loadReflectionPositionWithProj(LumenReflectionParams params, ScreenTraceProjection proj, uint2 pixel)
{
    if ((params.fastFlags & kReflectionFlagUseSceneDepth) != 0u) {
        const float deviceZ = resolveUniform(params.sceneDepth).Load(int3(pixel, 0));
        if (deviceZ <= 0.0f) { return 0.0f; }
        return lumenReconstructWorldPosition(proj, pixel, deviceZ);
    }
    return resolveUniform(params.position).Load(int3(pixel, 0));
}

float4 loadReflectionPosition(LumenReflectionParams params, uint2 pixel)
{
    if ((params.fastFlags & kReflectionFlagUseSceneDepth) != 0u) {
        const float deviceZ = resolveUniform(params.sceneDepth).Load(int3(pixel, 0));
        if (deviceZ <= 0.0f) { return 0.0f; }
        const ScreenTraceProjection proj = makeScreenTraceProjection(params.camera, params.currentJitter);
        return lumenReconstructWorldPosition(proj, pixel, deviceZ);
    }
    return resolveUniform(params.position).Load(int3(pixel, 0));
}

#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
static const uint kReflectionDownsampleFactor = 2u;
uint2 reflectionRayReceiverPixel(LumenReflectionParams params, uint2 pixel)
{
    return min(pixel * 2u + lumenReflectionScreenTileJitter(pixel, params.frameIndex),
        uint2(params.width, params.height) - 1u);
}
#else
static const uint kReflectionDownsampleFactor = 1u;
uint2 reflectionRayReceiverPixel(LumenReflectionParams params, uint2 pixel) { return pixel; }
#endif

// UE 5.7.4 LumenReflections.usf, full-resolution, opaque non-Substrate,
// isotropic single-lobe ray generation. Distance quantization is in centimeters.
float4 generateReflectionRay(LumenReflectionParams params, uint2 pixel, float3 worldPosition, float3 normal,
    float roughness)
{
    float3 cameraVector = params.camera.upProjection.w > 0.5f
        ? ScenePath.cameraForwardFrom(params.camera.eye, params.camera.center)
        : normalize(worldPosition - params.camera.eye.xyz);

    float3 rayDirection;
    float coneAngle = 0.0f;
    if (roughness < 0.001f) {
        rayDirection = reflect(cameraVector, normal);
    } else {
        float2 e = lumenProbeBlueNoiseVec2(resolveUniform(params.blueNoise), pixel, params.frameIndex % 1024u);
        e.y *= 1.0f - kGGXSamplingBias;
        float3x3 tangentBasis = getReflectionTangentBasis(normal);
        float3 tangentV = mul(tangentBasis, -cameraVector);
        float2 alpha = (roughness * roughness).xx;
        float4 ggxSample = importanceSampleVisibleReflectionGGX(e, alpha, tangentV);
        float3 worldH = mul(ggxSample.xyz, tangentBasis);
        rayDirection = reflect(cameraVector, worldH);
        coneAngle = 1.0f / max(ggxSample.w, 0.0001f);
    }
    coneAngle = max(coneAngle, kMinReflectionConeAngle);

    // Reading the reference PF_FloatRGBA ray buffer rounds the direction and cone.
    return f16tof32(f32tof16(float4(rayDirection, coneAngle)));
}

float quantizeReflectionDistanceCm(float distanceCm)
{
    return f16tof32(f32tof16(distanceCm));
}

float reflectionTraceDistanceThroughR16(float distance)
{
    return quantizeReflectionDistanceCm(distance * 100.0f) * 0.01f;
}

float reflectionTraceDistanceCm(LumenReflectionParams params)
{
    return min(params.maxTraceDistance * 100.0f, 65504.0f);
}

float reflectionQuantizedMaxDistance(float maxTraceDistanceCm)
{
    return f16tof32(f32tof16(maxTraceDistanceCm) & 0x7fffu) * 0.01f;
}

#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES)
bool traceReflectionScreen(LumenReflectionParams params, uint2 pixel, float3 position, float3 normal,
    float3 direction, float maxTraceDistance, out float3 lighting, out float hitDistance)
{
    const LumenScreenTraceInputs screen = {resolveUniform(params.screen.closestHZB),
        resolveUniform(params.screen.previousDepth), resolveUniform(params.screen.previousColor),
        resolveUniform(params.screen.traceView)};
    return traceLumenReflectionScreenRay(screen, params.hasSceneDepth != 0u,
        resolveUniform(params.sceneDepth), resolveUniform(params.position),
        pixel, position, normal, direction, maxTraceDistance,
        params.frameIndex, lighting, hitDistance);
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_DETAIL_TRACING)
bool traceReflectionDetail(LumenReflectionParams params, LumenGlobalTraceScene scene, uint2 pixel, float4 position,
    float3 samplePosition, float3 rayDirection, float maxTraceDistance, float traceStart,
    out float3 lighting, out float opaqueHitDistance, out uint cardState)
{
    const LumenReflectionMeshSDFBindings detail = params.detail;
    const float maxMeshSDFTraceDistance = detail.maxMeshSDFTraceDistance;
    const float cardTraceEndDistance = detail.cardTraceEndDistance;
    const uint cellIndex = lumenMeshSDFGridCellIndex(pixel, position.w, detail.grid.xyz);
    const uint2 cell = resolveUniform(detail.gridCells)[cellIndex];
    const MeshDistanceFieldResources meshes = {resolveUniform(detail.mips), resolveUniform(detail.indirection),
        resolveUniform(detail.atlas), resolveUniform(detail.atlasSampler), detail.bricksPerAxis};
    const LumenMeshSDFTraceScene meshScene = {meshes, resolveUniform(detail.instances),
        resolveUniform(detail.gridIndices), scene.cache};
    const LumenMeshSDFTraceInput meshRay = {samplePosition, rayDirection,
        max(traceStart - kSurfaceBias, 0.0f), maxTraceDistance, maxMeshSDFTraceDistance,
        cell.x, cell.y, false};
    const LumenMeshSDFTraceResult meshHit = traceLumenMeshSDFs(meshScene, meshRay);
    opaqueHitDistance = meshHit.hitDistance;
    const float distanceFromViewpoint = length(detail.cameraPosition - position.xyz);
    float distanceFade = saturate(4.0f * distanceFromViewpoint / cardTraceEndDistance - 3.0f);
    distanceFade = max(distanceFade, saturate((opaqueHitDistance - maxMeshSDFTraceDistance * .7f) /
        (maxMeshSDFTraceDistance * .3f)));
    const float transparency = lerp(meshHit.transparency, 1.0f, distanceFade);
    lighting = meshHit.radiance;
    cardState = meshHit.cardCovered ? kCacheSampled : kCacheUncovered;
    return transparency < screenTraceNoise(float2(pixel) + 0.5f, 0.0f);
}
#endif

float3 traceReflectionVoxels(LumenReflectionParams params, LumenGlobalTraceScene scene, uint2 pixel, float3 position,
    float3 samplePosition, float4 rayData, float traceHitDistance, float maxTraceDistance, float maxTraceDistanceCm,
    out float4 debugTrace, out float rayHitDistance)
{
    float startDistance = 0.0f;
#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES) || defined(METALLIC_LUMEN_REFLECTION_DETAIL_TRACING)
    // UE TraceVoxels pulls back four half-voxel extents from the previous method's endpoint.
    const uint clipmapForSurfaceExpand = computeGlobalDistanceFieldClipmapIndex(scene.domains, scene.clipmapCount,
        position + traceHitDistance * rayData.xyz);
    const float pullbackForSurfaceExpand = scene.domains[clipmapForSurfaceExpand].minAndVoxelSize.w * 2.0f;
    startDistance = max(traceHitDistance - pullbackForSurfaceExpand, 0.0f);
#endif
    const float stepFactorNoise = lerp(0.95f, 1.0f / 0.95f, screenTraceNoise(float2(pixel),
        float(params.frameIndex % 8u)));
    const float stepFactor = lerp(stepFactorNoise, 1.0f, saturate(rayData.w / (kLumenProbePi / 256.0f)));
    const LumenGlobalTraceRay ray = {float4(samplePosition, startDistance), float4(rayData.xyz, maxTraceDistance)};
    const LumenGlobalTraceResult hit = traceLumenReflectionGlobalRay(scene, ray, stepFactor);
    const bool isHit = hit.state.x == kGlobalDistanceFieldHit;
    rayHitDistance = isHit ? -max(hit.metrics.x * 100.0f, 0.0f) : maxTraceDistanceCm;
    debugTrace = float4(hit.metrics.x, float(hit.state.x),
        hit.state.y == ~0u ? -1.0f : float(hit.state.y), float(hit.state.w));
    if (!scene.identityMatches || hit.state.w == kReflectionCacheSceneMismatch) {
        return hit.radiance.xyz;
    }
    return applyLumenHeightFog(hit.radiance.xyz, params.heightFog, position, rayData.xyz, hit.metrics.x, isHit);
}

float3 traceSoftwareReflection(LumenReflectionParams params, uint2 pixel, float4 position, float3 normal,
    float4 rayData, out float4 debugTrace, out float rayHitDistance)
{
    const float maxTraceDistanceCm = reflectionTraceDistanceCm(params);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(maxTraceDistanceCm);
    float traceHitDistance = 0.0f;
#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES)
    float3 screenLighting;
    if (traceReflectionScreen(params, pixel, position.xyz, normal, rayData.xyz, maxTraceDistance,
            screenLighting, traceHitDistance)) {
        screenLighting = applyLumenHeightFog(screenLighting, params.heightFog, position.xyz, rayData.xyz,
            traceHitDistance, true);
        debugTrace = float4(traceHitDistance, float(kReflectionScreenHit), -1.0f, 0.0f);
        rayHitDistance = -max(traceHitDistance * 100.0f, 0.0f);
        return screenLighting;
    }
    traceHitDistance = reflectionTraceDistanceThroughR16(traceHitDistance);
#endif

    const float3 samplePosition = position.xyz + kSurfaceBias * rayData.xyz;
    const LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.clipmapCount);
#if defined(METALLIC_LUMEN_REFLECTION_DETAIL_TRACING)
    // UE 5.7.4 ReflectionCompactTracesCS, then TraceMeshSDFs for the unresolved near rays.
    const LumenReflectionMeshSDFBindings detail = params.detail;
    if (scene.identityMatches && detail.grid.w != 0u && position.w < detail.cardTraceEndDistance &&
        traceHitDistance <= detail.maxMeshSDFTraceDistance) {
        float3 lighting;
        float opaqueHitDistance;
        uint cardState;
        if (traceReflectionDetail(params, scene, pixel, position, samplePosition, rayData.xyz, maxTraceDistance,
                traceHitDistance, lighting, opaqueHitDistance, cardState)) {
            lighting = applyLumenHeightFog(lighting, params.heightFog, position.xyz, rayData.xyz,
                opaqueHitDistance, true);
            debugTrace = float4(opaqueHitDistance, float(kReflectionMeshSDFHit), -1.0f, float(cardState));
            rayHitDistance = -max(opaqueHitDistance * 100.0f, 0.0f);
            return lighting;
        }
        traceHitDistance = reflectionTraceDistanceThroughR16(opaqueHitDistance);
    }
#endif
    return traceReflectionVoxels(params, scene, pixel, position.xyz, samplePosition, rayData, traceHitDistance,
        maxTraceDistance, maxTraceDistanceCm, debugTrace, rayHitDistance);
}

#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
// UE6 RF-5: inline RayQuery hardware reflection trace with Surface Cache evaluation,
// optional Tier B Alpha-Mask and Tier 2 Hit-Lighting Lite, sky miss fallback, and analytical height fog (UT-03).
float3 traceReflectionHardwareRay(LumenReflectionHardwareParams hwParams, float4 position, float3 normal,
    float roughness, float4 rayData, float traceHitDistance, float maxTraceDistance, float maxTraceDistanceCm,
    out float4 debugTrace, out float rayHitDistance)
{
    // Distance-adaptive normal bias (UE6 ApplyRayBias) prevents FP32/normal-map self-hits on distant geometry.
    const float normalBias = max(kHardwareSurfaceBias, min(max(position.w, 0.0f) * 0.0015f, 0.05f));
    float rayTMin = normalBias * 0.5f;
#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES)
    if (traceHitDistance > 0.0f) {
        rayTMin = max(rayTMin, min(max(traceHitDistance - kHardwareScreenTracePullback, 0.0f), maxTraceDistance * 0.99f));
    }
#endif
    LumenHardwareRayInput rayInput;
    rayInput.origin = position.xyz + normal * normalBias;
    rayInput.tMin = rayTMin;
    rayInput.direction = rayData.xyz;
    rayInput.tMax = max(maxTraceDistance, rayTMin + 0.001f);
    rayInput.surfaceCacheBias = 0.0f; // use scene.defaultSurfaceCacheBias (0.10 m)
    rayInput.minSurfaceCacheDistance = kHardwareMinSurfaceCacheDistance;
    rayInput.instanceMask = kLumenHWRTMaskOpaqueAndMasked;
    rayInput.avoidSelfIntersections = true;
    rayInput.sampleSurfaceCache = true;
#if defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING
    rayInput.forceHitLighting = (roughness < hwParams.hitLightingRoughnessThreshold);
#else
    rayInput.forceHitLighting = false;
#endif

    const LumenHardwareTraceScene hwScene = resolveLumenHardwareTraceScene(hwParams.hwScene);
#if defined(METALLIC_LUMEN_REFLECTION_HWRT_MATERIAL)
    const LumenHardwareMaterialScene hwMatScene = resolveLumenHardwareMaterialScene(hwParams.hwMaterial);
    const LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(hwScene, hwMatScene, rayInput);
#else
    const LumenHardwareRayResult hit = traceLumenHardwareRaySurfaceCache(hwScene, rayInput);
#endif
    if (hit.bHit) {
        const float3 toHit = hit.hitPosition - position.xyz;
        const float dist = length(toHit);
        const float resolvedHitDistance = dist > 1e-4f ? dist : hit.hitDistance;
        rayHitDistance = -min(max(resolvedHitDistance * 100.0f, 0.0f), 65504.0f);
        const uint cacheState = hit.bHitLightingEvaluated
            ? kReflectionHitLighting
            : (hit.bValidSurfaceCache ? kCacheSampled : kCacheUncovered);
        debugTrace = float4(resolvedHitDistance, float(kReflectionHardwareHit), -1.0f, float(cacheState));
        const float3 lighting = (hit.bFrontFace || hit.bTwoSided) ? hit.radiance : float3(0.0f);
        return applyLumenHeightFog(lighting, hwParams.base.heightFog, position.xyz, rayData.xyz, resolvedHitDistance, true);
    }

    rayHitDistance = maxTraceDistanceCm;
    debugTrace = float4(-1.0f, float(kGlobalDistanceFieldMiss), -1.0f, 0.0f);
    const float3 skyRadiance = sampleLumenSky(hwParams.sky, rayData.xyz);
    return applyLumenHeightFog(skyRadiance, hwParams.base.heightFog, position.xyz, rayData.xyz, maxTraceDistance, false);
}

float3 traceHardwareReflection(LumenReflectionHardwareParams hwParams, uint2 pixel, float4 position, float3 normal,
    float roughness, float4 rayData, out float4 debugTrace, out float rayHitDistance)
{
    const LumenReflectionParams params = hwParams.base;
    const float maxTraceDistanceCm = reflectionTraceDistanceCm(params);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(maxTraceDistanceCm);
    float traceHitDistance = 0.0f;
#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES)
    float3 screenLighting;
    if (traceReflectionScreen(params, pixel, position.xyz, normal, rayData.xyz, maxTraceDistance,
            screenLighting, traceHitDistance)) {
        screenLighting = applyLumenHeightFog(screenLighting, params.heightFog, position.xyz, rayData.xyz,
            traceHitDistance, true);
        debugTrace = float4(traceHitDistance, float(kReflectionScreenHit), -1.0f, 0.0f);
        rayHitDistance = -max(traceHitDistance * 100.0f, 0.0f);
        return screenLighting;
    }
    traceHitDistance = reflectionTraceDistanceThroughR16(traceHitDistance);
#endif
    return traceReflectionHardwareRay(hwParams, position, normal, roughness, rayData,
        traceHitDistance, maxTraceDistance, maxTraceDistanceCm, debugTrace, rayHitDistance);
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_EXPORT_DEDICATED_RAYS)
// UE6 LumenVisualize.ush:56-81 (VISUALIZE_MODE_DEDICATED_REFLECTION_RAYS), adapted to Metallic Y-up.
void writeDedicatedReflectionRays(LumenReflectionParams params, uint2 pixel)
{
    const float4 position = loadReflectionPosition(params, pixel);
    if (position.w <= 0.0f) {
        resolveUniform(params.outputDedicatedReflectionRays)[pixel] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    const float3 rawNormal = resolveUniform(params.normal).Load(int3(pixel, 0)).xyz;
    const float normalLenSq = dot(rawNormal, rawNormal);
    const float3 normal = normalLenSq > 1e-12f ? rawNormal * rsqrt(normalLenSq) : float3(0.0f, 1.0f, 0.0f);
    const float3 lightDir = float3(0.70710678f, 0.70710678f, 0.0f);
    const float lighting = 0.5f * dot(lightDir, normal) + 0.5f;
    const float gray = 0.06f + 0.34f * lighting;
    float3 color = float3(gray, gray, gray);

    const float4 specular = resolveUniform(params.specular).Load(int3(pixel, 0));
    const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
    if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
        const float rayStrength = (1.0f - saturate(specular.w)) * 0.8f + 0.2f;
        color = lerp(color, float3(rayStrength, 0.0f, 0.0f), fadeAlpha);
    }
    resolveUniform(params.outputDedicatedReflectionRays)[pixel] = float4(saturate(color), 1.0f);
}
#endif

float4 clampReflectionLighting(float3 lighting, float fadeAlpha, float maxRayIntensity)
{
    lighting = max(lighting, 0.0f);
    lighting = select(isfinite(lighting), lighting, 0.0f);
    float maxLighting = max(lighting.x, max(lighting.y, lighting.z));
    if (maxLighting > maxRayIntensity) {
        lighting *= maxRayIntensity / maxLighting;
    }
    return float4(lighting, fadeAlpha);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionTraceMain(uint3 thread : SV_DispatchThreadID)
{
#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
    const LumenReflectionHardwareParams hwParams = getParameters<LumenReflectionHardwareParams>();
    const LumenReflectionParams params = hwParams.base;
#else
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
#endif
    uint2 pixel = thread.xy;
    if (any(pixel >= uint2(params.width, params.height))) { return; }

    const float4 position = loadReflectionPosition(params, pixel);
    const float4 specular = resolveUniform(params.specular).Load(int3(pixel, 0));
    const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
    float4 reflections = 0.0f;
    float4 debugTrace = kEmptyReflectionTrace;
    float4 rayData = 0.0f;
    float rayHitDistance = 0.0f;
    if (position.w > 0.0f && any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
        const float3 normal = normalize(resolveUniform(params.normal).Load(int3(pixel, 0)).xyz);
        rayData = generateReflectionRay(params, pixel, position.xyz, normal, specular.w);

#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
        float3 lighting = traceHardwareReflection(hwParams, pixel, position, normal, specular.w, rayData,
            debugTrace, rayHitDistance);
#else
        float3 lighting = traceSoftwareReflection(params, pixel, position, normal, rayData, debugTrace, rayHitDistance);
#endif
        reflections = clampReflectionLighting(lighting, fadeAlpha, params.maxRayIntensity);
    }
    resolveUniform(params.outputReflections)[pixel] = reflections;
    resolveUniform(params.trace)[pixel] = debugTrace;
    resolveUniform(params.outputRayData)[pixel] = rayData;
    resolveUniform(params.outputRayHitDistance)[pixel] = rayHitDistance;
}

#if defined(METALLIC_LUMEN_REFLECTION_TILED_TRACING)
bool getReflectionTilePixelAt(LumenReflectionParams params, uint2 group, uint2 lane, bool clear, uint downsampleFactor,
    uint countOffset, out uint2 pixel)
{
    const uint tileCount = resolveUniform(params.workCounts)[countOffset];
    const uint tileIndex = group.y * min(tileCount, params.maxDispatchX) + group.x;
    pixel = 0;
    if (tileIndex >= tileCount) { return false; }
    const uint tile = clear ? resolveUniform(params.clearTiles)[tileIndex] : resolveUniform(params.activeTiles)[tileIndex];
    pixel = uint2(tile & 0xfffu, tile >> 12u) * 8u + lane;
    return all(pixel < (uint2(params.width, params.height) + downsampleFactor - 1u) / downsampleFactor);
}

bool getReflectionTilePixel(LumenReflectionParams params, uint2 group, uint2 lane, bool clear, uint downsampleFactor,
    out uint2 pixel)
{
    return getReflectionTilePixelAt(params, group, lane, clear, downsampleFactor, clear ? 1u : 0u, pixel);
}

bool isFastTraceCoordActive(LumenReflectionParams params, uint2 traceCoord)
{
    const uint tilesX = (params.width + 7u) >> 3u;
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
    const uint traceTilesX = (tilesX + 1u) >> 1u;
    const uint2 traceTile = traceCoord >> 3u;
    return resolveUniform(params.fastState)[3u + traceTile.y * traceTilesX + traceTile.x] == params.frameGen;
#else
    const uint2 tile = traceCoord >> 3u;
    return resolveUniform(params.fastState)[tile.y * tilesX + tile.x] != 0u;
#endif
}

bool getReflectionCompactedPixel(LumenReflectionParams params, uint2 group, uint lane, uint countIndex, out uint2 pixel)
{
    const uint rayCount = resolveUniform(params.workCounts)[countIndex];
    const uint groupCount = (rayCount + 63u) / 64u;
    const uint rayIndex = (group.y * min(groupCount, params.maxDispatchX) + group.x) * 64u + lane;
    pixel = 0;
    if (rayIndex >= rayCount) { return false; }
    const uint ray = resolveUniform(params.rayList)[rayIndex];
    pixel = uint2(ray & 0x3fffu, ray >> 14u);
    return true;
}

void initializeTiledReflectionTrace(LumenReflectionParams params, uint2 pixel, float4 rayData, float fadeAlpha)
{
    resolveUniform(params.outputReflections)[pixel] = float4(0.0f, 0.0f, 0.0f, fadeAlpha);
    resolveUniform(params.trace)[pixel] = kEmptyReflectionTrace;
    resolveUniform(params.outputRayData)[pixel] = rayData;
    resolveUniform(params.outputRayHitDistance)[pixel] = 0.0f;
}

void writeTiledReflectionTrace(LumenReflectionParams params, uint2 pixel, float3 lighting, float4 debugTrace)
{
    const float roughness = resolveUniform(params.specular).Load(int3(reflectionRayReceiverPixel(params, pixel), 0)).w;
    resolveUniform(params.outputReflections)[pixel] = clampReflectionLighting(lighting,
        reflectionRoughnessFade(params.maxRoughness, roughness), params.maxRayIntensity);
    resolveUniform(params.trace)[pixel] = debugTrace;
}

// UE 5.7.4 ReflectionGenerateRaysCS, reading the full-resolution tracing tiles.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionGenerateTiledRaysMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionTilePixel(params, group.xy, lane.xy, false, kReflectionDownsampleFactor, pixel)) { return; }

    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float4 position = loadReflectionPosition(params, receiverPixel);
    const float4 specular = resolveUniform(params.specular).Load(int3(receiverPixel, 0));
    float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
    float4 rayData = 0.0f;
    if (position.w > 0.0f && any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
        const float3 normal = normalize(resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz);
        rayData = generateReflectionRay(params, receiverPixel, position.xyz, normal, specular.w);
    } else {
        fadeAlpha = 0.0f;
    }
    initializeTiledReflectionTrace(params, pixel, rayData, fadeAlpha);
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
    resolveUniform(params.outputTraceDepth)[pixel] = rayData.w > 0.0f ? position.w : -position.w;
#endif
}

void clearDenoisedReflectionPixel(LumenReflectionParams params, uint2 pixel)
{
    const float4 invalid = float4(kInvalidReflectionLighting, 0.0f);
    resolveUniform(params.outputTemporalReflections)[pixel] = invalid;
    resolveUniform(params.outputTemporalState)[pixel] = float2(0.0f, 0.0f);
    resolveUniform(params.outputCurrentLighting)[pixel] = invalid;
    resolveUniform(params.outputCurrentDepth)[pixel] = 0.0f;
    resolveUniform(params.outputCurrentAge)[pixel] = 0.0f;
    resolveUniform(params.outputBilateralReflections)[pixel] = invalid;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionClearTilesMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionTilePixel(params, group.xy, lane.xy, true, kReflectionDownsampleFactor, pixel)) { return; }

    initializeTiledReflectionTrace(params, pixel, 0.0f, 0.0f);
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
    resolveUniform(params.outputTraceDepth)[pixel] = -1.0f;
#else
    resolveUniform(params.outputResolvedReflections)[pixel] = float4(kInvalidReflectionLighting, 0.0f);
    resolveUniform(params.outputResolvedHitDistance)[pixel] = asfloat(0x7f7fffffu);
    clearDenoisedReflectionPixel(params, pixel);
#if defined(METALLIC_LUMEN_REFLECTION_EXPORT_DEDICATED_RAYS)
    writeDedicatedReflectionRays(params, pixel);
#endif
#endif
}

#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionClearResolveTilesMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionTilePixel(params, group.xy, lane.xy, true, 1u, pixel)) { return; }
    resolveUniform(params.outputResolvedReflections)[pixel] = float4(kInvalidReflectionLighting, 0.0f);
    resolveUniform(params.outputResolvedHitDistance)[pixel] = asfloat(0x7f7fffffu);
    clearDenoisedReflectionPixel(params, pixel);
#if defined(METALLIC_LUMEN_REFLECTION_EXPORT_DEDICATED_RAYS)
    writeDedicatedReflectionRays(params, pixel);
#endif
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES) && defined(METALLIC_LUMEN_REFLECTION_FAST_SCREEN_TRACE)
#if !defined(METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE)
#define METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE 0
#endif
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE == 0
groupshared uint sharedFastMissCount;
groupshared uint sharedFastMissBase;
groupshared uint sharedFastMissPixels[64];
#endif

// Wave F3: Fused RayGen + ScreenTrace + Inline Miss-Compaction (zero RayQuery registers for 100% occupancy).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionTraceScreenFastTiledMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID, uint groupIndex : SV_GroupIndex)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE == 0
    if (groupIndex == 0u) { sharedFastMissCount = 0u; }
    GroupMemoryBarrierWithGroupSync();
#endif
    uint2 pixel = 0u;
    const bool inTile = getReflectionTilePixelAt(params, group.xy, lane.xy, false, kReflectionDownsampleFactor, 1u, pixel);
    bool needsHwrt = false;
    if (inTile) {
        const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
        const float4 specular = resolveUniform(params.specular).Load(int3(receiverPixel, 0));
        const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
        bool validPixel = false;
        if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
            const ScreenTraceProjection proj = makeScreenTraceProjection(params.camera, params.currentJitter);
            const float4 position = loadReflectionPositionWithProj(params, proj, receiverPixel);
            if (position.w > 0.0f) {
                validPixel = true;
                const float3 rawNormal = resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz;
                const float normalLenSq = dot(rawNormal, rawNormal);
                const float3 normal = normalLenSq > 1e-12f ? rawNormal * rsqrt(normalLenSq) : float3(0.0f, 1.0f, 0.0f);
                const float4 rayData = generateReflectionRay(params, receiverPixel, position.xyz, normal, specular.w);
                const float maxTraceDistance = reflectionQuantizedMaxDistance(reflectionTraceDistanceCm(params));
                float3 screenLighting;
                float hitDistance;
                const bool hit = traceReflectionScreen(params, receiverPixel, position.xyz, normal, rayData.xyz,
                    maxTraceDistance, screenLighting, hitDistance);
                resolveUniform(params.outputRayData)[pixel] = rayData;
                const float hitDistanceCm = hitDistance * 100.0f;
                if (hit) {
                    screenLighting = applyLumenHeightFog(screenLighting, params.heightFog, position.xyz, rayData.xyz, hitDistance, true);
                    resolveUniform(params.outputReflections)[pixel] = clampReflectionLighting(screenLighting, fadeAlpha, params.maxRayIntensity);
                    resolveUniform(params.outputRayHitDistance)[pixel] = -max(hitDistanceCm, 1e-3f);
                } else {
                    resolveUniform(params.outputRayHitDistance)[pixel] = quantizeReflectionDistanceCm(hitDistanceCm);
                    needsHwrt = true;
                }
            }
        }
        if (!validPixel) {
            resolveUniform(params.outputReflections)[pixel] = 0.0f;
            resolveUniform(params.outputRayData)[pixel] = 0.0f;
            resolveUniform(params.outputRayHitDistance)[pixel] = 0.0f;
        }
    }
    const uint packedPixel = (pixel.x & 0x3fffu) | ((pixel.y & 0x3fffu) << 14u);
#if METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE > 0
    const uint missInWave = WaveActiveCountBits(needsHwrt);
    const uint missOffset = WavePrefixCountBits(needsHwrt);
    uint globalBase = 0u;
    if (WaveIsFirstLane() && missInWave > 0u) {
        InterlockedAdd(resolveUniform(params.fastState)[2u], missInWave, globalBase);
    }
    globalBase = WaveReadLaneFirst(globalBase);
    if (needsHwrt) {
        resolveUniform(params.rayList)[globalBase + missOffset] = packedPixel;
    }
#else
    if (needsHwrt) {
        uint localSlot;
        InterlockedAdd(sharedFastMissCount, 1u, localSlot);
        sharedFastMissPixels[localSlot] = packedPixel;
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u && sharedFastMissCount > 0u) {
        InterlockedAdd(resolveUniform(params.fastState)[2u], sharedFastMissCount, sharedFastMissBase);
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex < sharedFastMissCount) {
        resolveUniform(params.rayList)[sharedFastMissBase + groupIndex] = sharedFastMissPixels[groupIndex];
    }
#endif
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_SCREEN_TRACES)
// UE 5.7.4 ReflectionTraceScreenTexturesCS, preserving the miss endpoint in centimeters.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionTraceScreenTiledMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionTilePixel(params, group.xy, lane.xy, false, kReflectionDownsampleFactor, pixel)) { return; }
    const float4 rayData = resolveUniform(params.rayData).Load(int3(pixel, 0));
    if (rayData.w <= 0.0f) { return; }

    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float3 position = loadReflectionPosition(params, receiverPixel).xyz;
    const float3 normal = normalize(resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(reflectionTraceDistanceCm(params));
    float3 lighting;
    float hitDistance;
    const bool hit = traceReflectionScreen(params, receiverPixel, position, normal, rayData.xyz, maxTraceDistance, lighting, hitDistance);
    if (hit) {
        lighting = applyLumenHeightFog(lighting, params.heightFog, position, rayData.xyz, hitDistance, true);
        writeTiledReflectionTrace(params, pixel, lighting, float4(hitDistance, float(kReflectionScreenHit), -1.0f, 0.0f));
    }
    const float hitDistanceCm = hitDistance * 100.0f;
    // Use the explicit half conversion of the fused handoff before the R16F store.
    // Encode hits strictly negative (< 0) so Compact can skip reading the RGBA32F trace texture.
    resolveUniform(params.outputRayHitDistance)[pixel] = hit ? -max(hitDistanceCm, 1e-3f) : quantizeReflectionDistanceCm(hitDistanceCm);
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_DETAIL_TRACING)
// UE 5.7.4 ReflectionTraceMeshSDFsCS, using the first compacted ray list.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReflectionTraceDetailTiledMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionCompactedPixel(params, group.xy, lane, 2u, pixel)) { return; }
    const LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.clipmapCount);
    if (!scene.identityMatches || params.detail.grid.w == 0u) { return; }

    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float4 position = loadReflectionPosition(params, receiverPixel);
    const float3 direction = resolveUniform(params.rayData).Load(int3(pixel, 0)).xyz;
    const float3 samplePosition = position.xyz + kSurfaceBias * direction;
    const float maxTraceDistance = reflectionQuantizedMaxDistance(reflectionTraceDistanceCm(params));
    let rayHitDistance = resolveUniform(params.outputRayHitDistance);
    float3 lighting;
    float hitDistance;
    uint cardState;
    const bool hit = traceReflectionDetail(params, scene, receiverPixel, position, samplePosition, direction, maxTraceDistance,
        rayHitDistance[pixel] * 0.01f, lighting, hitDistance, cardState);
    if (hit) {
        lighting = applyLumenHeightFog(lighting, params.heightFog, position.xyz, direction, hitDistance, true);
        writeTiledReflectionTrace(params, pixel, lighting, float4(hitDistance, float(kReflectionMeshSDFHit), -1.0f, float(cardState)));
    }
    const float hitDistanceCm = hitDistance * 100.0f;
    rayHitDistance[pixel] = hit ? -max(hitDistanceCm, 1e-3f) : quantizeReflectionDistanceCm(hitDistanceCm);
}
#endif

#if defined(METALLIC_LUMEN_REFLECTION_HWRT)
// UE6 RF-5: inline RayQuery hardware tracing on the compacted unresolved reflection rays.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReflectionTraceHardwareTiledMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const LumenReflectionHardwareParams hwParams = getParameters<LumenReflectionHardwareParams>();
    const LumenReflectionParams params = hwParams.base;
    uint2 pixel;
    if (!getReflectionCompactedPixel(params, group.xy, lane, 3u, pixel)) { return; }
    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float4 position = loadReflectionPosition(params, receiverPixel);
    const float3 rawNormal = resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz;
    const float normalLenSq = dot(rawNormal, rawNormal);
    const float3 normal = normalLenSq > 1e-12f ? rawNormal * rsqrt(normalLenSq) : float3(0.0f, 1.0f, 0.0f);
    const float roughness = resolveUniform(params.specular).Load(int3(receiverPixel, 0)).w;
    const float4 rayData = resolveUniform(params.rayData).Load(int3(pixel, 0));
    const float maxTraceDistanceCm = reflectionTraceDistanceCm(params);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(maxTraceDistanceCm);
    let rayHitDistance = resolveUniform(params.outputRayHitDistance);
    float4 debugTrace;
    float hitDistanceCm;
    const float3 lighting = traceReflectionHardwareRay(hwParams, position, normal, roughness,
        rayData, rayHitDistance[pixel] * 0.01f, maxTraceDistance, maxTraceDistanceCm, debugTrace, hitDistanceCm);
    writeTiledReflectionTrace(params, pixel, lighting, debugTrace);
    rayHitDistance[pixel] = hitDistanceCm;
}

// Wave F3: Compacted HWRT pass for fastHardwarePath + screenTraces (omits debug trace writes).
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReflectionTraceHardwareFastCompactedMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const LumenReflectionHardwareParams hwParams = getParameters<LumenReflectionHardwareParams>();
    const LumenReflectionParams params = hwParams.base;
    uint2 pixel;
    if (!getReflectionCompactedPixel(params, group.xy, lane, 2u, pixel)) { return; }
    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float4 position = loadReflectionPosition(params, receiverPixel);
    const float3 rawNormal = resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz;
    const float normalLenSq = dot(rawNormal, rawNormal);
    const float3 normal = normalLenSq > 1e-12f ? rawNormal * rsqrt(normalLenSq) : float3(0.0f, 1.0f, 0.0f);
    const float roughness = resolveUniform(params.specular).Load(int3(receiverPixel, 0)).w;
    const float4 rayData = resolveUniform(params.rayData).Load(int3(pixel, 0));
    const float maxTraceDistanceCm = reflectionTraceDistanceCm(params);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(maxTraceDistanceCm);
    let rayHitDistance = resolveUniform(params.outputRayHitDistance);
    float4 unusedDebugTrace;
    float hitDistanceCm;
    const float3 lighting = traceReflectionHardwareRay(hwParams, position, normal, roughness,
        rayData, rayHitDistance[pixel] * 0.01f, maxTraceDistance, maxTraceDistanceCm, unusedDebugTrace, hitDistanceCm);
    resolveUniform(params.outputReflections)[pixel] = clampReflectionLighting(lighting,
        reflectionRoughnessFade(params.maxRoughness, roughness), params.maxRayIntensity);
    rayHitDistance[pixel] = hitDistanceCm;
}

// Wave F3: Fused Generate + Inline HWRT over active reflection tiles (for pure HWRT without screenTraces).
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionTraceHardwareFastTiledMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionHardwareParams hwParams = getParameters<LumenReflectionHardwareParams>();
    const LumenReflectionParams params = hwParams.base;
    uint2 pixel;
    if (!getReflectionTilePixelAt(params, group.xy, lane.xy, false, kReflectionDownsampleFactor, 1u, pixel)) { return; }

    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float4 specular = resolveUniform(params.specular).Load(int3(receiverPixel, 0));
    const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
    float4 reflections = 0.0f;
    float4 rayData = 0.0f;
    float rayHitDistance = 0.0f;
    if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
        const float4 position = loadReflectionPosition(params, receiverPixel);
        if (position.w > 0.0f) {
            const float3 rawNormal = resolveUniform(params.normal).Load(int3(receiverPixel, 0)).xyz;
            const float normalLenSq = dot(rawNormal, rawNormal);
            const float3 normal = normalLenSq > 1e-12f ? rawNormal * rsqrt(normalLenSq) : float3(0.0f, 1.0f, 0.0f);
            rayData = generateReflectionRay(params, receiverPixel, position.xyz, normal, specular.w);
            float4 unusedDebugTrace;
            const float3 lighting = traceHardwareReflection(hwParams, receiverPixel, position, normal, specular.w,
                rayData, unusedDebugTrace, rayHitDistance);
            reflections = clampReflectionLighting(lighting, fadeAlpha, params.maxRayIntensity);
        }
    }
    resolveUniform(params.outputReflections)[pixel] = reflections;
    resolveUniform(params.outputRayData)[pixel] = rayData;
    resolveUniform(params.outputRayHitDistance)[pixel] = rayHitDistance;
}
#else
// UE 5.7.4 ReflectionTraceVoxelsCS, using the remaining compacted rays.
[shader("compute")]
[numthreads(64, 1, 1)]
void lumenReflectionTraceGDFTiledMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionCompactedPixel(params, group.xy, lane, 3u, pixel)) { return; }
    const uint2 receiverPixel = reflectionRayReceiverPixel(params, pixel);
    const float3 position = loadReflectionPosition(params, receiverPixel).xyz;
    const float4 rayData = resolveUniform(params.rayData).Load(int3(pixel, 0));
    const float3 samplePosition = position + kSurfaceBias * rayData.xyz;
    const LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.clipmapCount);
    const float maxTraceDistanceCm = reflectionTraceDistanceCm(params);
    const float maxTraceDistance = reflectionQuantizedMaxDistance(maxTraceDistanceCm);
    let rayHitDistance = resolveUniform(params.outputRayHitDistance);
    float4 debugTrace;
    float hitDistanceCm;
    const float3 lighting = traceReflectionVoxels(params, scene, receiverPixel, position, samplePosition, rayData,
        rayHitDistance[pixel] * 0.01f, maxTraceDistance, maxTraceDistanceCm, debugTrace, hitDistanceCm);
    writeTiledReflectionTrace(params, pixel, lighting, debugTrace);
    rayHitDistance[pixel] = hitDistanceCm;
}
#endif
#endif

static const uint kSpatialReconstructionNumSamples = 5u;
static const float kSpatialReconstructionKernelRadius = 8.0f;

// UE 5.7.4 LumenReflectionResolve.usf, GetSampleWeight and BRDF.ush, D_GGX.
// Only h.z = dot(worldNormal, H) is needed, avoiding tangent-basis construction and reciprocal round-trips.
float getReflectionSampleWeight(float3 rayDirection, float invRayPDF, float3 worldNormal, float3 v, float a2, float a2OverPi)
{
    float3 hUnnorm = v + rayDirection;
    float hLenSq = dot(hUnnorm, hUnnorm);
    float hz = hLenSq > 1e-12f ? dot(worldNormal, hUnnorm * rsqrt(hLenSq)) : 0.0f;
    float d = (hz * a2 - hz) * hz + 1.0f;
    return (a2OverPi / (d * d)) * invRayPDF;
}

#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
// UE 5.7.4 LumenReflectionResolve.usf, 2x2 non-stochastic upsample for one opaque lobe.
void upsampleReflection2x2(LumenReflectionParams params, uint2 screenCoord, out float3 lighting,
    out float weightSum, out float minRayHitT, out float4 centerRay)
{
    const int2 downsampleFactor = int2(2, 2);
    const int2 sampleOffsets[4] = {int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1)};
    const uint2 downsampledScreenCoord00 = (max(screenCoord, 1u) - 1u) / uint2(downsampleFactor);
    const int2 screenCoordOffset = int2(max(screenCoord, 1u) - downsampledScreenCoord00 * uint2(downsampleFactor));
    const int2 toSample00 = int2(lumenReflectionScreenTileJitter(downsampledScreenCoord00, params.frameIndex)) - screenCoordOffset;
    const int2 toSample10 = int2(lumenReflectionScreenTileJitter(downsampledScreenCoord00 + uint2(1, 0), params.frameIndex)) +
        sampleOffsets[1] * downsampleFactor - screenCoordOffset;
    const int2 toSample01 = int2(lumenReflectionScreenTileJitter(downsampledScreenCoord00 + uint2(0, 1), params.frameIndex)) +
        sampleOffsets[2] * downsampleFactor - screenCoordOffset;
    const int2 toSample11 = int2(lumenReflectionScreenTileJitter(downsampledScreenCoord00 + uint2(1, 1), params.frameIndex)) +
        sampleOffsets[3] * downsampleFactor - screenCoordOffset;

    float4 upsampleWeights;
    upsampleWeights.x = (2.0f - abs(toSample00.x)) * (2.0f - abs(toSample00.y));
    upsampleWeights.y = (2.0f - abs(toSample10.x)) * (2.0f - abs(toSample10.y));
    upsampleWeights.z = (2.0f - abs(toSample01.x)) * (2.0f - abs(toSample01.y));
    upsampleWeights.w = (2.0f - abs(toSample11.x)) * (2.0f - abs(toSample11.y));

    // A texel load replaces each UE GatherRed component to avoid a sampler binding
    // and skips invalid coordinates before they reach a Vulkan load.
    const uint2 traceExtent = (uint2(params.width, params.height) + 1u) / 2u;
    const bool fastPath = (params.fastFlags & kReflectionFlagFastPath) != 0u;
    let depths = resolveUniform(params.traceDepth);
    let rayDataTex = resolveUniform(params.rayData);
    [unroll]
    for (uint sampleIndex = 0u; sampleIndex < 4u; ++sampleIndex) {
        const uint2 coord = downsampledScreenCoord00 + uint2(sampleOffsets[sampleIndex]);
        if (any(coord >= traceExtent)) {
            upsampleWeights[sampleIndex] = 0.0f;
        } else if (fastPath) {
#if defined(METALLIC_LUMEN_REFLECTION_TILED_TRACING)
            if (!isFastTraceCoordActive(params, coord) || rayDataTex.Load(int3(coord, 0)).w <= 0.0f) {
                upsampleWeights[sampleIndex] = 0.0f;
            }
#else
            if (rayDataTex.Load(int3(coord, 0)).w <= 0.0f) {
                upsampleWeights[sampleIndex] = 0.0f;
            }
#endif
        } else if (depths.Load(int3(coord, 0)) <= 0.0f) {
            upsampleWeights[sampleIndex] = 0.0f;
        }
    }

    lighting = 0.0f;
    weightSum = 0.0f;
    minRayHitT = asfloat(0x7f7fffffu);
    centerRay = 0.0f;
    if (any(upsampleWeights > 0.01f)) {
        const float epsilon = 0.001f;
        upsampleWeights /= max(dot(upsampleWeights, 1.0f), epsilon);
        let radiance = resolveUniform(params.reflections);
        float3 sampleRadiance[4];
        [unroll]
        for (uint sampleIndex = 0u; sampleIndex < 4u; ++sampleIndex) {
            const uint2 coord = downsampledScreenCoord00 + uint2(sampleOffsets[sampleIndex]);
            sampleRadiance[sampleIndex] = reflectionRGBToDenoiserSpace(upsampleWeights[sampleIndex] > 0.0f
                ? radiance.Load(int3(coord, 0)).rgb : 0.0f);
        }
        lighting = sampleRadiance[0] * upsampleWeights.x + sampleRadiance[1] * upsampleWeights.y +
            sampleRadiance[2] * upsampleWeights.z + sampleRadiance[3] * upsampleWeights.w;

        const float maxUpsampleWeight = max(max(max(upsampleWeights.x, upsampleWeights.y), upsampleWeights.z), upsampleWeights.w);
        uint2 reflectionTraceCoord = downsampledScreenCoord00;
        if (maxUpsampleWeight == upsampleWeights.x) { reflectionTraceCoord += uint2(sampleOffsets[0]); }
        else if (maxUpsampleWeight == upsampleWeights.y) { reflectionTraceCoord += uint2(sampleOffsets[1]); }
        else if (maxUpsampleWeight == upsampleWeights.z) { reflectionTraceCoord += uint2(sampleOffsets[2]); }
        else { reflectionTraceCoord += uint2(sampleOffsets[3]); }
        minRayHitT = abs(resolveUniform(params.rayHitDistance).Load(int3(reflectionTraceCoord, 0)));
        centerRay = resolveUniform(params.rayData).Load(int3(reflectionTraceCoord, 0));
        weightSum = 1.0f;
    }
}
#endif

// UE 5.7.4 LumenReflectionResolve.usf, opaque single-lobe spatial reconstruction.
void resolveReflectionPixel(LumenReflectionParams params, uint2 pixel)
{
    uint2 extent = uint2(params.width, params.height);

    let reflections = resolveUniform(params.reflections);
    let rayData = resolveUniform(params.rayData);
    float3 centerLighting = kInvalidReflectionLighting;
    float minRayHitT = asfloat(0x7f7fffffu);
    float4 specular = resolveUniform(params.specular).Load(int3(pixel, 0));
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
    float4 centerRay;
    const float fadeAlpha = reflectionRoughnessFade(params.maxRoughness, specular.w);
    float4 centerPosition = 0.0f;
    if (any(specular.xyz > 0.0f) && fadeAlpha > 0.0f) {
        centerPosition = loadReflectionPosition(params, pixel);
    }
    if (centerPosition.w > 0.0f) {
        float centerWeightSum;
        upsampleReflection2x2(params, pixel, centerLighting, centerWeightSum, minRayHitT, centerRay);
        let rayHitDistance = resolveUniform(params.rayHitDistance);
#else
    float4 centerRay = rayData.Load(int3(pixel, 0));
    float4 centerReflection = reflections.Load(int3(pixel, 0));
    const float fadeAlpha = centerReflection.a;
    // Trace writes a positive cone for every emitted ray, including valid black misses.
    if (centerRay.w > 0.0f) {
        const float4 centerPosition = loadReflectionPosition(params, pixel);
        let rayHitDistance = resolveUniform(params.rayHitDistance);
        centerLighting = reflectionRGBToDenoiserSpace(centerReflection.rgb);
        float centerWeightSum = 1.0f;
        minRayHitT = abs(rayHitDistance.Load(int3(pixel, 0)));
#endif

        float roughness = specular.w;
        float kernelRadiusInPixels = 0.0f;
        if (roughness > 0.05f) {
            kernelRadiusInPixels = float(kReflectionDownsampleFactor) * kSpatialReconstructionKernelRadius * saturate(roughness * 8.0f);
        }

        if (kernelRadiusInPixels > float(kReflectionDownsampleFactor)) {
            float2 blueNoise = lumenProbeBlueNoiseVec2(resolveUniform(params.blueNoise), pixel, params.frameIndex);
            let position = resolveUniform(params.position);
            float3 translatedWorldPosition = centerPosition.xyz - params.camera.eye.xyz;
            float3 v = -normalize(translatedWorldPosition);
            float3 worldNormal = normalize(resolveUniform(params.normal).Load(int3(pixel, 0)).xyz);
            float effectiveRoughness = clamp(roughness, 0.0f, 1.0f);
            float alpha = effectiveRoughness * effectiveRoughness;
            float a2 = alpha * alpha;
            float a2OverPi = a2 * (1.0f / kLumenProbePi);
            float2 kernelMajorAxis = float2(kernelRadiusInPixels, 0.0f);
            float2 kernelMinorAxis = float2(0.0f, kernelRadiusInPixels);

            float centerRayHitT = minRayHitT;
            float centerSampleWeight = centerRay.w != 0.0f
                ? getReflectionSampleWeight(centerRay.xyz, abs(centerRay.w), worldNormal, v, a2, a2OverPi) : 0.0f;
            centerSampleWeight = max(centerSampleWeight, 0.001f);
            centerLighting *= centerSampleWeight;
            centerWeightSum = centerSampleWeight;

            float3 neighborLighting = 0.0f;
            float neighborWeightSum = 0.0f;
            const uint2 tracingExtent = (extent + kReflectionDownsampleFactor - 1u) / kReflectionDownsampleFactor;
            const bool fastPath = (params.fastFlags & kReflectionFlagFastPath) != 0u;
            const ScreenTraceProjection resolveProj = makeScreenTraceProjection(params.camera, params.currentJitter);
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
            let traceDepthTex = resolveUniform(params.traceDepth);
#endif
            for (uint neighborIndex = 0u; neighborIndex < kSpatialReconstructionNumSamples; ++neighborIndex) {
                float2 neighborOffsetInRect = frac(lumenHammersley16(neighborIndex, kSpatialReconstructionNumSamples, uint2(0u, 0u)) + blueNoise);
                float2 neighborOffset = uniformSampleDiskConcentric(neighborOffsetInRect);
                neighborOffset = neighborOffset.x * kernelMajorAxis + neighborOffset.y * kernelMinorAxis;
                int2 neighborPixel = int2(float2(pixel) + neighborOffset + 0.5f);
                int2 neighborTracingCoord = neighborPixel / int(kReflectionDownsampleFactor);
                if (all(neighborTracingCoord >= 0) && all(neighborTracingCoord < int2(tracingExtent))) {
                    bool neighborValid = true;
#if defined(METALLIC_LUMEN_REFLECTION_TILED_TRACING)
                    if (fastPath && !isFastTraceCoordActive(params, uint2(neighborTracingCoord))) {
                        neighborValid = false;
                    }
#endif
#if defined(METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X)
                    if (neighborValid && !fastPath && traceDepthTex.Load(int3(neighborTracingCoord, 0)) <= 0.0f) {
                        neighborValid = false;
                    }
#endif
                    if (neighborValid) {
                        const float4 neighborRay = rayData.Load(int3(neighborTracingCoord, 0));
                        if (neighborRay.w > 0.0f) {
                            const uint2 receiverPixel = reflectionRayReceiverPixel(params, uint2(neighborTracingCoord));
                            float3 neighborTranslatedWorldPosition = loadReflectionPositionWithProj(params, resolveProj, receiverPixel).xyz - params.camera.eye.xyz;
                            float traceHitDistance = abs(rayHitDistance.Load(int3(neighborTracingCoord, 0)));
                            traceHitDistance = min(traceHitDistance, centerRayHitT);

                            float3 neighborHitPosition = neighborTranslatedWorldPosition + neighborRay.xyz * (traceHitDistance * 0.01f);
                            float3 toNeighborHit = neighborHitPosition - translatedWorldPosition;
                            float distSq = dot(toNeighborHit, toNeighborHit);
                            float3 directionToNeighborHit = distSq > 0.0f
                                ? toNeighborHit * rsqrt(distSq)
                                : neighborRay.xyz;

                            float sampleWeight = getReflectionSampleWeight(directionToNeighborHit, abs(neighborRay.w),
                                worldNormal, v, a2, a2OverPi);
                            if (sampleWeight > 1e-6f) {
                                float3 sampleRadiance = reflectionRGBToDenoiserSpace(reflections.Load(int3(neighborTracingCoord, 0)).rgb);
                                neighborLighting += sampleRadiance * sampleWeight;
                                neighborWeightSum += sampleWeight;
                                minRayHitT = min(minRayHitT, traceHitDistance);
                            }
                        }
                    }
                }
            }

            // The UE 5.7.4 default SpatialReconstruction.MinWeight is zero.
            centerLighting += neighborLighting;
            centerWeightSum += neighborWeightSum;
        }

        if (centerWeightSum > 1e-6f) {
            centerLighting = centerLighting / centerWeightSum;
        }
        centerLighting = reflectionDenoiserSpaceToRGB(centerLighting);
    }

    if ((params.fastFlags & kReflectionFlagFastPath) != 0u) {
        resolveUniform(params.outputResolvedReflections)[pixel] = float4(centerLighting, minRayHitT);
    } else {
        resolveUniform(params.outputResolvedReflections)[pixel] = float4(centerLighting, fadeAlpha);
        resolveUniform(params.outputResolvedHitDistance)[pixel] = minRayHitT;
    }
#if defined(METALLIC_LUMEN_REFLECTION_EXPORT_DEDICATED_RAYS)
    writeDedicatedReflectionRays(params, pixel);
#endif
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionResolveMain(uint3 thread : SV_DispatchThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    if (any(thread.xy >= uint2(params.width, params.height))) { return; }
    resolveReflectionPixel(params, thread.xy);
}

#if defined(METALLIC_LUMEN_REFLECTION_TILED_TRACING)
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionResolveTiledMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    const LumenReflectionParams params = getParameters<LumenReflectionParams>();
    uint2 pixel;
    if (!getReflectionTilePixelAt(params, group.xy, lane.xy, false, 1u, 0u, pixel)) { return; }
    resolveReflectionPixel(params, pixel);
}
#endif
