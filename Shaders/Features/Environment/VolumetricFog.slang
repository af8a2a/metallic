module VolumetricFog;

import ShaderCore;
import Core;
import ParameterRoot;
import ScenePathMath;
import Atmosphere;
import Lighting;
import LumenScreenTrace;
import LumenTranslucencyVolumeEncoding;
import VolumetricFogPunctual;
import FogSkyOcclusion;
using Metallic;
using Metallic.ScenePath;
using Metallic.Lighting;

#include "../../../Source/Runtime/Render/Environment/VolumetricFogParameters.h"
__include "LocalFogVolumes.slang";

// Reference: UE nvrtx-5.7 8284a0e654e8, VolumetricFog.usf,
// HeightFogCommon.ush, ParticipatingMediaCommon.ush and GenerateConservativeDepth.usf.
// The renderer camera and TLAS use meters/Y-up. Grid Z and medium coefficients
// retain UE centimeters. Reconstruct camera-relative positions before integration.
float computeDepthFromZSlice(float zSlice, float3 gridZ)
{
    return (exp2(zSlice / gridZ.z) - gridZ.y) / gridZ.x;
}

float computeNormalizedZSlice(float depthCm, VolumetricFogParams p)
{
    return log2(depthCm * p.gridZ.x + p.gridZ.y) * p.gridZ.z / float(p.grid.z);
}

struct FogCameraBasis
{
    float3 forward;
    float3 right;
    float3 up;
    float halfHeightScale; // ortho: clipOrtho.z * 50.0f (cm); perspective: tan(fov * 0.5f)
    float aspect;
    bool ortho;
};

FogCameraBasis makeFogCameraBasis(ViewCameraConstants camera)
{
    FogCameraBasis basis;
    basis.forward = cameraForwardFrom(camera.eye, camera.center);
    basis.right = cameraRightFrom(basis.forward, camera.upProjection.xyz);
    basis.up = cameraUpFrom(basis.forward, basis.right);
    basis.ortho = camera.upProjection.w > 0.5f;
    basis.halfHeightScale = basis.ortho ? camera.clipOrtho.z * 50.0f : tan(camera.viewport.w * 0.5f);
    basis.aspect = camera.viewport.x;
    return basis;
}

float3 computeCellTranslatedWorldPositionFast(uint3 coordinate, float3 offset, VolumetricFogParams p, FogCameraBasis basis)
{
    float2 uv = (float2(coordinate.xy) + offset.xy) / float2(p.grid.xy);
    float2 ndc = (uv * 2.0f - 1.0f) * float2(1.0f, -1.0f);
    float sceneDepth = computeDepthFromZSlice(max(float(coordinate.z) + offset.z, 0.0f), p.gridZ.xyz);
    float halfHeight = basis.ortho ? basis.halfHeightScale : sceneDepth * basis.halfHeightScale;
    return basis.forward * sceneDepth + (basis.right * (ndc.x * basis.aspect) + basis.up * ndc.y) * halfHeight;
}

float3 computeCellTranslatedWorldPosition(uint3 coordinate, float3 offset, VolumetricFogParams p)
{
    return computeCellTranslatedWorldPositionFast(coordinate, offset, p, makeFogCameraBasis(p.current));
}

float halton(uint index, uint base)
{
    float result = 0.0f;
    float invBase = 1.0f / float(base);
    float fraction = invBase;
    while (index > 0u) {
        result += float(index % base) * fraction;
        index /= base;
        fraction *= invBase;
    }
    return result;
}

float3 frameJitterOffset(uint sampleIndex, VolumetricFogParams p)
{
    if (p.temporal.y == 0u || p.distances.w == 0.0f) { return 0.5f; }
    uint frame = (p.temporal.x - sampleIndex) & 1023u;
    return float3(halton(frame, 2u), halton(frame, 3u), halton(frame, 5u));
}

float2 volumeUVMax(VolumetricFogParams p)
{
    float2 physicalSize = float2(p.grid.xy * p.grid.w);
    return (physicalSize - (p.grid.w / 2u + 1u)) / physicalSize;
}

float reversedDeviceZ(float depthCm, ViewCameraConstants camera)
{
    float viewZ = depthCm * 0.01f;
    float nearZ = camera.clipOrtho.x;
    float farZ = camera.clipOrtho.y;
    return camera.upProjection.w > 0.5f ? (farZ - viewZ) / (farZ - nearZ) :
        nearZ * (farZ - viewZ) / (viewZ * (farZ - nearZ));
}

float3 previousTranslatedPosition(float3 translatedCm, VolumetricFogParams p)
{
    return (p.current.eye.xyz - p.previous.eye.xyz) + translatedCm * 0.01f;
}

float3 computeHistoryVolumeUVFast(float3 translatedCm, VolumetricFogParams p, FogCameraBasis prevBasis)
{
    float3 translated = previousTranslatedPosition(translatedCm, p);
    float viewZ = dot(translated, prevBasis.forward);
    if (viewZ <= 0.0f) { return -1.0f; }
    float halfHeight = prevBasis.ortho ? prevBasis.halfHeightScale * 0.01f : viewZ * prevBasis.halfHeightScale;
    float2 ndc = float2(dot(translated, prevBasis.right) / (halfHeight * prevBasis.aspect),
        dot(translated, prevBasis.up) / halfHeight);
    float2 uv = ndc * float2(0.5f, -0.5f) + 0.5f;
    // UE uses the previous/current view-to-padded-grid ratio. The pass
    // invalidates history on an extent change and allocates its exact view grid.
    return min(float3(uv, computeNormalizedZSlice(viewZ * 100.0f, p)), 1.0f);
}

float2 fixupHistoryUV(float2 uv, float prevCellDeviceZ, VolumetricFogParams p, out bool valid)
{
    float2 size = float2(p.grid.xy);
    float2 fullResUV = uv * size;
    float2 screenCoord = floor(fullResUV - 0.5f);
    float2 gatherUV = (screenCoord + 1.0f) / size;
    float2 fullResOffset = fullResUV - screenCoord;
    float4 prevDepths = resolveUniform(p.previousDepth).GatherRed(resolveUniform(p.sampler), gatherUV);
    bool4 validSamples = prevDepths < prevCellDeviceZ;
    valid = true;
    if (all(validSamples)) { return uv; }
    if (all(validSamples.wz)) { return (screenCoord + float2(fullResOffset.x, 0.5f)) / size; }
    if (all(validSamples.xy)) { return (screenCoord + float2(fullResOffset.x, 1.5f)) / size; }
    if (all(validSamples.wx)) { return (screenCoord + float2(0.5f, fullResOffset.y)) / size; }
    if (all(validSamples.zy)) { return (screenCoord + float2(1.5f, fullResOffset.y)) / size; }
    if (validSamples.x) { return (screenCoord + float2(0.5f, 1.5f)) / size; }
    if (validSamples.y) { return (screenCoord + float2(1.5f, 1.5f)) / size; }
    if (validSamples.w) { return (screenCoord + float2(0.5f, 0.5f)) / size; }
    if (validSamples.z) { return (screenCoord + float2(1.5f, 0.5f)) / size; }
    valid = false;
    return uv;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void materialSetup(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricFogParams>();
    if (any(id >= p.grid.xyz)) { return; }
    FogCameraBasis basis = makeFogCameraBasis(p.current);
    float2 uv = (float2(id.xy) + 0.5f) / float2(p.grid.xy);
    float2 ndc = (uv * 2.0f - 1.0f) * float2(1.0f, -1.0f);
    float sceneDepth = computeDepthFromZSlice(float(id.z) + 0.5f, p.gridZ.xyz);
    float halfHeight = basis.ortho ? basis.halfHeightScale : sceneDepth * basis.halfHeightScale;
    float cellY = basis.forward.y * sceneDepth + (basis.right.y * (ndc.x * basis.aspect) + basis.up.y * ndc.y) * halfHeight;
    float height = p.current.eye.y * 100.0f + cellY;
    float first = p.fogLayer0.x * exp2(-p.fogLayer0.y * (height - p.fogLayer0.z));
    float second = p.fogLayer1.x * exp2(-p.fogLayer1.y * (height - p.fogLayer1.z));
    float globalDensity = (first + second) * 0.5f;
    float extinction = max(globalDensity * p.albedoExtinction.w, 0.0f);
    float3 scattering = p.albedoExtinction.rgb * extinction;
    float3 additionalEmissive = 0.0f;
    if (p.localFog.instances.count != 0u) {
        injectLocalFog(id, p, scattering, extinction, additionalEmissive);
    }
    resolveUniform(p.materialOut)[id] = float4(scattering, extinction);
    if (p.localFog.emissiveOut.index != 0xffffffffu) {
        resolveUniform(p.localFog.emissiveOut)[id] = float4(p.emissive.rgb + additionalEmissive, 0.0f);
    }
}

float applyShadowDepthConstraint(uint3 id, float3 offset, VolumetricFogParams p, FogCameraBasis basis,
    Texture2D<float> depthTex, uint2 depthSize)
{
    int2 pixel = clamp(int2((float2(id.xy) + offset.xy) * float(p.grid.w)), int2(0), int2(depthSize) - 1);
    float deviceZ = depthTex.Load(int3(pixel, 0));
    if (deviceZ <= 0.0f) { return offset.z; }
    float nearZ = p.current.clipOrtho.x;
    float farZ = p.current.clipOrtho.y;
    float sceneDepthCm = 100.0f * (basis.ortho ? lerp(farZ, nearZ, deviceZ) :
        nearZ * farZ / (nearZ + deviceZ * (farZ - nearZ)));
    float depthSlice = log2(max(sceneDepthCm * p.gridZ.x + p.gridZ.y, 1.0f)) * p.gridZ.z;
    // Match UE ApplyFroxelGridDepthConstraintsToOffset: pull samples inside the
    // surface-intersecting froxel layer slightly in front of raster depth so shadow
    // rays never start underground behind terrain/walls, while keeping froxels
    // strictly behind foreground silhouettes at their true depth.
    const float kDepthBiasSlices = 0.35f;
    const float kDepthThresholdSlices = 1.35f;
    float targetSlice = depthSlice - kDepthBiasSlices;
    float sampleSlice = float(id.z) + offset.z;
    float delta = targetSlice - sampleSlice;
    if (delta < 0.0f && -delta < kDepthThresholdSlices) {
        return max(offset.z + delta, -0.5f);
    }
    return offset.z;
}

float traceDirectionalShadowRay(uint3 id, float3 offset, VolumetricFogParams p, FogCameraBasis basis)
{
    float3 translatedCm = computeCellTranslatedWorldPositionFast(id, offset, p, basis);
    RayDesc ray;
    ray.Origin = p.current.eye.xyz + translatedCm * 0.01f;
    ray.Direction = p.lightDirectionPhase.xyz;
    ray.TMin = 0.0f;
    ray.TMax = 1.0e25f; // UE's 1e27 cm in the Metallic TLAS.
    // This permutation is specifically for opaque casters. The stream TLAS
    // tags opaque instances; alpha-tested geometry needs a material any-hit path.
    const uint flags = RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<flags> query;
    query.TraceRayInline(resolveAccelerationStructure(p.scene), flags, 0xffu, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0.0f : 1.0f;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void directionalShadow(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricFogParams>();
    if (any(id >= p.grid.xyz)) { return; }
    if (p.lightColorIntensity.w == 0.0f) {
        resolveUniform(p.shadowOut)[id] = 1.0f;
        return;
    }
    if (p.temporal.z != 0u) {
        float frontDepth = computeDepthFromZSlice(max(float(id.z) - 0.5f, 0.0f), p.gridZ.xyz);
        if (resolveUniform(p.currentDepth).Load(int3(id.xy, 0)) > reversedDeviceZ(frontDepth, p.current)) {
            resolveUniform(p.shadowOut)[id] = 1.0f;
            return;
        }
    }
    FogCameraBasis basis = makeFogCameraBasis(p.current);
    bool hasDepth = p.depth.index != 0xffffffffu;
    uint2 depthSize = uint2(1u, 1u);
    if (hasDepth) {
        resolveUniform(p.depth).GetDimensions(depthSize.x, depthSize.y);
    }

    // Preserve deterministic single-center evaluation when sub-voxel jitter is disabled.
    if (p.temporal.y == 0u || p.distances.w == 0.0f) {
        float3 offset = 0.5f;
        if (hasDepth) {
            offset.z = applyShadowDepthConstraint(id, offset, p, basis, resolveUniform(p.depth), depthSize);
        }
        resolveUniform(p.shadowOut)[id] = traceDirectionalShadowRay(id, offset, p, basis);
        return;
    }

    // Temporally-static 4-tap 3D Latin-hypercube stratification with a small
    // spatially-ordered 2x2x2 Bayer sub-stratum shift (zero frame-index dependence).
    // Eliminates static-camera 1-spp Halton boiling and moving-camera disocclusion
    // binary popping while trilinear composite dissolves 4-level strata smoothly.
    static const float3 kShadowStrata[4] = {
        float3(0.125f, 0.375f, 0.125f),
        float3(0.625f, 0.125f, 0.375f),
        float3(0.375f, 0.875f, 0.625f),
        float3(0.875f, 0.625f, 0.875f),
    };
    float3 subStratumShift = (float3(
        float((id.y & 1u) ^ (id.z & 1u)),
        float((id.x & 1u) ^ (id.z & 1u)),
        float((id.x & 1u) ^ (id.y & 1u))) - 0.5f) * 0.125f;

    float visibility = 0.0f;
    [unroll]
    for (uint tap = 0u; tap < 4u; ++tap) {
        float3 offset = kShadowStrata[tap] + subStratumShift;
        if (hasDepth) {
            offset.z = applyShadowDepthConstraint(id, offset, p, basis, resolveUniform(p.depth), depthSize);
        }
        visibility += traceDirectionalShadowRay(id, offset, p, basis) * 0.25f;
    }
    resolveUniform(p.shadowOut)[id] = visibility;
}

groupshared float sConservativeDepthBlockMin[18][18];

float reduceDepthRectMin(Texture2D<float> depth, SamplerState samp, int2 low, int2 high, float2 invSize)
{
    float minDepth = 1.0f;
    int2 highEven = low + ((high - low) & ~1);
    for (int y = low.y; y < highEven.y; y += 2) {
        for (int x = low.x; x < highEven.x; x += 2) {
            float4 d = depth.GatherRed(samp, (float2(x, y) + 1.0f) * invSize);
            minDepth = min(minDepth, min(min(d.x, d.y), min(d.z, d.w)));
        }
    }
    if (highEven.x < high.x) {
        for (int y = low.y; y < high.y; ++y) {
            minDepth = min(minDepth, depth.Load(int3(highEven.x, y, 0)));
        }
    }
    if (highEven.y < high.y) {
        for (int x = low.x; x < highEven.x; ++x) {
            minDepth = min(minDepth, depth.Load(int3(x, highEven.y, 0)));
        }
    }
    return minDepth;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void conservativeDepth(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    let p = getParameters<VolumetricFogParams>();
    uint2 size;
    let depth = resolveUniform(p.depth);
    depth.GetDimensions(size.x, size.y);
    let samp = resolveUniform(p.sampler);
    float2 invSize = rcp(float2(size));

    // Shared 8x8 pixel-block pre-reduction for the standard 16-pixel froxel grid:
    // each pixel is fetched once via 2x2 GatherRed instead of 4x overlapping 32x32 scalar loads.
    int2 originBlock = int2(groupId.xy) * 16 - 1;
    if (p.grid.w == 16u) {
        for (uint idx = groupIndex; idx < 324u; idx += 64u) {
            int bx = int(idx % 18u);
            int by = int(idx / 18u);
            int2 blockStart = (originBlock + int2(bx, by)) * 8;
            float bMin = 1.0f;
            if (blockStart.x < int(size.x) && blockStart.y < int(size.y) &&
                blockStart.x + 8 > 0 && blockStart.y + 8 > 0) {
                int2 bLow = max(blockStart, int2(0));
                int2 bHigh = min(blockStart + 8, int2(size));
                bMin = reduceDepthRectMin(depth, samp, bLow, bHigh, invSize);
            }
            sConservativeDepthBlockMin[by][bx] = bMin;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (any(id.xy >= p.grid.xy)) { return; }
    // Same half-tile margin, inclusive pixel centers and 4x4 HZB footprint
    // as UE. Reduce the covered leaves directly from the matching raster depth.
    float2 tileMin = (float2(id.xy) - 0.5f) * float(p.grid.w);
    float2 tileMax = (float2(id.xy) + 1.5f) * float(p.grid.w);
    int2 pixelMin = int2(clamp(tileMin, 0.0f, float2(size)) + 0.5f);
    int2 pixelMax = min(int2(clamp(tileMax, 0.0f, float2(size)) - 0.5f), int2(size) - 1);
    int2 hzbMin = pixelMin >> 1;
    int2 hzbMax = max(pixelMin, pixelMax) >> 1;
    int2 mipXY = firstbithigh(hzbMax - hzbMin);
    int mip = max(max(mipXY.x, mipXY.y) - 1, 0);
    mip += any((hzbMax >> mip) - (hzbMin >> mip) > 3) ? 1 : 0;
    int2 low = (hzbMin >> mip) << (mip + 1);
    int2 high = min(((hzbMax >> mip) + 1) << (mip + 1), int2(size));
    float minDepth = 1.0f;
    if (p.grid.w == 16u && mip == 2) {
        int2 blkLow = max((low >> 3) - originBlock, int2(0));
        int2 blkHigh = min(((high + 7) >> 3) - originBlock, int2(18));
        for (int by = blkLow.y; by < blkHigh.y; ++by) {
            for (int bx = blkLow.x; bx < blkHigh.x; ++bx) {
                minDepth = min(minDepth, sConservativeDepthBlockMin[by][bx]);
            }
        }
    } else {
        minDepth = reduceDepthRectMin(depth, samp, low, high, invSize);
    }
    resolveUniform(p.currentDepthOut)[id.xy] = minDepth;
    if (p.historyDepthOut.index != 0xffffffffu) { resolveUniform(p.historyDepthOut)[id.xy] = minDepth; }
}

// UE GetSkySHDiffuseSimple uses the linear terms plus the packed constant,
// which includes the constant part of UE Y20. Metallic's convolved SH stores
// irradiance (pi times diffuse radiance) and uses Z-polar SH in a Y-up world.
float3 getSkySHDiffuseSimple(float3 direction, FogSkyLightParameters sky)
{
    float3 local = float3(sky.rotationCos * direction.x - sky.rotationSin * direction.z, direction.y,
        sky.rotationSin * direction.x + sky.rotationCos * direction.z);
    let sh = resolveUniform(sky.irradianceSH);
    // Y20 about world up equals -1/2 Y20 - sqrt(3)/2 Y22 in the stored basis.
    float3 upZonal = -0.5f * sh[6].rgb - 0.8660254038f * sh[8].rgb;
    float3 constant = SH::basis(0u, local) * sh[0].rgb - 0.3153915653f * upZonal;
    float3 diffuse = SH::basis(3u, local) * sh[3].rgb + SH::basis(1u, local) * sh[1].rgb +
        SH::basis(2u, local) * sh[2].rgb + constant;
    return max(0.0f, diffuse / SH::kPi);
}

void writeScattering(uint3 id, float4 value, VolumetricFogParams p)
{
    resolveUniform(p.scatteringOut)[id] = value;
    if (p.historyScatteringOut.index != 0xffffffffu) { resolveUniform(p.historyScatteringOut)[id] = value; }
}

float3 physicalSunIrradianceNoClouds(GPUAtmosphereParameters atmosphere,
    Texture2D<float4> transmittance, SamplerState linearClamp, float3 worldPosition)
{
    float4 observerPlanetBottom = atmosphere.observerPlanetBottom;
    float4 observerWorldTop = atmosphere.observerWorldTop;
    float3 positionKm = observerPlanetBottom.xyz + (worldPosition - observerWorldTop.xyz) * 0.001f;
    float3 direction = atmosphere.sunDirectionRadius.xyz;
    float4 source = atmosphere.sunIrradianceEnabled;
    bool aboveAtmosphere = false;
    float3 trans = Metallic.Atmosphere::transmittanceToSourceSampled(
        observerPlanetBottom.w, observerWorldTop.w, transmittance, linearClamp, positionKm, direction, aboveAtmosphere);
    if (aboveAtmosphere) {
        trans = Metallic.Atmosphere::integrateTransmittance(atmosphere, positionKm, direction);
    }
    return Metallic.Atmosphere::spectralToWorking(source.xyz * source.w * trans);
}

// Bit-exact unshadowed punctual light path for fast-path volumetric fog (avoids linking
// VirtualShadowMapWorld when worldShadowFaces is unbound).
float3 fogPunctualScatteringUnshadowed(ClusterLightGridParams grid, StructuredBuffer<ClusterLightData> lights,
    StructuredBuffer<ClusterLightGridCell> cells, StructuredBuffer<uint> indices, StructuredBuffer<uint> candidates,
    uint2 pixel, float sceneDepthMeters, float3 eyeMeters, float3 cellCm, float3 cameraVector,
    float cellRadius, float phaseG)
{
    ClusterLightGridLookup lookup = clusterLightGridLookup(grid, cells, pixel, sceneDepthMeters);
    float distanceBiasSqr = max(cellRadius, 1.0f);
    distanceBiasSqr *= distanceBiasSqr;
    float3 lightScattering = 0.0f;
    for (uint i = 0; i < lookup.count + clusterLightGridGlobalLightCount(grid); ++i) {
        uint index = i < lookup.count ? clusterLightGridLocalLightIndex(lookup, indices, candidates, i)
            : clusterLightGridGlobalLightIndex(grid, candidates, i - lookup.count);
        if (index >= grid.counts.y) { continue; }
        ClusterLightData light = lights[index];
        bool isSpotLight = light.directionType.w > 1.5f;
        float intensity = f16tof32(f32tof16(light.spot.w));
        if (intensity > 0.0f) {
            float3 toLight = (light.positionRange.xyz - eyeMeters) * 100.0f - cellCm;
            float distanceSqr = dot(toLight, toLight);
            float3 L = toLight * rsqrt(distanceSqr);
            float invRadius = light.positionRange.w > 0.0f ? rcp(max(0.00001f, light.positionRange.w * 100.0f)) : 0.0f;
            float radiusRatioSqr = distanceSqr * (invRadius * invRadius);
            float lightMask = saturate(1.0f - radiusRatioSqr * radiusRatioSqr);
            lightMask *= lightMask;
            if (isSpotLight) {
                float2 angles = fogSpotAngles(light.spot.xy);
                float cone = saturate((dot(L, -light.directionType.xyz) - angles.x) * angles.y);
                lightMask *= cone * cone;
            }
            lightMask = applyPunctualIESProfile(light, -L, lightMask);
            float lighting = rcp(distanceSqr + distanceBiasSqr);
            float combinedAttenuation = lighting * lightMask;
            float3 lightColor = light.colorIntensity.rgb * (light.colorIntensity.w * 10000.0f);
            float colorLength = length(lightColor);
            float3 dir = colorLength > 1e-8f ? lightColor * rcp(colorLength) : 0.0f;
            uint3 packedDir = uint3(dir * 1023.0f) & 1023u;
            lightColor = (colorLength / 1023.0f) * float3(packedDir);
            lightScattering += lightColor * (fogPhaseFunction(phaseG, dot(L, -cameraVector)) * combinedAttenuation * intensity);
        }
    }
    return lightScattering;
}

// LumenTranslucencyVolumeShared.ush::GetTranslucencyGIVolumeLighting(false)
// and the RotatedHGZonalHarmonic dot in VolumetricFog.usf.
float3 fogIndirectScattering(float3 translatedWorldPositionCm, float3 cameraVector, VolumetricFogParams p)
{
    // Project in camera-relative meters; UE's perspective clip W uses centimeters.
    ViewCameraConstants camera = p.current;
    camera.center.xyz -= camera.eye.xyz;
    camera.eye.xyz = 0.0f;
    Lumen.ScreenTraceProjection view = Lumen.makeScreenTraceProjection(camera,
        float2(p.indirectLight.rasterJitterX, p.indirectLight.rasterJitterY));
    float4 clip = Lumen.screenTraceWorldToClip(view, translatedWorldPositionCm * 0.01f);
    float2 uv = Lumen.screenTraceScreenUV(clip.xy / clip.w);
    float clipW = camera.upProjection.w > 0.5f ? clip.w : clip.w * 100.0f;
    float4 gridZ = p.indirectLight.gridZ;
    float slice = log2(clipW * gridZ.x + gridZ.y) * gridZ.z;
    // The physical texture can have padding after the last active slice.
    float z = min(slice, gridZ.w - 0.5f) / p.indirectLight.textureDepth;
    float3 volumeUV = float3(uv, z);
    float3 ambient = resolveUniform(p.indirectLight.ambient).SampleLevel(resolveUniform(p.sampler), volumeUV, 0).rgb;
    float3 directional = resolveUniform(p.indirectLight.directional).SampleLevel(resolveUniform(p.sampler), volumeUV, 0).rgb;
    Lumen.LumenTranslucencyVolumeSH sh = Lumen.decodeLumenTranslucencyVolumeSH(ambient, directional);
    // The volume's SH coefficients use the UE axes. Metallic -Z/X/Y map to UE X/Y/Z.
    float3 directionUE = float3(-cameraVector.z, cameraVector.x, cameraVector.y);
    float g = p.lightDirectionPhase.w;
    float4 rotatedHG = float4(1.0f, directionUE.y, directionUE.z, directionUE.x) * float4(1.0f, g, g, g);
    return max(float3(dot(sh.red, rotatedHG), dot(sh.green, rotatedHG), dot(sh.blue, rotatedHG)), 0.0f);
}

void scatterFogLight(uint3 id, bool physicalSun, bool fastPath)
{
    let p = getParameters<VolumetricFogParams>();
    if (any(id >= p.grid.xyz)) { return; }
    if (p.temporal.z != 0u) {
        float frontDepth = computeDepthFromZSlice(max(float(id.z) - 0.5f, 0.0f), p.gridZ.xyz);
        if (resolveUniform(p.currentDepth).Load(int3(id.xy, 0)) > reversedDeviceZ(frontDepth, p.current)) {
            writeScattering(id, 0.0f, p);
            return;
        }
    }
    FogCameraBasis curBasis = makeFogCameraBasis(p.current);
    float historyAlpha = p.distances.z;
    float3 historyUV = 0.0f;
    if (historyAlpha > 0.0f) {
        FogCameraBasis prevBasis = makeFogCameraBasis(p.previous);
        historyUV = computeHistoryVolumeUVFast(computeCellTranslatedWorldPositionFast(id, 0.5f, p, curBasis), p, prevBasis);
        if (p.temporal.z != 0u) {
            float3 cellFront = computeCellTranslatedWorldPositionFast(id, float3(0.5f, 0.5f, -0.5f), p, curBasis);
            float prevZ = dot(previousTranslatedPosition(cellFront, p), prevBasis.forward) * 100.0f;
            bool valid;
            historyUV.xy = fixupHistoryUV(historyUV.xy, reversedDeviceZ(prevZ, p.previous), p, valid);
            if (!valid) { historyAlpha = 0.0f; }
        }
    }
    if (any(historyUV < 0.0f) || any(historyUV >= 1.0f)) { historyAlpha = 0.0f; }
    bool needsSubVoxelJitter = p.lightGrid.index != 0xffffffffu ||
        (!fastPath && (p.cloudShadow.index != 0xffffffffu ||
            p.indirectLight.ambient.index != 0xffffffffu ||
            p.skyLight.clipmapCount > 0u));
    uint numSamples = (needsSubVoxelJitter && p.temporal.y != 0u && historyAlpha < 0.001f) ? p.temporal.w : 1u;
    float shadowFactor = p.shadow.index == 0xffffffffu ? 1.0f : resolveUniform(p.shadow).Load(int4(id, 0));
    float directScale = p.lightColorIntensity.w * shadowFactor;
    let linearClamp = resolveUniform(p.sampler);
    float3 light = 0.0f;
    for (uint sampleIndex = 0u; sampleIndex < numSamples; ++sampleIndex) {
        float3 offset = needsSubVoxelJitter ? frameJitterOffset(sampleIndex, p) : float3(0.5f, 0.5f, 0.5f);
        float3 cell = computeCellTranslatedWorldPositionFast(id, offset, p, curBasis);
        float3 cameraVector = curBasis.ortho ? curBasis.forward : normalize(cell);
        if (directScale > 0.0f) {
            float cosTheta = dot(p.lightDirectionPhase.xyz, -cameraVector);
            float phase = fogPhaseFunction(p.lightDirectionPhase.w, cosTheta);
            float3 irradiance = p.lightColorIntensity.rgb;
            if (physicalSun) {
                if (fastPath) {
                    irradiance = physicalSunIrradianceNoClouds(resolveUniform(p.atmosphereParameters)[0],
                        resolveUniform(p.transmittance), linearClamp, p.current.eye.xyz + cell * 0.01f);
                } else {
                    irradiance = physicalCelestialIrradianceSampled(resolveUniform(p.atmosphereParameters)[0],
                        resolveUniform(p.transmittance), linearClamp, p.cloudShadow, 0u, p.current.eye.xyz + cell * 0.01f);
                }
            }
            light += (irradiance * directScale) * phase;
        }
        if (fastPath) {
            if (p.skyLight.irradianceSH.index != 0xffffffffu) {
                float3 skyLighting = p.skyLight.environmentIntensity *
                    getSkySHDiffuseSimple(cameraVector * -p.lightDirectionPhase.w, p.skyLight);
                light += p.skyLight.volumetricScatteringIntensity * skyLighting;
            }
            if (p.lightGrid.index != 0xffffffffu) {
                float sceneDepthCm = computeDepthFromZSlice(max(float(id.z) + offset.z, 0.0f), p.gridZ.xyz);
                float cellRadius = length(cell - computeCellTranslatedWorldPositionFast(id + uint3(1, 1, 1), offset, p, curBasis));
                light += fogPunctualScatteringUnshadowed(resolveUniform(p.lightGrid)[0], resolveUniform(p.lights),
                    resolveUniform(p.lightCells), resolveUniform(p.lightIndices), resolveUniform(p.lightCandidates),
                    id.xy * p.grid.w, sceneDepthCm * 0.01f, p.current.eye.xyz, cell, cameraVector,
                    cellRadius, p.lightDirectionPhase.w);
            }
        } else {
            if (p.indirectLight.ambient.index != 0xffffffffu) {
                light += fogIndirectScattering(cell, cameraVector, p);
            } else if (p.skyLight.irradianceSH.index != 0xffffffffu) {
                float3 skyLighting = p.skyLight.environmentIntensity *
                    getSkySHDiffuseSimple(cameraVector * -p.lightDirectionPhase.w, p.skyLight);
                float visibility = Metallic.Fog::computeSkyVisibility(p.current.eye.xyz + cell * 0.01f,
                    p.skyLight.pageTable, p.skyLight.pageAtlas, p.skyLight.domains, p.sampler,
                    p.skyLight.maxOcclusionDistanceMeters, p.skyLight.clipmapCount);
                light += (visibility * p.skyLight.volumetricScatteringIntensity) * skyLighting;
            }
            if (p.lightGrid.index != 0xffffffffu) {
                float sceneDepthCm = computeDepthFromZSlice(max(float(id.z) + offset.z, 0.0f), p.gridZ.xyz);
                float cellRadius = length(cell - computeCellTranslatedWorldPositionFast(id + uint3(1, 1, 1), offset, p, curBasis));
                light += fogPunctualScattering(resolveUniform(p.lightGrid)[0], resolveUniform(p.lights),
                    resolveUniform(p.lightCells), resolveUniform(p.lightIndices), resolveUniform(p.lightCandidates),
                    p.worldShadowFaces, id.xy * p.grid.w, sceneDepthCm * 0.01f, p.current.eye.xyz, cell, cameraVector,
                    cellRadius, p.lightDirectionPhase.w);
            }
        }
    }
    light /= float(numSamples);
    float4 medium = resolveUniform(p.material).Load(int4(id, 0));
    // UE's default PROJECT_EXPFOG_MATCHES_VFOG=0 writes a constant to FP16 VBufferB.
    float3 emissive = (fastPath || p.localFog.emissive.index == 0xffffffffu) ? f16tof32(f32tof16(p.emissive.rgb)) :
        resolveUniform(p.localFog.emissive).Load(int4(id, 0)).rgb;
    float4 result = float4(light * medium.rgb + emissive, medium.a);
    if (historyAlpha > 0.0f) {
        float4 previous = resolveUniform(p.history).SampleLevel(linearClamp,
            min(historyUV, float3(volumeUVMax(p), 1.0f)), 0.0f);
        result = lerp(result, previous, historyAlpha);
    }
    writeScattering(id, select(asuint(result) >= 0x7f800000u, 0.0f, result), p);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void lightScattering(uint3 id : SV_DispatchThreadID)
{
    scatterFogLight(id, false, false);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void lightScatteringPhysicalSun(uint3 id : SV_DispatchThreadID)
{
    scatterFogLight(id, true, false);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void lightScatteringPhysicalSunFast(uint3 id : SV_DispatchThreadID)
{
    scatterFogLight(id, true, true);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void finalIntegration(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricFogParams>();
    if (any(id.xy >= p.grid.xy)) { return; }
    FogCameraBasis basis = makeFogCameraBasis(p.current);
    float3 accumulatedLighting = 0.0f;
    float accumulatedTransmittance = 1.0f;
    float3 previousSlice = computeCellTranslatedWorldPositionFast(uint3(id.xy, 0), float3(0.5f, 0.5f, 0.0f), p, basis);
    float accumulatedDepth = 0.0f;
    for (uint layerIndex = 0u; layerIndex < p.grid.z; ++layerIndex) {
        uint3 layer = uint3(id.xy, layerIndex);
        float4 source = resolveUniform(p.scattering).Load(int4(layer, 0));
        float3 position = computeCellTranslatedWorldPositionFast(layer, 0.5f, p, basis);
        float stepLength = length(position - previousSlice);
        previousSlice = position;
        float transmittance = exp(-source.w * stepLength);
        accumulatedDepth += stepLength;
        float fade = saturate(accumulatedDepth * p.distances.y);
        float3 integrated = fade * (source.rgb - source.rgb * transmittance) / max(source.w, 0.00001f);
        accumulatedLighting += integrated * accumulatedTransmittance;
        accumulatedTransmittance *= lerp(1.0f, transmittance, fade);
        resolveUniform(p.integratedOut)[layer] = float4(accumulatedLighting, accumulatedTransmittance);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compositeFog(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricFogParams>();
    uint2 size;
    resolveUniform(p.colorOut).GetDimensions(size.x, size.y);
    if (any(id.xy >= size)) { return; }
    float deviceZ = resolveUniform(p.depth).Load(int3(id.xy, 0));
    float nearZ = p.current.clipOrtho.x;
    float farZ = p.current.clipOrtho.y;
    float sceneDepth = 100.0f * (p.current.upProjection.w > 0.5f ? lerp(farZ, nearZ, deviceZ) :
        nearZ * farZ / (nearZ + deviceZ * (farZ - nearZ)));
    float zSlice = computeNormalizedZSlice(sceneDepth, p);
    float2 uv = (float2(id.xy) + 0.5f) / float2(p.grid.xy * p.grid.w);
    float4 fog = resolveUniform(p.integrated).SampleLevel(resolveUniform(p.sampler),
        float3(min(uv, volumeUVMax(p)), zSlice), 0.0f);
    fog = lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), fog, saturate((sceneDepth - p.distances.x) * 100000000.0f));
    float4 source = resolveUniform(p.sceneColor).Load(int3(id.xy, 0));
    float3 fogRadiance = p.preExposedHdr != 0u ? (fog.rgb * p.hdrPreExposure) : fog.rgb;
    float3 composed = fogRadiance + fog.a * source.rgb;
    if (p.preExposedHdr != 0u) {
        composed = min(max(composed, 0.0f), 65000.0f);
    }
    resolveUniform(p.colorOut)[id.xy] = float4(composed, source.a);
}
