#language slang 2026
module Clouds;

import AtmosphereTypes;
import ShaderCore;
import SimpleVolumetricCloud;

namespace Metallic.Clouds
{
public bool enabled(GPUAtmosphereParameters p)
{
    return p.cloudOptics.w > 0.5 && p.cloudLayer.z > 0.0 &&
        p.cloudLayer.w > 0.0 && p.cloudOptics.x > 0.0;
}

public bool voxelCloudEnabled(GPUAtmosphereParameters p)
{
    return p.voxelCloudMinKm.w > 0.0f;
}

float3 cloudWorldPositionKm(GPUAtmosphereParameters p, float3 planetPositionKm)
{
    return (planetPositionKm - p.observerPlanetBottom.xyz) + p.observerWorldTop.xyz * 0.001f;
}

// Return the signed entry and exit distances. The shadow atlas also needs to
// distinguish a ray entering behind its near plane from an empty column.
public bool voxelCloudIntersection(GPUAtmosphereParameters p, float3 position, float3 direction, out float2 range)
{
    float3 worldKm = cloudWorldPositionKm(p, position);
    range = float2(-1e30f, 1e30f);
    [unroll]
    for (uint axis = 0u; axis < 3u; ++axis) {
        float nearOffset = p.voxelCloudMinKm[axis] - worldKm[axis];
        float farOffset = p.voxelCloudMaxKm[axis] - worldKm[axis];
        if (direction[axis] == 0.0f) {
            if (nearOffset > 0.0f || farOffset < 0.0f) { return false; }
            continue;
        }
        float a = nearOffset / direction[axis];
        float b = farOffset / direction[axis];
        range.x = max(range.x, min(a, b));
        range.y = min(range.y, max(a, b));
    }
    return range.y > range.x;
}

uint hash(uint value)
{
    value ^= value >> 16; value *= 0x7feb352du;
    value ^= value >> 15; value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

float2 cloudSeedOffset(GPUAtmosphereParameters p)
{
    // Seed zero preserves the reference placement. Other seeds translate the same field.
    uint seed = hash(asuint(p.cloudAdvection.w));
    return float2(seed & 0xffffu, seed >> 16u) * (1.0f / 65536.0f);
}

public float3 voxelCloudLocalPositionKm(GPUAtmosphereParameters p, float3 planetPositionKm)
{
    return cloudWorldPositionKm(p, planetPositionKm) - p.voxelCloudMinKm.xyz;
}

public float voxelCloudExtinctionLocal(GPUAtmosphereParameters p, float3 localKm, float sampleSpanKm)
{
    float3 uv = localKm / (p.voxelCloudMaxKm.xyz - p.voxelCloudMinKm.xyz);
    if (any(uv < 0.0f) || any(uv > 1.0f)) { return 0.0f; }

    let volume = resolveUniform(ResourceHandle<Texture3D<float>>(p.voxelCloudResources.x));
    let clampSampler = resolveUniform(SamplerHandle(p.voxelCloudResources.y));
    float body = volume.SampleLevel(clampSampler, uv, 0.0f);
    if (body > 0.0f && p.cloudDetailSampling.x > 0.0f && p.cloudDetailSampling.y > 0.0f) {
        let noise = resolveUniform(ResourceHandle<Texture3D<float4>>(p.cloudShapeResources.z));
        let wrapSampler = resolveUniform(SamplerHandle(p.cloudShapeResources.w));
        // The moving volume already supplies material-local coordinates for both density bands.
        body = erodeCloudBillows(noise, wrapSampler, body, localKm.xzy, cloudSeedOffset(p), p.cloudDetailSampling.xy,
            sampleSpanKm);
    }
    return saturate(body * (p.cloudOptics.x * 0.001f * p.cloudLayer.w));
}

public float cloudNormalizedHeight(GPUAtmosphereParameters p, float3 planetPositionKm)
{
    float altitude = length(planetPositionKm) - p.observerPlanetBottom.w;
    return (altitude - p.cloudLayer.x) / (p.cloudLayer.y - p.cloudLayer.x);
}

float3 cloudShapeCoordinates(GPUAtmosphereParameters p, float3 cameraRelativeKm,
    out float3 fieldKm, out float2 seedOffset, out float3 wind)
{
    float3 worldKm = cameraRelativeKm + p.observerWorldTop.xyz * 0.001f;
    float periodKm = p.cloudAdvection.y;
    fieldKm = float3(worldKm.xz - p.cloudShapeTransform.xy, worldKm.y);
    float3 skyTexScale = float3(fieldKm.xy / periodKm + 0.5f, fieldKm.z / p.cloudShapeTransform.z);
    seedOffset = cloudSeedOffset(p);
    skyTexScale.xy += seedOffset;
    wind = float3(-p.cloudAdvection.xz / periodKm, 0.0f);
    return skyTexScale;
}

public float4 cloudConservativeDensity(GPUAtmosphereParameters p, float3 cameraRelativeKm, float h,
    float sampleSpanKm = 0.0f)
{
    float3 fieldKm, wind;
    float2 seedOffset;
    float3 skyTexScale = cloudShapeCoordinates(p, cameraRelativeKm, fieldKm, seedOffset, wind);
    return simpleCloudConservativeDensity(p.cloudShapeResources, skyTexScale, h, wind,
        p.cloudLayer.z - 0.7f, fieldKm, seedOffset, p.cloudDetailSampling, sampleSpanKm);
}

// UE material If_1 uses AEqualsB for abs(h - 0.5) <= EqualsThreshold.
public bool cloudMaterialContainsHeight(float h)
{
    return abs(h - 0.5f) <= 0.48f;
}

// View rays use the pixel area only when the procedural coordinate warp is minified.
public float cloudPixelExtinctionPerMeter(GPUAtmosphereParameters p, float3 planetPositionKm,
    float3 diagonalA, float3 diagonalB)
{
    float h = cloudNormalizedHeight(p, planetPositionKm);
    if (!cloudMaterialContainsHeight(h)) { return 0.0f; }
    float3 cameraRelativeKm = planetPositionKm - p.observerPlanetBottom.xyz;
    float3 fieldKm, wind;
    float2 seedOffset;
    float3 skyTexScale = cloudShapeCoordinates(p, cameraRelativeKm, fieldKm, seedOffset, wind);
    return simpleCloudPixelExtinction(p.cloudShapeResources, skyTexScale, h, wind, p.cloudLayer.z - 0.7f,
        p.cloudOptics.x * 0.001f * p.cloudLayer.w, length(cameraRelativeKm), diagonalA, diagonalB, p.cloudDetailSampling.yz);
}

public float cloudMaterialExtinction(GPUAtmosphereParameters p, float4 conservative, float cameraDistanceKm)
{
    float extinctionPerMetre = p.cloudOptics.x * 0.001f;
    return simpleCloudExtinction(conservative, extinctionPerMetre * p.cloudLayer.w, cameraDistanceKm);
}

// Called within an active cloud layer, where extinction and the shape textures are valid.
public float cloudExtinctionPerMeter(GPUAtmosphereParameters p, float3 planetPositionKm, float sampleSpanKm = 0.0f)
{
    if (voxelCloudEnabled(p)) {
        return voxelCloudExtinctionLocal(p, voxelCloudLocalPositionKm(p, planetPositionKm), sampleSpanKm);
    }

    float h = cloudNormalizedHeight(p, planetPositionKm);
    if (!cloudMaterialContainsHeight(h)) { return 0.0f; }
    float3 cameraRelativeKm = planetPositionKm - p.observerPlanetBottom.xyz;
    float4 conservative = cloudConservativeDensity(p, cameraRelativeKm, h, sampleSpanKm);
    return cloudMaterialExtinction(p, conservative, length(cameraRelativeKm));
}

public float density(GPUAtmosphereParameters p, float3 planetPositionKm, float sampleSpanKm = 0.0f)
{
    if (!enabled(p)) { return 0.0; }
    // The transport callers multiply dimensionless density by the authored extinction per km.
    return (cloudExtinctionPerMeter(p, planetPositionKm, sampleSpanKm) * 1000.0f) / p.cloudOptics.x;
}
float2 roots(float3 position, float3 direction, float radius)
{
    float b = dot(position, direction), r = length(position);
    float c = (r - radius) * (r + radius), discriminant = b * b - c;
    if (discriminant < 0.0) { return float2(-1.0); }
    float root = sqrt(max(discriminant, 0.0));
    float near = -b - root, far = -b + root;
    if (b < 0.0 && abs(far) > 1e-8) { near = c / far; }
    if (b > 0.0 && abs(near) > 1e-8) { far = c / near; }
    return float2(near, far);
}
// A local cloud has at most one interval. A ray can cross the spherical layer
// twice when it misses the solid planet. Negative pairs mean no interval.
public float4 intervals(GPUAtmosphereParameters p, float3 position, float3 direction, float maximumDistance)
{
    float4 result = float4(-1.0);
    if (!enabled(p) || maximumDistance <= 0.0) { return result; }
    if (voxelCloudEnabled(p)) {
        float2 range;
        if (!voxelCloudIntersection(p, position, direction, range)) { return result; }
        range = float2(max(range.x, 0.0f), min(range.y, maximumDistance));
        if (range.y > range.x) { result.xy = range; }
        return result;
    }

    float2 outer = roots(position, direction, p.observerPlanetBottom.w + p.cloudLayer.y);
    float begin = max(outer.x, 0.0), end = min(outer.y, maximumDistance);
    if (end <= begin || outer.y < 0.0) { return result; }
    float2 inner = roots(position, direction, p.observerPlanetBottom.w + p.cloudLayer.x);
    if (inner.y <= begin || inner.x >= end || inner.y < 0.0) { return float4(begin, end, -1.0, -1.0); }
    float firstEnd = min(end, inner.x), secondBegin = max(begin, inner.y);
    if (firstEnd > begin) { result.xy = float2(begin, firstEnd); }
    if (end > secondBegin) {
        if (result.x < 0.0) { result.xy = float2(secondBegin, end); }
        else { result.zw = float2(secondBegin, end); }
    }
    return result;
}
public float opticalDepth(GPUAtmosphereParameters p, float3 position, float3 direction,
    float maximumDistance = 1e9, uint samples = 16u)
{
    float4 ranges = intervals(p, position, direction, maximumDistance);
    float depth = 0.0;
    samples = clamp(samples, 1u, 64u);
    for (uint interval = 0u; interval < 2u; ++interval) {
        float begin = interval == 0u ? ranges.x : ranges.z;
        float end = interval == 0u ? ranges.y : ranges.w;
        if (begin < 0.0 || end <= begin) { continue; }
        float stepLength = (end - begin) / float(samples);
        for (uint step = 0u; step < samples; ++step) {
            depth += density(p, position + direction * (begin + (float(step) + 0.5) * stepLength), stepLength) * stepLength;
        }
    }
    return min(depth * p.cloudOptics.x, 80.0);
}
public float transmittance(GPUAtmosphereParameters p, float3 position, float3 direction,
    float maximumDistance = 1e9, uint samples = 16u)
{
    return exp(-opticalDepth(p, position, direction, maximumDistance, samples));
}
} // namespace Metallic.Clouds
