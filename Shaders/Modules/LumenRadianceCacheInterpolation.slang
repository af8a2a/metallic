module LumenRadianceCacheInterpolation;

import LumenProbeMath;
import LumenRadianceCache;

namespace Metallic.Lumen
{
public struct LumenRadianceCacheInputs
{
    public StructuredBuffer<uint> indirection;
    public StructuredBuffer<LumenRadianceCacheClipmap> clipmaps;
    public Texture2D<float4> radiance;
    public SamplerState sampler;
};

public struct LumenRadianceCacheCoverage
{
    public float minTraceDistance;
    public bool valid;
    uint clipmapIndex;
    uint3 corner;
    float3 lerpAlphas;
    uint probeIndices[8];
};

// UE6 LumenRadianceCacheCommon.ush:54-70 and LumenRadianceCacheInterpolation.ush:197,381.
// An incomplete neighborhood can occur at the physical atlas limit and cannot cap geometry tracing.
public LumenRadianceCacheCoverage getLumenRadianceCacheCoverageWithClipmapBias(
    LumenRadianceCacheInputs inputs, float3 worldPosition, uint clipmapBias)
{
    LumenRadianceCacheCoverage coverage = {};
    coverage.minTraceDistance = 100000.0f;
    uint clipmapCount = inputs.clipmaps[0].layout.y;
    uint clipmapIndex = lumenRadianceClipmapForPosition(worldPosition, inputs.clipmaps, 0.0f);
    if (clipmapIndex >= clipmapCount) {
        return coverage;
    }
    clipmapIndex = min(clipmapIndex + clipmapBias, clipmapCount - 1u);

    LumenRadianceCacheClipmap clipmap = inputs.clipmaps[clipmapIndex];
    float3 cornerProbeCoordFloat = lumenRadianceProbeCoordFloat(worldPosition, clipmap) - 0.5f;
    int3 cornerInt = int3(floor(cornerProbeCoordFloat));
    if (any(cornerInt < 0) || any(cornerInt + 1 >= int(clipmap.layout.x))) {
        return coverage;
    }
    coverage.clipmapIndex = clipmapIndex;
    coverage.corner = uint3(cornerInt);
    coverage.lerpAlphas = frac(cornerProbeCoordFloat);

    uint maxNumProbes = lumenRadianceMaxProbes(clipmap);
    for (uint index = 0u; index < 8u; ++index) {
        uint3 offset = uint3(index >> 2u, (index >> 1u) & 1u, index & 1u);
        uint address = lumenRadianceIndirectionAddress(coverage.corner + offset, clipmapIndex, clipmap.layout.x, clipmapCount);
        uint probeIndex = inputs.indirection[address];
        if (probeIndex >= maxNumProbes) {
            return coverage;
        }
        coverage.probeIndices[index] = probeIndex;
    }

    float cellOcclusionDistance = clipmap.cornerAndCellSize.w * sqrt(3.0f);
    coverage.minTraceDistance = clipmap.traceSettings.x + cellOcclusionDistance;
    coverage.valid = true;
    return coverage;
}

public LumenRadianceCacheCoverage getLumenRadianceCacheCoverage(LumenRadianceCacheInputs inputs, float3 worldPosition)
{
    return getLumenRadianceCacheCoverageWithClipmapBias(inputs, worldPosition, 0u);
}

// UE 5.7.4 Common.ush RayIntersectSphere, far intersection.
float radianceCacheRaySphereExit(float3 rayOrigin, float3 rayDirection, float3 sphereCenter, float sphereRadius)
{
    float3 localPosition = rayOrigin - sphereCenter;
    float localPositionSqr = dot(localPosition, localPosition);
    float3 quadraticCoef;
    quadraticCoef.x = dot(rayDirection, rayDirection);
    quadraticCoef.y = 2.0f * dot(rayDirection, localPosition);
    quadraticCoef.z = localPositionSqr - sphereRadius * sphereRadius;
    float discriminant = quadraticCoef.y * quadraticCoef.y - 4.0f * quadraticCoef.x * quadraticCoef.z;
    float intersection = -1.0f;
    if (discriminant >= 0.0f) {
        float sqrtDiscriminant = sqrt(discriminant);
        intersection = (-quadraticCoef.y + sqrtDiscriminant) / (2.0f * quadraticCoef.x);
    }
    return intersection;
}

// UE6 LumenRadianceCacheInterpolation.ush:269-311: pow2 mask/shift atlas addressing with hoisted invariants.
float3 sampleRadianceCacheProbeWithParallaxCorrection(LumenRadianceCacheInputs inputs, LumenRadianceCacheClipmap clipmap,
    uint3 probeCoord, uint probeIndex, float3 worldPosition, float3 worldDirection, float reprojectionRadius,
    uint atlasXMask, uint atlasXShift, float2 invAtlasProbes, float2 uvScaleBias)
{
    float3 probeWorldPosition = lumenRadianceProbeWorldPosition(probeCoord, clipmap);
    float t = radianceCacheRaySphereExit(worldPosition, worldDirection, probeWorldPosition, reprojectionRadius);
    float3 intersectionPosition = worldPosition + worldDirection * t;
    float3 reprojectedDirection = intersectionPosition - probeWorldPosition;
    float correctionFactor = t * t / (reprojectionRadius * dot(reprojectedDirection, worldDirection));

    float2 probeUV = lumenInverseEquiAreaSphericalMapping(reprojectedDirection);
    float2 probeAtlasBaseUV = float2(probeIndex & atlasXMask, probeIndex >> atlasXShift) * invAtlasProbes;
    float2 finalProbeUV = probeUV * uvScaleBias.x + uvScaleBias.y;
    float2 probeAtlasUV = probeAtlasBaseUV + finalProbeUV * invAtlasProbes;
    float3 radiance = inputs.radiance.SampleLevel(inputs.sampler, probeAtlasUV, 0.0f).xyz;
    return radiance * correctionFactor;
}

// UE6 LumenRadianceCacheInterpolation.ush:418-505, trilinear interpolation with hoisted UV/atlas invariants
// and post-interpolation pre-exposure scaling.
public float3 sampleLumenRadianceCache(LumenRadianceCacheInputs inputs, LumenRadianceCacheCoverage coverage,
    float3 worldPosition, float3 worldDirection, float preExposureScale)
{
    LumenRadianceCacheClipmap clipmap = inputs.clipmaps[coverage.clipmapIndex];
    uint3 corner = coverage.corner;
    float reprojectionRadius = clipmap.traceSettings.z * clipmap.traceSettings.x;
    uint probeResolution = clipmap.layout.z;
    uint finalProbeResolution = probeResolution + 2u;
    uint atlasProbesX = clipmap.layout.w;
    uint atlasProbesY = lumenRadianceAtlasProbesY(clipmap);
    uint atlasXMask = atlasProbesX - 1u;
    uint atlasXShift = uint(firstbithigh(atlasProbesX));
    float2 invAtlasProbes = 1.0f / float2(float(atlasProbesX), float(atlasProbesY));
    float2 uvScaleBias = float2(float(probeResolution), 1.0f) / float(finalProbeResolution);

    float3 sample000 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(0, 0, 0),
        coverage.probeIndices[0], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample001 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(0, 0, 1),
        coverage.probeIndices[1], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample010 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(0, 1, 0),
        coverage.probeIndices[2], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample011 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(0, 1, 1),
        coverage.probeIndices[3], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample100 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(1, 0, 0),
        coverage.probeIndices[4], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample101 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(1, 0, 1),
        coverage.probeIndices[5], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample110 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(1, 1, 0),
        coverage.probeIndices[6], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);
    float3 sample111 = sampleRadianceCacheProbeWithParallaxCorrection(inputs, clipmap, corner + uint3(1, 1, 1),
        coverage.probeIndices[7], worldPosition, worldDirection, reprojectionRadius, atlasXMask, atlasXShift, invAtlasProbes, uvScaleBias);

    float3 lerpAlphas = coverage.lerpAlphas;
    float3 zLerp00 = lerp(sample000, sample001, lerpAlphas.z);
    float3 zLerp01 = lerp(sample010, sample011, lerpAlphas.z);
    float3 zLerp10 = lerp(sample100, sample101, lerpAlphas.z);
    float3 zLerp11 = lerp(sample110, sample111, lerpAlphas.z);
    float3 yLerp0 = lerp(zLerp00, zLerp01, lerpAlphas.y);
    float3 yLerp1 = lerp(zLerp10, zLerp11, lerpAlphas.y);
    return lerp(yLerp0, yLerp1, lerpAlphas.x) * preExposureScale;
}

public float3 sampleLumenRadianceCache(LumenRadianceCacheInputs inputs, LumenRadianceCacheCoverage coverage,
    float3 worldPosition, float3 worldDirection)
{
    return sampleLumenRadianceCache(inputs, coverage, worldPosition, worldDirection, 1.0f);
}
} // namespace Metallic.Lumen
