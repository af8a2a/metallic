module LumenScreenProbeFilter;

import ShaderCore;
import ParameterRoot;
import LumenAdaptiveProbes;
import LumenProbeMath;
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
import LumenProbeImportance;
#endif
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
import LumenScreenProbeWork;
#endif

using Metallic;
using Metallic.Lumen;

static const float kSpatialFilterMaxRadianceHitAngle = 10.0f * kLumenProbePi / 180.0f;
static const float kSpatialFilterPositionWeightScale = 1000.0f;

// Slang image format r11f_g11f_b10f, matching the UE default lighting data format.
typealias ProbeIrradianceImage = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 5>;

typealias SHDirectionalImage = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;

struct LumenScreenProbeFilterParams
{
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<RWStructuredBuffer<uint2>> probeOutput;
    ResourceHandle<StructuredBuffer<uint2>> probeInput;
    ResourceHandle<StructuredBuffer<LumenFilteredProbeRadiance>> inputRadiance;
    ResourceHandle<StructuredBuffer<float>> inputDistance;
    ResourceHandle<RWStructuredBuffer<LumenFilteredProbeRadiance>> outputRadiance;
    uint width;
    uint height;
    uint probeWidth;
    uint probeHeight;
    uint frameIndex;
    ResourceHandle<Texture2D<float2>> blueNoiseVec2;
    ResourceHandle<RWStructuredBuffer<float>> outputDistance;
    ResourceHandle<ProbeIrradianceImage> irradianceOutput;
    ResourceHandle<SHDirectionalImage> shDirectionalOutput;
    uint rayDirectionFrameIndex;
    ResourceHandle<StructuredBuffer<float4>> previousProbeExposure;
    float probeExposureFallback;
    float globalLightingFastUpdate;
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
    ResourceHandle<StructuredBuffer<uint>> probeWorkList;
    ResourceHandle<StructuredBuffer<uint>> probeWorkState;
#endif
#if defined(METALLIC_LUMEN_COMPACT_PROBE_ATLAS)
    ResourceHandle<StructuredBuffer<uint>> probeOrigins;
#endif
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
    ResourceHandle<StructuredBuffer<uint>> structuredRayInfo;
#endif
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    ResourceHandle<StructuredBuffer<uint>> probeTraceMoving;
    ResourceHandle<RWStructuredBuffer<float>> compositedProbeMoving;
    ResourceHandle<RWStructuredBuffer<float>> probeMoving;
#endif
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
    ResourceHandle<StructuredBuffer<float>> probeDisocclusion;
#endif
};

#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
bool resolveFilterProbeIndex(LumenScreenProbeFilterParams params, uint3 group, out uint probeIndex)
{
    return resolveLumenActiveProbe(group, resolveUniform(params.probeWorkList),
        resolveUniform(params.probeWorkState), probeIndex);
}
#endif

[shader("compute")]
[numthreads(9, 1, 1)]
void lumenPlaceAdaptiveProbesMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenScreenProbeFilterParams params = getParameters<LumenScreenProbeFilterParams>();
    Texture2D<float4> position = resolveUniform(params.position);
    Texture2D<float4> normal = resolveUniform(params.normal);
    RWStructuredBuffer<uint2> probeOutput = resolveUniform(params.probeOutput);
    uint index = lumenProbeIndex(group.xy, lane.x, params.probeWidth);
    probeOutput[index] = placeLumenAdaptiveProbe(group.xy, lane.x, uint2(params.width, params.height),
        uint2(params.probeWidth, params.probeHeight), position, normal, params.frameIndex);
}

#if defined(METALLIC_LUMEN_JITTER_PROBE_DIRECTIONS)
static const uint kRaysPerProbe = kLumenProbeGatherResolution * kLumenProbeGatherResolution;
static const uint kTraceSamples = kLumenProbeTraceResolution * kLumenProbeTraceResolution;
static const float kCompositeWeightQuantizeScale = 4096.0f;
groupshared uint sharedLightingR[kRaysPerProbe];
groupshared uint sharedLightingG[kRaysPerProbe];
groupshared uint sharedLightingB[kRaysPerProbe];
groupshared uint sharedWeightSum[kRaysPerProbe];
groupshared uint sharedMinHitDistance[kRaysPerProbe];
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
groupshared uint sharedMoving[kRaysPerProbe];

float quantizeProbeMoving(float value)
{
    // UE uses R8 UNORM for both the scattered texels and the reduced probes.
    return round(saturate(value) * 255.0f) / 255.0f;
}
#endif

// UE6 ScreenProbeCompositeTracesWithScatterCS.
[shader("compute")]
[numthreads(kLumenProbeTraceResolution, kLumenProbeTraceResolution, 1)]
void lumenCompositeScreenProbesMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenScreenProbeFilterParams params = getParameters<LumenScreenProbeFilterParams>();
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
    uint probeIndex;
    if (!resolveFilterProbeIndex(params, group, probeIndex)) { return; }
#else
    uint probeIndex = lumenProbeIndex(group.xy, group.z, params.probeWidth);
#endif
    uint traceAddress = lumenProbeTraceAddress(probeIndex, lane.xy);
    bool writeGather = all(lane.xy < kLumenProbeGatherResolution);
    uint gatherThread = lane.y * kLumenProbeGatherResolution + lane.x;
    uint address = lumenProbeGatherAddress(probeIndex, lane.xy);
    RWStructuredBuffer<LumenFilteredProbeRadiance> radiance = resolveUniform(params.outputRadiance);
    RWStructuredBuffer<float> distance = resolveUniform(params.outputDistance);
    uint2 probePixel = resolveUniform(params.probeInput)[probeIndex];
#if !defined(METALLIC_LUMEN_ACTIVE_PROBES)
    if (probePixel.x == kLumenInvalidProbe) {
        if (writeGather) {
            radiance[address] = makeLumenFilteredProbeRadiance(0.0f, 0.0f);
            distance[address] = -1.0f;
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
            resolveUniform(params.compositedProbeMoving)[address] = 0.0f;
#endif
        }
        return;
    }
#endif

    // Metallic stores unencoded meters; +infinity distinguishes a gather bin with no valid ray.
    const uint emptyDistance = 0x7f800000u;
    if (writeGather) {
        sharedLightingR[gatherThread] = 0u;
        sharedLightingG[gatherThread] = 0u;
        sharedLightingB[gatherThread] = 0u;
        sharedWeightSum[gatherThread] = 0u;
        sharedMinHitDistance[gatherThread] = emptyDistance;
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
        sharedMoving[gatherThread] = 0u;
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    float preExposure = lumenProbePreExposure(params.previousProbeExposure, params.probeExposureFallback);
    float hitDistance = resolveUniform(params.inputDistance)[traceAddress];
    if (hitDistance >= 0.0f) {
        Texture2D<float2> noise = resolveUniform(params.blueNoiseVec2);
        uint2 screenTileCoord = lumenScreenTileCoord(probePixel, uint2(params.probeWidth, params.probeHeight), params.frameIndex);
        uint rayDirectionFrameIndex = params.rayDirectionFrameIndex;
        float2 probeTexelCenter = lumenProbeBlueNoiseVec2(noise, screenTileCoord, rayDirectionFrameIndex);
#if defined(METALLIC_LUMEN_STRUCTURED_IMPORTANCE_SAMPLING)
        uint rayInfo = resolveUniform(params.structuredRayInfo)[traceAddress];
        uint2 rayTexelCoord;
        uint rayLevel;
        lumenUnpackProbeRayInfo(rayInfo, rayTexelCoord, rayLevel);
        uint mipSize = lumenProbeRayMipSize(rayLevel);
#else
        uint2 rayTexelCoord = lane.xy;
        const uint mipSize = kLumenProbeTraceResolution;
#endif
        float2 gatherTexelCoord = (float2(rayTexelCoord) + probeTexelCenter) * kLumenProbeGatherResolution / mipSize - 0.5f;
        float2 random = lumenProbeBlueNoiseVec2(noise, screenTileCoord, rayDirectionFrameIndex + 63u / 2u);
        int2 quantizedCoord = int2(floor(gatherTexelCoord)) +
            select(frac(gatherTexelCoord) < random, int2(0), int2(1));
        uint2 gatherCoord = wrapOctahedralBorder(uint2(quantizedCoord + 1), kLumenProbeGatherResolution + 2u, 1u);
        uint dest = gatherCoord.y * kLumenProbeGatherResolution + gatherCoord.x;
        float sampleWeight = float(kLumenProbeGatherResolution) / mipSize * kLumenProbeGatherResolution / mipSize;
        // Scattering reads the raw trace payload. Its alpha is consumed by trace scheduling.
        let traceRadiance = resolveUniform(ResourceHandle<StructuredBuffer<float4>>(params.inputRadiance.index));
        float3 lighting = traceRadiance[traceAddress].xyz * preExposure;
        uint3 quantizedLighting = lumenQuantizeProbeLighting(lighting * sampleWeight, kTraceSamples);
        InterlockedAdd(sharedLightingR[dest], quantizedLighting.x);
        InterlockedAdd(sharedLightingG[dest], quantizedLighting.y);
        InterlockedAdd(sharedLightingB[dest], quantizedLighting.z);
        // Max mipSize is 64 (6-bit ray coord), so min sampleWeight is 1/4096 and every weight is 4^-k.
        const uint quantizedWeight = uint(sampleWeight * kCompositeWeightQuantizeScale);
        InterlockedAdd(sharedWeightSum[dest], quantizedWeight);
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
        if (resolveUniform(params.probeTraceMoving)[traceAddress] != 0u) {
            InterlockedAdd(sharedMoving[dest], quantizedWeight);
        }
#endif
        InterlockedMin(sharedMinHitDistance[dest], asuint(hitDistance));
    }
    GroupMemoryBarrierWithGroupSync();

    if (!writeGather) { return; }
    uint3 sum = uint3(sharedLightingR[gatherThread], sharedLightingG[gatherThread], sharedLightingB[gatherThread]);
    const float invWeightQuantizeScale = 1.0f / kCompositeWeightQuantizeScale;
    const float weightSum = float(sharedWeightSum[gatherThread]) * invWeightQuantizeScale;
    const bool anySampleValid = weightSum > 0.0f;
    float3 compositedLighting = lumenDecodeProbeLighting(sum, kTraceSamples) / preExposure;
    compositedLighting /= anySampleValid ? weightSum : 1.0f;
    radiance[address] = makeLumenFilteredProbeRadiance(compositedLighting, 0.0f);
    uint minDistance = sharedMinHitDistance[gatherThread];
    distance[address] = (anySampleValid && minDistance != emptyDistance) ? asfloat(minDistance) : -1.0f;
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    resolveUniform(params.compositedProbeMoving)[address] = quantizeProbeMoving(float(sharedMoving[gatherThread]) * invWeightQuantizeScale);
#endif
}

#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
groupshared float sharedTexelMoving[kRaysPerProbe * 4u];

// UE 5.7.4 ScreenProbeCalculateMovingCS, operating on linear atlas addresses.
[shader("compute")]
[numthreads(kLumenProbeGatherResolution, kLumenProbeGatherResolution, 1)]
void lumenReduceScreenProbeMotionMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID, uint threadIndex : SV_GroupIndex)
{
    const LumenScreenProbeFilterParams params = getParameters<LumenScreenProbeFilterParams>();
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
    uint probeIndex;
    if (!resolveFilterProbeIndex(params, group, probeIndex)) { return; }
#else
    const uint probeIndex = lumenProbeIndex(group.xy, group.z, params.probeWidth);
#endif
    sharedTexelMoving[threadIndex] = resolveUniform(params.compositedProbeMoving)[lumenProbeGatherAddress(probeIndex, lane.xy)];
    GroupMemoryBarrierWithGroupSync();
    uint numValuesToAccumulate = kRaysPerProbe;
    uint offset = 0u;
    while (numValuesToAccumulate > 1u) {
        const uint threadBaseIndex = threadIndex * 4u;
        if (threadBaseIndex < numValuesToAccumulate) {
            float value = sharedTexelMoving[threadBaseIndex + offset];
            if (threadBaseIndex + 1u < numValuesToAccumulate) { value += sharedTexelMoving[threadBaseIndex + 1u + offset]; }
            if (threadBaseIndex + 2u < numValuesToAccumulate) { value += sharedTexelMoving[threadBaseIndex + 2u + offset]; }
            if (threadBaseIndex + 3u < numValuesToAccumulate) { value += sharedTexelMoving[threadBaseIndex + 3u + offset]; }
            sharedTexelMoving[threadIndex + offset + numValuesToAccumulate] = value;
        }
        offset += numValuesToAccumulate;
        numValuesToAccumulate = (numValuesToAccumulate + 3u) / 4u;
        GroupMemoryBarrierWithGroupSync();
    }
    if (threadIndex == 0u) {
        const float probeMoving = sharedTexelMoving[offset] / float(kRaysPerProbe);
        resolveUniform(params.probeMoving)[probeIndex] = quantizeProbeMoving(probeMoving);
    }
}
#endif
#endif

// UE 5.7.4 FastMathThirdParty.ush:108.
float probeAcosFast(float inputValue)
{
    float x = abs(inputValue);
    float result = -0.156583f * x + (0.5f * kLumenProbePi);
    result *= sqrt(1.0f - x);
    return inputValue >= 0.0f ? result : kLumenProbePi - result;
}

float getFilterPositionWeight(float probeDepth, float sceneDepth)
{
    float depthDifference = abs(probeDepth - sceneDepth);
    float relativeDepthDifference = depthDifference / sceneDepth;
    return exp2(-kSpatialFilterPositionWeightScale * (relativeDepthDifference * relativeDepthDifference));
}

// UE6 GatherNeighborRadiance without adaptive neighbor search or extra AO.
void gatherNeighborRadiance(int2 neighborTile, uint2 probeSize, uint2 ray, float4 receiver, float3 coneDirection,
    float hitDistance, bool relaxAngleWeight, StructuredBuffer<uint2> probes, Texture2D<float4> position,
    StructuredBuffer<LumenFilteredProbeRadiance> inputRadiance, StructuredBuffer<float> inputDistance,
    inout float3 totalRadiance, inout float totalWeight)
{
    if (any(neighborTile < 0) || any(neighborTile >= int2(probeSize))) {
        return;
    }
#if defined(METALLIC_LUMEN_COMPACT_PROBE_ATLAS)
    uint neighborIndex = lumenPackedUniformProbeIndex(uint2(neighborTile), probeSize.x);
#else
    uint neighborIndex = lumenProbeIndex(uint2(neighborTile), 0u, probeSize.x);
#endif
    uint2 neighborPixel = probes[neighborIndex];
    if (neighborPixel.x == kLumenInvalidProbe) {
        return;
    }

    float4 neighbor = position.Load(int3(neighborPixel, 0));
    float positionWeight = getFilterPositionWeight(neighbor.w, receiver.w);
    if (positionWeight <= 0.0f) {
        return;
    }

    uint neighborAddress = lumenProbeGatherAddress(neighborIndex, ray);
    float neighborRadianceDepth = inputDistance[neighborAddress];
    if (neighborRadianceDepth < 0.0f) {
        return;
    }
    float angleWeight = 1.0f;
    if (!relaxAngleWeight) {
        if (hitDistance >= 0.0f) {
            neighborRadianceDepth = min(neighborRadianceDepth, hitDistance);
        }
        float3 neighborHitPosition = neighbor.xyz + coneDirection * neighborRadianceDepth;
        float3 toNeighborHit = neighborHitPosition - receiver.xyz;
        // Coincident endpoints have no direction. Constrain the cosine to the domain of sqrt in acosFast.
        float neighborHitLength = length(toNeighborHit);
        if (neighborHitLength == 0.0f) {
            return;
        }
        float neighborAngle = probeAcosFast(clamp(dot(toNeighborHit, coneDirection) / neighborHitLength, -1.0f, 1.0f));
        angleWeight = 1.0f - saturate(neighborAngle / kSpatialFilterMaxRadianceHitAngle);
    }
    float weight = positionWeight * angleWeight;
    totalRadiance += unpackLumenFilteredProbeRadiance(inputRadiance[neighborAddress]) * weight;
    totalWeight += weight;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenFilterScreenProbesMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    LumenScreenProbeFilterParams params = getParameters<LumenScreenProbeFilterParams>();
    StructuredBuffer<uint2> probes = resolveUniform(params.probeInput);
    RWStructuredBuffer<LumenFilteredProbeRadiance> outputRadiance = resolveUniform(params.outputRadiance);
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
    uint probeIndex;
    if (!resolveFilterProbeIndex(params, group, probeIndex)) { return; }
#else
    uint probeIndex = lumenProbeIndex(group.xy, group.z, params.probeWidth);
#endif
    uint address = lumenProbeGatherAddress(probeIndex, lane.xy);
    uint2 probePixel = probes[probeIndex];
#if !defined(METALLIC_LUMEN_ACTIVE_PROBES)
    if (probePixel.x == kLumenInvalidProbe) {
        outputRadiance[address] = makeLumenFilteredProbeRadiance(0.0f, 0.0f);
        return;
    }
#endif

    Texture2D<float4> position = resolveUniform(params.position);
    StructuredBuffer<LumenFilteredProbeRadiance> inputRadiance = resolveUniform(params.inputRadiance);
    StructuredBuffer<float> inputDistance = resolveUniform(params.inputDistance);
    float4 receiver = position.Load(int3(probePixel, 0));
#if defined(METALLIC_LUMEN_JITTER_PROBE_DIRECTIONS)
    uint2 screenTileCoord = lumenScreenTileCoord(probePixel, uint2(params.probeWidth, params.probeHeight), params.frameIndex);
    float2 probeTexelCenter = lumenProbeBlueNoiseVec2(resolveUniform(params.blueNoiseVec2), screenTileCoord,
        params.rayDirectionFrameIndex);
#else
#if defined(METALLIC_LUMEN_COMPACT_PROBE_ATLAS)
    uint2 screenTileCoord = lumenProbeTileForIndex(resolveUniform(params.probeOrigins)[probeIndex], params.probeWidth);
#elif defined(METALLIC_LUMEN_ACTIVE_PROBES)
    uint2 screenTileCoord = lumenProbeTileForIndex(probeIndex, params.probeWidth);
#else
    uint2 screenTileCoord = group.xy;
#endif
    float2 probeTexelCenter = 0.5f;
#endif
    float3 coneDirection = lumenEquiAreaSphericalMapping((float2(lane.xy) + probeTexelCenter) / float(kLumenProbeGatherResolution));
    float hitDistance = inputDistance[address];
    LumenFilteredProbeRadiance trace = inputRadiance[address];
    float3 totalRadiance = hitDistance >= 0.0f ? unpackLumenFilteredProbeRadiance(trace) : float3(0.0f);
    float totalWeight = hitDistance >= 0.0f ? 1.0f : 0.0f;
    bool relaxAngleWeight = params.globalLightingFastUpdate > 0.25f;
    bool strongFilter = params.globalLightingFastUpdate > 0.5f;
#if defined(METALLIC_LUMEN_PROBE_DISOCCLUSION)
    if (resolveUniform(params.probeDisocclusion)[probeIndex] > 0.5f) {
        relaxAngleWeight = true;
    }
#endif
#if defined(METALLIC_LUMEN_FAST_LIGHTING_UPDATE)
    if (resolveUniform(params.probeMoving)[probeIndex] > 0.01f) {
        strongFilter = true;
        relaxAngleWeight = true;
    }
#endif

    const int2 offsets[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
    [loop]
    for (uint offsetIndex = 0u; offsetIndex < 4u; ++offsetIndex) {
        gatherNeighborRadiance(int2(screenTileCoord) + offsets[offsetIndex], uint2(params.probeWidth, params.probeHeight),
            lane.xy, receiver, coneDirection, hitDistance, relaxAngleWeight, probes, position, inputRadiance, inputDistance,
            totalRadiance, totalWeight);
    }
    if (strongFilter) {
        const int2 movingOffsets[8] = {int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2),
            int2(-1, 1), int2(1, 1), int2(-1, -1), int2(1, -1)};
        [loop]
        for (uint offsetIndex = 0u; offsetIndex < 8u; ++offsetIndex) {
            gatherNeighborRadiance(int2(screenTileCoord) + movingOffsets[offsetIndex], uint2(params.probeWidth, params.probeHeight),
                lane.xy, receiver, coneDirection, hitDistance, relaxAngleWeight, probes, position, inputRadiance, inputDistance,
                totalRadiance, totalWeight);
        }
    }
    if (totalWeight > 0.0f) {
        totalRadiance /= totalWeight;
    }

    // Float32 storage preserves the radiance without the UE low-precision atlas's blue-noise rounding.
#if defined(METALLIC_LUMEN_COMPACT_FILTERED_RADIANCE)
    outputRadiance[address] = makeLumenFilteredProbeRadiance(totalRadiance, 0.0f);
#else
    outputRadiance[address] = makeLumenFilteredProbeRadiance(totalRadiance, trace.w);
#endif
}

#if defined(METALLIC_LUMEN_JITTER_PROBE_DIRECTIONS)
static const uint kNumLightingSHCoefficients = 9u;
groupshared float sharedSHBasisFunctions[kRaysPerProbe][kNumLightingSHCoefficients];
groupshared float4 sharedLightingRadiance[kRaysPerProbe];
groupshared float sharedSums[kNumLightingSHCoefficients * 4u];

// UE 5.7.4 ScreenProbeConvertToIrradianceCS, shared-memory SH reduction.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenConvertScreenProbesToIrradianceMain(uint3 group : SV_GroupID, uint3 lane : SV_GroupThreadID,
    uint threadIndex : SV_GroupIndex)
{
    LumenScreenProbeFilterParams params = getParameters<LumenScreenProbeFilterParams>();
#if defined(METALLIC_LUMEN_ACTIVE_PROBES)
    uint probeIndex;
    if (!resolveFilterProbeIndex(params, group, probeIndex)) { return; }
#else
    uint probeIndex = lumenProbeIndex(group.xy, group.z, params.probeWidth);
#endif
#if defined(METALLIC_LUMEN_COMPACT_PROBE_ATLAS)
    uint2 probeCoord = lumenPackedProbeAtlasCoord(probeIndex, params.probeWidth);
#else
    uint2 probeCoord = lumenProbeAtlasCoord(probeIndex, params.probeWidth);
#endif
#if defined(METALLIC_LUMEN_IRRADIANCE_SH3)
#if defined(METALLIC_LUMEN_COMPACT_PROBE_ATLAS)
    uint atlasWidth = params.probeWidth;
#else
    uint atlasWidth = params.probeWidth * kLumenProbeSlotsPerTileAxis;
#endif
    SHDirectionalImage directionalOutput = resolveUniform(params.shDirectionalOutput);
#else
    uint2 outputCoord = probeCoord * kLumenIrradianceProbeWithBorderResolution + lane.xy;
#endif
    ProbeIrradianceImage irradianceOutput = resolveUniform(params.irradianceOutput);
    const uint2 probePixel = resolveUniform(params.probeInput)[probeIndex];
#if !defined(METALLIC_LUMEN_ACTIVE_PROBES)
    if (probePixel.x == kLumenInvalidProbe) {
#if defined(METALLIC_LUMEN_IRRADIANCE_SH3)
        if (threadIndex == 0u) { irradianceOutput[probeCoord] = 0.0f; }
        if (threadIndex < 6u) { directionalOutput[probeCoord + uint2(threadIndex * atlasWidth, 0u)] = 0.0f; }
#else
        irradianceOutput[outputCoord] = 0.0f;
#endif
        return;
    }
#endif

    float2 probeUV = (float2(lane.xy) + 0.5f) / float(kLumenProbeGatherResolution);
    ThreeBandSHVector basis = shBasisFunction3(lumenEquiAreaSphericalMapping(probeUV));
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        sharedSHBasisFunctions[threadIndex][i] = basis.v0[i];
        sharedSHBasisFunctions[threadIndex][i + 4u] = basis.v1[i];
    }
    sharedSHBasisFunctions[threadIndex][8] = basis.v2;
    uint address = lumenProbeGatherAddress(probeIndex, lane.xy);
    sharedLightingRadiance[threadIndex] = float4(unpackLumenFilteredProbeRadiance(resolveUniform(params.inputRadiance)[address]), 1.0f);
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex < kNumLightingSHCoefficients * 4u) {
        uint shCoefficientIndex = threadIndex % kNumLightingSHCoefficients;
        uint radianceCoefficientIndex = threadIndex % 4u;
        float sum = 0.0f;
        for (uint i = 0u; i < kRaysPerProbe; ++i) {
            float coefficient = radianceCoefficientIndex == 3u ? 1.0f : sharedSHBasisFunctions[i][shCoefficientIndex];
            sum += coefficient * sharedLightingRadiance[i][radianceCoefficientIndex];
        }
        sharedSums[radianceCoefficientIndex * kNumLightingSHCoefficients + shCoefficientIndex] = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    float normalizeWeight = 1.0f / sharedSums[3u * kNumLightingSHCoefficients];
#if defined(METALLIC_LUMEN_IRRADIANCE_SH3)
    if (threadIndex == 0u) {
        float3 ambientRGB = float3(sharedSums[0], sharedSums[kNumLightingSHCoefficients],
            sharedSums[2u * kNumLightingSHCoefficients]) * normalizeWeight;
        // Seed quantization from layout-invariant probePixel so compact and sparse atlases match bit-for-bit.
        irradianceOutput[probeCoord] = float4(lumenQuantizeForFloatRenderTarget(
            ambientRGB, int3(probePixel, params.frameIndex & 7u), kLumenR11G11B10QuantizationError), 0.0f);
    }
    if (threadIndex < 3u) {
        uint i = threadIndex * kNumLightingSHCoefficients;
        float4 directionalSH0 = float4(sharedSums[i + 1u], sharedSums[i + 2u], sharedSums[i + 3u], sharedSums[i + 4u]) * normalizeWeight;
        float4 directionalSH1 = float4(sharedSums[i + 5u], sharedSums[i + 6u], sharedSums[i + 7u], sharedSums[i + 8u]) * normalizeWeight;
        directionalOutput[probeCoord + uint2((threadIndex * 2u) * atlasWidth, 0u)] = directionalSH0;
        directionalOutput[probeCoord + uint2((threadIndex * 2u + 1u) * atlasWidth, 0u)] = directionalSH1;
    }
#else
    uint2 wrapped = wrapOctahedralBorder(lane.xy, kLumenIrradianceProbeWithBorderResolution, 1u);
    float2 irradianceProbeUV = (float2(wrapped) + 0.5f) / float(kLumenIrradianceProbeResolution);
    ThreeBandSHVector diffuseTransferSH = calcDiffuseTransferSH3(lumenEquiAreaSphericalMapping(irradianceProbeUV), 1.0f);
    float3 dotSH;
    [unroll]
    for (uint channel = 0u; channel < 3u; ++channel) {
        uint i = channel * kNumLightingSHCoefficients;
        float4 v0 = float4(sharedSums[i], sharedSums[i + 1u], sharedSums[i + 2u], sharedSums[i + 3u]) * normalizeWeight;
        float4 v1 = float4(sharedSums[i + 4u], sharedSums[i + 5u], sharedSums[i + 6u], sharedSums[i + 7u]) * normalizeWeight;
        float v2 = sharedSums[i + 8u] * normalizeWeight;
        dotSH[channel] = dot(v0, diffuseTransferSH.v0);
        dotSH[channel] += dot(v1, diffuseTransferSH.v1);
        dotSH[channel] += v2 * diffuseTransferSH.v2;
    }
    float3 irradiance = 4.0f * kLumenProbePi * dotSH;
    irradianceOutput[outputCoord] = float4(lumenQuantizeForFloatRenderTarget(
        irradiance, int3(probePixel * kLumenIrradianceProbeWithBorderResolution + lane.xy, params.frameIndex & 7u),
        kLumenR11G11B10QuantizationError), 0.0f);
#endif
}
#endif
