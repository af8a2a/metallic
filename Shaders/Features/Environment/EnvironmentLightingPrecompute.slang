module EnvironmentLightingPrecompute;

#include "../../../Source/Runtime/Render/Core/LightingKernelParameters.h"
[[vk::push_constant]] ConstantBuffer<EnvironmentLightingPrecomputeParams> gParams;

import ShaderCore;
using Metallic;
import LightingCore;
using Metallic.Lighting;

// GPU projection and cosine convolution: irradiance SH through l=2.

static const uint kIntegratePartials = 0u;
static const uint kFinalizeCoefficients = 1u;
static const uint kInvalidSamplerHandle = 0xFFFFFFFFu;
static const uint kThreadCount = 128u;
static const uint kCoefficientCount = SH::L2RGB::kCoefficientCount;
static const float kPi = 3.14159265358979323846;

#define gEnvironmentMap resolveUniform(gParams.radiance)

#define gPartials gParams.partials

#define gCoefficients gParams.coefficients
#define gSpecular gParams.specular

groupshared float4 gShared[kCoefficientCount * kThreadCount];

void integratePartials(
    uint3 groupId,
    uint groupThreadIndex,
    EnvironmentLightingPrecomputePush push)
{
    uint partialIndex = groupId.y * push.dispatchWidth + groupId.x;
    uint texelIndex = partialIndex * kThreadCount + groupThreadIndex;
    float3 weightedRadiance = float3(0.0);
    float3 direction = float3(0.0, 1.0, 0.0);
    uint texelCount = push.width * push.height;
    if (partialIndex < push.partialCount && texelIndex < texelCount) {
        uint2 texel = uint2(texelIndex % push.width, texelIndex / push.width);
        float2 uv = (float2(texel) + 0.5) / float2(push.width, push.height);
        float theta = uv.y * kPi;
        float phi = environmentLongitudeFromU(uv.x);
        float sineTheta = sin(theta);
        direction = float3(cos(phi) * sineTheta, cos(theta), sin(phi) * sineTheta);
        float solidAngle = (2.0 * kPi / float(push.width)) *
            (cos(float(texel.y) * kPi / float(push.height)) -
                cos(float(texel.y + 1u) * kPi / float(push.height)));
        float3 radiance = push.procedural != 0u ? proceduralEnvironmentLocalRadiance(direction)
            : gEnvironmentMap.Load(int3(texel, 0)).rgb;
        radiance = all(isfinite(radiance)) ? max(radiance, 0.0) : float3(0.0);
        weightedRadiance = radiance * solidAngle;
    }

    SH::L2RGB projected = SH::projectOntoL2(direction, weightedRadiance);
    for (uint coefficientIndex = 0u; coefficientIndex < kCoefficientCount; ++coefficientIndex) {
        gShared[coefficientIndex * kThreadCount + groupThreadIndex] =
            float4(projected.c[coefficientIndex], 0.0);
    }
    GroupMemoryBarrierWithGroupSync();

    if (partialIndex < push.partialCount && groupThreadIndex < kCoefficientCount) {
        float4 sum = float4(0.0);
        uint baseIndex = groupThreadIndex * kThreadCount;
        for (uint threadIndex = 0u; threadIndex < kThreadCount; ++threadIndex) {
            sum += gShared[baseIndex + threadIndex];
        }
        gPartials.store(partialIndex * kCoefficientCount + groupThreadIndex, sum);
    }
}

void finalizeCoefficient(
    uint3 groupId,
    uint groupThreadIndex,
    EnvironmentLightingPrecomputePush push)
{
    // GPUPrecompute::build dispatches exactly kCoefficientCount workgroups.
    uint coefficientIndex = groupId.x;
    float4 sum = float4(0.0);
    for (uint partialIndex = groupThreadIndex;
         partialIndex < push.partialCount;
         partialIndex += kThreadCount) {
        sum += gPartials[partialIndex * kCoefficientCount + coefficientIndex];
    }
    gShared[groupThreadIndex] = sum;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = kThreadCount / 2u; stride > 0u; stride /= 2u) {
        if (groupThreadIndex < stride) {
            gShared[groupThreadIndex] += gShared[groupThreadIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (groupThreadIndex == 0u) {
        // Each workgroup owns one coefficient; retain the parallel reduction
        // and pack the same cosine-convolved irradiance ABI consumed by SH.
        gCoefficients.store(coefficientIndex, gShared[0] * SH::cosineConvolutionWeight(coefficientIndex));
    }
}

float3 prefilterSampleDirection(
    uint sample,
    float invSamples,
    float alpha2,
    float3 normal,
    float3 tangent,
    float3 bitangent,
    out float cosine)
{
    float2 xi = float2((float(sample) + 0.5) * invSamples, float(reversebits(sample)) * 2.32830643654e-10);
    float phi = 6.28318530718 * xi.x;
    cosine = sqrt((1.0 - xi.y) / (1.0 + (alpha2 - 1.0) * xi.y));
    float sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);
    float3 halfVector = tangent * (cosPhi * sine) + bitangent * (sinPhi * sine) + normal * cosine;
    return reflect(-normal, halfVector);
}

float prefilterSampleSolidAngle(float cosine, float alpha2, uint samples)
{
    // V=N for split-sum convolution: p(L)=D(H)*NoH/(4*VoH)=D(H)/4.
    // Integrate each sample's footprint instead of repeatedly picking
    // isolated full-resolution HDR texels (which produces bright dots).
    float denominator = cosine * cosine * (alpha2 - 1.0) + 1.0;
    float pdf = alpha2 / max(4.0 * kPi * denominator * denominator, 1e-20);
    return 1.0 / max(float(samples) * pdf, 1e-12);
}

// The split-sum radiance convolution is independent of camera, exposure and
// environment rotation. Rebuild only when the source HDRI changes.
void prefilterSpecular(uint3 groupId, uint groupThreadIndex, EnvironmentLightingPrecomputePush push)
{
    uint startLayer = 0u;
    uint layerCount = kEnvironmentFilterLayers;
    if (push.specularLayerRange != 0u) {
        startLayer = push.specularLayerRange & 0xFFFFu;
        layerCount = push.specularLayerRange >> 16u;
    }

    uint layerSize = kEnvironmentFilterWidth * kEnvironmentFilterHeight;
    uint flatIndex = groupId.x * kThreadCount + groupThreadIndex;
    // Supports both 1D dispatches (layerCount * layerSize / kThreadCount, 1, 1)
    // and Z-sliced dispatches (layerSize / kThreadCount, 1, layerCount).
    uint localLayer = groupId.z + (flatIndex / layerSize);
    uint layer = startLayer + localLayer;
    if (localLayer >= layerCount || layer >= kEnvironmentFilterLayers) { return; }

    uint pixel = flatIndex % layerSize;
    uint outIndex = layer * layerSize + pixel;
    float2 uvOut = (float2(pixel % kEnvironmentFilterWidth, pixel / kEnvironmentFilterWidth) + 0.5) /
        float2(kEnvironmentFilterWidth, kEnvironmentFilterHeight);
    float3 normal = environmentFilterDirection(uvOut);
    bool useProcedural = push.procedural != 0u;
    bool useHardwareSampler = !useProcedural && push.linearSamplerHandle != kInvalidSamplerHandle;

    if (layer == 0u) {
        float3 value;
        if (useProcedural) {
            value = proceduralEnvironmentLocalRadiance(normal);
        } else if (useHardwareSampler) {
            Texture2D<float4> envMap = gEnvironmentMap;
            SamplerState linearSampler = resolveUniform(SamplerHandle(push.linearSamplerHandle));
            value = envMap.SampleLevel(linearSampler, uvOut, 0.0).rgb;
        } else {
            Texture2D<float4> envMap = gEnvironmentMap;
            EnvironmentFilterSourceInfo sourceInfo = environmentFilterSourceInfo(envMap);
            value = environmentFilterSourceMipUv(
                envMap, uvOut, sourceInfo.width, sourceInfo.height, 0u);
        }
        value = all(isfinite(value)) ? max(value, 0.0) : float3(0.0);
        gSpecular.store(outIndex, float4(value, 1.0));
        return;
    }

    float roughness = float(layer) / float(kEnvironmentFilterLayers - 1u);
    float alpha = max(roughness * roughness, 0.0001);
    float alpha2 = alpha * alpha;
    float3 tangent = normalize(cross(abs(normal.y) < 0.999 ? float3(0, 1, 0) : float3(1, 0, 0), normal));
    float3 bitangent = cross(normal, tangent);
    float3 radiance = float3(0.0);
    float weight = 0.0;
    const uint samples = 256u;
    const float invSamples = 1.0 / float(samples);

    if (useHardwareSampler) {
        Texture2D<float4> envMap = gEnvironmentMap;
        SamplerState linearSampler = resolveUniform(SamplerHandle(push.linearSamplerHandle));
        EnvironmentFilterSourceInfo sourceInfo = environmentFilterSourceInfo(envMap);
        for (uint sample = 0u; sample < samples; ++sample) {
            float cosine;
            float3 direction = prefilterSampleDirection(
                sample, invSamples, alpha2, normal, tangent, bitangent, cosine);
            float nl = saturate(dot(normal, direction));
            if (nl > 0.0) {
                float solidAngle = prefilterSampleSolidAngle(cosine, alpha2, samples);
                float3 value = environmentFilterSourceHardware(
                    envMap, linearSampler, sourceInfo, direction, solidAngle);
                radiance += (all(isfinite(value)) ? max(value, 0.0) : float3(0.0)) * nl;
                weight += nl;
            }
        }
    } else if (!useProcedural) {
        Texture2D<float4> envMap = gEnvironmentMap;
        EnvironmentFilterSourceInfo sourceInfo = environmentFilterSourceInfo(envMap);
        for (uint sample = 0u; sample < samples; ++sample) {
            float cosine;
            float3 direction = prefilterSampleDirection(
                sample, invSamples, alpha2, normal, tangent, bitangent, cosine);
            float nl = saturate(dot(normal, direction));
            if (nl > 0.0) {
                float solidAngle = prefilterSampleSolidAngle(cosine, alpha2, samples);
                float3 value = environmentFilterSource(envMap, sourceInfo, direction, solidAngle);
                radiance += (all(isfinite(value)) ? max(value, 0.0) : float3(0.0)) * nl;
                weight += nl;
            }
        }
    } else {
        for (uint sample = 0u; sample < samples; ++sample) {
            float cosine;
            float3 direction = prefilterSampleDirection(
                sample, invSamples, alpha2, normal, tangent, bitangent, cosine);
            float nl = saturate(dot(normal, direction));
            if (nl > 0.0) {
                float3 value = proceduralEnvironmentLocalRadiance(direction);
                radiance += (all(isfinite(value)) ? max(value, 0.0) : float3(0.0)) * nl;
                weight += nl;
            }
        }
    }
    gSpecular.store(outIndex, float4(radiance / max(weight, 1e-6), 1.0));
}

[shader("compute")]
[numthreads(kThreadCount, 1, 1)]
void environmentLightingPrecomputeMain(
    uint3 groupId : SV_GroupID,
    uint groupThreadIndex : SV_GroupIndex)
{
    EnvironmentLightingPrecomputePush push = gParams.settings;
    if (push.mode == kIntegratePartials) {
        integratePartials(groupId, groupThreadIndex, push);
    } else if (push.mode == kFinalizeCoefficients) {
        finalizeCoefficient(groupId, groupThreadIndex, push);
    } else if (push.mode == 2u) {
        prefilterSpecular(groupId, groupThreadIndex, push);
    }
}
