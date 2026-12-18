module LumenReflectionBilateral;

import ShaderCore;
import ParameterRoot;
import LumenProbeMath;
import LumenReflectionSampling;
import LumenScreenTrace;

using Metallic;
using Metallic.Lumen;

struct LumenReflectionBilateralParams
{
    ViewCameraConstants camera;
    ResourceHandle<Texture2D<float4>> position, normal, specular, temporalReflections, currentLighting;
    ResourceHandle<Texture2D<float>> currentAge;
    ResourceHandle<RWTexture2D<float4>> bilateralReflections;
    uint width, height, frameIndex;
    ResourceHandle<Texture2D<float2>> blueNoise;
    float globalLightingFastUpdate;
    float2 currentJitter;
    ResourceHandle<Texture2D<float>> sceneDepth;
    float maxRoughness;
    uint fastFlags; // bit 0: useSceneDepth, bit 1: fastPath
    uint biPad0, biPad1, biPad2;
#if defined(METALLIC_LUMEN_REFLECTION_TILED_DENOISE)
    ResourceHandle<StructuredBuffer<uint>> activeTiles, workCounts;
    uint maxDispatchX;
    uint countOffset;
#endif
};

static const uint kReflectionBilateralUseSceneDepth = 1u << 0u;
static const uint kReflectionBilateralFastPath      = 1u << 1u;

static const uint kReflectionBilateralNumSamples = 4u;
static const float kReflectionBilateralKernelRadius = 8.0f;
static const float kReflectionBilateralDepthWeightScale = 10000.0f;
static const float kReflectionBilateralMaxDisocclusionFrames = 2.0f;

// UE 5.7.4 Common.ush, AtanFast (x >= 0), and LumenReflectionDenoiserCommon.ush.
float reflectionAtanFast(float x)
{
    float3 a = x < 1.0f ? float3(x, 0.0f, 1.0f) : float3(1.0f / x, 0.5f * kLumenProbePi, -1.0f);
    return a.y + a.z * (((-0.130234f * a.x - 0.0954105f) * a.x + 1.00712f) * a.x - 0.00001203333f);
}

float getReflectionLobeHalfAngle(float roughness)
{
    const float energy = 0.75f;
    return reflectionAtanFast(((roughness * roughness) * energy) / (1.0f - energy));
}

// Eberly's degree-1 approximation for the saturated dot product, as used by
// UE FastMathThirdParty.ush (Shader Fast Math Lib, MIT, copyright 2014 Michal Drobot).
float reflectionNormalAngle(float normalDot)
{
    float x = saturate(normalDot);
    float result = -0.156583f * x + (0.5f * kLumenProbePi);
    return result * sqrt(1.0f - x);
}

float3 tonemapReflectionDisocclusion(float3 lighting, float disocclusionFactor)
{
    return lighting / (1.0f + disocclusionFactor * WorkingColor.luminance(lighting));
}

float3 inverseTonemapReflectionDisocclusion(float3 lighting, float disocclusionFactor)
{
    return lighting / (1.0f - disocclusionFactor * WorkingColor.luminance(lighting));
}

// UE6 LumenReflectionDenoiserSpatial.usf, full-resolution opaque permutation.
[shader("compute")]
[numthreads(8, 8, 1)]
void lumenReflectionBilateralMain(uint3 thread : SV_DispatchThreadID, uint3 group : SV_GroupID,
    uint3 local : SV_GroupThreadID)
{
    LumenReflectionBilateralParams params = getParameters<LumenReflectionBilateralParams>();
#if defined(METALLIC_LUMEN_REFLECTION_TILED_DENOISE)
    const uint tileCount = resolveUniform(params.workCounts)[params.countOffset];
    const uint tileIndex = group.y * min(tileCount, params.maxDispatchX) + group.x;
    if (tileIndex >= tileCount) { return; }
    const uint tile = resolveUniform(params.activeTiles)[tileIndex];
    const uint2 pixel = uint2(tile & 0xfffu, tile >> 12u) * 8u + local.xy;
#else
    const uint2 pixel = thread.xy;
#endif
    uint2 extent = uint2(params.width, params.height);
    if (any(pixel >= extent)) { return; }

    let lightingAndMoment = resolveUniform(params.currentLighting);
    float4 center = lightingAndMoment.Load(int3(pixel, 0));
    float3 specularLighting = center.rgb;
    const bool validCenter = isReflectionLightingValid(specularLighting);
    float roughness = 1.0f;
    if (validCenter) {
        center.rgb = reflectionRGBToDenoiserSpace(center.rgb);
        float centerLuminance = WorkingColor.luminance(center.rgb);
        float centerStdDev = sqrt(max(center.w - centerLuminance * centerLuminance, 0.0f));
        roughness = resolveUniform(params.specular).Load(int3(pixel, 0)).w;

        float disocclusionFactor = 0.0f;
        float numFramesAccumulated = resolveUniform(params.currentAge).Load(int3(pixel, 0)) * 32.0f;
        uint maxFramesAccumulated = uint(getReflectionMaxFramesAccumulated(roughness));
        if (maxFramesAccumulated > 1u && kReflectionBilateralMaxDisocclusionFrames > 0.0f) {
            disocclusionFactor = 1.0f - saturate(numFramesAccumulated / kReflectionBilateralMaxDisocclusionFrames);
        }

        float3 specularLightingSum = tonemapReflectionDisocclusion(center.rgb, disocclusionFactor);
        float specularLightingWeightSum = 1.0f;
        float kernelRadiusInPixels = kReflectionBilateralKernelRadius * saturate(roughness * 8.0f);
        float fastUpdateBoost = saturate(params.globalLightingFastUpdate);
        float filterBoost = max(disocclusionFactor, fastUpdateBoost * 0.5f);
        uint numSamplePairs = uint(lerp(float(kReflectionBilateralNumSamples / 2u),
            float(kReflectionBilateralNumSamples), filterBoost) + 0.5f);
        bool filterSpecular = centerStdDev / max(centerLuminance, 0.1f) > 0.5f ||
            disocclusionFactor > 0.01f || fastUpdateBoost > 0.25f;

        if (kernelRadiusInPixels > 1.0f && filterSpecular) {
            // Use the STBN blue-noise LUT with antithetic stratified disk pairs so low tap
            // counts distribute residual variance into high-frequency blue noise without
            // center self-duplication or 2x2 grid imprinting.
            float2 blueNoise = lumenProbeBlueNoiseVec2(resolveUniform(params.blueNoise), pixel, params.frameIndex);
            let positions = resolveUniform(params.position);
            let sceneDepthTex = resolveUniform(params.sceneDepth);
            let normals = resolveUniform(params.normal);
            const bool useSceneDepth = (params.fastFlags & kReflectionBilateralUseSceneDepth) != 0u;
            const ScreenTraceProjection biProj = makeScreenTraceProjection(params.camera, params.currentJitter);
            float4 position = useSceneDepth
                ? lumenReconstructWorldPosition(biProj, pixel, sceneDepthTex.Load(int3(pixel, 0)))
                : positions.Load(int3(pixel, 0));
            float3 normal = normalize(normals.Load(int3(pixel, 0)).xyz);
            float3 translatedWorldPosition = position.xyz - params.camera.eye.xyz;
            float4 scenePlane = float4(normal, dot(translatedWorldPosition, normal));
            float lobeHalfAngle = (getReflectionLobeHalfAngle(roughness) + 0.01f) * lerp(1.0f, 4.0f, disocclusionFactor);
            lobeHalfAngle = clamp(lobeHalfAngle, 0.01f, 0.5f * kLumenProbePi);

            for (uint pairIndex = 0u; pairIndex < numSamplePairs; ++pairIndex) {
                float2 xi = frac(lumenHammersley16(pairIndex, numSamplePairs, uint2(0u, 0u)) + blueNoise);
                float angle = xi.x * kLumenProbePi;
                float radius = lerp(1.0f, kernelRadiusInPixels, sqrt(xi.y));
                float2 baseOffset = float2(cos(angle), sin(angle)) * radius;

                [unroll]
                for (int sign = -1; sign <= 1; sign += 2) {
                    int2 neighborPixel = int2(round(float2(pixel) + float(sign) * baseOffset));
                    if (all(neighborPixel >= 0) && all(neighborPixel < int2(extent)) && any(neighborPixel != int2(pixel))) {
                        float3 neighborLighting = lightingAndMoment.Load(int3(neighborPixel, 0)).rgb;
                        if (isReflectionLightingValid(neighborLighting)) {
                            float3 neighborPos = useSceneDepth
                                ? lumenReconstructWorldPosition(biProj, uint2(neighborPixel), sceneDepthTex.Load(int3(neighborPixel, 0))).xyz
                                : positions.Load(int3(neighborPixel, 0)).xyz;
                            float3 neighborTranslatedWorldPosition = neighborPos - params.camera.eye.xyz;
                            float planeDistance = abs(dot(float4(neighborTranslatedWorldPosition, -1.0f), scenePlane));
                            float relativeDepthDifference = planeDistance / position.w;
                            float depthWeight = exp2(-kReflectionBilateralDepthWeightScale *
                                (relativeDepthDifference * relativeDepthDifference));

                            float3 neighborNormal = normalize(normals.Load(int3(neighborPixel, 0)).xyz);
                            float angleBetweenNormals = reflectionNormalAngle(dot(scenePlane.xyz, neighborNormal));
                            float normalWeight = 1.0f - saturate(angleBetweenNormals / lobeHalfAngle);

                            neighborLighting = reflectionRGBToDenoiserSpace(neighborLighting);
                            float luminanceDelta = abs(centerLuminance - WorkingColor.luminance(neighborLighting));
                            float luminanceWeight = exp2(-luminanceDelta / max(centerStdDev, 0.001f));
                            luminanceWeight = lerp(luminanceWeight, 1.0f, disocclusionFactor);

                            float specularNeighborWeight = depthWeight * normalWeight * luminanceWeight;
                            specularLightingSum += tonemapReflectionDisocclusion(neighborLighting, disocclusionFactor) *
                                specularNeighborWeight;
                            specularLightingWeightSum += specularNeighborWeight;
                        }
                    }
                }
            }
        }

        specularLighting = inverseTonemapReflectionDisocclusion(
            specularLightingSum / specularLightingWeightSum, disocclusionFactor);
        specularLighting = reflectionDenoiserSpaceToRGB(specularLighting);
    }

    float fade = (params.fastFlags & kReflectionBilateralFastPath) != 0u
        ? (validCenter ? reflectionRoughnessFade(params.maxRoughness, roughness) : 0.0f)
        : resolveUniform(params.temporalReflections).Load(int3(pixel, 0)).a;
    resolveUniform(params.bilateralReflections)[pixel] = float4(specularLighting, fade);
}
