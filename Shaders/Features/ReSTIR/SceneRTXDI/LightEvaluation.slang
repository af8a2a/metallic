#language slang 2026
implementing SceneRTXDI;

import Core;
import Lighting;
import SceneSurface;
using Metallic;
using Metallic.Lighting;
using Metallic.SceneSurface;

LightEvaluation evaluateIncidentLight(float3 direction, float distance, float3 incidentRadiance, Surface surface)
{
    float nDotL = saturate(dot(surface.normal, direction));
    float3 halfVector = safeNormalize(direction + surface.viewDirection, surface.normal);
    float nDotH = saturate(dot(surface.normal, halfVector));
    float specularPower = lerp(128.0, 4.0, surface.roughness);

    LightEvaluation evaluation;
    evaluation.diffuseRadiance = incidentRadiance * (nDotL / Metallic.SceneSurface.kPi);
    evaluation.specularRadiance = incidentRadiance * nDotL *
        ((specularPower + 2.0) / (2.0 * Metallic.SceneSurface.kPi)) *
        pow(nDotH, specularPower);
    evaluation.contribution = evaluation.diffuseRadiance * surface.diffuseAlbedo +
        evaluation.specularRadiance * surface.specularF0;
    evaluation.direction = direction;
    evaluation.distance = distance;
    evaluation.target = max(luminance(evaluation.contribution), 0.0);
    return evaluation;
}

LightEvaluation evaluateDeltaLight(PunctualLightSample light, Surface surface)
{
    return evaluateIncidentLight(light.direction, light.distance, light.illuminance, surface);
}

LightEvaluation evaluateLight(uint lightIndex, Surface surface, SceneRTXDIPush push)
{
    let lights = sceneLights();
    if (lightIndex >= punctualLightCount(lights)) {
        return emptyLightEvaluation();
    }
    return evaluateDeltaLight(samplePunctualLight(lights, lightIndex, surface.position), surface);
}

bool isEnvironmentSample(uint lightIndex) { return (lightIndex & kEnvironmentSampleBit) != 0u; }
uint environmentTexelIndex(uint lightIndex) { return lightIndex & kEnvironmentSampleMask; }
uint encodeEnvironmentSample(uint texelIndex) { return kEnvironmentSampleBit | (texelIndex & kEnvironmentSampleMask); }

float3 environmentRadiance(float3 direction, SceneRTXDIPush push)
{
    if (!behaviorEnabled(push, kBehaviorEnvironmentEnabled) || push.environmentIntensity <= 0.0) {
        return float3(0.0);
    }
    uint width = 0u, height = 0u;
    let envMap = sceneEnvironmentMap();
    envMap.GetDimensions(width, height);
    if (width == 0u || height == 0u) {
        return float3(0.0);
    }
    float2 uv = environmentUvFromDirection(direction, push.environmentRotationRadians);
    uint2 texel = min(uint2(uv * float2(width, height)), uint2(width - 1u, height - 1u));
    return max(envMap.Load(int3(texel, 0)).rgb, float3(0.0)) * push.environmentIntensity;
}

LightEvaluation evaluateEnvironmentSample(uint encodedSample, Surface surface, SceneRTXDIPush push)
{
    LightEvaluation evaluation = emptyLightEvaluation();
    float distance = max(sceneView().current.clipOrtho.y, push.sceneCenterRadius.w * 16.0);
    evaluation.distance = distance;

    uint width = 0u, height = 0u;
    let envMap = sceneEnvironmentMap();
    envMap.GetDimensions(width, height);
    uint texelIndex = environmentTexelIndex(encodedSample);
    if (!behaviorEnabled(push, kBehaviorEnvironmentEnabled) || width == 0u || height == 0u ||
        texelIndex >= width * height) {
        return evaluation;
    }

    uint2 texel = uint2(texelIndex % width, texelIndex / width);
    if (texel.y >= height) {
        return evaluation;
    }
    float2 uv = (float2(texel) + 0.5) / float2(width, height);
    float3 direction = safeNormalize(
        environmentLocalDirectionToWorld(
            environmentLocalDirectionFromUv(uv),
            push.environmentRotationRadians),
        float3(0.0, 1.0, 0.0));
    float3 incidentRadiance = max(envMap.Load(int3(texel, 0)).rgb, float3(0.0)) * push.environmentIntensity;
    return evaluateIncidentLight(direction, distance, incidentRadiance, surface);
}

LightEvaluation evaluateLightSample(uint lightIndex, Surface surface, SceneRTXDIPush push)
{
    return isEnvironmentSample(lightIndex)
        ? evaluateEnvironmentSample(lightIndex, surface, push)
        : evaluateLight(lightIndex, surface, push);
}
