#language slang 2026
module OpenPBRShadowTransmittance;

import Core;
import MaterialTextureDecode;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import OpenPBR;
import OpenPBRSurface;
import SceneRayTraversal;
using Metallic;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
using Metallic.ScenePathTracing;

namespace Metallic.OpenPBRPathTracing
{

public static const uint kOpenPBRInteriorStackCapacity = 8u;

public struct OpenPBRInteriorStackEntry
{
    public uint materialIndex;
    public float ior;
};

public struct OpenPBRInteriorStack
{
    public OpenPBRInteriorStackEntry entries[kOpenPBRInteriorStackCapacity];
    public uint count;
};

public OpenPBRInteriorStack makeOpenPBRInteriorStack()
{
    OpenPBRInteriorStack stack;
    stack.count = 0u;
    return stack;
}

public float openPbrMaterialIor(OpenPBRMaterialParameters material)
{
    return clamp(material.glassParams.y, 1.0, 3.0);
}

public float openPbrInteriorStackTopIor(OpenPBRInteriorStack stack)
{
    return stack.count > 0u ? stack.entries[stack.count - 1u].ior : OpenPBRVacuumIor;
}

public float openPbrInteriorStackNextIor(OpenPBRInteriorStack stack)
{
    return stack.count > 1u ? stack.entries[stack.count - 2u].ior : OpenPBRVacuumIor;
}

public float openPbrExteriorIorForHit(OpenPBRInteriorStack stack, HitInfo hit)
{
    if (hit.frontFace) {
        return openPbrInteriorStackTopIor(stack);
    }
    if (stack.count > 0u && stack.entries[stack.count - 1u].materialIndex == hit.materialIndex) {
        return openPbrInteriorStackNextIor(stack);
    }
    return openPbrInteriorStackTopIor(stack);
}

public float3 openPbrVolumeTransmittance(OpenPBRInteriorStack stack, float distance)
{
    if (stack.count == 0u || distance <= 0.0) {
        return float3(1.0, 1.0, 1.0);
    }

    OpenPBRMaterialParameters mediumMaterial = loadSceneOpenPBRMaterial(stack.entries[stack.count - 1u].materialIndex);
    float attenuationDistance = max(mediumMaterial.glassParams.w, 0.0);
    if (attenuationDistance <= 0.0001) {
        return float3(1.0, 1.0, 1.0);
    }

    float3 attenuationColor = clamp(
        mediumMaterial.attenuationColor.rgb,
        float3(0.0000001, 0.0000001, 0.0000001),
        float3(1.0, 1.0, 1.0));
    float exponent = max(distance, 0.0) / attenuationDistance;
    return float3(
        pow(attenuationColor.x, exponent),
        pow(attenuationColor.y, exponent),
        pow(attenuationColor.z, exponent));
}

public void openPbrInteriorStackPush(inout OpenPBRInteriorStack stack, uint materialIndex, float ior)
{
    if (stack.count > 0u && stack.entries[stack.count - 1u].materialIndex == materialIndex) {
        stack.entries[stack.count - 1u].ior = ior;
        return;
    }
    if (stack.count >= kOpenPBRInteriorStackCapacity) {
        stack.entries[kOpenPBRInteriorStackCapacity - 1u].materialIndex = materialIndex;
        stack.entries[kOpenPBRInteriorStackCapacity - 1u].ior = ior;
        return;
    }

    stack.entries[stack.count].materialIndex = materialIndex;
    stack.entries[stack.count].ior = ior;
    stack.count += 1u;
}

public void openPbrInteriorStackPopMaterial(inout OpenPBRInteriorStack stack, uint materialIndex)
{
    if (stack.count == 0u) {
        return;
    }
    if (stack.entries[stack.count - 1u].materialIndex == materialIndex) {
        stack.count -= 1u;
        return;
    }

    for (uint i = stack.count; i > 0u; --i) {
        uint entryIndex = i - 1u;
        if (stack.entries[entryIndex].materialIndex == materialIndex) {
            for (uint j = entryIndex; j + 1u < stack.count; ++j) {
                stack.entries[j] = stack.entries[j + 1u];
            }
            stack.count -= 1u;
            return;
        }
    }
}

public void openPbrUpdateInteriorStackAfterTransmission(
    inout OpenPBRInteriorStack stack,
    HitInfo hit,
    OpenPBRMaterialParameters material)
{
    if (hit.frontFace) {
        openPbrInteriorStackPush(stack, hit.materialIndex, openPbrMaterialIor(material));
    } else {
        openPbrInteriorStackPopMaterial(stack, hit.materialIndex);
    }
}

public float3 openPbrRayOffsetNormal(float3 direction, float3 geometryNormal)
{
    return dot(direction, geometryNormal) >= 0.0 ? geometryNormal : -geometryNormal;
}

public static const uint kOpenPBRShadowTransmissionMaxHits = 16u;

#ifndef METALLIC_SCENE_STRICT_OPAQUE_SHADOWS
#define METALLIC_SCENE_STRICT_OPAQUE_SHADOWS 0
#endif

public float3 openPbrShadowTransmittance(
    float3 origin,
    float3 direction,
    float maxDistance,
    OpenPBRInteriorStack interiorStack,
    ScenePathTracePush push)
{
    Ray ray;
    ray.origin = origin;
    ray.direction = Metallic::safeNormalize(direction, float3(0.0, 1.0, 0.0));
    float remainingDistance = max(maxDistance, 0.001);
    float3 transmittance = float3(1.0, 1.0, 1.0);

#if !METALLIC_PT_RAY_PIPELINE && !METALLIC_REALTIME_DEFERRED
#if METALLIC_SCENE_STRICT_OPAQUE_SHADOWS
    return traceStrictOpaqueShadow(ray, 0.001, remainingDistance) ? float3(0.0) : float3(1.0);
#else
    if ((push.deferredSettings & kScenePathTraceStrictOpaqueShadows) != 0u) {
        return traceStrictOpaqueShadow(ray, 1.0e-4, remainingDistance) ? float3(0.0) : float3(1.0);
    }
#endif
#endif

#if !(METALLIC_SCENE_STRICT_OPAQUE_SHADOWS && !METALLIC_PT_RAY_PIPELINE && !METALLIC_REALTIME_DEFERRED)

    for (uint hitIndex = 0u; hitIndex < kOpenPBRShadowTransmissionMaxHits; ++hitIndex) {
        HitInfo shadowHit;
        bool opaqueShadow;
        if (!traceClosestShadow(ray, 1.0e-4, remainingDistance, push, opaqueShadow, shadowHit) || shadowHit.t >= remainingDistance) {
            return transmittance;
        }
        if (opaqueShadow) { return float3(0.0); }

        if (!openPbrDebugFlag(push, kOpenPBRDebugDisableVolumeAttenuation)) {
            transmittance *= openPbrVolumeTransmittance(interiorStack, shadowHit.t);
        }
        let shadowTransport = loadSceneMaterial(shadowHit.materialIndex);
#if !(defined(METALLIC_SCENE_NO_ALPHA_COVERAGE) && METALLIC_SCENE_NO_ALPHA_COVERAGE)
        if (shadowTransport.textureParams.w > 1.5) {
            float alpha = evaluateSceneCoverage(shadowHit.materialIndex, sceneMaterialCoverageParameters(shadowTransport), shadowHit.texcoord, push).opacity;
            transmittance *= 1.0 - alpha;
            remainingDistance -= shadowHit.t;
            ray.origin = offsetRay(shadowHit.position, openPbrRayOffsetNormal(ray.direction, shadowHit.geometryNormal));
            if (remainingDistance <= 1.0e-4 || luminanceMax(transmittance) <= 0.0001) { return transmittance; }
            continue;
        }
#endif
        // Slab and Fiber have independent scattering contracts and do not
        // participate in this OpenPBR straight-through transmission policy.
#if !defined(METALLIC_SCENE_HAS_FIBER) || METALLIC_SCENE_HAS_FIBER
        if (materialDomain(shadowTransport) == kMaterialDomainFiber) { return float3(0); }
#endif
        if (sceneSurfaceMaterialFamily(shadowHit.materialIndex) != 0u) { return float3(0); }
        let shadowMaterial = sceneOpenPBRParameters(shadowTransport);
        Mip0MaterialTextureSampler mip0Sampler = makeMip0MaterialTextureSampler(push);
        if (openPbrDebugFlag(push, kOpenPBRDebugDisableMaterialTextures)) {
            mip0Sampler.countAndFlags = 0u;
        }
        float4 transmissionSample = float4(1.0);
        float4 metallicRoughnessSample = float4(1.0);
        mip0Sampler.trySample(shadowMaterial.transmissionTexture, shadowHit.texcoord, transmissionSample);
        mip0Sampler.trySample(shadowMaterial.metallicRoughnessTexture, shadowHit.texcoord, metallicRoughnessSample);
        float metallic = saturate(shadowMaterial.params.x * metallicRoughnessSample.b);
        float surfaceTransmission =
            saturate(shadowMaterial.glassParams.x * transmissionSample.r) *
            (1.0 - metallic);
        if (openPbrDebugFlag(push, kOpenPBRDebugDisableTransmission)) {
            surfaceTransmission = 0.0;
        }
        if (surfaceTransmission <= 0.01) {
            return float3(0.0, 0.0, 0.0);
        }

        float4 baseColorSample = float4(1.0);
        mip0Sampler.trySample(shadowMaterial.baseColorTexture, shadowHit.texcoord, baseColorSample);
        float3 baseColor = saturate(
            materialTextureModulate(shadowMaterial.baseColor.rgb, baseColorSample.rgb, shadowMaterial.baseColorTexture.transform0.w));
        transmittance *= surfaceTransmission * powColor(baseColor, 0.5);
        if (luminanceMax(transmittance) <= 0.0001) {
            return float3(0.0, 0.0, 0.0);
        }

        // This NEE visibility term uses straight-through transmission; fully
        // refracted connections remain the responsibility of BSDF-sampled paths.
        // An exit interface must not collapse visibility to an opaque black band.
        openPbrUpdateInteriorStackAfterTransmission(
            interiorStack,
            shadowHit,
            shadowMaterial);
        remainingDistance -= shadowHit.t;
        ray.origin = offsetRay(
            shadowHit.position,
            openPbrRayOffsetNormal(ray.direction, shadowHit.geometryNormal));
    }

    return float3(0.0, 0.0, 0.0);
#endif
}

} // namespace Metallic.OpenPBRPathTracing
