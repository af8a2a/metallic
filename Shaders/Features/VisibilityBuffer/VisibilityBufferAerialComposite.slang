#language slang 2026
module VisibilityBufferAerialComposite;

import Core;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import Atmosphere;
import VirtualShadowMapWorld;
import AtmosphereVirtualShadowMap;
import VisibilityBufferViewCommon;
using Metallic;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.VisibilityView;

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_RECEIVERS
#define METALLIC_DEFERRED_LUMEN_RECEIVERS 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_POSITION
#define METALLIC_DEFERRED_LUMEN_POSITION METALLIC_DEFERRED_LUMEN_RECEIVERS
#endif
#ifndef METALLIC_DEFERRED_LUMEN_DIFFUSE
#define METALLIC_DEFERRED_LUMEN_DIFFUSE METALLIC_DEFERRED_LUMEN_RECEIVERS
#endif
#ifndef METALLIC_DEFERRED_LUMEN_SPECULAR
#define METALLIC_DEFERRED_LUMEN_SPECULAR 0
#endif

#define gAerialVisibility resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<uint>>>(kSceneVisibilityOffset))
#define gAerialVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))

Metallic.Atmosphere::DirectionalAtmosphereShadow aerialAtmosphereShadow(float3 rayOriginMeters)
{
    let faces = getResourceParameterField<SceneRealtimeResourceParameters, Metallic.Shadow::WorldShadowFaces>(
        kSceneAtmosphereWorldShadowFacesOffset);
    return Metallic.Atmosphere::DirectionalAtmosphereShadow::forRay(faces.index, 3u, rayOriginMeters);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferAerialCompositeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }

#if !METALLIC_DEFERRED_FAST_PATH
    if (resolveBuffer<StructuredBuffer<ShadowParameters>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneShadowParametersOffset))[0].control.w != 0u) {
        float encoded = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneShadowVisibilityOffset)).Load(int3(pixel, 0));
        sceneOutput()[pixel] = float4(float3(encoded * encoded), 1.0);
        clearDeferredLumenReceivers(pixel);
        return;
    }
#endif

    if (gAerialVisibility.Load(int3(pixel, 0)) == 0u) { return; }
    float depth = gAerialVisibilityDepth.Load(int3(pixel, 0));
    if (depth <= 0.0f) { return; }
#if METALLIC_DEFERRED_LUMEN_RECEIVERS && METALLIC_DEFERRED_LUMEN_POSITION
    let lumenPosResources = getSceneResourceParameters();
    if (resolveUniform(lumenPosResources.positionCurrent)[pixel].w <= 0.0f) { return; }
#endif

    let resources = getSceneResourceParameterField<EnvironmentResourceParameters>(kSceneEnvironmentOffset);
    let aerialVolume = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture3D<float4>>>(
        kSceneCameraAerialVolumeOffset);
    let aerialSampler = getResourceParameterField<SceneRealtimeResourceParameters, SamplerHandle>(
        kSceneCameraAerialSamplerOffset);

    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    float2 rayPixel = float2(pixel) + 0.5 + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);
    float t = rasterRayDistance(pixel, ray, view);
    float3 hitPosition = ray.origin + ray.direction * t;

#if METALLIC_DEFERRED_FAST_PATH
    let segment = physicalAerialSegment(resources, aerialVolume, aerialSampler, hitPosition, ray.origin);
#else
    let shadow = aerialAtmosphereShadow(ray.origin);
    let segment = physicalAerialSegment(resources, aerialVolume, aerialSampler, hitPosition, ray.origin, shadow,
        (push.deferredSettings & kSceneDeferredIndependentViewClouds) == 0u);
#endif

#if METALLIC_DEFERRED_LUMEN_RECEIVERS && (METALLIC_DEFERRED_LUMEN_DIFFUSE || METALLIC_DEFERRED_LUMEN_SPECULAR)
    let lumenResources = getSceneResourceParameters();
#if METALLIC_DEFERRED_LUMEN_DIFFUSE
    let diffuseTex = resolveUniform(lumenResources.baseColorMetalness);
    float4 diffuseVal = diffuseTex[pixel];
    diffuseTex[pixel] = float4(diffuseVal.rgb * segment.transmittance, diffuseVal.a);
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    let specTex = resolveUniform(lumenResources.noisySpecular);
    float4 specVal = specTex[pixel];
    specTex[pixel] = float4(specVal.rgb * segment.transmittance, specVal.a);
#endif
#endif

    float4 current = sceneOutput()[pixel];
    if ((push.deferredSettings & kSceneDeferredPreExposedHdr) != 0u) {
        float preExposure = deferredHdrPreExposure(push);
        float3 composed = max(segment.transmittance * current.rgb + segment.radiance * preExposure, float3(0.0));
        sceneOutput()[pixel] = float4(min(composed, float3(kPreExposedHdrMaxFp16)), 1.0);
    } else {
        sceneOutput()[pixel] = float4(max(segment.transmittance * current.rgb + segment.radiance, float3(0.0)), 1.0);
    }
}
