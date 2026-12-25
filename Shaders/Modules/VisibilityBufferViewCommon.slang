#language slang 2026
module VisibilityBufferViewCommon;

import Core;
import ScenePathTypes;
import ScenePathMath;
using Metallic;
using Metallic.ScenePath;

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
#ifndef METALLIC_DEFERRED_LUMEN_AO_ALBEDO
#define METALLIC_DEFERRED_LUMEN_AO_ALBEDO 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_SPECULAR
#define METALLIC_DEFERRED_LUMEN_SPECULAR 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
#define METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION 0
#endif
#ifndef METALLIC_DEFERRED_SUBSURFACE_BUFFERS
#define METALLIC_DEFERRED_SUBSURFACE_BUFFERS 0
#endif

namespace Metallic.VisibilityView
{

public static const uint kSceneDeferredPreExposedHdr = 1u << 16u;
public static const uint kSceneDeferredPreExposureExpShift = 17u;
public static const uint kSceneDeferredPreExposureExpMask = 0x3fu;
public static const int kSceneDeferredPreExposureExpBias = 32;
public static const uint kSceneDeferredPixelBinning = 1u << 23u;
public static const float kPreExposedHdrMaxFp16 = 65000.0f;

[ForceInline]
public float deferredHdrPreExposure(ScenePathTracePush push)
{
    if ((push.deferredSettings & kSceneDeferredPreExposedHdr) == 0u) {
        return 1.0f;
    }
    int expSigned = int((push.deferredSettings >> kSceneDeferredPreExposureExpShift) & kSceneDeferredPreExposureExpMask)
        - kSceneDeferredPreExposureExpBias;
    return asfloat(uint(expSigned + 127) << 23u);
}

[ForceInline]
public float3 encodeDeferredHdrColor(float3 physicalRadiance, ScenePathTracePush push)
{
    float3 c = max(physicalRadiance, float3(0.0));
    if ((push.deferredSettings & kSceneDeferredPreExposedHdr) != 0u) {
        c = min(c * deferredHdrPreExposure(push), float3(kPreExposedHdrMaxFp16));
    }
    return c;
}

[ForceInline]
public void clearDeferredLumenReceivers(uint2 pixel)
{
#if METALLIC_DEFERRED_LUMEN_RECEIVERS
    let resources = getSceneResourceParameters();
#if METALLIC_DEFERRED_LUMEN_POSITION
    resolveUniform(resources.positionCurrent)[pixel] = 0.0f;
#endif
    resolveUniform(resources.normalCurrent)[pixel] = 0.0f;
#if METALLIC_DEFERRED_LUMEN_DIFFUSE
    resolveUniform(resources.baseColorMetalness)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
    resolveUniform(resources.noisyDiffuse)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    resolveUniform(resources.noisySpecular)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
    resolveUniform(resources.positionPrevious)[pixel] = 0.0f;
#endif
#endif
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
    {
        let resources = getSceneResourceParameters();
        // ScreenSpaceSubsurfacePass gates on linearZ (normalPrevious.w <= 0) first and never reads emissive on sky pixels.
        resolveUniform(resources.normalPrevious)[pixel] = 0.0f;
    }
#endif
}

public struct CameraRayBasis
{
    public float3 origin;
    public float3 forward;
    public float3 rightHalfFov;
    public float3 upHalfFov;
    public float2 invResolution;
    public bool isOrthographic;
};

public CameraRayBasis makeCameraRayBasis(ViewConstants view)
{
    CameraRayBasis basis;
#if METALLIC_DEFERRED_FAST_PATH
    basis.isOrthographic = false;
#else
    basis.isOrthographic = view.currentBasis.upHalfFov.w > 0.5;
#endif
    basis.origin = view.current.eye.xyz;
    basis.forward = view.currentBasis.forward.xyz;
    basis.rightHalfFov = view.currentBasis.rightHalfFov.xyz;
    basis.upHalfFov = view.currentBasis.upHalfFov.xyz;
    basis.invResolution = float2(view.currentBasis.forward.w, view.currentBasis.rightHalfFov.w);
    return basis;
}

public Ray cameraRayFromPixel(CameraRayBasis basis, float2 pixel)
{
    float2 ndc = float2(pixel.x * basis.invResolution.x * 2.0 - 1.0, 1.0 - pixel.y * basis.invResolution.y * 2.0);
    Ray ray;
#if !METALLIC_DEFERRED_FAST_PATH
    if (basis.isOrthographic) {
        ray.origin = basis.origin + basis.rightHalfFov * ndc.x + basis.upHalfFov * ndc.y;
        ray.direction = basis.forward;
    } else
#endif
    {
        ray.origin = basis.origin;
        ray.direction = Metallic::safeNormalize(basis.forward + basis.rightHalfFov * ndc.x + basis.upHalfFov * ndc.y, basis.forward);
    }
    return ray;
}

public float rasterRayDistanceFromDepth(float depth, Ray ray, ViewConstants view)
{
    ViewCameraConstants camera = view.current;
#if METALLIC_DEFERRED_FAST_PATH
    float viewDepth = camera.clipOrtho.x * camera.clipOrtho.y / max(camera.clipOrtho.x + depth * (camera.clipOrtho.y - camera.clipOrtho.x), 1e-6);
#else
    float viewDepth = view.currentBasis.upHalfFov.w > 0.5 ? lerp(camera.clipOrtho.y, camera.clipOrtho.x, depth)
        : camera.clipOrtho.x * camera.clipOrtho.y / max(camera.clipOrtho.x + depth * (camera.clipOrtho.y - camera.clipOrtho.x), 1e-6);
#endif
    float3 forward = view.currentBasis.forward.xyz;
    return (viewDepth - dot(ray.origin - camera.eye.xyz, forward)) / max(dot(ray.direction, forward), 1e-6);
}

public float rasterRayDistance(uint2 pixel, Ray ray, ViewConstants view)
{
    float depth = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset)).Load(int3(pixel, 0));
    return rasterRayDistanceFromDepth(depth, ray, view);
}

} // namespace Metallic.VisibilityView
