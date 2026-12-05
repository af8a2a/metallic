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

namespace Metallic.VisibilityView
{

public ScenePathTracePush deferredViewPush()
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    if ((push.deferredSettings & kScenePathTraceUseGlobalView) != 0u) {
        ViewConstants view = resolveBuffer<StructuredBuffer<ViewConstants>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneViewOffset))[0];
        push.eye = view.current.eye;
        push.center = view.current.center;
        push.upProjection = view.current.upProjection;
        push.viewport = view.current.viewport;
        push.clipOrtho = view.current.clipOrtho;
        push.previousEye = view.previous.eye;
        push.previousCenter = view.previous.center;
        push.previousUpProjection = view.previous.upProjection;
        push.previousViewport = view.previous.viewport;
        push.previousClipOrtho = view.previous.clipOrtho;
        push.jitterOffsetX = view.jitter.x;
        push.jitterOffsetY = view.jitter.y;
        push.previousCameraValid = view.frame.y;
        push.temporalJitter = view.frame.z;
    }
    return push;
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

public CameraRayBasis makeCameraRayBasis(ScenePathTracePush push)
{
    CameraRayBasis basis;
#if METALLIC_DEFERRED_FAST_PATH
    basis.isOrthographic = false;
#else
    basis.isOrthographic = push.upProjection.w > 0.5;
#endif
    basis.origin = push.eye.xyz;
    basis.forward = Metallic.ScenePath::safeNormalize(push.center.xyz - push.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = Metallic.ScenePath::safeNormalize(push.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = Metallic.ScenePath::safeNormalize(cross(basis.forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = Metallic.ScenePath::safeNormalize(cross(right, basis.forward), float3(0.0, 1.0, 0.0));
    float aspect = max(push.viewport.x, 0.001);
    basis.invResolution = 1.0 / float2(max(push.width, 1u), max(push.height, 1u));

#if !METALLIC_DEFERRED_FAST_PATH
    if (basis.isOrthographic) {
        float halfHeight = max(push.clipOrtho.z * 0.5, 0.0001);
        basis.rightHalfFov = right * (halfHeight * aspect);
        basis.upHalfFov = up * halfHeight;
    } else
#endif
    {
        float fovRadians = clamp(push.viewport.w, 0.017453292, 3.12413936);
        float halfHeight = tan(fovRadians * 0.5);
        basis.rightHalfFov = right * (aspect * halfHeight);
        basis.upHalfFov = up * halfHeight;
    }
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
        ray.direction = Metallic.ScenePath::safeNormalize(basis.forward + basis.rightHalfFov * ndc.x + basis.upHalfFov * ndc.y, basis.forward);
    }
    return ray;
}

public float rasterRayDistance(uint2 pixel, Ray ray, ScenePathTracePush push)
{
    float depth = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset)).Load(int3(pixel, 0));
#if METALLIC_DEFERRED_FAST_PATH
    float viewDepth = push.clipOrtho.x * push.clipOrtho.y / max(push.clipOrtho.x + depth * (push.clipOrtho.y - push.clipOrtho.x), 1e-6);
#else
    float viewDepth = push.upProjection.w > 0.5 ? lerp(push.clipOrtho.y, push.clipOrtho.x, depth)
        : push.clipOrtho.x * push.clipOrtho.y / max(push.clipOrtho.x + depth * (push.clipOrtho.y - push.clipOrtho.x), 1e-6);
#endif
    float3 forward = cameraForwardFrom(push.eye, push.center);
    return (viewDepth - dot(ray.origin - push.eye.xyz, forward)) / max(dot(ray.direction, forward), 1e-6);
}

} // namespace Metallic.VisibilityView
