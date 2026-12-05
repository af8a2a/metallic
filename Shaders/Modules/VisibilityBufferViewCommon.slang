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

public struct CameraRayBasis
{
    public float3 origin;
    public float3 forward;
    public float3 rightHalfFov;
    public float3 upHalfFov;
    public float2 invResolution;
    public bool isOrthographic;
};

public CameraRayBasis makeCameraRayBasis(ViewCameraConstants camera)
{
    CameraRayBasis basis;
#if METALLIC_DEFERRED_FAST_PATH
    basis.isOrthographic = false;
#else
    basis.isOrthographic = camera.upProjection.w > 0.5;
#endif
    basis.origin = camera.eye.xyz;
    basis.forward = Metallic.ScenePath::safeNormalize(camera.center.xyz - camera.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = Metallic.ScenePath::safeNormalize(camera.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = Metallic.ScenePath::safeNormalize(cross(basis.forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = Metallic.ScenePath::safeNormalize(cross(right, basis.forward), float3(0.0, 1.0, 0.0));
    float aspect = max(camera.viewport.x, 0.001);
    basis.invResolution = 1.0 / max(camera.viewport.yz, float2(1.0));

#if !METALLIC_DEFERRED_FAST_PATH
    if (basis.isOrthographic) {
        float halfHeight = max(camera.clipOrtho.z * 0.5, 0.0001);
        basis.rightHalfFov = right * (halfHeight * aspect);
        basis.upHalfFov = up * halfHeight;
    } else
#endif
    {
        float fovRadians = clamp(camera.viewport.w, 0.017453292, 3.12413936);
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

public float rasterRayDistance(uint2 pixel, Ray ray, ViewCameraConstants camera)
{
    float depth = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset)).Load(int3(pixel, 0));
#if METALLIC_DEFERRED_FAST_PATH
    float viewDepth = camera.clipOrtho.x * camera.clipOrtho.y / max(camera.clipOrtho.x + depth * (camera.clipOrtho.y - camera.clipOrtho.x), 1e-6);
#else
    float viewDepth = camera.upProjection.w > 0.5 ? lerp(camera.clipOrtho.y, camera.clipOrtho.x, depth)
        : camera.clipOrtho.x * camera.clipOrtho.y / max(camera.clipOrtho.x + depth * (camera.clipOrtho.y - camera.clipOrtho.x), 1e-6);
#endif
    float3 forward = cameraForwardFrom(camera.eye, camera.center);
    return (viewDepth - dot(ray.origin - camera.eye.xyz, forward)) / max(dot(ray.direction, forward), 1e-6);
}

} // namespace Metallic.VisibilityView
