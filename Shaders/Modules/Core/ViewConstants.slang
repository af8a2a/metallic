#language slang 2026
implementing ShaderCore;

namespace Metallic
{
public struct ViewCameraConstants
{
    public float4 eye;
    public float4 center;
    public float4 upProjection;
    public float4 viewport;
    public float4 clipOrtho; // near plane, far plane, orthographic height, fixed 1 for reversed Z.
};

public struct ViewCameraBasis
{
    public float4 forward;      // xyz = unit forward,      w = 1.0 / max(renderWidth, 1)
    public float4 rightHalfFov; // xyz = right * halfWidth, w = 1.0 / max(renderHeight, 1)
    public float4 upHalfFov;    // xyz = up * halfHeight,   w = orthographic ? 1.0 : 0.0
    public float4 projection;   // x = 1/(halfWidth*denomX), y = 1/(halfHeight^2), z = coneWidth, w = coneSpread
};

public struct ViewConstants
{
    public ViewCameraConstants current;
    public ViewCameraConstants previous;
    public float4 jitter;
    public uint4 frame;
    public float4 outputSize;
    public ViewCameraBasis currentBasis;
    public ViewCameraBasis previousBasis;
};

public float3 rayDirectionFromPixel(float2 pixel, ViewConstants view)
{
    ViewCameraBasis basis = view.currentBasis;
    if (basis.upHalfFov.w > 0.5) {
        return basis.forward.xyz;
    }
    float2 ndc = float2(pixel.x * basis.forward.w * 2.0 - 1.0, 1.0 - pixel.y * basis.rightHalfFov.w * 2.0);
    return safeNormalize(
        basis.forward.xyz + basis.rightHalfFov.xyz * ndc.x + basis.upHalfFov.xyz * ndc.y,
        basis.forward.xyz);
}

public float3 rayOriginFromPixel(float2 pixel, ViewConstants view)
{
    ViewCameraBasis basis = view.currentBasis;
    if (basis.upHalfFov.w <= 0.5) {
        return view.current.eye.xyz;
    }
    float2 ndc = float2(pixel.x * basis.forward.w * 2.0 - 1.0, 1.0 - pixel.y * basis.rightHalfFov.w * 2.0);
    return view.current.eye.xyz + basis.rightHalfFov.xyz * ndc.x + basis.upHalfFov.xyz * ndc.y;
}

public bool projectWorldToUv(float3 worldPosition, ViewCameraConstants camera, ViewCameraBasis basis, out float2 uv)
{
    float3 view = worldPosition - camera.eye.xyz;
    float2 ndc;
    if (basis.upHalfFov.w > 0.5) {
        ndc = float2(
            dot(view, basis.rightHalfFov.xyz) * basis.projection.x,
            dot(view, basis.upHalfFov.xyz) * basis.projection.y);
    } else {
        float viewZ = dot(view, basis.forward.xyz);
        if (viewZ <= max(camera.clipOrtho.x, 0.0001)) {
            uv = float2(0.0, 0.0);
            return false;
        }
        float invZ = 1.0 / viewZ;
        ndc = float2(
            dot(view, basis.rightHalfFov.xyz) * (basis.projection.x * invZ),
            dot(view, basis.upHalfFov.xyz) * (basis.projection.y * invZ));
    }
    uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return true;
}

public float cameraLinearDepth(float3 worldPosition, ViewConstants view)
{
    return max(dot(worldPosition - view.current.eye.xyz, view.currentBasis.forward.xyz), 0.0);
}
} // namespace Metallic
