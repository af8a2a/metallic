#language slang 2026
module ScenePathMath;

import ShaderCore;
import ScenePathTypes;
import Material;

namespace Metallic.ScenePath
{
using Metallic.Material;

internal static const float kPi = 3.14159265358979323846;

public float3 safeNormalize(float3 value, float3 fallback)
{
    float lengthSquared = dot(value, value);
    return lengthSquared > 0.00000001 ? value * rsqrt(lengthSquared) : fallback;
}

public float3 safeTriangleNormal(float3 edge1, float3 edge2, float3 fallback)
{
    float3 unnormalizedNormal = cross(edge1, edge2);
    float normalLengthSquared = dot(unnormalizedNormal, unnormalizedNormal);
    float edgeLengthProduct = dot(edge1, edge1) * dot(edge2, edge2);
    if (edgeLengthProduct <= 0.0 ||
        normalLengthSquared <= edgeLengthProduct * 1e-12) {
        return fallback;
    }
    return unnormalizedNormal * rsqrt(normalLengthSquared);
}

public uint hash(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

public float rand(inout uint state)
{
    state = hash(state);
    return float(state & 0x00ffffffu) / 16777216.0;
}

public float4 rand4(inout uint state)
{
    return float4(rand(state), rand(state), rand(state), rand(state));
}

public float safeLog2(float value)
{
    return log2(max(value, 0.0000001));
}

public RayCone makeRayCone(float width, float spreadAngle)
{
    RayCone rayCone;
    rayCone.width = width;
    rayCone.spreadAngle = spreadAngle;
    return rayCone;
}

public RayCone propagateRayCone(RayCone rayCone, float distance)
{
    rayCone.width = abs(rayCone.width) + abs(rayCone.spreadAngle) * max(distance, 0.0);
    return rayCone;
}

public float rayConeSpreadAngleExpansionByScatterPdf(float bsdfScatterPdf)
{
    float inversePdfSolidAngle = (1.0 / max(bsdfScatterPdf, 0.000001)) / (2.0 * kPi);
    return 0.3 * 2.0 * acos(max(-1.0, 1.0 - inversePdfSolidAngle));
}

public RayCone expandRayConeAfterScatter(RayCone rayCone, float bsdfScatterPdf)
{
    rayCone.spreadAngle = min(
        rayCone.spreadAngle + rayConeSpreadAngleExpansionByScatterPdf(bsdfScatterPdf),
        2.0 * kPi);
    return rayCone;
}

public ViewCameraBasis computeViewCameraBasis(ViewCameraConstants camera)
{
    float3 forward = safeNormalize(camera.center.xyz - camera.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = safeNormalize(camera.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = safeNormalize(cross(forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = safeNormalize(cross(right, forward), float3(0.0, 1.0, 0.0));
    float aspect = max(camera.viewport.x, 0.001);
    float2 resolution = max(camera.viewport.yz, float2(1.0));
    float2 invResolution = 1.0 / resolution;
    bool orthographic = camera.upProjection.w > 0.5;
    float halfHeight = orthographic
        ? max(camera.clipOrtho.z * 0.5, 0.0001)
        : max(tan(clamp(camera.viewport.w, 0.017453292, 3.12413936) * 0.5), 0.0001);
    float halfWidth = aspect * halfHeight;
    float denomX = max(halfWidth, 0.0001);
    float2 cone = primaryTextureRayCone(uint2(resolution), camera.viewport.x,
        camera.viewport.w, camera.clipOrtho.z, orthographic);

    ViewCameraBasis basis;
    basis.forward = float4(forward, invResolution.x);
    basis.rightHalfFov = float4(right * halfWidth, invResolution.y);
    basis.upHalfFov = float4(up * halfHeight, orthographic ? 1.0 : 0.0);
    basis.projection = float4(1.0 / (halfWidth * denomX), 1.0 / (halfHeight * halfHeight), cone.x, cone.y);
    return basis;
}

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

public RayCone primaryRayConeFromPixel(float2 pixel, ViewConstants view)
{
    return makeRayCone(view.currentBasis.projection.z, view.currentBasis.projection.w);
}

public float3 offsetRay(float3 position, float3 normal)
{
    return position + normal * 0.001;
}

public float3 cameraForwardFrom(float4 eye, float4 center)
{
    return safeNormalize(center.xyz - eye.xyz, float3(0.0, 0.0, -1.0));
}

public float3 cameraRightFrom(float3 forward, float3 cameraUp)
{
    return safeNormalize(cross(forward, safeNormalize(cameraUp, float3(0.0, 1.0, 0.0))), float3(1.0, 0.0, 0.0));
}

public float3 cameraUpFrom(float3 forward, float3 right)
{
    return safeNormalize(cross(right, forward), float3(0.0, 1.0, 0.0));
}

public bool projectWorldToUv(
    float3 worldPosition,
    float4 eye,
    float4 center,
    float4 upProjection,
    float4 viewport,
    float4 clipOrtho,
    out float2 uv)
{
    float3 forward = cameraForwardFrom(eye, center);
    float3 right = cameraRightFrom(forward, upProjection.xyz);
    float3 up = cameraUpFrom(forward, right);
    float3 view = worldPosition - eye.xyz;
    float aspect = max(viewport.x, 0.001);
    float2 ndc;
    if (upProjection.w > 0.5) {
        float halfHeight = max(clipOrtho.z * 0.5, 0.0001);
        ndc = float2(
            dot(view, right) / max(halfHeight * aspect, 0.0001),
            dot(view, up) / halfHeight);
    } else {
        float viewZ = dot(view, forward);
        if (viewZ <= max(clipOrtho.x, 0.0001)) {
            uv = float2(0.0, 0.0);
            return false;
        }
        float fovRadians = clamp(viewport.w, 0.017453292, 3.12413936);
        float halfHeight = max(tan(fovRadians * 0.5), 0.0001);
        ndc = float2(
            dot(view, right) / max(viewZ * aspect * halfHeight, 0.0001),
            dot(view, up) / max(viewZ * halfHeight, 0.0001));
    }
    uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return true;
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

// SDK guide textures use standard depth (near 0, far 1), independently of the
// renderer's reversed-Z attachments and projection.
public float cameraHardwareDepth(float linearDepth, ViewCameraConstants camera)
{
    float zNear = max(camera.clipOrtho.x, 0.0001);
    float zFar = max(camera.clipOrtho.y, zNear + 0.0001);
    float viewDepth = clamp(linearDepth, zNear, zFar);
    if (camera.upProjection.w > 0.5) {
        return saturate((viewDepth - zNear) / (zFar - zNear));
    }
    return saturate(
        zFar / (zFar - zNear) -
        (zNear * zFar) / ((zFar - zNear) * viewDepth));
}

public float2 motionVectorToPrevious(float3 worldPosition, float2 currentPixelCenter, ViewConstants view)
{
    if (view.frame.y == 0u) {
        return float2(0.0, 0.0);
    }

    float2 previousUv;
    if (!projectWorldToUv(worldPosition, view.previous, view.previousBasis, previousUv)) {
        return float2(0.0, 0.0);
    }
    // The hit came from the jittered primary ray. Subtract that same sample
    // position so a stationary camera produces zero motion, as required by
    // Streamline's motionVectorsJittered = false contract.
    float2 samplePixel = currentPixelCenter + view.jitter.xy;
    float2 currentUv = samplePixel * float2(view.currentBasis.forward.w, view.currentBasis.rightHalfFov.w);
    return previousUv - currentUv;
}

public float2 skyMotionVectorToPrevious(float3 direction, float2 currentPixelCenter, ViewConstants view)
{
    // A sky direction is a point at infinity (w = 0). Project it relative to
    // the previous eye so camera translation cannot create sky parallax.
    if (view.current.upProjection.w > 0.5) {
        return float2(0.0, 0.0);
    }
    return motionVectorToPrevious(
        view.previous.eye.xyz + direction * max(view.previous.clipOrtho.y, 1.0),
        currentPixelCenter,
        view);
}

public void computeTriangleTangentSpace(
    float3 p0,
    float3 p1,
    float3 p2,
    float2 uv0,
    float2 uv1,
    float2 uv2,
    float3 normal,
    out float3 tangent,
    out float3 bitangent)
{
    float3 edge1 = p1 - p0;
    float3 edge2 = p2 - p0;
    float2 deltaUv1 = uv1 - uv0;
    float2 deltaUv2 = uv2 - uv0;
    float determinant = deltaUv1.x * deltaUv2.y - deltaUv1.y * deltaUv2.x;

    if (abs(determinant) <= 0.0000001) {
        float3 referenceAxis = abs(normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
        tangent = safeNormalize(cross(referenceAxis, normal), float3(1.0, 0.0, 0.0));
        bitangent = safeNormalize(cross(normal, tangent), float3(0.0, 1.0, 0.0));
        return;
    }

    float invDeterminant = 1.0 / determinant;
    tangent = (edge1 * deltaUv2.y - edge2 * deltaUv1.y) * invDeterminant;
    bitangent = (edge2 * deltaUv1.x - edge1 * deltaUv2.x) * invDeterminant;
}

} // namespace Metallic.ScenePath
