#language slang 2026
module ScreenSpaceShadows;
import Core;
using Metallic;
import LightingCore;
using Metallic.Lighting;

// Reuse scene alpha-mask and neural-texture evaluation for closest-hit shadow rays.
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.ScenePath;
import SceneRayTraversal;
using Metallic.ScenePathTracing;

import NRDEncoding;
using Metallic.Interop.NRDEncoding;

#ifndef METALLIC_SHADOW_BINARY_VISIBILITY
#define METALLIC_SHADOW_BINARY_VISIBILITY 0
#endif
#ifndef METALLIC_SHADOW_RAY_CAPTURE
#define METALLIC_SHADOW_RAY_CAPTURE 0
#endif
#ifndef METALLIC_SHADOW_CELESTIAL_ONLY
#define METALLIC_SHADOW_CELESTIAL_ONLY 0
#endif
#ifndef METALLIC_SHADOW_STRICT_OPAQUE
#define METALLIC_SHADOW_STRICT_OPAQUE 0
#endif

// Distant geometry beyond this view depth uses per-pixel pure-HW opaque
// shadow traversal (FORCE_OPAQUE retains foliage canopy shadows while skipping
// alpha-texture decode and procedural voxel AABBs, with zero wave-block pops).
static const float kShadowFarOpaqueViewZ = 240.0;

#define gShadowParameters resolveBuffer<StructuredBuffer<ShadowParameters>>(getResourceParameters<SceneResourceParameters>().shadowParameters)
#define gDepth resolveUniform(getResourceParameters<SceneResourceParameters>().shadowDepth)
#define gPenumbra resolveUniform(getResourceParameters<SceneResourceParameters>().penumbra)
#define gNormal resolveUniform(getResourceParameters<SceneResourceParameters>().shadowNormal)
#define gViewZ resolveUniform(getResourceParameters<SceneResourceParameters>().shadowViewZ)
#define gMotion resolveUniform(getResourceParameters<SceneResourceParameters>().shadowMotion)
#define gRawShadow resolveUniform(getResourceParameters<SceneResourceParameters>().shadowVisibility)
#define gShadow resolveUniform(getResourceParameters<SceneResourceParameters>().shadowOutput)

import SceneShadowQueries;
using Metallic.SceneShadowQueries;

struct ShadowCameraBasis
{
    float3 forward;
    float3 right;
    float3 up;
    float halfHeightScale;
    float aspect;
    float2 invViewport;
    bool ortho;
};

ShadowCameraBasis makeShadowCameraBasis(ViewCameraConstants camera)
{
    ShadowCameraBasis basis;
    basis.forward = normalize(camera.center.xyz - camera.eye.xyz);
    basis.right = normalize(cross(basis.forward, camera.upProjection.xyz));
    basis.up = cross(basis.right, basis.forward);
    basis.ortho = camera.upProjection.w > 0.5;
    basis.halfHeightScale = basis.ortho ? camera.clipOrtho.z * 0.5 : tan(camera.viewport.w * 0.5);
    basis.aspect = camera.viewport.x;
    basis.invViewport = rcp(camera.viewport.yz);
    return basis;
}

float shadowLinearDepthFromRaw(float depth, ViewCameraConstants camera)
{
    float nearPlane = camera.clipOrtho.x, farPlane = camera.clipOrtho.y;
    if (camera.upProjection.w > 0.5) { return lerp(farPlane, nearPlane, depth); }
    // Keep reversed-Z precision when the near/far ratio is very small.
    float denominator = nearPlane + depth * (farPlane - nearPlane);
    return nearPlane * farPlane / max(denominator, 1e-7);
}

float shadowLinearDepth(int2 pixel, ViewCameraConstants camera)
{
    return shadowLinearDepthFromRaw(gDepth.Load(int3(pixel, 0)), camera);
}

float3 shadowWorldPositionFast(int2 pixel, float z, ViewCameraConstants camera, float2 jitter, ShadowCameraBasis basis)
{
    float2 uv = (float2(pixel) + 0.5 + jitter) * basis.invViewport;
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float halfHeight = basis.ortho ? basis.halfHeightScale : z * basis.halfHeightScale;
    return camera.eye.xyz + basis.forward * z + halfHeight *
        (basis.right * ndc.x * basis.aspect + basis.up * ndc.y);
}

#if !METALLIC_SHADOW_BINARY_VISIBILITY || METALLIC_SHADOW_RAY_CAPTURE
float3 shadowProjectFast(float3 position, ViewCameraConstants camera, ShadowCameraBasis basis)
{
    float3 delta = position - camera.eye.xyz;
    float z = dot(delta, basis.forward);
    float halfHeight = basis.ortho ? basis.halfHeightScale : max(z, 1e-6) * basis.halfHeightScale;
    return float3(float2(dot(delta, basis.right) / (halfHeight * basis.aspect),
        -dot(delta, basis.up) / halfHeight) * 0.5 + 0.5, z);
}
#endif

float3 shadowDepthNormalFast(int2 pixel, float centerZ, float3 position, ViewCameraConstants camera,
    float2 jitter, ShadowCameraBasis basis)
{
    int2 last = int2(camera.viewport.yz) - 1;
    int2 left = max(pixel - int2(1, 0), int2(0));
    int2 right = min(pixel + int2(1, 0), last);
    int2 top = max(pixel - int2(0, 1), int2(0));
    int2 bottom = min(pixel + int2(0, 1), last);
    float leftZ = shadowLinearDepth(left, camera);
    float rightZ = shadowLinearDepth(right, camera);
    float topZ = shadowLinearDepth(top, camera);
    float bottomZ = shadowLinearDepth(bottom, camera);
    // Choose the neighbor on the same surface at depth discontinuities.
    bool useLeft = pixel.x == last.x || (pixel.x > 0 && abs(leftZ - centerZ) < abs(rightZ - centerZ));
    bool useTop = pixel.y == last.y || (pixel.y > 0 && abs(topZ - centerZ) < abs(bottomZ - centerZ));
    float3 dx = useLeft
        ? position - shadowWorldPositionFast(left, leftZ, camera, jitter, basis)
        : shadowWorldPositionFast(right, rightZ, camera, jitter, basis) - position;
    float3 dy = useTop
        ? position - shadowWorldPositionFast(top, topZ, camera, jitter, basis)
        : shadowWorldPositionFast(bottom, bottomZ, camera, jitter, basis) - position;
    float3 normal = cross(dy, dx);
    return dot(normal, normal) > 1e-20 ? normalize(normal)
        : normalize(camera.eye.xyz - camera.center.xyz);
}

#if !METALLIC_SHADOW_BINARY_VISIBILITY || METALLIC_SHADOW_RAY_CAPTURE
uint shadowHash(uint seed)
{
    seed ^= seed >> 16;
    seed *= 0x7feb352du;
    seed ^= seed >> 15;
    seed *= 0x846ca68bu;
    return seed ^ (seed >> 16);
}

float shadowRandom(inout uint seed)
{
    seed = shadowHash(seed);
    return float(seed >> 8) * (1.0 / 16777216.0);
}
#else
// Temporally-static 4x4 Bayer-ordered Vogel spiral disk sample.
// Every 4x4 tile covers all 16 stratified disk points once with zero frame RNG,
// so pairing with the 5x5 partition-of-unity spatial filter yields smooth,
// shift-invariant 16-spp-equivalent soft penumbras with 0% static-camera jitter.
float2 shadowStratifiedDiskSample(uint2 pixel)
{
    static const uint kBayer4x4[16] = {
         0u,  8u,  2u, 10u,
        12u,  4u, 14u,  6u,
         3u, 11u,  1u,  9u,
        15u,  7u, 13u,  5u
    };
    uint idx = kBayer4x4[((pixel.y & 3u) << 2u) | (pixel.x & 3u)];
    float radius = sqrt((float(idx) + 0.5) * (1.0 / 16.0));
    float angle = (float(idx) + 0.5) * 2.399963229728653;
    return radius * float2(cos(angle), sin(angle));
}
#endif

// Preserves exact baseBias for close-up geometry (viewZ <= 20 m) while scaling
// bias gently with distance to clear LOD/voxel-to-fallback-BLAS depth offsets.
float3 shadowRayOriginWithBias(float3 position, float3 normal, float3 lightDir, float baseBias, float viewZ,
    bool isCelestial, float maxLightDist)
{
#if METALLIC_SHADOW_RAY_CAPTURE
    return position + normal * baseBias;
#else
    float distBias = min(max(viewZ - 20.0, 0.0) * 0.0022, 0.45);
    if (!isCelestial) {
        distBias = min(distBias, max(maxLightDist * 0.15 - baseBias, 0.0));
    }
    return position + normal * (baseBias + distBias) + lightDir * (distBias * 0.6);
#endif
}

[shader("compute")]
[numthreads(8, 8, 1)]
void rayTracedShadowsMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ShadowParameters p = gShadowParameters[0];
    uint2 pixel = dispatchId.xy;
    uint2 size = uint2(p.view.current.viewport.yz);
    if (any(pixel >= size)) { return; }
#if METALLIC_SHADOW_RAY_CAPTURE
    ShadowRayCaptureRecord capture = (ShadowRayCaptureRecord)0;
    capture.rawCommittedT = -1.0;
    capture.instanceId = capture.clusterId = capture.primitiveId = 0xffffffffu;
#endif
    float viewZ = shadowLinearDepth(int2(pixel), p.view.current);
    bool background = viewZ >= p.view.current.clipOrtho.y * 0.9999;
    if (background) {
#if !METALLIC_SHADOW_BINARY_VISIBILITY || METALLIC_SHADOW_RAY_CAPTURE
        gViewZ[pixel] = 1e6;
        gNormal[pixel] = packNrdNormalRoughness(float3(0, 0, 1), 1.0, 0.0);
        gMotion[pixel] = float4(0.0);
        gPenumbra[pixel] = kNRDFP16Max;
#endif
        gShadow[pixel] = 1.0;
#if METALLIC_SHADOW_RAY_CAPTURE
        capture.shadowDistance = kNRDFP16Max;
        capture.penumbra = kNRDFP16Max;
        capture.visibility = 1.0;
        ((ShadowRayCaptureRecord*)getConstants<ShadowGeometryPush>().outputAddress)[pixel.y * size.x + pixel.x] = capture;
#endif
        return;
    }

#if METALLIC_SHADOW_BINARY_VISIBILITY && !METALLIC_SHADOW_RAY_CAPTURE
    if (p.control.x == 0u) {
        gShadow[pixel] = 1.0;
        return;
    }
#endif

    ShadowCameraBasis curBasis = makeShadowCameraBasis(p.view.current);
    float2 jitter = p.view.frame.z != 0u ? p.view.jitter.xy : float2(0.0);
    float3 position = shadowWorldPositionFast(int2(pixel), viewZ, p.view.current, jitter, curBasis);
    float3 normal = shadowDepthNormalFast(int2(pixel), viewZ, position, p.view.current, jitter, curBasis);

#if !METALLIC_SHADOW_BINARY_VISIBILITY || METALLIC_SHADOW_RAY_CAPTURE
    gViewZ[pixel] = viewZ;
    gNormal[pixel] = packNrdNormalRoughness(normal, 1.0, 0.0);
    float2 motion = float2(0.0);
    if (p.view.frame.y != 0u) {
        ShadowCameraBasis prevBasis = makeShadowCameraBasis(p.view.previous);
        float3 previous = shadowProjectFast(position, p.view.previous, prevBasis);
        float2 currentUv = shadowProjectFast(position, p.view.current, curBasis).xy;
        if (previous.z > p.view.previous.clipOrtho.x) { motion = previous.xy - currentUv; }
    }
    gMotion[pixel] = float4(motion, 0.0, 0.0);
#endif

#if METALLIC_SHADOW_BINARY_VISIBILITY && !METALLIC_SHADOW_RAY_CAPTURE
    bool occluded = false;
#if METALLIC_SHADOW_CELESTIAL_ONLY
    float3 irradiance = p.light.colorIntensity.xyz * p.light.colorIntensity.w;
    if (any(irradiance > 0.0)) {
        float3 lightDir = normalize(-p.light.directionType.xyz);
        float3 origin = shadowRayOriginWithBias(position, normal, lightDir, p.trace.z, viewZ, true, p.trace.x);
        float3 direction = lightDir;
        if (p.shape.z > 0.0 && p.trace.w > 1e-6) {
            float2 disk2 = shadowStratifiedDiskSample(pixel);
            float3 tangent = normalize(cross(abs(lightDir.z) < 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), lightDir));
            float3 bitangent = cross(lightDir, tangent);
            direction = normalize(lightDir + p.trace.w * (disk2.x * tangent + disk2.y * bitangent));
        }
        float rayLength = p.trace.x;
        if (rayLength > 0.001) {
#if METALLIC_SHADOW_STRICT_OPAQUE
            occluded = traceGeometryShadowOccludedStrictOpaque(origin, direction, rayLength);
#else
            if (viewZ > kShadowFarOpaqueViewZ) {
                occluded = traceGeometryShadowOccludedStrictOpaque(origin, direction, rayLength);
            } else {
                occluded = traceGeometryShadowOccluded(origin, direction, rayLength);
            }
#endif
        }
    }
#else
    bool celestialSource = p.control.y != 0u;
    PunctualLightSample light;
    if (celestialSource) {
        GPUCelestialLight celestial = (GPUCelestialLight)0;
        celestial.direction = p.light.directionType.xyz;
        celestial.irradiance = p.light.colorIntensity.xyz * p.light.colorIntensity.w;
        celestial.flags = kCelestialLightEnabled | kCelestialLightCastsShadow;
        light = sampleCelestialLightData(celestial);
    } else {
        light = samplePunctualLightData(p.light, position);
    }
    if (any(light.illuminance > 0.0)) {
        float3 origin = shadowRayOriginWithBias(position, normal, light.direction, p.trace.z, viewZ, celestialSource, light.distance);
        float3 direction;
        float rayLength = p.trace.x;
        float effectiveRadius = celestialSource ? p.trace.w : p.shape.x;
        if (p.shape.z > 0.0 && effectiveRadius > 1e-6) {
            float2 disk2 = shadowStratifiedDiskSample(pixel);
            float3 tangent = normalize(cross(abs(light.direction.z) < 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), light.direction));
            float3 bitangent = cross(light.direction, tangent);
            float3 disk = disk2.x * tangent + disk2.y * bitangent;
            if (celestialSource) {
                direction = normalize(light.direction + p.trace.w * disk);
            } else {
                float3 target = p.light.positionRange.xyz + p.shape.x * disk;
                float3 delta = target - origin;
                float targetDistance = length(delta);
                direction = delta / max(targetDistance, 1e-6);
                rayLength = min(rayLength, targetDistance - 0.001);
            }
        } else if (celestialSource) {
            direction = normalize(light.direction);
        } else {
            float3 delta = p.light.positionRange.xyz - origin;
            float targetDistance = length(delta);
            direction = delta / max(targetDistance, 1e-6);
            rayLength = min(rayLength, targetDistance - 0.001);
        }
        if (rayLength > 0.001) {
#if METALLIC_SHADOW_STRICT_OPAQUE
            occluded = traceGeometryShadowOccludedStrictOpaque(origin, direction, rayLength);
#else
            if (viewZ > kShadowFarOpaqueViewZ) {
                occluded = traceGeometryShadowOccludedStrictOpaque(origin, direction, rayLength);
            } else {
                occluded = traceGeometryShadowOccluded(origin, direction, rayLength);
            }
#endif
        }
    }
#endif
    gShadow[pixel] = occluded ? 0.0 : 1.0;
#else
    float distance = kNRDFP16Max;
    float penumbra = kNRDFP16Max;
    if (p.control.x != 0u) {
        // The shadow adapter carries an explicit domain; generic local records
        // never regain a directional variant through this shader-only conversion.
        bool celestialSource = p.control.y != 0u;
        PunctualLightSample light;
        if (celestialSource) {
            GPUCelestialLight celestial = (GPUCelestialLight)0;
            celestial.direction = p.light.directionType.xyz;
            celestial.irradiance = p.light.colorIntensity.xyz * p.light.colorIntensity.w;
            celestial.flags = kCelestialLightEnabled | kCelestialLightCastsShadow;
            light = sampleCelestialLightData(celestial);
        } else {
            light = samplePunctualLightData(p.light, position);
        }
        if (any(light.illuminance > 0.0)) {
            float3 origin = shadowRayOriginWithBias(position, normal, light.direction, p.trace.z, viewZ, celestialSource, light.distance);
            float3 direction;
            float rayLength = p.trace.x;
            if (p.shape.y > 0.0) {
                uint seed = shadowHash(pixel.x + pixel.y * size.x + shadowHash(p.view.frame.x));
                float2 random = float2(shadowRandom(seed), shadowRandom(seed));
                float angle = random.x * 6.28318530718;
                float radius = sqrt(random.y);
                float3 tangent = normalize(cross(abs(light.direction.z) < 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), light.direction));
                float3 bitangent = cross(light.direction, tangent);
                float angularRadius = celestialSource ? p.trace.w : p.shape.x / max(light.distance, 1e-4);
                // NRD-Sample/TraceOpaque.cs.hlsl: sample the source disk, query the
                // scene TLAS, then pack the blocker distance and tan(angular radius).
                float3 disk = radius * (cos(angle) * tangent + sin(angle) * bitangent);
                if (celestialSource) {
                    direction = normalize(light.direction + angularRadius * disk);
                } else {
                    // End at the sampled local emitter, accounting for the origin offset.
                    float3 target = p.light.positionRange.xyz + p.shape.x * disk;
                    float3 delta = target - origin;
                    float targetDistance = length(delta);
                    direction = delta / max(targetDistance, 1e-6);
                    rayLength = min(rayLength, targetDistance - 0.001);
                }
            } else if (celestialSource) {
                direction = normalize(light.direction);
            } else {
                float3 delta = p.light.positionRange.xyz - origin;
                float targetDistance = length(delta);
                direction = delta / max(targetDistance, 1e-6);
                rayLength = min(rayLength, targetDistance - 0.001);
            }
            if (rayLength > 0.001) { distance = traceGeometryShadow(origin, direction, rayLength
#if METALLIC_SHADOW_RAY_CAPTURE
                , capture
#endif
            ); }
            penumbra = celestialSource ? packNrdPenumbra(distance, p.trace.w)
                : packNrdPenumbra(distance, light.distance, p.shape.x * 2.0);
        }
    }
    gPenumbra[pixel] = penumbra;
    // SIGMA reads the previous encoded output during Copy; preserve it until denoising.
    if (p.shape.y == 0.0) { gShadow[pixel] = distance >= kNRDFP16Max ? 1.0 : 0.0; }
#if METALLIC_SHADOW_RAY_CAPTURE
    capture.shadowDistance = distance;
    capture.penumbra = penumbra;
    capture.visibility = distance >= kNRDFP16Max ? 1.0 : 0.0;
    ((ShadowRayCaptureRecord*)getConstants<ShadowGeometryPush>().outputAddress)[pixel.y * size.x + pixel.x] = capture;
#endif
#endif
}

groupshared float sFilterShadow[12][12];
groupshared float sFilterDepth[12][12];

// Lightweight plane-aware 5x5 partition-of-unity spatial filter for non-NRD
// builds when sigmaDenoise is enabled. Averages all 16 stratified disk strata
// with exact uniform 1/16 weight on smooth surfaces while stopping at depth
// discontinuities, outputting SIGMA's sqrt(visibility) encoding.
[shader("compute")]
[numthreads(8, 8, 1)]
void rayTracedShadowSpatialFilterMain(
    uint3 dispatchId : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint groupIndex : SV_GroupIndex)
{
    ShadowParameters p = gShadowParameters[0];
    uint2 size = uint2(p.view.current.viewport.yz);
    int2 maxPixel = max(int2(size) - 1, int2(0));
    int2 tileOrigin = int2(groupId.xy) * 8 - 2;

    for (uint idx = groupIndex; idx < 144u; idx += 64u) {
        uint lx = idx % 12u;
        uint ly = idx / 12u;
        int2 samplePx = clamp(tileOrigin + int2(lx, ly), int2(0), maxPixel);
        sFilterShadow[ly][lx] = gRawShadow.Load(int3(samplePx, 0));
        sFilterDepth[ly][lx] = shadowLinearDepth(samplePx, p.view.current);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 pixel = dispatchId.xy;
    if (any(pixel >= size)) { return; }

    uint cx = groupThreadId.x + 2u;
    uint cy = groupThreadId.y + 2u;
    float centerZ = sFilterDepth[cy][cx];
    if (centerZ >= p.view.current.clipOrtho.y * 0.9999) {
        gShadow[pixel] = 1.0;
        return;
    }

    float centerVis = sFilterShadow[cy][cx];
    bool celestialSource = p.control.y != 0u;
    float effectiveRadius = celestialSource ? p.trace.w : p.shape.x;
    if (p.control.x == 0u || effectiveRadius <= 1e-6) {
        gShadow[pixel] = centerVis;
        return;
    }

    float zL = sFilterDepth[cy][cx - 1u];
    float zR = sFilterDepth[cy][cx + 1u];
    float zU = sFilterDepth[cy - 1u][cx];
    float zD = sFilterDepth[cy + 1u][cx];
    float maxSlope = centerZ * 0.08;
    float dzdx = abs(zL - centerZ) < abs(zR - centerZ) ? (centerZ - zL) : (zR - centerZ);
    float dzdy = abs(zU - centerZ) < abs(zD - centerZ) ? (centerZ - zU) : (zD - centerZ);
    if (abs(dzdx) > maxSlope) { dzdx = 0.0; }
    if (abs(dzdy) > maxSlope) { dzdy = 0.0; }
    float invCenterZ = rcp(max(centerZ, 0.25));

    float sumVis = 0.0;
    float sumWeight = 0.0;
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        float wy = (dy == -2 || dy == 2) ? 0.5 : 1.0;
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            float wx = (dx == -2 || dx == 2) ? 0.5 : 1.0;
            float sampleZ = sFilterDepth[int(cy) + dy][int(cx) + dx];
            float expectedZ = centerZ + dzdx * float(dx) + dzdy * float(dy);
            float planeErr = abs(sampleZ - expectedZ) * invCenterZ;
            float wZ = exp2(-planeErr * planeErr * 16000.0);
            float w = wx * wy * wZ;
            sumVis += sFilterShadow[int(cy) + dy][int(cx) + dx] * w;
            sumWeight += w;
        }
    }
    float vis = sumWeight > 1e-6 ? saturate(sumVis / sumWeight) : centerVis;
    gShadow[pixel] = sqrt(vis);
}
