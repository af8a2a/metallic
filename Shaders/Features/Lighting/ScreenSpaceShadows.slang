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
#ifndef METALLIC_SHADOW_CHECKERBOARD
#define METALLIC_SHADOW_CHECKERBOARD 0
#endif

// Distant geometry beyond this view depth uses per-pixel pure-HW opaque
// shadow traversal (FORCE_OPAQUE retains foliage canopy shadows while skipping
// alpha-texture decode and procedural voxel AABBs, with zero wave-block pops).
static const float kShadowFarOpaqueViewZ = 65.0;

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

float3 shadowDepthNormalFromNeighbors(
    int2 pixel, float centerZ, float leftZ, float rightZ, float topZ, float bottomZ,
    float3 position, ViewCameraConstants camera, float2 jitter, ShadowCameraBasis basis)
{
    int2 last = int2(camera.viewport.yz) - 1;
    int2 left = max(pixel - int2(1, 0), int2(0));
    int2 right = min(pixel + int2(1, 0), last);
    int2 top = max(pixel - int2(0, 1), int2(0));
    int2 bottom = min(pixel + int2(0, 1), last);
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
#elif METALLIC_SHADOW_CHECKERBOARD
// Temporally-static 8-point Bayer-ordered Vogel spiral disk across the 8 even
// checkerboard pixels of every 4x4 tile. Under the 5x5 {0.5, 1, 1, 1, 0.5}
// spatial filter, both even and odd pixels integrate all 8 strata with exact
// uniform weight 1.0 -> ripple-free soft penumbras with 0% static-camera jitter.
float2 shadowStratifiedDiskSample(uint2 pixel)
{
    static const uint kCheckerBayer8[8] = {
        0u, 4u,
        6u, 2u,
        3u, 7u,
        5u, 1u
    };
    uint idx = kCheckerBayer8[((pixel.y & 3u) << 1u) | ((pixel.x >> 1u) & 1u)];
    float radius = sqrt((float(idx) + 0.5) * (1.0 / 8.0));
    float angle = (float(idx) + 0.5) * 2.399963229728653;
    return radius * float2(cos(angle), sin(angle));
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

// Conservative wave-coherent solid-backface predicate: returns true only when
// the local 3x3 depth surface is smooth, flat (tiny second derivative), and
// faces well away from the light (>14.5 deg past terminator). Gating the skip
// with WaveActiveAllTrue over a full wave guarantees that porous/double-sided
// foliage canopies and voxel crowns are never falsely shadowed.
bool isSmoothSolidBackfaceCandidate(
    float centerZ, float leftZ, float rightZ, float topZ, float bottomZ,
    float3 normal, float3 lightDir)
{
    if (dot(normal, lightDir) >= -0.25) { return false; }
    float maxDz = centerZ * 0.015;
    float maxCurv = centerZ * 0.006;
    bool smoothX = abs(leftZ - centerZ) < maxDz && abs(rightZ - centerZ) < maxDz &&
        abs((leftZ + rightZ) - 2.0 * centerZ) < maxCurv;
    bool smoothY = abs(topZ - centerZ) < maxDz && abs(bottomZ - centerZ) < maxDz &&
        abs((topZ + bottomZ) - 2.0 * centerZ) < maxCurv;
    return smoothX && smoothY;
}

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

#if METALLIC_SHADOW_CHECKERBOARD
static const uint kTraceLdsW = 18u;
groupshared float sTraceDepth[10][18];
#else
static const uint kTraceLdsW = 10u;
groupshared float sTraceDepth[10][10];
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void rayTracedShadowsMain(
    uint3 dispatchId : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint groupIndex : SV_GroupIndex)
{
    ShadowParameters p = gShadowParameters[0];
    uint2 size = uint2(p.view.current.viewport.yz);
    int2 maxPixel = max(int2(size) - 1, int2(0));
#if METALLIC_SHADOW_CHECKERBOARD
    int2 tileOrigin = int2(int(groupId.x) * 16 - 1, int(groupId.y) * 8 - 1);
    const uint ldsTotal = 180u;
#else
    int2 tileOrigin = int2(int(groupId.x) * 8 - 1, int(groupId.y) * 8 - 1);
    const uint ldsTotal = 100u;
#endif
    for (uint idx = groupIndex; idx < ldsTotal; idx += 64u) {
        uint lx = idx % kTraceLdsW;
        uint ly = idx / kTraceLdsW;
        int2 samplePx = clamp(tileOrigin + int2(int(lx), int(ly)), int2(0), maxPixel);
        sTraceDepth[ly][lx] = shadowLinearDepth(samplePx, p.view.current);
    }
    GroupMemoryBarrierWithGroupSync();

#if METALLIC_SHADOW_CHECKERBOARD
    uint2 writeCoord = dispatchId.xy;
    uint rawWidth = (size.x + 1u) >> 1u;
    if (writeCoord.x >= rawWidth || writeCoord.y >= size.y) { return; }
    uint2 pixel = uint2((writeCoord.x << 1u) | (writeCoord.y & 1u), writeCoord.y);
    if (pixel.x >= size.x) {
        gShadow[writeCoord] = 1.0;
        return;
    }
    uint cx = (groupThreadId.x << 1u) + (pixel.y & 1u) + 1u;
    uint cy = groupThreadId.y + 1u;
#else
    uint2 writeCoord = dispatchId.xy;
    uint2 pixel = dispatchId.xy;
    if (any(pixel >= size)) { return; }
    uint cx = groupThreadId.x + 1u;
    uint cy = groupThreadId.y + 1u;
#endif
#if METALLIC_SHADOW_RAY_CAPTURE
    ShadowRayCaptureRecord capture = (ShadowRayCaptureRecord)0;
    capture.rawCommittedT = -1.0;
    capture.instanceId = capture.clusterId = capture.primitiveId = 0xffffffffu;
#endif
    float viewZ = sTraceDepth[cy][cx];
    bool background = viewZ >= p.view.current.clipOrtho.y * 0.9999;
    if (background) {
#if !METALLIC_SHADOW_BINARY_VISIBILITY || METALLIC_SHADOW_RAY_CAPTURE
        gViewZ[pixel] = 1e6;
        gNormal[pixel] = packNrdNormalRoughness(float3(0, 0, 1), 1.0, 0.0);
        gMotion[pixel] = float4(0.0);
        gPenumbra[pixel] = kNRDFP16Max;
#endif
        gShadow[writeCoord] = 1.0;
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
        gShadow[writeCoord] = 1.0;
        return;
    }
#endif

    ShadowCameraBasis curBasis = makeShadowCameraBasis(p.view.current);
    float2 jitter = p.view.frame.z != 0u ? p.view.jitter.xy : float2(0.0);
    float3 position = shadowWorldPositionFast(int2(pixel), viewZ, p.view.current, jitter, curBasis);
    float leftZ = sTraceDepth[cy][cx - 1u];
    float rightZ = sTraceDepth[cy][cx + 1u];
    float topZ = sTraceDepth[cy - 1u][cx];
    float bottomZ = sTraceDepth[cy + 1u][cx];
    float3 normal = shadowDepthNormalFromNeighbors(
        int2(pixel), viewZ, leftZ, rightZ, topZ, bottomZ, position, p.view.current, jitter, curBasis);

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
        bool smoothBackface = (p.control.w == 0u) &&
            isSmoothSolidBackfaceCandidate(viewZ, leftZ, rightZ, topZ, bottomZ, normal, lightDir);
        bool skipWaveBackface = (WaveActiveCountBits(true) == WaveGetLaneCount()) &&
            WaveActiveAllTrue(smoothBackface);
        if (skipWaveBackface) {
            occluded = true;
        } else {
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
        bool smoothBackface = (p.control.w == 0u) &&
            (celestialSource || light.distance > p.shape.x * 4.0) &&
            isSmoothSolidBackfaceCandidate(viewZ, leftZ, rightZ, topZ, bottomZ, normal, light.direction);
        bool skipWaveBackface = (WaveActiveCountBits(true) == WaveGetLaneCount()) &&
            WaveActiveAllTrue(smoothBackface);
        if (skipWaveBackface) {
            occluded = true;
        } else {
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
    }
#endif
    gShadow[writeCoord] = occluded ? 0.0 : 1.0;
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

#if METALLIC_SHADOW_CHECKERBOARD
groupshared float sFilterShadow[12][10];
#else
groupshared float sFilterShadow[12][20];
#endif
groupshared float sFilterDepth[12][20];
groupshared uint sFilterWaveMask[8];

#if METALLIC_SHADOW_CHECKERBOARD
void accumulateCheckerTap(
    uint ly, uint lx, uint lhx, float expectedQ, float wBase, float invQ2Scale,
    inout float sumVis, inout float sumWeight)
{
    float dq = sFilterDepth[ly][lx] - expectedQ;
    float w = wBase * exp2(dq * dq * invQ2Scale);
    sumVis += sFilterShadow[ly][lhx] * w;
    sumWeight += w;
}
#endif

// Lightweight plane-aware 5x5 partition-of-unity spatial filter for non-NRD
// builds when sigmaDenoise is enabled. Uses 16x8 CTAs (128 threads = 4 Wave32s)
// for 100% SM occupancy, 1 raw-shadow load/thread (checkerboard), at most 2
// depth loads/thread (division-free projective 1/z planar metric), and 20x12 LDS
// uniform-tile early-out. Outputs SIGMA's sqrt(visibility) encoding.
[shader("compute")]
[numthreads(16, 8, 1)]
void rayTracedShadowSpatialFilterMain(
    uint3 dispatchId : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint groupIndex : SV_GroupIndex)
{
    ShadowParameters p = gShadowParameters[0];
    uint2 size = uint2(p.view.current.viewport.yz);
    int2 maxPixel = max(int2(size) - 1, int2(0));
    int2 tileOrigin = int2(int(groupId.x) * 16 - 2, int(groupId.y) * 8 - 2);

    uint localMask = 0u;
#if METALLIC_SHADOW_CHECKERBOARD
    int maxRawX = max(int((size.x + 1u) >> 1u) - 1, 0);
    int rawOriginX = int(groupId.x) * 8 - 1;
    // Division-free single-load bijection of 120 samples onto [0..9] x [0..11]:
    // groupIndex 0..95 -> [0..7] x [0..11], 96..119 -> [8..9] x [0..11].
    if (groupIndex < 120u) {
        uint lhx = (groupIndex < 96u) ? (groupIndex & 7u) : (8u + (groupIndex & 1u));
        uint ly = (groupIndex < 96u) ? (groupIndex >> 3u) : ((groupIndex - 96u) >> 1u);
        int hx = clamp(rawOriginX + int(lhx), 0, maxRawX);
        int sy = clamp(tileOrigin.y + int(ly), 0, maxPixel.y);
        float v = gRawShadow.Load(int3(hx, sy, 0));
        sFilterShadow[ly][lhx] = v;
        localMask = (v > 0.001 ? 1u : 0u) | (v < 0.999 ? 2u : 0u);
    }
#else
    // Division-free 2-load bijection of 240 samples onto [0..19] x [0..11].
    {
        uint lx0 = groupThreadId.x;
        uint ly0 = groupThreadId.y;
        int2 px0 = clamp(tileOrigin + int2(int(lx0), int(ly0)), int2(0), maxPixel);
        float v0 = gRawShadow.Load(int3(px0, 0));
        sFilterShadow[ly0][lx0] = v0;
        localMask |= (v0 > 0.001 ? 1u : 0u) | (v0 < 0.999 ? 2u : 0u);
    }
    if (groupIndex < 112u) {
        uint lx1;
        uint ly1;
        if (groupIndex < 64u) {
            lx1 = groupIndex & 15u;
            ly1 = 8u + (groupIndex >> 4u);
        } else if (groupIndex < 96u) {
            uint i = groupIndex - 64u;
            lx1 = 16u + (i & 3u);
            ly1 = i >> 2u;
        } else {
            uint i = groupIndex - 96u;
            lx1 = 16u + (i & 3u);
            ly1 = 8u + (i >> 2u);
        }
        int2 px1 = clamp(tileOrigin + int2(int(lx1), int(ly1)), int2(0), maxPixel);
        float v1 = gRawShadow.Load(int3(px1, 0));
        sFilterShadow[ly1][lx1] = v1;
        localMask |= (v1 > 0.001 ? 1u : 0u) | (v1 < 0.999 ? 2u : 0u);
    }
#endif
    uint waveMask = WaveActiveBitOr(localMask);
    uint waveCount = max(128u / WaveGetLaneCount(), 1u);
    if (WaveIsFirstLane()) {
        sFilterWaveMask[groupIndex / WaveGetLaneCount()] = waveMask;
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileMask = 0u;
    for (uint w = 0u; w < waveCount; ++w) {
        tileMask |= sFilterWaveMask[w];
    }
    uint2 pixel = dispatchId.xy;
    if (tileMask == 1u) {
        // Entire 20x12 neighborhood is 100% lit (includes all sky tiles): zero depth reads!
        if (all(pixel < size)) { gShadow[pixel] = 1.0; }
        return;
    }

    float nearPlane = p.view.current.clipOrtho.x;
    float farPlane = p.view.current.clipOrtho.y;
    bool isOrtho = p.view.current.upProjection.w > 0.5;
    float perspOffset = nearPlane / max(farPlane - nearPlane, 1e-6);
    float bgPerspQ = perspOffset * (1.0 / 0.9999);
    float bgOrthoZ = farPlane * 0.9999;

    if (tileMask == 2u) {
        // Entire 20x12 neighborhood is 100% shadowed.
        if (all(pixel < size)) {
#if METALLIC_SHADOW_CHECKERBOARD
            // Preserve 1-pixel background openings on untraced odd pixels (division-free).
            float rawD = gDepth.Load(int3(pixel, 0));
            bool isBg = isOrtho ? (lerp(farPlane, nearPlane, rawD) >= bgOrthoZ)
                                : (rawD + perspOffset <= bgPerspQ);
            gShadow[pixel] = isBg ? 1.0 : 0.0;
#else
            gShadow[pixel] = 0.0;
#endif
        }
        return;
    }

    // Mixed penumbra tile: division-free 2-load preload of 20x12 projective depth q = d + n/(f-n)
    // (exact affine/linear function of screen x,y on any 3D plane under perspective!).
    {
        uint lx0 = groupThreadId.x;
        uint ly0 = groupThreadId.y;
        int2 px0 = clamp(tileOrigin + int2(int(lx0), int(ly0)), int2(0), maxPixel);
        float d0 = gDepth.Load(int3(px0, 0));
        sFilterDepth[ly0][lx0] = isOrtho ? lerp(farPlane, nearPlane, d0) : (d0 + perspOffset);
    }
    if (groupIndex < 112u) {
        uint lx1;
        uint ly1;
        if (groupIndex < 64u) {
            lx1 = groupIndex & 15u;
            ly1 = 8u + (groupIndex >> 4u);
        } else if (groupIndex < 96u) {
            uint i = groupIndex - 64u;
            lx1 = 16u + (i & 3u);
            ly1 = i >> 2u;
        } else {
            uint i = groupIndex - 96u;
            lx1 = 16u + (i & 3u);
            ly1 = 8u + (i >> 2u);
        }
        int2 px1 = clamp(tileOrigin + int2(int(lx1), int(ly1)), int2(0), maxPixel);
        float d1 = gDepth.Load(int3(px1, 0));
        sFilterDepth[ly1][lx1] = isOrtho ? lerp(farPlane, nearPlane, d1) : (d1 + perspOffset);
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(pixel >= size)) { return; }

    uint cx = groupThreadId.x + 2u;
    uint cy = groupThreadId.y + 2u;
    float centerQ = sFilterDepth[cy][cx];
    if (isOrtho ? (centerQ >= bgOrthoZ) : (centerQ <= bgPerspQ)) {
        gShadow[pixel] = 1.0;
        return;
    }

#if METALLIC_SHADOW_CHECKERBOARD
    if (p.control.x == 0u) {
        gShadow[pixel] = 1.0;
        return;
    }
#else
    bool celestialSource = p.control.y != 0u;
    float effectiveRadius = celestialSource ? p.trace.w : p.shape.x;
    if (p.control.x == 0u || effectiveRadius <= 1e-6) {
        gShadow[pixel] = sFilterShadow[cy][cx];
        return;
    }
#endif

    float qL = sFilterDepth[cy][cx - 1u];
    float qR = sFilterDepth[cy][cx + 1u];
    float qU = sFilterDepth[cy - 1u][cx];
    float qD = sFilterDepth[cy + 1u][cx];
    float maxSlope = centerQ * 0.08;
    float dqdx = abs(qL - centerQ) < abs(qR - centerQ) ? (centerQ - qL) : (qR - centerQ);
    float dqdy = abs(qU - centerQ) < abs(qD - centerQ) ? (centerQ - qU) : (qD - centerQ);
    if (abs(dqdx) > maxSlope) { dqdx = 0.0; }
    if (abs(dqdy) > maxSlope) { dqdy = 0.0; }
    float invCenterQ = rcp(isOrtho ? max(centerQ, 0.25) : max(centerQ, 1e-7));
    float invQ2Scale = -16000.0 * invCenterQ * invCenterQ;

#if METALLIC_SHADOW_CHECKERBOARD
    // Zero-divergence 12-tap constant-row checkerboard reconstruction:
    // even pixels include center (0, 0) with exact weight 1.0, then both parities
    // reuse 4 column indices across 5 constant rows + 2 symmetric extra taps
    // (13 even / 12 odd taps, exact partition-of-unity sum = 8.0 on both parities).
    uint odd = (groupThreadId.x ^ groupThreadId.y) & 1u;
    bool isOdd = odd != 0u;
    float fOdd = float(odd);
    float sumVis = isOdd ? 0.0 : sFilterShadow[cy][cx >> 1u];
    float sumWeight = isOdd ? 0.0 : 1.0;

    uint lxM2 = cx - 2u + odd;
    uint lxP2 = cx + 2u - odd;
    uint lxM1 = cx - 1u + odd;
    uint lxP1 = cx + 1u + odd;
    uint lhxM2 = lxM2 >> 1u;
    uint lhxP2 = lxP2 >> 1u;
    uint lhxM1 = lxM1 >> 1u;
    uint lhxP1 = lxP1 >> 1u;

    float dM2 = (-2.0 + fOdd) * dqdx;
    float dP2 = ( 2.0 - fOdd) * dqdx;
    float dM1 = (-1.0 + fOdd) * dqdx;
    float dP1 = ( 1.0 + fOdd) * dqdx;

    float wOuter = isOdd ? 0.50 : 0.25;
    float wMidX  = isOdd ? 1.00 : 0.50;
    float wDiagP = isOdd ? 0.50 : 1.00;

    float rowM2 = centerQ - 2.0 * dqdy;
    accumulateCheckerTap(cy - 2u, lxM2, lhxM2, rowM2 + dM2, wOuter, invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy - 2u, lxP2, lhxP2, rowM2 + dP2, wOuter, invQ2Scale, sumVis, sumWeight);

    float rowM1 = centerQ - dqdy;
    accumulateCheckerTap(cy - 1u, lxM1, lhxM1, rowM1 + dM1, 1.00,   invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy - 1u, lxP1, lhxP1, rowM1 + dP1, wDiagP, invQ2Scale, sumVis, sumWeight);

    accumulateCheckerTap(cy,      lxM2, lhxM2, centerQ + dM2, wMidX, invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy,      lxP2, lhxP2, centerQ + dP2, wMidX, invQ2Scale, sumVis, sumWeight);

    float rowP1 = centerQ + dqdy;
    accumulateCheckerTap(cy + 1u, lxM1, lhxM1, rowP1 + dM1, 1.00,   invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy + 1u, lxP1, lhxP1, rowP1 + dP1, wDiagP, invQ2Scale, sumVis, sumWeight);

    float rowP2 = centerQ + 2.0 * dqdy;
    accumulateCheckerTap(cy + 2u, lxM2, lhxM2, rowP2 + dM2, wOuter, invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy + 2u, lxP2, lhxP2, rowP2 + dP2, wOuter, invQ2Scale, sumVis, sumWeight);

    uint lxExtra = cx - (odd << 1u);
    uint lhxExtra = lxExtra >> 1u;
    float qExtraBase = centerQ + (-2.0 * fOdd) * dqdx;
    float dExtraY = (2.0 - fOdd) * dqdy;
    accumulateCheckerTap(cy - 2u + odd, lxExtra, lhxExtra, qExtraBase - dExtraY, 0.50, invQ2Scale, sumVis, sumWeight);
    accumulateCheckerTap(cy + 2u - odd, lxExtra, lhxExtra, qExtraBase + dExtraY, 0.50, invQ2Scale, sumVis, sumWeight);

    float vis;
    if (sumWeight > 1e-6) {
        vis = saturate(sumVis / sumWeight);
    } else {
        // Rare 1px depth silhouette on untraced pixel: nearest cardinal neighbor.
        float dL = abs(qL - centerQ);
        float dR = abs(qR - centerQ);
        float dU = abs(qU - centerQ);
        float dD = abs(qD - centerQ);
        float vH = (dL <= dR) ? sFilterShadow[cy][(cx - 1u) >> 1u] : sFilterShadow[cy][(cx + 1u) >> 1u];
        float dH = min(dL, dR);
        float vV = (dU <= dD) ? sFilterShadow[cy - 1u][cx >> 1u] : sFilterShadow[cy + 1u][cx >> 1u];
        float dV = min(dU, dD);
        vis = (dH <= dV) ? vH : vV;
    }
    gShadow[pixel] = sqrt(vis);
#else
    float sumVis = 0.0;
    float sumWeight = 0.0;
    float centerVis = sFilterShadow[cy][cx];
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        float wy = (dy == -2 || dy == 2) ? 0.5 : 1.0;
        float rowQ = centerQ + dqdy * float(dy);
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            float wx = (dx == -2 || dx == 2) ? 0.5 : 1.0;
            float dq = sFilterDepth[int(cy) + dy][int(cx) + dx] - (rowQ + dqdx * float(dx));
            float w = wx * wy * exp2(dq * dq * invQ2Scale);
            sumVis += sFilterShadow[int(cy) + dy][int(cx) + dx] * w;
            sumWeight += w;
        }
    }
    float vis = sumWeight > 1e-6 ? saturate(sumVis / sumWeight) : centerVis;
    gShadow[pixel] = sqrt(vis);
#endif
}
