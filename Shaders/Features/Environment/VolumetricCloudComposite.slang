module VolumetricCloudComposite;

import ShaderCore;
import ParameterRoot;
import LumenScreenTrace;

using Metallic;
using Metallic.Lumen;

#include "../../../Source/Runtime/Render/Environment/VolumetricCloudViewParameters.h"

// UE 5.7.4 VolumetricRenderTarget.usf: mode 0 checkerboard reconstruction,
// bilateral upsampling (mode 4), and clear pass without raymarching imports.
public static const float kCloudMaxDepthKm = 65504.0f;
public static const float kCloudTraceEndTransmittance = 0.99f;

public struct CloudTargetSample
{
    public float4 farRGBT, nearRGBT;
    public float4 depthKm; // Reprojection front, traced scene depth, near and far scene depth.
    public float2 weightedDepthMeters; // Metallic graph output, far and near, weighted by opacity.
};

public float cloudSceneDepthKm(ScreenTraceProjection camera, float deviceDepth, float cosView)
{
    if (deviceDepth == 0.0f) { return kCloudMaxDepthKm; }
    return min(kCloudMaxDepthKm, screenTraceConvertFromDeviceZ(camera, deviceDepth) * 0.001f / cosView);
}

public void writeCloudTargets(VolumetricCloudViewParams p, uint2 coord, CloudTargetSample s)
{
    resolveUniform(p.writeFar)[coord] = s.farRGBT;
    resolveUniform(p.writeNear)[coord] = s.nearRGBT;
    resolveUniform(p.writeDepth)[coord] = s.depthKm;
    resolveUniform(p.writeRepresentativeDepth)[coord] = s.weightedDepthMeters;
}

public uint2 cloudHistorySize(VolumetricCloudViewParams p)
{
    uint2 size = uint2(p.camera.viewport.yz);
    return p.historyDivisor == 1u ? size : (size + 1u) / 2u;
}

struct CloudBilinear
{
    int2 lo, hi;
    float2 f;
};

CloudBilinear cloudBilinear(float2 uv, uint2 size)
{
    float2 pos = clamp(uv * float2(size) - 0.5f, 0.0f, float2(size - 1u));
    CloudBilinear b;
    b.lo = int2(pos);
    b.hi = min(b.lo + 1, int2(size) - 1);
    b.f = frac(pos);
    return b;
}

float4 sampleCloudImage(Texture2D<float4> image, CloudBilinear b)
{
    return lerp(lerp(image.Load(int3(b.lo, 0)), image.Load(int3(b.hi.x, b.lo.y, 0)), b.f.x),
        lerp(image.Load(int3(b.lo.x, b.hi.y, 0)), image.Load(int3(b.hi, 0)), b.f.x), b.f.y);
}

float2 sampleCloudImage(Texture2D<float2> image, CloudBilinear b)
{
    return lerp(lerp(image.Load(int3(b.lo, 0)), image.Load(int3(b.hi.x, b.lo.y, 0)), b.f.x),
        lerp(image.Load(int3(b.lo.x, b.hi.y, 0)), image.Load(int3(b.hi, 0)), b.f.x), b.f.y);
}

CloudTargetSample sampleCloudTargets(VolumetricCloudViewParams p, bool previous, CloudBilinear b)
{
    if (!previous) {
        b.lo *= int(p.traceStorageStride);
        b.hi *= int(p.traceStorageStride);
    }
    CloudTargetSample s;
    s.farRGBT = sampleCloudImage(resolveUniform(previous ? p.previousFar : p.currentFar), b);
    s.nearRGBT = sampleCloudImage(resolveUniform(previous ? p.previousNear : p.currentNear), b);
    s.depthKm = sampleCloudImage(resolveUniform(previous ? p.previousDepth : p.currentDepth), b);
    s.weightedDepthMeters = sampleCloudImage(resolveUniform(previous ? p.previousRepresentativeDepth : p.currentRepresentativeDepth), b);
    return s;
}

CloudTargetSample loadCloudTargets(VolumetricCloudViewParams p, bool previous, uint2 coord)
{
    CloudTargetSample s;
    s.farRGBT = resolveUniform(previous ? p.previousFar : p.currentFar).Load(int3(coord, 0));
    s.nearRGBT = resolveUniform(previous ? p.previousNear : p.currentNear).Load(int3(coord, 0));
    s.depthKm = resolveUniform(previous ? p.previousDepth : p.currentDepth).Load(int3(coord, 0));
    s.weightedDepthMeters = resolveUniform(previous ? p.previousRepresentativeDepth : p.currentRepresentativeDepth).Load(int3(coord, 0));
    return s;
}

bool rejectCloudHistory(VolumetricCloudViewParams p, ScreenTraceProjection camera,
    CloudTargetSample fresh, CloudTargetSample history)
{
    float3 cameraMotion = camera.eye - p.previousCamera.eye.xyz;
    float historyOpacity = 1.0f - history.farRGBT.a;
    if (fresh.farRGBT.a > kCloudTraceEndTransmittance) {
        // A nearly clear ray reprojects its trace end. A cloud beyond this reach
        // from the previous eye cannot lie on the current ray segment.
        float maxPreviousDistanceMeters = fresh.depthKm.x * 1000.0f + length(cameraMotion);
        if (history.weightedDepthMeters.x > historyOpacity * maxPreviousDistanceMeters) { return true; }
    }
    const float kTransmittanceTolerance = 0.02f;
    if (abs(fresh.farRGBT.a - history.farRGBT.a) <= kTransmittanceTolerance) { return false; }

    // Either a newly visible cloud or an old one can have the smaller footprint.
    // After translating across that footprint, prefer the current trace neighborhood.
    float nearestDepthMeters = fresh.depthKm.x * 1000.0f;
    if (historyOpacity > 0.0f) {
        nearestDepthMeters = min(nearestDepthMeters, history.weightedDepthMeters.x / historyOpacity);
    }
    float traceTexelSize = 4.0f * float(p.historyDivisor) * camera.halfExtent.y / p.camera.viewport.z;
    float footprintMeters = camera.orthographic ? traceTexelSize : traceTexelSize * nearestDepthMeters;
    return dot(cameraMotion, cameraMotion) > footprintMeters * footprintMeters;
}

void filterSkyCloudSample<let radius : int>(VolumetricCloudViewParams p, int2 center, float2 subpixel, uint2 historySize,
    inout float4 rgbt, inout float weightedDepth)
{
    let radiance = resolveUniform(p.currentFar);
    let depth = resolveUniform(p.currentDepth);
    let distance = resolveUniform(p.currentRepresentativeDepth);
    float invOpacityScale = rcp(0.035f + 0.15f * (1.0f - rgbt.a));
    float4 scatteringOpacitySum = 0.0f;
    float distanceSum = 0.0f, weightSum = 0.0f;
    [unroll] for (int y = -radius; y <= radius; ++y) {
        [unroll] for (int x = -radius; x <= radius; ++x) {
            int2 tap = int2(x, y);
            int2 coord = clamp(center + tap, int2(0), int2(historySize) - 1);
            // Exclude tiles containing opaque depth even when the output pixel sees sky.
            if (depth.Load(int3(coord, 0)).z == kCloudMaxDepthKm) {
                float4 sample = radiance.Load(int3(coord, 0));
                // The filter spans two render pixels on either side at both history resolutions.
                float2 delta = (float2(tap) - subpixel) / float(radius);
                float opacityDelta = (sample.a - rgbt.a) * invOpacityScale;
                float weight = exp2(-1.4f * dot(delta, delta)) / (1.0f + opacityDelta * opacityDelta);
                scatteringOpacitySum += weight * float4(sample.rgb, 1.0f - sample.a);
                distanceSum += weight * distance.Load(int3(coord, 0)).x;
                weightSum += weight;
            }
        }
    }
    // The pure-sky center guarantees a non-zero weight.
    float4 scatteringOpacity = scatteringOpacitySum / weightSum;
    rgbt = float4(scatteringOpacity.rgb, 1.0f - scatteringOpacity.a);
    weightedDepth = distanceSum / weightSum;
}

// Default UE bilateral resolve for opaque geometry and sky. Metallic carries
// one additional interpolant through exactly the same tap choice as the RGBT.
public float4 composeCloudSample(VolumetricCloudViewParams p, uint2 pixel, uint2 historySize,
    float sceneKm, out float depthMeters)
{
    depthMeters = 0.0f;
    int2 center = int2(p.historyDivisor == 1u ? pixel : pixel / 2u);
    float2 subpixel = p.historyDivisor == 1u ? p.jitter : float2(int2(pixel % 2u) * 2 - 1) * 0.25f;
    int2 offset = int2(sign(subpixel));
    int2 coords[4] = {center, center + int2(offset.x, 0), center + offset, center + int2(0, offset.y)};
    float depthDifference = 0.0f;
    bool sampleNear = false;
    int2 bestCoord = center;
    float minDepth = kCloudMaxDepthKm, maxDepth = 0.0f;
    bool allBehind = true, allInFrontOfNear = true, allDistant = true;
    [unroll] for (uint i = 0; i < 4; ++i) {
        int2 coord = clamp(coords[i], int2(0), int2(historySize) - 1);
        float4 d = resolveUniform(p.currentDepth).Load(int3(coord, 0));
        // The reference visits the far then the near sample; keep the first on ties.
        float diff = abs(sceneKm - d.w);
        if (i == 0u || diff < depthDifference) {
            bestCoord = coord; sampleNear = false; depthDifference = diff;
        }
        diff = abs(sceneKm - d.z);
        if (diff < depthDifference) {
            bestCoord = coord; sampleNear = true; depthDifference = diff;
        }
        minDepth = min(minDepth, min(d.z, d.w));
        maxDepth = max(maxDepth, max(d.z, d.w));
        allBehind = allBehind && d.x > sceneKm + 0.001f;
        allInFrontOfNear = allInFrontOfNear && d.x <= d.z;
        allDistant = allDistant && all(d.yzw >= 5.0f);
    }
    if (allBehind) { return float4(0, 0, 0, 1); }
    float4 rgbt;
    float weightedDepth;
    if ((allInFrontOfNear && maxDepth - minDepth < 1.0f) || (allInFrontOfNear && allDistant)) {
        float2 sampleUV = (float2(center) + 0.5f + subpixel) / float2(historySize);
        CloudBilinear b = cloudBilinear(sampleUV, historySize);
        rgbt = sampleCloudImage(resolveUniform(p.currentFar), b);
        weightedDepth = sampleCloudImage(resolveUniform(p.currentRepresentativeDepth), b).x;
        if (p.skySpatialFilter != 0u && sceneKm == kCloudMaxDepthKm && minDepth == kCloudMaxDepthKm) {
            if (p.historyDivisor == 1u) {
                filterSkyCloudSample<2>(p, center, subpixel, historySize, rgbt, weightedDepth);
            } else {
                filterSkyCloudSample<1>(p, center, subpixel, historySize, rgbt, weightedDepth);
            }
        }
    } else {
        rgbt = resolveUniform(sampleNear ? p.currentNear : p.currentFar).Load(int3(bestCoord, 0));
        float2 weights = resolveUniform(p.currentRepresentativeDepth).Load(int3(bestCoord, 0));
        weightedDepth = sampleNear ? weights.y : weights.x;
    }
    float opacity = 1.0f - rgbt.a;
    if (opacity > 0.0f) { depthMeters = min(weightedDepth / opacity, sceneKm * 1000.0f); }
    return rgbt;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void clearCloudViewMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    if (any(id.xy >= uint2(p.camera.viewport.yz))) { return; }
    resolveUniform(p.scattering)[id.xy] = 0.0f;
    resolveUniform(p.transmittance)[id.xy] = 1.0f;
    resolveUniform(p.cloudDepth)[id.xy] = 0.0f;
    resolveUniform(p.color)[id.xy] = resolveUniform(p.sceneColor).Load(int3(id.xy, 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudReconstructMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 historySize = cloudHistorySize(p);
    if (any(id.xy >= historySize)) { return; }
    uint2 traceSize = (historySize + 1u) / 2u;
    float2 uv = (float2(id.xy) + 0.5f) / float2(historySize);
    float2 traceUV = p.historyDivisor == 1u ?
        ((float2(id.xy) - float2(p.tracingPixelOffset)) * 0.5f + 0.5f) / float2(traceSize) : uv;
    bool writesStaticCount = p.writeStaticSampleCount.index != 0xffffffffu;
    // All previous textures are bound together when the history is valid.
    if (p.previousFar.index == 0xffffffffu) {
        if (writesStaticCount) { resolveUniform(p.writeStaticSampleCount)[id.xy] = 0u; }
        writeCloudTargets(p, id.xy, sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize)));
        return;
    }

    CloudTargetSample fresh = loadCloudTargets(p, false, (id.xy / 2u) * p.traceStorageStride);
    bool useNew = all((id.xy % 2u) == p.tracingPixelOffset);
    if (p.staticSamplePhase != 0xffffffffu && fresh.depthKm.z == kCloudMaxDepthKm) {
        // The unjittered camera is unchanged, so load the exact history texel.
        CloudTargetSample past = loadCloudTargets(p, true, id.xy);
        if (past.depthKm.z == kCloudMaxDepthKm) {
            uint count = resolveUniform(p.previousStaticSampleCount).Load(int3(id.xy, 0));
            CloudTargetSample s = past;
            if (useNew && count < p.staticSampleCount) {
                s = fresh;
                if (count != 0u) {
                    float weight = rcp(float(count + 1u));
                    s.farRGBT = lerp(past.farRGBT, fresh.farRGBT, weight);
                    s.nearRGBT = lerp(past.nearRGBT, fresh.nearRGBT, weight);
                    s.weightedDepthMeters = lerp(past.weightedDepthMeters, fresh.weightedDepthMeters, weight);
                }
                ++count;
            }
            resolveUniform(p.writeStaticSampleCount)[id.xy] = count;
            writeCloudTargets(p, id.xy, s);
            return;
        }
    }
    if (writesStaticCount) { resolveUniform(p.writeStaticSampleCount)[id.xy] = 0u; }

    // UE ConvertToDeviceZ(front depth) treats ray distance as view-axis depth.
    // Current and previous unjittered projections implement ClipToPrevClip.
    ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, 0.0f);
    float3 world = screenTraceScreenToWorld(camera, screenTraceScreenPosition(uv), fresh.depthKm.x * 1000.0f);
    float4 clip = screenTraceWorldToClip(makeScreenTraceProjection(p.previousCamera, 0.0f), world);
    float2 previousUV = screenTraceScreenUV(clip.xy / clip.w);
    bool validUV = all(previousUV > 0.0f) && all(previousUV < 1.0f) && fresh.depthKm.x >= 0.0f;
    fresh.depthKm = select(fresh.depthKm > 60000.0f, kCloudMaxDepthKm, fresh.depthKm);
    // UE tests depth changes before choosing even the offscreen fallback. Its
    // previous depth sampler clamps outside the viewport.
    CloudBilinear historyFilter = cloudBilinear(clip.w == 0.0f ? uv : previousUV, historySize);
    float4 historyDepth = sampleCloudImage(resolveUniform(p.previousDepth), historyFilter);
    historyDepth = select(historyDepth > 60000.0f, kCloudMaxDepthKm, historyDepth);
    if (any(fresh.depthKm.yzw < 5.0f) || any(historyDepth.yzw < 5.0f)) {
        if ((abs(fresh.depthKm.z - fresh.depthKm.w) > 2.0f &&
             abs(fresh.depthKm.z - fresh.depthKm.y) < abs(fresh.depthKm.w - fresh.depthKm.y)) ||
            historyDepth.y < fresh.depthKm.y - 2.0f || historyDepth.y > fresh.depthKm.y + 2.0f) {
            useNew = true;
        }
    }
    CloudTargetSample s;
    if (useNew) {
        s = fresh;
    } else if (validUV) {
        if (abs(fresh.depthKm.z - historyDepth.z) > 1.0f) {
            s = fresh;
        } else {
            s = sampleCloudTargets(p, true, historyFilter);
            s.depthKm = historyDepth;
            if (rejectCloudHistory(p, camera, fresh, s)) {
                s = sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize));
            }
        }
        if (!(all(isfinite(s.farRGBT)) && all(isfinite(s.nearRGBT)) && all(isfinite(s.depthKm.xy)))) {
            s.farRGBT = s.nearRGBT = float4(0, 0, 0, 1);
            s.depthKm = 1000.0f;
            s.weightedDepthMeters = 0.0f;
        }
    } else {
        s = sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize));
    }
    writeCloudTargets(p, id.xy, s);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudComposeMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 fullSize = uint2(p.camera.viewport.yz);
    if (any(id.xy >= fullSize)) { return; }
    uint2 pixel = id.xy;
    float4 rgbt = float4(0, 0, 0, 1);
    float depthMeters = 0.0f;
    float z = resolveUniform(p.depth).Load(int3(pixel, 0));
    if (z > 0.0f || p.skyVisible != 0u) {
        ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, p.jitter);
        float2 screen = screenTraceScreenPosition((float2(pixel) + 0.5f + p.jitter) / float2(fullSize));
        float cosView = camera.orthographic ? 1.0f : rsqrt(1.0f + dot(screen * camera.halfExtent, screen * camera.halfExtent));
        float sceneKm = cloudSceneDepthKm(camera, z, cosView);
        rgbt = composeCloudSample(p, pixel, cloudHistorySize(p), sceneKm, depthMeters);
    }
    float4 scene = resolveUniform(p.sceneColor).Load(int3(pixel, 0));
    float3 cloudRadiance = p.preExposedHdr != 0u ? (rgbt.rgb * p.hdrPreExposure) : rgbt.rgb;
    float3 composed = cloudRadiance + rgbt.a * scene.rgb;
    if (p.preExposedHdr != 0u) {
        cloudRadiance = min(max(cloudRadiance, 0.0f), 65000.0f);
        composed = min(max(composed, 0.0f), 65000.0f);
    }
    resolveUniform(p.scattering)[pixel] = float4(cloudRadiance, 1.0f - rgbt.a);
    resolveUniform(p.transmittance)[pixel] = rgbt.a;
    resolveUniform(p.cloudDepth)[pixel] = depthMeters;
    resolveUniform(p.color)[pixel] = float4(composed, scene.a);
}
