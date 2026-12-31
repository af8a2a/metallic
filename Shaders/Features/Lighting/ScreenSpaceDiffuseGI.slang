module ScreenSpaceDiffuseGI;

import ShaderCore;
import ParameterRoot;
import WorkingColor;
import ScenePathMath;
import LumenProbeMath;
import LumenShortRangeAOPacking;
import LumenScreenTrace;

using Metallic;
using Metallic.ScenePath;
using Metallic.Lumen;

#include "../../../Source/Runtime/Render/RenderPass/BuiltinPass/ScreenSpaceDiffuseGIParameters.h"

static const float kSSGIPi = 3.14159265358979323846f;
static const float kSSGIRcpPi = 0.31830988618379067154f;
static const float kSSGIMaxPreExposedFp16 = 65000.0f;

groupshared float4 gSSGITileRaw[10][10];

float3 ssgiClampFirefly(float3 radiance, float maxLuma)
{
    float3 c = Metallic.WorkingColor::sanitizeRadiance(max(radiance, float3(0.0f)));
    if (maxLuma <= 0.0f) {
        return c;
    }
    float luma = Metallic.WorkingColor::luminance(c);
    if (luma > maxLuma) {
        c *= maxLuma / max(luma, 1e-6f);
    }
    return c;
}

float3 ssgiKarisTonemap(float3 color)
{
    float3 c = max(color, float3(0.0f));
    return c / (1.0f + Metallic.WorkingColor::luminance(c));
}

float3 ssgiKarisInverseTonemap(float3 color)
{
    float3 c = max(color, float3(0.0f));
    return c / max(1.0f - Metallic.WorkingColor::luminance(c), 1e-4f);
}

uint ssgiPackOct8(float3 n)
{
    float3 an = abs(n);
    float denom = max(an.x + an.y + an.z, 1e-6f);
    float2 p = n.xy / denom;
    if (n.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * s;
    }
    uint2 q = uint2(round(saturate(p * 0.5f + 0.5f) * 255.0f));
    return (q.x & 0xffu) | ((q.y & 0xffu) << 8u);
}

float3 ssgiUnpackOct8(uint packedOct16)
{
    float2 p = float2(float(packedOct16 & 0xffu), float((packedOct16 >> 8u) & 0xffu)) * (2.0f / 255.0f) - 1.0f;
    float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
    float t = max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return normalize(n);
}

uint ssgiPackGeometry32(float linearDepth, float3 unitNormal)
{
    uint depth16 = f32tof16(min(max(linearDepth, 0.0f), 65504.0f));
    uint oct16 = ssgiPackOct8(unitNormal);
    return (depth16 & 0xffffu) | (oct16 << 16u);
}

void ssgiBuildONB(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// UE6 DeferredShadingCommon.ush AOMultiBounce.
float3 ssgiAOMultiBounce(float3 baseColor, float ao)
{
    float3 a = 2.0404f * baseColor - 0.3324f;
    float3 b = -4.7951f * baseColor + 0.6417f;
    float3 c = 2.7552f * baseColor + 0.6903f;
    return max(float3(ao), ((ao * a + b) * ao + c) * ao);
}

// Exact match to VisibilityBufferLighting.slang::environmentDiffuseIrradiance.
float3 ssgiEvaluateSkySHIrradiance(StructuredBuffer<float4> sh, float3 normal, float cosYaw, float sinYaw, float envIntensity)
{
    if (envIntensity <= 0.0f) {
        return float3(0.0f);
    }
    float3 d = float3(
        cosYaw * normal.x - sinYaw * normal.z,
        normal.y,
        sinYaw * normal.x + cosYaw * normal.z);
    float3 irradiance = sh[0].xyz * 0.2820947918f;
    irradiance += sh[1].xyz * (0.4886025119f * d.y);
    irradiance += sh[2].xyz * (0.4886025119f * d.z);
    irradiance += sh[3].xyz * (0.4886025119f * d.x);
    irradiance += sh[4].xyz * (1.0925484306f * d.x * d.y);
    irradiance += sh[5].xyz * (1.0925484306f * d.y * d.z);
    irradiance += sh[6].xyz * (0.3153915653f * (3.0f * d.z * d.z - 1.0f));
    irradiance += sh[7].xyz * (1.0925484306f * d.x * d.z);
    irradiance += sh[8].xyz * (0.5462742153f * (d.x * d.x - d.y * d.y));
    return max(irradiance, float3(0.0f)) * envIntensity;
}

float ssgiClipSegmentToUnitRect(float2 origin, float2 delta)
{
    float tMax = 1.0f;
    if (delta.x > 1e-6f) { tMax = min(tMax, (1.0f - origin.x) / delta.x); }
    else if (delta.x < -1e-6f) { tMax = min(tMax, (0.0f - origin.x) / delta.x); }
    if (delta.y > 1e-6f) { tMax = min(tMax, (1.0f - origin.y) / delta.y); }
    else if (delta.y < -1e-6f) { tMax = min(tMax, (0.0f - origin.y) / delta.y); }
    return saturate(tMax);
}

// Stage 1: Depth-aware half-res (pre-exposed HDR radiance, closest linear depth) downsample.
[shader("compute")]
[numthreads(8, 8, 1)]
void ssgiDownsampleMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScreenSpaceDiffuseGIParams p = getParameters<ScreenSpaceDiffuseGIParams>();
    uint2 halfCoord = dispatchId.xy;
    if (halfCoord.x >= p.halfWidth || halfCoord.y >= p.halfHeight) {
        return;
    }

    ViewConstants view = resolveUniform(p.view)[0];
    ScreenTraceProjection proj = makeScreenTraceProjection(view.current, view.jitter.xy);
    Texture2D<float> depthTex = resolveUniform(p.depth);
    Texture2D<float4> colorTex = resolveUniform(p.sceneColor);

    uint2 baseFull = halfCoord * 2u;
    uint2 maxFull = uint2(p.fullWidth - 1u, p.fullHeight - 1u);

    float minDepth = 1e30f;
    float depths[4];
    float3 colors[4];
    bool valid[4];

    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        uint2 fp = min(baseFull + uint2(i & 1u, i >> 1u), maxFull);
        float devZ = depthTex.Load(int3(fp, 0));
        valid[i] = devZ > 0.0f;
        depths[i] = valid[i] ? screenTraceConvertFromDeviceZ(proj, devZ) : 0.0f;
        if (valid[i]) {
            minDepth = min(minDepth, depths[i]);
        }
        colors[i] = ssgiClampFirefly(colorTex.Load(int3(fp, 0)).rgb, p.fireflyMaxLuminance);
    }

    if (minDepth > 1e20f) {
        resolveUniform(p.halfColorDepthWrite)[halfCoord] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float3 colorSum = float3(0.0f);
    float weightSum = 0.0f;
    float depthCutoff = minDepth * 1.15f + 0.15f;
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        if (valid[i] && depths[i] <= depthCutoff) {
            colorSum += colors[i];
            weightSum += 1.0f;
        }
    }

    float3 avgColor = weightSum > 0.0f ? (colorSum / weightSum) : float3(0.0f);
    float clampedDepth = min(minDepth, 65000.0f);
    resolveUniform(p.halfColorDepthWrite)[halfCoord] = float4(avgColor, clampedDepth);
}

// Stage 2: Half-res blue-noise cosine-weighted 1-bounce screen-space diffuse GI ray march.
[shader("compute")]
[numthreads(8, 8, 1)]
void ssgiTraceMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScreenSpaceDiffuseGIParams p = getParameters<ScreenSpaceDiffuseGIParams>();
    uint2 halfCoord = dispatchId.xy;
    if (halfCoord.x >= p.halfWidth || halfCoord.y >= p.halfHeight) {
        return;
    }

    if ((p.flags & kSSGIFlagEnableGI) == 0u || p.giIntensity <= 0.0f) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }

    ViewConstants view = resolveUniform(p.view)[0];
    uint2 fullSize = uint2(p.fullWidth, p.fullHeight);
    uint2 fullPixel = min(halfCoord * 2u + lumenShortRangeAOJitter(halfCoord, p.frameIndex), fullSize - 1u);

    float deviceZ = resolveUniform(p.depth).Load(int3(fullPixel, 0));
    float3 rawNormal = resolveUniform(p.normal).Load(int3(fullPixel, 0)).xyz;
    float normalLenSq = dot(rawNormal, rawNormal);
    if (deviceZ <= 0.0f || normalLenSq <= 1e-8f) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }

    ScreenTraceProjection proj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float sceneDepth = screenTraceConvertFromDeviceZ(proj, deviceZ);
    if (sceneDepth <= 0.0f || sceneDepth >= p.fadeEndDistance) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }

    float3 worldNormal = rawNormal * rsqrt(normalLenSq);
    float2 fullUV = (float2(fullPixel) + 0.5f) / float2(fullSize);
    float3 worldPos = screenTraceScreenToWorld(proj, screenTraceScreenPosition(fullUV), sceneDepth);
    float3 viewDir = normalize(proj.eye - worldPos);
    if (dot(worldNormal, viewDir) < 0.0f) {
        worldNormal = -worldNormal;
    }

    float nearPlane = view.current.clipOrtho.x;
    float pixelWorldSize = (proj.orthographic ? 1.0f : sceneDepth) * proj.halfExtent.y * (2.0f / float(p.fullHeight));
    float3 rayOrigin = worldPos + worldNormal * (pixelWorldSize * 1.5f) + viewDir * (pixelWorldSize * 0.5f);
    float startLinearZ = dot(rayOrigin - proj.eye, proj.forward);
    if (startLinearZ <= nearPlane * 1.05f) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }

    float4 startClip = screenTraceWorldToClip(proj, rayOrigin);
    if (startClip.w <= 1e-4f) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }
    float2 startUV = screenTraceScreenUV(startClip.xy / startClip.w);
    if (any(startUV <= 0.0f) || any(startUV >= 1.0f)) {
        resolveUniform(p.rawGIWrite)[halfCoord] = float4(0.0f);
        return;
    }

    float3 tangent;
    float3 bitangent;
    ssgiBuildONB(worldNormal, tangent, bitangent);

    Texture2D<float4> halfCDTex = resolveUniform(p.halfColorDepthRead);
    Texture2D<float4> normalTex = resolveUniform(p.normal);
    float2 bn = lumenProbeBlueNoiseVec2(resolveUniform(p.blueNoiseVec2), halfCoord, p.frameIndex);

    uint rayCount = max(p.rayCount, 1u);
    uint steps = max(p.stepsPerRay, 2u);
    float2 halfSizeF = float2(p.halfWidth, p.halfHeight);
    int2 maxHalfPx = int2(int(p.halfWidth) - 1, int(p.halfHeight) - 1);
    float rcpStartZ = 1.0f / max(startLinearZ, 1e-4f);

    float3 bounceSum = float3(0.0f);
    float hitSum = 0.0f;

    [loop]
    for (uint r = 0u; r < rayCount; ++r) {
        float u1 = frac(bn.x + (float(r) + 0.5f) / float(rayCount));
        float u2 = frac(bn.y + frac(float(r) * 0.61803398875f));

        // Cosine-weighted hemisphere sampling avoids extreme grazing self-hits while staying smooth.
        float sinThetaSq = clamp(u2, 0.04f, 0.96f);
        float sinTheta = sqrt(sinThetaSq);
        float cosTheta = sqrt(1.0f - sinThetaSq);
        float phi = u1 * (2.0f * kSSGIPi);
        float sinPhi;
        float cosPhi;
        sincos(phi, sinPhi, cosPhi);
        float3 rayDir = normalize(
            tangent * (cosPhi * sinTheta) +
            bitangent * (sinPhi * sinTheta) +
            worldNormal * cosTheta);

        float rayWorldDist = clamp(sceneDepth * 0.35f, 1.5f, p.maxTraceDistance);
        float rayDotFwd = dot(rayDir, proj.forward);
        if (rayDotFwd < -1e-4f) {
            float maxFrontDist = max(startLinearZ - nearPlane * 1.5f, 0.0f) / (-rayDotFwd);
            rayWorldDist = min(rayWorldDist, maxFrontDist);
        }
        if (rayWorldDist <= 1e-3f) {
            continue;
        }

        float3 rayEnd = rayOrigin + rayDir * rayWorldDist;
        float endLinearZ = dot(rayEnd - proj.eye, proj.forward);
        float4 endClip = screenTraceWorldToClip(proj, rayEnd);
        if (endClip.w <= 1e-4f || endLinearZ <= nearPlane * 1.05f) {
            continue;
        }

        float2 endUV = screenTraceScreenUV(endClip.xy / endClip.w);
        float2 uvDelta = endUV - startUV;
        float uvLen = length(uvDelta);
        if (uvLen <= 1e-5f) {
            continue;
        }

        float clipT = ssgiClipSegmentToUnitRect(startUV, uvDelta);
        if (p.maxScreenFraction > 0.0f && uvLen * clipT > p.maxScreenFraction) {
            clipT = p.maxScreenFraction / uvLen;
        }
        if (clipT <= 1e-4f) {
            continue;
        }

        float2 clippedEndUV = startUV + uvDelta * clipT;
        float2 screenDeltaHalf = (clippedEndUV - startUV) * halfSizeF;
        float screenLenHalf = length(screenDeltaHalf);
        if (screenLenHalf < 2.0f) {
            continue;
        }

        float minS = min(1.75f / screenLenHalf, 0.5f);
        float rcpEndZ = 1.0f / max(endLinearZ, 1e-4f);
        float rcpClippedEndZ = lerp(rcpStartZ, rcpEndZ, clipT);
        float clippedEndLinearZ = lerp(startLinearZ, endLinearZ, clipT);

        float stepJitter = frac(bn.y + float(r) * 0.7548776662f);
        float prevS = 0.0f;

        [loop]
        for (uint stepIdx = 0u; stepIdx < steps; ++stepIdx) {
            float f = (float(stepIdx) + stepJitter) / float(steps);
            float s = lerp(minS, 1.0f, f * f);
            float2 sampleUV = lerp(startUV, clippedEndUV, s);
            int2 sampleHalf = clamp(int2(sampleUV * halfSizeF), int2(0, 0), maxHalfPx);

            float4 sampleCD = halfCDTex.Load(int3(sampleHalf, 0));
            float surfaceDepth = sampleCD.a;
            if (surfaceDepth > 0.0f) {
                float rayDepth = proj.orthographic
                    ? lerp(startLinearZ, clippedEndLinearZ, s)
                    : rcp(max(lerp(rcpStartZ, rcpClippedEndZ, s), 1e-6f));
                float deltaZ = rayDepth - surfaceDepth;
                float thickness = max(p.thicknessMeters, surfaceDepth * p.relativeThickness);

                if (deltaZ > 0.0f && deltaZ < thickness) {
                    float hitS = s;
                    float2 hitUV = sampleUV;
                    float3 hitRadiance = sampleCD.rgb;

                    // Single midpoint refinement sharpens close contact bounce without hurting miss speed.
                    if (stepIdx > 0u) {
                        float midS = 0.5f * (prevS + s);
                        float2 midUV = lerp(startUV, clippedEndUV, midS);
                        int2 midHalf = clamp(int2(midUV * halfSizeF), int2(0, 0), maxHalfPx);
                        float4 midCD = halfCDTex.Load(int3(midHalf, 0));
                        if (midCD.a > 0.0f) {
                            float midRayDepth = proj.orthographic
                                ? lerp(startLinearZ, clippedEndLinearZ, midS)
                                : rcp(max(lerp(rcpStartZ, rcpClippedEndZ, midS), 1e-6f));
                            float midDeltaZ = midRayDepth - midCD.a;
                            float midThickness = max(p.thicknessMeters, midCD.a * p.relativeThickness);
                            if (midDeltaZ > 0.0f && midDeltaZ < midThickness) {
                                hitS = midS;
                                hitUV = midUV;
                                hitRadiance = midCD.rgb;
                            }
                        }
                    }

                    // Attenuate solid backfacing emitters while keeping two-sided foliage bounce alive.
                    uint2 hitFullPx = min(uint2(hitUV * float2(fullSize)), fullSize - 1u);
                    float3 hitRawN = normalTex.Load(int3(hitFullPx, 0)).xyz;
                    float hitNLenSq = dot(hitRawN, hitRawN);
                    float emitterFacing = 1.0f;
                    if (hitNLenSq > 1e-8f) {
                        float3 hitN = hitRawN * rsqrt(hitNLenSq);
                        emitterFacing = lerp(0.25f, 1.0f, saturate(dot(hitN, -rayDir) * 1.5f + 0.35f));
                    }

                    float2 edgeDist = saturate(min(hitUV, 1.0f - hitUV) * 12.0f);
                    float edgeWeight = edgeDist.x * edgeDist.y;
                    float rangeFade = 1.0f - smoothstep(0.75f, 1.0f, hitS);
                    bounceSum += hitRadiance * (emitterFacing * edgeWeight * rangeFade);
                    hitSum += 1.0f;
                    break;
                }
            }
            prevS = s;
        }
    }

    float invRays = 1.0f / float(rayCount);
    float3 rawBounce = Metallic.WorkingColor::sanitizeRadiance(bounceSum * (invRays * p.giIntensity));
    resolveUniform(p.rawGIWrite)[halfCoord] = float4(rawBounce, hitSum * invRays);
}

// Stage 3: Half-res 3x3 LDS spatial pre-filter + motion-reprojected temporal accumulation (GI + SRAO).
[shader("compute")]
[numthreads(8, 8, 1)]
void ssgiTemporalMain(
    uint3 dispatchId : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint3 gtId : SV_GroupThreadID)
{
    ScreenSpaceDiffuseGIParams p = getParameters<ScreenSpaceDiffuseGIParams>();
    Texture2D<float4> rawGITex = resolveUniform(p.rawGIRead);
    Texture2D<float4> halfCDTex = resolveUniform(p.halfColorDepthRead);

    // Cooperative 10x10 LDS tile load for 3x3 depth-aware spatial filter + Karis variance box.
    uint linearId = gtId.y * 8u + gtId.x;
    int2 tileOrigin = int2(groupId.xy * 8u) - int2(1, 1);
    int2 maxHalfPx = int2(int(p.halfWidth) - 1, int(p.halfHeight) - 1);
    [unroll]
    for (uint idx = linearId; idx < 100u; idx += 64u) {
        uint sy = idx / 10u;
        uint sx = idx - sy * 10u;
        int2 hc = clamp(tileOrigin + int2(int(sx), int(sy)), int2(0, 0), maxHalfPx);
        float3 rawRgb = max(rawGITex.Load(int3(hc, 0)).rgb, float3(0.0f));
        float hDepth = halfCDTex.Load(int3(hc, 0)).a;
        gSSGITileRaw[sy][sx] = float4(rawRgb, hDepth);
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 halfCoord = dispatchId.xy;
    if (halfCoord.x >= p.halfWidth || halfCoord.y >= p.halfHeight) {
        return;
    }

    ViewConstants view = resolveUniform(p.view)[0];
    uint2 fullSize = uint2(p.fullWidth, p.fullHeight);
    uint2 fullPixel = min(halfCoord * 2u + lumenShortRangeAOJitter(halfCoord, p.frameIndex), fullSize - 1u);

    float deviceZ = resolveUniform(p.depth).Load(int3(fullPixel, 0));
    float3 rawNormal = resolveUniform(p.normal).Load(int3(fullPixel, 0)).xyz;
    float normalLenSq = dot(rawNormal, rawNormal);
    if (deviceZ <= 0.0f || normalLenSq <= 1e-8f) {
        resolveUniform(p.currGIWrite)[halfCoord] = float4(0.0f);
        resolveUniform(p.currAOWrite)[halfCoord] = packLumenScreenBentNormal(float3(0.0f, 1.0f, 0.0f));
        resolveUniform(p.currGeomWrite)[halfCoord] = 0u;
        return;
    }

    float3 worldNormal = rawNormal * rsqrt(normalLenSq);
    ScreenTraceProjection proj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float sceneDepth = screenTraceConvertFromDeviceZ(proj, deviceZ);
    float2 fullUV = (float2(fullPixel) + 0.5f) / float2(fullSize);
    float3 worldPos = screenTraceScreenToWorld(proj, screenTraceScreenPosition(fullUV), sceneDepth);

    // 3x3 depth-aware spatial filter & Karis moments from LDS.
    int2 sc = int2(gtId.xy) + int2(1, 1);
    float4 centerRaw = gSSGITileRaw[sc.y][sc.x];
    float3 centerT = ssgiKarisTonemap(centerRaw.rgb);
    float3 spatialSum = centerRaw.rgb;
    float spatialWeight = 1.0f;
    float3 m1 = centerT;
    float3 m2 = centerT * centerT;
    float momentCount = 1.0f;

    [unroll]
    for (int oy = -1; oy <= 1; ++oy) {
        [unroll]
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            float4 nVal = gSSGITileRaw[sc.y + oy][sc.x + ox];
            if (nVal.a <= 0.0f) {
                continue;
            }
            float relDiff = abs(nVal.a - sceneDepth) / max(sceneDepth, 0.1f);
            if (relDiff > 0.15f) {
                continue;
            }
            float wSpatial = ((ox == 0 || oy == 0) ? 0.5f : 0.25f) * exp2(-32.0f * relDiff * relDiff);
            spatialSum += nVal.rgb * wSpatial;
            spatialWeight += wSpatial;
            float3 nT = ssgiKarisTonemap(nVal.rgb);
            m1 += nT;
            m2 += nT * nT;
            momentCount += 1.0f;
        }
    }

    float3 currentGI = spatialSum / max(spatialWeight, 1e-4f);
    float3 currentBentNormal = worldNormal;
    if ((p.flags & kSSGIFlagHasShortRangeAO) != 0u) {
        currentBentNormal = unpackLumenScreenBentNormal(resolveUniform(p.shortRangeAORaw).Load(int3(halfCoord, 0)));
    }

    float3 resolvedGI = currentGI;
    float3 resolvedBentNormal = currentBentNormal;
    float newCount = 1.0f;

    if ((p.flags & kSSGIFlagHistoryValid) != 0u) {
        float2 prevUV;
        if ((p.flags & kSSGIFlagHasMotion) != 0u) {
            float2 mv = resolveUniform(p.motionVectors).Load(int3(fullPixel, 0));
            prevUV = all(isfinite(mv)) ? (fullUV + mv) : float2(-1.0f, -1.0f);
        } else {
            ScreenTraceProjection prevProj = makeScreenTraceProjection(view.previous, float2(0.0f, 0.0f));
            float4 prevClip = screenTraceWorldToClip(prevProj, worldPos);
            prevUV = prevClip.w > 1e-4f ? screenTraceScreenUV(prevClip.xy / prevClip.w) : float2(-1.0f, -1.0f);
        }

        if (prevUV.x >= 0.0f && prevUV.y >= 0.0f && prevUV.x <= 1.0f && prevUV.y <= 1.0f) {
            float3 prevForward = ScenePath.cameraForwardFrom(view.previous.eye, view.previous.center);
            float expectedPrevDepth = (view.frame.y != 0u)
                ? dot(worldPos - view.previous.eye.xyz, prevForward)
                : sceneDepth;
            if (expectedPrevDepth <= 0.0f) {
                expectedPrevDepth = sceneDepth;
            }

            float2 halfSizeF = float2(p.halfWidth, p.halfHeight);
            float2 prevHalfPos = prevUV * halfSizeF - 0.5f;
            int2 basePrev = int2(floor(prevHalfPos));
            float2 fracPrev = saturate(prevHalfPos - float2(basePrev));

            Texture2D<float4> prevGITex = resolveUniform(p.prevGI);
            Texture2D<uint> prevAOTex = resolveUniform(p.prevAO);
            Texture2D<uint> prevGeomTex = resolveUniform(p.prevGeometry);

            float3 histGISum = float3(0.0f);
            float3 histAOSum = float3(0.0f);
            float histCountSum = 0.0f;
            float wSum = 0.0f;

            [unroll]
            for (int oy = 0; oy <= 1; ++oy) {
                [unroll]
                for (int ox = 0; ox <= 1; ++ox) {
                    int2 tap = basePrev + int2(ox, oy);
                    if (tap.x < 0 || tap.y < 0 || tap.x > maxHalfPx.x || tap.y > maxHalfPx.y) {
                        continue;
                    }
                    uint packedGeom = prevGeomTex.Load(int3(tap, 0));
                    if (packedGeom == 0u) {
                        continue;
                    }
                    float prevDepth = f16tof32(packedGeom & 0xffffu);
                    float relDepth = abs(prevDepth - expectedPrevDepth) / max(expectedPrevDepth, 0.1f);
                    if (relDepth > 0.12f) {
                        continue;
                    }
                    float3 prevNormal = ssgiUnpackOct8(packedGeom >> 16u);
                    float nDot = dot(prevNormal, worldNormal);
                    if (nDot < 0.60f) {
                        continue;
                    }
                    float wBilin = ((ox == 0) ? (1.0f - fracPrev.x) : fracPrev.x) *
                                   ((oy == 0) ? (1.0f - fracPrev.y) : fracPrev.y);
                    float wDepth = exp2(-48.0f * relDepth * relDepth);
                    float wNormal = saturate((nDot - 0.60f) * 2.5f);
                    float w = wBilin * wDepth * wNormal;
                    if (w > 1e-5f) {
                        float4 prevGIVal = prevGITex.Load(int3(tap, 0));
                        histGISum += max(prevGIVal.rgb, float3(0.0f)) * w;
                        histCountSum += prevGIVal.a * w;
                        histAOSum += unpackLumenScreenBentNormal(prevAOTex.Load(int3(tap, 0))) * w;
                        wSum += w;
                    }
                }
            }

            if (wSum > 1e-4f) {
                float invW = 1.0f / wSum;
                float3 histGI = histGISum * (invW * max(p.prevToCurrExposureScale, 1e-6f));
                float3 histBent = histAOSum * invW;
                float histCount = clamp(histCountSum * invW, 0.0f, p.maxHistoryFrames);

                // Soft Karis-tonemapped neighborhood variance clamp prevents lighting trails without crushing bounce.
                if (momentCount >= 2.0f) {
                    float invM = 1.0f / momentCount;
                    float3 mean = m1 * invM;
                    float3 stdDev = sqrt(max(m2 * invM - mean * mean, float3(0.0f)));
                    float3 boxMin = max(mean - 2.25f * stdDev, float3(0.0f));
                    float3 boxMax = min(mean + 2.25f * stdDev, float3(0.9999f));
                    float3 histT = ssgiKarisTonemap(histGI);
                    if (any(histT < boxMin) || any(histT > boxMax)) {
                        histGI = ssgiKarisInverseTonemap(clamp(histT, boxMin, boxMax));
                    }
                }

                newCount = min(histCount + 1.0f, p.maxHistoryFrames);
                float alphaGI = max(1.0f / newCount, 1.0f / max(p.maxHistoryFrames, 1.0f));
                float maxAOFrames = min(p.maxHistoryFrames, 8.0f);
                float alphaAO = max(1.0f / min(histCount + 1.0f, maxAOFrames), 1.0f / max(maxAOFrames, 1.0f));

                // Use unfiltered center sample once history is warm, 3x3 filtered sample while converging.
                float3 blendSample = lerp(currentGI, centerRaw.rgb, saturate((histCount - 2.0f) * 0.25f));
                resolvedGI = lerp(histGI, blendSample, alphaGI);
                resolvedBentNormal = lerp(histBent, currentBentNormal, alphaAO);
            }
        }
    }

    resolvedGI = Metallic.WorkingColor::sanitizeRadiance(max(resolvedGI, float3(0.0f)));
    if ((p.flags & kSSGIFlagPreExposedHdr) != 0u) {
        resolvedGI = min(resolvedGI, float3(kSSGIMaxPreExposedFp16));
    }

    resolveUniform(p.currGIWrite)[halfCoord] = float4(resolvedGI, newCount);
    resolveUniform(p.currAOWrite)[halfCoord] = packLumenScreenBentNormal(resolvedBentNormal);
    resolveUniform(p.currGeomWrite)[halfCoord] = ssgiPackGeometry32(sceneDepth, worldNormal);
}

// Stage 4: Full-res 2x2 bilateral upsample + exact bent-normal Sky SH AO + 1-bounce diffuse GI composite.
[shader("compute")]
[numthreads(8, 8, 1)]
void ssgiCompositeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScreenSpaceDiffuseGIParams p = getParameters<ScreenSpaceDiffuseGIParams>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= p.fullWidth || pixel.y >= p.fullHeight) {
        return;
    }

    float4 sceneSample = resolveUniform(p.sceneColor).Load(int3(pixel, 0));
    float deviceZ = resolveUniform(p.depth).Load(int3(pixel, 0));
    if (deviceZ <= 0.0f) {
        resolveUniform(p.colorOut)[pixel] = sceneSample;
        return;
    }

    float3 rawNormal = resolveUniform(p.normal).Load(int3(pixel, 0)).xyz;
    float4 albedoSample = resolveUniform(p.diffuseAlbedo).Load(int3(pixel, 0));
    float normalLenSq = dot(rawNormal, rawNormal);
    float3 diffuseAlbedo = max(albedoSample.rgb, float3(0.0f));
    if (normalLenSq <= 1e-8f || albedoSample.w <= 0.5f ||
        max(diffuseAlbedo.r, max(diffuseAlbedo.g, diffuseAlbedo.b)) <= 1e-5f) {
        resolveUniform(p.colorOut)[pixel] = sceneSample;
        return;
    }

    ViewConstants view = resolveUniform(p.view)[0];
    ScreenTraceProjection proj = makeScreenTraceProjection(view.current, view.jitter.xy);
    float sceneDepth = screenTraceConvertFromDeviceZ(proj, deviceZ);
    float distFade = 1.0f - smoothstep(p.fadeStartDistance, p.fadeEndDistance, sceneDepth);
    if (distFade <= 1e-4f) {
        resolveUniform(p.colorOut)[pixel] = sceneSample;
        return;
    }

    float3 worldNormal = rawNormal * rsqrt(normalLenSq);

    // 2x2 bilateral upsample from half-res temporally filtered GI & bent normal.
    float2 halfPos = (float2(pixel) + 0.5f) * 0.5f - 0.5f;
    int2 baseHalf = int2(floor(halfPos));
    float2 fracHalf = saturate(halfPos - float2(baseHalf));
    int2 maxHalfPx = int2(int(p.halfWidth) - 1, int(p.halfHeight) - 1);

    Texture2D<float4> filteredGITex = resolveUniform(p.filteredGIRead);
    Texture2D<uint> filteredAOTex = resolveUniform(p.filteredAORead);
    Texture2D<uint> filteredGeomTex = resolveUniform(p.filteredGeomRead);

    float3 giSum = float3(0.0f);
    float3 bentSum = float3(0.0f);
    float wSum = 0.0f;
    float bestMatch = -1.0f;
    float3 bestGI = float3(0.0f);
    float3 bestBent = worldNormal;

    [unroll]
    for (int oy = 0; oy <= 1; ++oy) {
        [unroll]
        for (int ox = 0; ox <= 1; ++ox) {
            int2 hc = clamp(baseHalf + int2(ox, oy), int2(0, 0), maxHalfPx);
            uint packedGeom = filteredGeomTex.Load(int3(hc, 0));
            if (packedGeom == 0u) {
                continue;
            }
            float hDepth = f16tof32(packedGeom & 0xffffu);
            float3 hNormal = ssgiUnpackOct8(packedGeom >> 16u);
            float relDepth = abs(hDepth - sceneDepth) / max(sceneDepth, 0.1f);
            float wDepth = exp2(-60.0f * relDepth * relDepth);
            float nDot = saturate(dot(hNormal, worldNormal));
            float wNormal = max(nDot * nDot * nDot * nDot, 0.02f);
            float matchScore = wDepth * wNormal;
            float wBilin = ((ox == 0) ? (1.0f - fracHalf.x) : fracHalf.x) *
                           ((oy == 0) ? (1.0f - fracHalf.y) : fracHalf.y);
            float w = wBilin * matchScore;

            float3 tapGI = max(filteredGITex.Load(int3(hc, 0)).rgb, float3(0.0f));
            float3 tapBent = unpackLumenScreenBentNormal(filteredAOTex.Load(int3(hc, 0)));
            if (matchScore > bestMatch) {
                bestMatch = matchScore;
                bestGI = tapGI;
                bestBent = tapBent;
            }
            giSum += tapGI * w;
            bentSum += tapBent * w;
            wSum += w;
        }
    }

    float3 bounceIrradianceOverPi = wSum > 1e-5f ? (giSum / wSum) : bestGI;
    float3 bentNormalVec = wSum > 1e-5f ? (bentSum / wSum) : bestBent;

    float3 baseColor = Metallic.WorkingColor::sanitizeRadiance(max(sceneSample.rgb, float3(0.0f)));
    float3 aoDelta = float3(0.0f);

    // Exact bent-normal Sky SH modulation: modulates ambient/sky indirect diffuse ONLY (never direct sun).
    if ((p.flags & kSSGIFlagHasShortRangeAO) != 0u &&
        (p.flags & kSSGIFlagHasSkySH) != 0u &&
        p.aoStrength > 0.0f) {
        float bentLen = length(bentNormalVec);
        float rawAO = saturate(bentLen);
        float3 bentDir = bentLen > 1e-4f ? (bentNormalVec / bentLen) : worldNormal;
        float ao = lerp(1.0f, rawAO, saturate(p.aoStrength));
        float3 aoColor = ssgiAOMultiBounce(min(diffuseAlbedo, float3(0.5f)), ao);

        StructuredBuffer<float4> skySH = resolveUniform(p.skySH);
        float3 skyIrrWorld = ssgiEvaluateSkySHIrradiance(skySH, worldNormal, p.envCosYaw, p.envSinYaw, p.envIntensity);
        float3 skyIrrBent = ssgiEvaluateSkySHIrradiance(skySH, bentDir, p.envCosYaw, p.envSinYaw, p.envIntensity);

        float3 skyDiffuseScale = diffuseAlbedo * (kSSGIRcpPi * p.hdrPreExposure);
        float3 skyOrig = skyIrrWorld * skyDiffuseScale;
        float3 skyBent = (skyIrrBent * aoColor) * skyDiffuseScale;
        float3 rawDelta = (skyBent - skyOrig) * distFade;

        // Bound negative delta by actual ambient sky present in baseColor (preserves materialAO & prevents negative luminance).
        float3 presentRatio = saturate(baseColor / max(skyOrig, float3(1e-6f)));
        aoDelta = select(rawDelta < 0.0f, rawDelta * presentRatio, min(rawDelta, skyOrig * 0.25f));
    }

    float3 giContribution = ((p.flags & kSSGIFlagEnableGI) != 0u)
        ? (diffuseAlbedo * bounceIrradianceOverPi * distFade)
        : float3(0.0f);

    float3 composed = Metallic.WorkingColor::sanitizeRadiance(max(baseColor + aoDelta + max(giContribution, float3(0.0f)), float3(0.0f)));
    if ((p.flags & kSSGIFlagPreExposedHdr) != 0u) {
        composed = min(composed, float3(kSSGIMaxPreExposedFp16));
    }
    resolveUniform(p.colorOut)[pixel] = float4(composed, sceneSample.a);
}
