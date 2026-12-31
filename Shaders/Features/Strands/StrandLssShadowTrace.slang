#language slang 2026
module StrandLssShadowTrace;

import ShaderCore;
import Material;
import NeuralHairShading;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandLssShadowParameters.h"
import ParameterRoot;

float3 lssSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-16f ? (v * rsqrt(l2)) : fallback;
}

float3 lssStrandPosition(float3 basePos, float u, float phase, float amplitude)
{
    float sway = u * u * amplitude;
    return basePos + float3(sin(phase + basePos.y * 2.5f) * sway, 0.0f, cos(phase * 0.7f + basePos.x * 2.5f) * sway * 0.5f);
}

float lssUnpackU(uint packed)
{
    return float(packed & 0xffffu) * (1.0f / 65535.0f);
}

float lssResolveOpaqueViewZ(StrandLssShadowParams p, StrandFrame f, uint2 px)
{
    if ((p.flags.z & kStrandLssDynFlagHasOpaqueDepth) == 0u) {
        return f.camera.forwardFar.w;
    }
    float raw = resolveUniform(p.opaqueDepth).Load(int3(px, 0));
    if ((p.flags.z & kStrandLssDynFlagOpaqueDepthLinear) != 0u) {
        return (raw > 0.0f) ? raw : f.camera.forwardFar.w;
    }
    // Reversed-Z hardware depth (1 at near, 0 at far)
    if (raw <= 1e-6f) {
        return f.camera.forwardFar.w;
    }
    float nearP = max(f.camera.eyeNear.w, 1e-4f);
    float farP = max(f.camera.forwardFar.w, nearP + 1e-3f);
    if (f.camera.rightTan.w <= 0.0f) {
        return lerp(farP, nearP, saturate(raw));
    }
    return (nearP * farP) / max(nearP + raw * (farP - nearP), 1e-7f);
}

float3 lssReconstructWorldPos(StrandCamera cam, uint2 px, uint2 extent, float viewZ)
{
    float2 ndc = ((float2(px) + 0.5f) / max(float2(extent), float2(1.0f))) * 2.0f - 1.0f;
    if (cam.rightTan.w <= 0.0f) {
        float halfH = -cam.rightTan.w;
        return cam.eyeNear.xyz
             + cam.rightTan.xyz * (ndc.x * cam.upAspect.w * halfH)
             - cam.upAspect.xyz * (ndc.y * halfH)
             + cam.forwardFar.xyz * viewZ;
    }
    float3 ray = cam.forwardFar.xyz
               + cam.rightTan.xyz * (ndc.x * cam.upAspect.w * cam.rightTan.w)
               - cam.upAspect.xyz * (ndc.y * cam.rightTan.w);
    return cam.eyeNear.xyz + ray * viewZ;
}

float3 lssReconstructOpaqueNormal(StrandLssShadowParams p, StrandFrame f, uint2 px, float centerZ, float3 centerPos)
{
    uint2 extent = uint2(f.width, f.height);
    uint2 pxL = uint2(px.x > 0u ? (px.x - 1u) : px.x, px.y);
    uint2 pxR = uint2((px.x + 1u) < f.width ? (px.x + 1u) : px.x, px.y);
    uint2 pxU = uint2(px.x, px.y > 0u ? (px.y - 1u) : px.y);
    uint2 pxD = uint2(px.x, (px.y + 1u) < f.height ? (px.y + 1u) : px.y);

    float zL = lssResolveOpaqueViewZ(p, f, pxL);
    float zR = lssResolveOpaqueViewZ(p, f, pxR);
    float zU = lssResolveOpaqueViewZ(p, f, pxU);
    float zD = lssResolveOpaqueViewZ(p, f, pxD);

    float3 posX = (abs(zR - centerZ) <= abs(zL - centerZ))
        ? (lssReconstructWorldPos(f.camera, pxR, extent, zR) - centerPos)
        : (centerPos - lssReconstructWorldPos(f.camera, pxL, extent, zL));
    float3 posY = (abs(zD - centerZ) <= abs(zU - centerZ))
        ? (lssReconstructWorldPos(f.camera, pxD, extent, zD) - centerPos)
        : (centerPos - lssReconstructWorldPos(f.camera, pxU, extent, zU));

    float3 n = lssSafeNormalize(cross(posY, posX), -f.camera.forwardFar.xyz);
    float3 wo = lssSafeNormalize(f.camera.eyeNear.xyz - centerPos, -f.camera.forwardFar.xyz);
    if (dot(n, wo) < 0.0f) { n = -n; }
    return n;
}

bool intersectStrandCapsuleRay(
    BufferSpan<StrandSegmentHot> segs,
    uint segIdx,
    float3 rayOrigin,
    float3 rayDir,
    float tMin,
    float tMax,
    out float outHitT)
{
    outHitT = tMax;
    StrandSegmentHot s = segs.load(segIdx);
    if (s.params.z <= 0.0f) { return false; }

    float3 p0 = s.a.xyz;
    float r0 = max(s.a.w, 1e-5f);
    float3 p1 = s.b.xyz;
    float r1 = max(s.b.w, 1e-5f);
    float3 v = p1 - p0;
    float dr = r1 - r0;
    float3 w = rayOrigin - p0;

    float bestT = tMax;
    bool hitAny = false;

    float vv = dot(v, v);
    float k2 = vv - dr * dr;
    if (k2 > 1e-12f) {
        float invK2 = 1.0f / k2;
        float u0 = (dot(v, w) + r0 * dr) * invK2;
        float u1 = dot(v, rayDir) * invK2;
        float3 q0 = w - v * u0;
        float3 q1 = rayDir - v * u1;
        float rho0 = r0 + dr * u0;
        float rho1 = dr * u1;
        float A = dot(q1, q1) - rho1 * rho1;
        float B = dot(q0, q1) - rho0 * rho1;
        if (abs(A) > 1e-12f) {
            float tCenter = -B / A;
            float3 qTc = q0 + q1 * tCenter;
            float rhoTc = rho0 + rho1 * tCenter;
            float delta2 = -(dot(qTc, qTc) - rhoTc * rhoTc) / A;
            if (delta2 >= 0.0f) {
                float delta = sqrt(delta2);
                float tNear = tCenter - delta;
                float tFar = tCenter + delta;
                float uNear = u0 + tNear * u1;
                if (tNear >= tMin && tNear < bestT && uNear >= 0.0f && uNear <= 1.0f && (r0 + dr * uNear) > 0.0f) {
                    bestT = tNear;
                    hitAny = true;
                } else {
                    float uFar = u0 + tFar * u1;
                    if (tFar >= tMin && tFar < bestT && uFar >= 0.0f && uFar <= 1.0f && (r0 + dr * uFar) > 0.0f) {
                        bestT = tFar;
                        hitAny = true;
                    }
                }
            }
        }
    }

    [unroll]
    for (uint cap = 0u; cap < 2u; ++cap) {
        float3 c = (cap == 0u) ? p0 : p1;
        float r = (cap == 0u) ? r0 : r1;
        float3 oc = rayOrigin - c;
        float tCenter = -dot(oc, rayDir);
        float3 perp = oc + rayDir * tCenter;
        float discS = r * r - dot(perp, perp);
        if (discS >= 0.0f) {
            float sRoot = sqrt(discS);
            float tS = tCenter - sRoot;
            if (tS < tMin) { tS = tCenter + sRoot; }
            if (tS >= tMin && tS < bestT) {
                bestT = tS;
                hitAny = true;
            }
        }
    }

    outHitT = bestT;
    return hitAny;
}

bool traceSceneClosestUnified(
    RaytracingAccelerationStructure sceneTlas,
    StrandLssShadowParams p,
    float3 origin,
    float3 dir,
    float tMin,
    float tMax,
    uint instanceMask,
    bool useHwLss,
    bool acceptFirstHit,
    out uint outInstId,
    out uint outPrimIdx,
    out float outHitT)
{
    outInstId = 0u;
    outPrimIdx = 0u;
    outHitT = tMax;

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    if (useHwLss) {
        if (acceptFirstHit) {
            RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(sceneTlas, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, instanceMask, ray);
            while (q.Proceed()) {}
            if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
            outInstId = q.CommittedInstanceID();
            outPrimIdx = q.CommittedPrimitiveIndex();
            outHitT = q.CommittedRayT();
            return true;
        }
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(sceneTlas, RAY_FLAG_FORCE_OPAQUE, instanceMask, ray);
        while (q.Proceed()) {}
        if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
        outInstId = q.CommittedInstanceID();
        outPrimIdx = q.CommittedPrimitiveIndex();
        outHitT = q.CommittedRayT();
        return true;
    }

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(sceneTlas, RAY_FLAG_NONE, instanceMask, ray);
    while (q.Proceed()) {
        uint ct = q.CandidateType();
        if (ct == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        } else if (ct == CANDIDATE_PROCEDURAL_PRIMITIVE &&
                   (q.CandidateInstanceID() & kGroomRayInstanceIdBit) != 0u) {
            float candT;
            if (intersectStrandCapsuleRay(p.segmentsHot, q.CandidatePrimitiveIndex(), origin, dir, tMin, q.CommittedRayT(), candT)) {
                q.CommitProceduralPrimitiveHit(candT);
            }
        }
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
    outInstId = q.CommittedInstanceID();
    outPrimIdx = q.CommittedPrimitiveIndex();
    outHitT = q.CommittedRayT();
    return true;
}

// §9.2 Split LSS shadow & optical depth: pure hair-only tau + exact hitHead flag + 4-step volume tail!
void traceHairLssShadowAndTauSplit(
    float3 worldPos,
    float3 lightDir,
    StrandLssShadowParams p,
    StrandFrame f,
    RaytracingAccelerationStructure sceneTlas,
    bool useHwLss,
    bool hasVolumeMask,
    int maxHits,
    out float outVisSs,
    out float outTauHairLss,
    out float outTauNearHairLss,
    out bool outHitHead,
    out bool outHeadInNear)
{
    float D = max(f.optBoundsMinCharD.w, 0.1f);
    float dNear = 0.08f * D;
    float densityScale = max(p.filterParams.y, 0.05f);
    uint maxSeg = max(f.segmentCount, 1u) - 1u;

    int kMaxHits = clamp(maxHits, 1, 8);
    static const int kMaxSelfSkips = 2;
    int hits = 0;
    int selfSkips = 0;
    bool hitHead = false;
    bool headInNear = false;
    float tauHair = 0.0f;
    float tauNear = 0.0f;
    float tCur = 1e-5f;

    for (int iter = 0; iter < (kMaxHits + kMaxSelfSkips); ++iter) {
        if (hits >= kMaxHits) { break; }

        uint instId, primIdx;
        float hitT;
        if (!traceSceneClosestUnified(sceneTlas, p, worldPos, lightDir, tCur, 1e4f, 0xFFu, useHwLss, false, instId, primIdx, hitT)) {
            break;
        }

        if ((instId & kGroomRayInstanceIdBit) == 0u) {
            // Opaque head / body / scene blocker
            hitHead = true;
            headInNear = (hitT <= dNear);
            break;
        }

        uint segIdx = min(primIdx, maxSeg);
        StrandSegmentHot hs = p.segmentsHot.load(segIdx);
        float3 p0 = hs.a.xyz;
        float r0 = max(hs.a.w, 1e-5f);
        float3 p1 = hs.b.xyz;
        float r1 = max(hs.b.w, 1e-5f);
        float3 segV = p1 - p0;
        float len2 = dot(segV, segV);
        float3 axis = (len2 > 1e-12f) ? (segV * rsqrt(len2)) : float3(0.0f, -1.0f, 0.0f);

        float3 hitPos = worldPos + lightDir * hitT;
        float uHit = saturate(dot(hitPos - p0, segV) / max(len2, 1e-12f));
        float3 cHit = lerp(p0, p1, uHit);
        float rHit = max(lerp(r0, r1, uHit), 1e-5f);

        // Exact self-capsule rejection on initial segment / shared joint
        if (hits == 0 && selfSkips < kMaxSelfSkips) {
            float u0 = saturate(dot(worldPos - p0, segV) / max(len2, 1e-12f));
            float3 c0 = lerp(p0, p1, u0);
            float rSeg0 = max(lerp(r0, r1, u0), 1e-5f);
            float3 diff0 = worldPos - c0;
            if (dot(diff0, diff0) <= (1.30f * rSeg0) * (1.30f * rSeg0)) {
                selfSkips += 1;
                tCur = hitT + max(0.25f * rHit, 2e-5f);
                continue;
            }
        }

        hits += 1;
        tauHair += densityScale;
        if (hitT <= dNear) { tauNear += densityScale; }

        // Exact 4-FLOP chord-exit jump past this hit cylinder (prevents oblique back-wall double-count)
        float3 mPerp = (hitPos - cHit) - axis * dot(hitPos - cHit, axis);
        float3 dPerp = lightDir - axis * dot(lightDir, axis);
        float dtExit = (-2.0f * min(dot(mPerp, dPerp), 0.0f)) / max(dot(dPerp, dPerp), 0.04f);
        tCur = hitT + clamp(dtExit + 0.35f * rHit, 0.5f * rHit, 6.0f * rHit) + 2e-5f;
    }

    // Smooth 4-step volume tail continuation ONLY when saturated at K_max hits inside thick bulk.
    if (hits >= kMaxHits && !hitHead) {
        float tHeadLimit = 1e6f;
        {
            uint headInst, headPrim;
            float headT;
            if (traceSceneClosestUnified(sceneTlas, p, worldPos, lightDir, tCur, 1e4f, kStrandLssTlasMaskOpaque, true, false, headInst, headPrim, headT)) {
                hitHead = true;
                tHeadLimit = headT;
                headInNear = (tHeadLimit <= dNear);
            }
        }

        if (hasVolumeMask && f.optBoundsInvExtentFlag.w > 0.5f) {
            float3 bMin = f.optBoundsMinCharD.xyz;
            float3 invE = max(f.optBoundsInvExtentFlag.xyz, float3(1e-5f));
            float3 bMax = bMin + (1.0f / invE);
            float tMax = tHeadLimit;
            [unroll]
            for (int a = 0; a < 3; ++a) {
                float d = lightDir[a];
                if (abs(d) >= 1e-7f) {
                    float invD = 1.0f / d;
                    tMax = min(tMax, max((bMin[a] - worldPos[a]) * invD, (bMax[a] - worldPos[a]) * invD));
                }
            }
            if (tMax > tCur + 1e-4f) {
                float ds = (tMax - tCur) * 0.25f;
                Texture3D<float4> volMask = resolveUniform(p.opticalVolumeMask);
                SamplerState linSamp = resolveUniform(p.linearSampler);
                [unroll]
                for (int sIdx = 0; sIdx < 4; ++sIdx) {
                    float tMid = tCur + (float(sIdx) + 0.5f) * ds;
                    float3 uvw = (worldPos + lightDir * tMid - bMin) * invE;
                    float sig = max(volMask.SampleLevel(linSamp, uvw, 0.0f).x, 0.0f) * densityScale;
                    float dt = sig * ds;
                    tauHair += dt;
                    float nearFrac = saturate((dNear - (tMid - 0.5f * ds)) / max(ds, 1e-5f));
                    tauNear += dt * nearFrac;
                    if (tauHair >= 24.0f) { break; }
                }
            }
        }
    }

    outVisSs = (hits == 0 && !hitHead) ? 1.0f : 0.0f;
    outTauHairLss = min(tauHair, 24.0f);
    outTauNearHairLss = min(tauNear, 12.0f);
    outHitHead = hitHead;
    outHeadInNear = headInNear;
}

float traceHairLssVisOnly(
    float3 worldPos,
    float3 lightDir,
    StrandLssShadowParams p,
    StrandFrame f,
    RaytracingAccelerationStructure sceneTlas,
    bool useHwLss)
{
    uint maxSeg = max(f.segmentCount, 1u) - 1u;
    float tCur = 1e-5f;

    [unroll]
    for (int iter = 0; iter < 3; ++iter) {
        uint instId, primIdx;
        float hitT;
        if (!traceSceneClosestUnified(sceneTlas, p, worldPos, lightDir, tCur, 1e4f, 0xFFu, useHwLss, false, instId, primIdx, hitT)) {
            return 1.0f;
        }
        if ((instId & kGroomRayInstanceIdBit) == 0u) {
            return 0.0f;
        }
        uint segIdx = min(primIdx, maxSeg);
        StrandSegmentHot hs = p.segmentsHot.load(segIdx);
        float3 segV = hs.b.xyz - hs.a.xyz;
        float len2 = dot(segV, segV);
        float u0 = saturate(dot(worldPos - hs.a.xyz, segV) / max(len2, 1e-12f));
        float3 c0 = lerp(hs.a.xyz, hs.b.xyz, u0);
        float r0 = max(lerp(hs.a.w, hs.b.w, u0), 1e-5f);
        float3 diff0 = worldPos - c0;
        if (iter < 2 && dot(diff0, diff0) <= (1.30f * r0) * (1.30f * r0)) {
            tCur = hitT + max(0.25f * r0, 2e-5f);
            continue;
        }
        return 0.0f;
    }
    return 0.0f;
}

float traceNonHairLssVisJit(
    float3 worldPos,
    float3 N,
    float3 wiCenter,
    float halfAngleRad,
    float2 xi,
    float dGroom,
    StrandLssShadowParams p,
    RaytracingAccelerationStructure sceneTlas,
    bool useHwLss)
{
    if (dot(N, wiCenter) <= 1e-4f) {
        return 0.0f;
    }
    float3 wiJit = Metallic.Hair.sampleHairConcentricDiskCone(wiCenter, halfAngleRad, xi);
    float NdotL = dot(N, wiJit);
    if (NdotL <= 0.005f) {
        return 0.0f;
    }
    float baseBias = clamp(0.0022f * max(dGroom, 0.1f), 6e-4f, 2.5e-3f);
    float bias = baseBias * (1.0f + 2.5f * (1.0f - saturate(NdotL)));
    uint instId, primIdx;
    float hitT;
    bool hit = traceSceneClosestUnified(
        sceneTlas, p, worldPos + N * bias, wiJit, 1e-4f, 1e4f, 0xFFu, useHwLss, true,
        instId, primIdx, hitT);
    return hit ? 0.0f : 1.0f;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLssShadowTraceMain(uint3 tid : SV_DispatchThreadID)
{
    StrandLssShadowParams p = getParameters<StrandLssShadowParams>();
    StrandFrame f = p.frame.load(0);
    if (tid.x >= f.width || tid.y >= f.height) {
        return;
    }

    uint2 px = tid.xy;
    uint4 counts = resolveUniform(p.counts)[px];
    bool hasHair = (counts.x > 0u);
    float opaqueViewZ = lssResolveOpaqueViewZ(p, f, px);
    bool hasOpaque = ((p.flags.z & kStrandLssDynFlagHasOpaqueDepth) != 0u) &&
        (opaqueViewZ < f.camera.forwardFar.w * 0.985f) &&
        (p.filterParams.w > 1e-4f);

    if (!hasHair && !hasOpaque) {
        return;
    }

    RaytracingAccelerationStructure sceneTlas = resolveDescriptor(
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(uint(p.sceneTlas), uint(p.sceneTlas >> 32u))));

    uint frameIdx = p.flags.x;
    uint filterMode = p.flags.y;
    uint dynFlags = p.flags.z;
    uint auxLayers = (p.flags.w >> 8u) & 3u;
    bool useHwLss = (dynFlags & kStrandLssDynFlagUseLssHardware) != 0u;
    bool hasVolumeMask = (dynFlags & kStrandLssDynFlagHasVolumeMask) != 0u;
    bool enableRimNeural = (dynFlags & kStrandLssDynFlagEnableRimNeural) != 0u;
    int maxHits = clamp(int(round(p.filterParams.z)), 1, 8);

    float3 wiKey = lssSafeNormalize(p.keyDirIntensity.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 wiRim = lssSafeNormalize(p.rimDirIntensity.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 wiSun = lssSafeNormalize(p.sunDirIntensity.xyz, float3(0.0f, 1.0f, 0.0f));
    bool hasKey = (p.keyDirIntensity.w > 0.5f);
    bool hasRim = (p.rimDirIntensity.w > 0.5f);
    bool hasSeparateSun = (p.sunDirIntensity.w > 0.5f);

    RWTexture2DArray<float4> outKey = resolveUniform(p.outLssKey);

    if (hasHair) {
        uint pixelTotal = f.width * f.height;
        uint pixelIdx = px.y * f.width + px.x;

        StrandVisibilityRecord r0 = p.records.load(pixelIdx);
        StrandSegmentHot s0 = p.segmentsHot.load(r0.segment);
        float u0 = lssUnpackU(r0.uCoverage);
        float3 pos0 = lerp(
            lssStrandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude),
            lssStrandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude), u0);

        float4 k0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
        if (hasKey) {
            float2 xiKey = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 0u, frameIdx);
            float3 wiKeyJit = Metallic.Hair.sampleHairConcentricDiskCone(wiKey, p.sunAngleParams.x, xiKey);
            float visKeySs, tauHairKey, tauNearKey;
            bool hitHead, headInNear;
            traceHairLssShadowAndTauSplit(
                pos0, wiKeyJit, p, f, sceneTlas, useHwLss, hasVolumeMask, maxHits,
                visKeySs, tauHairKey, tauNearKey, hitHead, headInNear);
            k0 = Metallic.Hair.encodeHairLssTupleUnorm8(float4(visKeySs, tauHairKey, tauNearKey, hitHead ? 1.0f : 0.0f));
        }
        outKey[uint3(px, 0u)] = k0;

        // Layer 1: deeper overlapping hair strand (> 6 mm behind frontmost strand), else reuse L0 at zero extra rays!
        float4 k1 = k0;
        if (hasKey && counts.x > 1u) {
            uint maxLayer = min(counts.x, 8u);
            for (uint l = 1u; l < maxLayer; ++l) {
                StrandVisibilityRecord rl = p.records.load(l * pixelTotal + pixelIdx);
                if (abs(rl.depth - r0.depth) > 0.006f) {
                    StrandSegmentHot sl = p.segmentsHot.load(rl.segment);
                    float ul = lssUnpackU(rl.uCoverage);
                    float3 posl = lerp(
                        lssStrandPosition(sl.a.xyz, sl.params.x, f.phase, f.amplitude),
                        lssStrandPosition(sl.b.xyz, sl.params.y, f.phase, f.amplitude), ul);
                    float2 xiKey1 = Metallic.Hair.sampleHairLssDiskXi(px, 1u, 0u, frameIdx);
                    float3 wiKeyJit1 = Metallic.Hair.sampleHairConcentricDiskCone(wiKey, p.sunAngleParams.x, xiKey1);
                    float visSs1, tauHair1, tauNear1;
                    bool hitHead1, headInNear1;
                    traceHairLssShadowAndTauSplit(
                        posl, wiKeyJit1, p, f, sceneTlas, useHwLss, hasVolumeMask, maxHits,
                        visSs1, tauHair1, tauNear1, hitHead1, headInNear1);
                    k1 = Metallic.Hair.encodeHairLssTupleUnorm8(float4(visSs1, tauHair1, tauNear1, hitHead1 ? 1.0f : 0.0f));
                    break;
                }
            }
        }
        outKey[uint3(px, 1u)] = k1;

        if (auxLayers >= 1u) {
            RWTexture2DArray<float4> outAux = resolveUniform(p.outLssAux);
            float4 auxRim = float4(1.0f, 0.0f, 0.0f, 0.0f);
            if (hasRim) {
                float2 xiRim = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 1u, frameIdx);
                float3 wiRimJit = Metallic.Hair.sampleHairConcentricDiskCone(wiRim, p.sunAngleParams.y, xiRim);
                if (enableRimNeural) {
                    float visRim, tauRim, tauNearRim;
                    bool hitHeadRim, headNearRim;
                    traceHairLssShadowAndTauSplit(
                        pos0, wiRimJit, p, f, sceneTlas, useHwLss, hasVolumeMask, 4,
                        visRim, tauRim, tauNearRim, hitHeadRim, headNearRim);
                    auxRim = Metallic.Hair.encodeHairLssTupleUnorm8(float4(visRim, tauRim, tauNearRim, hitHeadRim ? 1.0f : 0.0f));
                } else {
                    float visRim = traceHairLssVisOnly(pos0, wiRimJit, p, f, sceneTlas, useHwLss);
                    auxRim = float4(saturate(visRim), 0.0f, 0.0f, 0.0f);
                }
            }
            outAux[uint3(px, 0u)] = auxRim;

            if (auxLayers >= 2u) {
                float4 auxSun = float4(1.0f, 0.0f, 0.0f, 0.0f);
                if (hasSeparateSun) {
                    float2 xiSun = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 2u, frameIdx);
                    float3 wiSunJit = Metallic.Hair.sampleHairConcentricDiskCone(wiSun, p.sunAngleParams.z, xiSun);
                    float visSun, tauSun, tauNearSun;
                    bool hitHeadSun, headNearSun;
                    traceHairLssShadowAndTauSplit(
                        pos0, wiSunJit, p, f, sceneTlas, useHwLss, hasVolumeMask, 4,
                        visSun, tauSun, tauNearSun, hitHeadSun, headNearSun);
                    auxSun = Metallic.Hair.encodeHairLssTupleUnorm8(float4(visSun, tauSun, tauNearSun, hitHeadSun ? 1.0f : 0.0f));
                }
                outAux[uint3(px, 1u)] = auxSun;
            }
        }
    }

    if (hasOpaque) {
        float dGroom = max(f.optBoundsMinCharD.w, 0.1f);
        float3 opaquePos = lssReconstructWorldPos(f.camera, px, uint2(f.width, f.height), opaqueViewZ);
        float3 opaqueN = lssReconstructOpaqueNormal(p, f, px, opaqueViewZ, opaquePos);
        float visKey = 1.0f;
        float visRim = 1.0f;
        float visSun = 1.0f;

        if (filterMode == kStrandLssFilterSpatial) {
            float2 xiK0 = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 0u, frameIdx);
            float2 xiR0 = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 1u, frameIdx);
            float2 xiS0 = Metallic.Hair.sampleHairLssDiskXi(px, 0u, 2u, frameIdx);
            visKey = hasKey ? 0.5f * (
                traceNonHairLssVisJit(opaquePos, opaqueN, wiKey, p.sunAngleParams.x, xiK0, dGroom, p, sceneTlas, useHwLss) +
                traceNonHairLssVisJit(opaquePos, opaqueN, wiKey, p.sunAngleParams.x, frac(xiK0 + 0.5f), dGroom, p, sceneTlas, useHwLss)) : 1.0f;
            visRim = hasRim ? 0.5f * (
                traceNonHairLssVisJit(opaquePos, opaqueN, wiRim, p.sunAngleParams.y, xiR0, dGroom, p, sceneTlas, useHwLss) +
                traceNonHairLssVisJit(opaquePos, opaqueN, wiRim, p.sunAngleParams.y, frac(xiR0 + 0.5f), dGroom, p, sceneTlas, useHwLss)) : 1.0f;
            visSun = hasSeparateSun ? 0.5f * (
                traceNonHairLssVisJit(opaquePos, opaqueN, wiSun, p.sunAngleParams.z, xiS0, dGroom, p, sceneTlas, useHwLss) +
                traceNonHairLssVisJit(opaquePos, opaqueN, wiSun, p.sunAngleParams.z, frac(xiS0 + 0.5f), dGroom, p, sceneTlas, useHwLss)) : 1.0f;
        } else {
            visKey = hasKey ? traceNonHairLssVisJit(opaquePos, opaqueN, wiKey, p.sunAngleParams.x, Metallic.Hair.sampleHairLssDiskXi(px, 0u, 0u, frameIdx), dGroom, p, sceneTlas, useHwLss) : 1.0f;
            visRim = hasRim ? traceNonHairLssVisJit(opaquePos, opaqueN, wiRim, p.sunAngleParams.y, Metallic.Hair.sampleHairLssDiskXi(px, 0u, 1u, frameIdx), dGroom, p, sceneTlas, useHwLss) : 1.0f;
            visSun = hasSeparateSun ? traceNonHairLssVisJit(opaquePos, opaqueN, wiSun, p.sunAngleParams.z, Metallic.Hair.sampleHairLssDiskXi(px, 0u, 2u, frameIdx), dGroom, p, sceneTlas, useHwLss) : 1.0f;
        }
        outKey[uint3(px, 2u)] = float4(saturate(visKey), saturate(visRim), saturate(visSun), 1.0f);
    }
}
