module GroomSimulation;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomSimulationParameters.h"
import ParameterRoot;

float3 groomSafeNormalize(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return len2 > 1e-12 ? (v * rsqrt(len2)) : fallback;
}

float3 groomClampSpeed(float3 v, float maxSpeed)
{
    float len2 = dot(v, v);
    if (len2 > maxSpeed * maxSpeed && len2 > 1e-12) {
        return v * (maxSpeed * rsqrt(len2));
    }
    return v;
}

void groomResolveCapsuleCollider(
    inout float3 pos,
    float3 prevSubPos,
    float strandRadius,
    GroomSimColliderCapsule cap,
    float margin,
    float friction)
{
    float r0 = cap.p0Radius.w;
    float r1 = cap.p1Radius.w;
    if (r0 <= 0.0 && r1 <= 0.0) {
        return;
    }
    float3 a = cap.p0Radius.xyz;
    float3 b = cap.p1Radius.xyz;
    float3 ab = b - a;
    float abLen2 = dot(ab, ab);
    float t = (abLen2 > 1e-10) ? saturate(dot(pos - a, ab) / abLen2) : 0.0;
    float3 q = a + ab * t;
    float rEff = lerp(r0, r1, t) + strandRadius + margin;
    float3 diff = pos - q;
    float dist2 = dot(diff, diff);
    if (dist2 < rEff * rEff) {
        float dist = sqrt(max(dist2, 1e-12));
        float3 n = (dist > 1e-6) ? (diff / dist) : float3(0.0, 1.0, 0.0);
        float3 pushed = q + n * rEff;
        float3 stepDisp = pushed - prevSubPos;
        float3 normalDisp = n * dot(stepDisp, n);
        float3 tangentDisp = stepDisp - normalDisp;
        pos = prevSubPos + normalDisp + tangentDisp * (1.0 - saturate(friction));
        float3 d2 = pos - q;
        float l2 = dot(d2, d2);
        if (l2 < rEff * rEff) {
            float l = sqrt(max(l2, 1e-12));
            float3 n2 = (l > 1e-6) ? (d2 / l) : n;
            pos = q + n2 * rEff;
        }
    }
}

// Zero-spill groupshared storage for 1-warp-per-guide XPBD solving (~3.6 KB per workgroup).
groupshared float3 gsPos[kGroomMaxGuidePoints];
groupshared float3 gsPrevSub[kGroomMaxGuidePoints];
groupshared float3 gsVel[kGroomMaxGuidePoints];
groupshared float3 gsRestPos[kGroomMaxGuidePoints];
groupshared float3 gsFrameStart[kGroomMaxGuidePoints];
groupshared float4 gsRestMeta[kGroomMaxGuidePoints]; // x: L1, y: L2, z: radius, w: u
groupshared float gsInvMass[kGroomMaxGuidePoints];

void projectDistanceEdge(uint aIdx, uint bIdx, float restLen, float alpha)
{
    float w0 = gsInvMass[aIdx];
    float w1 = gsInvMass[bIdx];
    float wSum = w0 + w1 + alpha;
    if (wSum <= 1e-12) { return; }
    float3 d = gsPos[bIdx] - gsPos[aIdx];
    float len = length(d);
    if (len <= 1e-7) { return; }
    float C = len - restLen;
    float3 corr = (C / wSum) * (d / len);
    gsPos[aIdx] += corr * w0;
    gsPos[bIdx] -= corr * w1;
}

// Dispatched with 1 workgroup (32 threads = 1 warp) per Guide Curve -> saturates all SMs with zero register spill.
[shader("compute")]
[numthreads(32, 1, 1)]
void groomSimulateGuidesMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    GroomSimulateGuidesParams p = getParameters<GroomSimulateGuidesParams>();
    uint guideIdx = gid.x;
    uint lane = gtid.x;
    if (guideIdx >= p.guideCount) {
        return;
    }

    GroomSimGuideCurve curve = p.guideCurves.load(guideIdx);
    uint ptCount = min(curve.pointCount, kGroomMaxGuidePoints);
    if (ptCount < 2u) {
        return;
    }
    uint baseOff = curve.pointOffset;

    for (uint i = lane; i < ptCount; i += 32u) {
        GroomSimGuidePoint rp = p.guideRestPoints.load(baseOff + i);
        gsRestPos[i] = rp.restPosInvMass.xyz;
        gsInvMass[i] = rp.restPosInvMass.w;
        gsRestMeta[i] = rp.restMeta;

        GroomSimGuideState st = p.guideState.load(baseOff + i);
        if (p.resetState != 0u || st.currPos.w < 0.5) {
            gsPos[i] = rp.restPosInvMass.xyz;
            gsVel[i] = float3(0.0, 0.0, 0.0);
            gsFrameStart[i] = rp.restPosInvMass.xyz;
        } else {
            gsPos[i] = st.currPos.xyz;
            gsVel[i] = st.velocity.xyz;
            gsFrameStart[i] = st.currPos.xyz;
        }
        gsPrevSub[i] = gsPos[i];
    }
    GroupMemoryBarrierWithGroupSync();

    if (p.resetState != 0u) {
        for (uint i = lane; i < ptCount; i += 32u) {
            GroomSimGuideState outSt;
            outSt.currPos = float4(gsRestPos[i], 1.0);
            outSt.prevPos = float4(gsRestPos[i], 0.0);
            outSt.velocity = float4(0.0, 0.0, 0.0, 0.0);
            p.guideState.store(baseOff + i, outSt);
        }
        return;
    }

    uint substeps = max(p.substeps, 1u);
    uint iters = max(p.constraintIters, 1u);
    float frameDt = clamp(p.gravityDt.w, 1e-4, 0.05);
    float subDt = frameDt / float(substeps);
    float invSubDt = 1.0 / subDt;
    float invSubDt2 = invSubDt * invSubDt;

    float3 gravity = p.gravityDt.xyz;
    float3 windBase = p.windParams.xyz;
    float windTurb = max(p.windParams.w, 0.0);
    float damping = max(p.simParams0.x, 0.0);
    float stretchAlpha = max(p.simParams0.y, 0.0) * invSubDt2;
    float bendAlpha = max(p.simParams0.z, 0.0) * invSubDt2;
    float rootStiff = clamp(p.simParams0.w, 0.0, 60.0);
    float simTime = p.simParams1.x;
    float colMargin = max(p.simParams1.y, 0.0);
    float friction = saturate(p.simParams1.z);
    float maxSpeed = max(p.simParams1.w, 0.5);
    float dampFactor = exp(-damping * subDt);
    uint colCount = min(p.colliderCount, kGroomMaxColliders);

    float3 rootStart = gsPos[0];
    float3 rootTarget = gsRestPos[0];

    for (uint s = 0u; s < substeps; ++s) {
        float subFrac = float(s + 1u) / float(substeps);
        float subTime = simTime + frameDt * subFrac;
        float3 rootPinned = lerp(rootStart, rootTarget, subFrac);

        // 1. Parallel symplectic Euler prediction across all control points in the guide.
        for (uint i = lane; i < ptCount; i += 32u) {
            gsPrevSub[i] = gsPos[i];
            if (i == 0u) {
                gsPos[0] = rootPinned;
                gsVel[0] = (rootPinned - gsPrevSub[0]) * invSubDt;
            } else {
                float u = gsRestMeta[i].w;
                float wave = sin(subTime * 3.1 + float(guideIdx) * 0.73 + u * 4.2);
                float gust = 1.0 + windTurb * 0.45 * wave;
                float3 windAcc = windBase * gust * (0.35 + 0.65 * u);
                float3 v = gsVel[i] * dampFactor + (gravity + windAcc) * subDt;
                v = groomClampSpeed(v, maxSpeed);
                gsPos[i] = gsPos[i] + v * subDt;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. Parallel Red-Black XPBD constraint projection in groupshared memory.
        for (uint it = 0u; it < iters; ++it) {
            // Distance constraints: even pairs (0,1), (2,3)... then odd pairs (1,2), (3,4)...
            for (uint i = 1u + lane * 2u; i < ptCount; i += 64u) {
                projectDistanceEdge(i - 1u, i, gsRestMeta[i].x, stretchAlpha);
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint i = 2u + lane * 2u; i < ptCount; i += 64u) {
                projectDistanceEdge(i - 1u, i, gsRestMeta[i].x, stretchAlpha);
            }
            GroupMemoryBarrierWithGroupSync();

            // 2-ring bending constraints: disjoint batches ((i-2)&2)==0 then ((i-2)&2)!=0.
            if (bendAlpha < 1e8) {
                for (uint i = 2u + lane; i < ptCount; i += 32u) {
                    if (((i - 2u) & 2u) == 0u) {
                        projectDistanceEdge(i - 2u, i, gsRestMeta[i].y, bendAlpha);
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                for (uint i = 2u + lane; i < ptCount; i += 32u) {
                    if (((i - 2u) & 2u) != 0u) {
                        projectDistanceEdge(i - 2u, i, gsRestMeta[i].y, bendAlpha);
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }

            // Soft rest-shape tether + capsule/sphere head colliders + root pin (fully parallel).
            for (uint i = lane; i < ptCount; i += 32u) {
                if (i == 0u) {
                    gsPos[0] = rootPinned;
                } else {
                    float3 curP = gsPos[i];
                    if (rootStiff > 0.0) {
                        float falloff = 1.0 - gsRestMeta[i].w;
                        float k = saturate(rootStiff * falloff * falloff * subDt);
                        curP = lerp(curP, gsRestPos[i], k);
                    }
                    float rad = gsRestMeta[i].z;
                    float3 prevP = gsPrevSub[i];
                    for (uint c = 0u; c < colCount; ++c) {
                        groomResolveCapsuleCollider(curP, prevP, rad, p.colliders[c], colMargin, friction);
                    }
                    gsPos[i] = curP;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 3. Reconstruct XPBD velocities in parallel.
        for (uint i = 1u + lane; i < ptCount; i += 32u) {
            gsVel[i] = groomClampSpeed((gsPos[i] - gsPrevSub[i]) * invSubDt, maxSpeed);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint i = lane; i < ptCount; i += 32u) {
        GroomSimGuideState outSt;
        outSt.currPos = float4(gsPos[i], 1.0);
        outSt.prevPos = float4(gsFrameStart[i], 0.0);
        outSt.velocity = float4(gsVel[i], 0.0);
        p.guideState.store(baseOff + i, outSt);
    }
}

void sampleGuideAtU(
    GroomInterpolateStrandsParams p,
    uint guideIdx,
    float u,
    out float3 outRest,
    out float3 outCurrDisp,
    out float3 outPrevDisp)
{
    if (guideIdx >= p.guideCount) {
        outRest = float3(0.0);
        outCurrDisp = float3(0.0);
        outPrevDisp = float3(0.0);
        return;
    }
    GroomSimGuideCurve curve = p.guideCurves.load(guideIdx);
    uint ptCount = curve.pointCount;
    if (ptCount < 2u) {
        outRest = float3(0.0);
        outCurrDisp = float3(0.0);
        outPrevDisp = float3(0.0);
        return;
    }
    float f = saturate(u) * float(ptCount - 1u);
    uint i0 = min(uint(floor(f)), ptCount - 1u);
    uint i1 = min(i0 + 1u, ptCount - 1u);
    float alpha = frac(f);

    uint idx0 = curve.pointOffset + i0;
    uint idx1 = curve.pointOffset + i1;
    float3 r0 = p.guideRestPoints.load(idx0).restPosInvMass.xyz;
    float3 r1 = p.guideRestPoints.load(idx1).restPosInvMass.xyz;
    GroomSimGuideState s0 = p.guideState.load(idx0);
    GroomSimGuideState s1 = p.guideState.load(idx1);

    outRest = lerp(r0, r1, alpha);
    float3 currP = lerp(s0.currPos.xyz, s1.currPos.xyz, alpha);
    float3 prevP = lerp(s0.prevPos.xyz, s1.prevPos.xyz, alpha);
    outCurrDisp = currP - outRest;
    outPrevDisp = prevP - outRest;
}

float3 rotateNormalForTangentChange(float3 normal, float3 restDir, float3 simDir)
{
    float3 t0 = groomSafeNormalize(restDir, float3(0.0, -1.0, 0.0));
    float3 t1 = groomSafeNormalize(simDir, t0);
    float cosTheta = clamp(dot(t0, t1), -1.0, 1.0);
    if (cosTheta > 0.9999) {
        return groomSafeNormalize(normal, float3(0.0, 0.0, 1.0));
    }
    float3 axis = cross(t0, t1);
    float axisLen2 = dot(axis, axis);
    if (axisLen2 <= 1e-10) {
        return groomSafeNormalize(normal, float3(0.0, 0.0, 1.0));
    }
    float3 k = axis * rsqrt(axisLen2);
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float3 rotated = normal * cosTheta + cross(k, normal) * sinTheta + k * (dot(k, normal) * (1.0 - cosTheta));
    return groomSafeNormalize(rotated, normal);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void groomInterpolateStrandsMain(uint3 tid : SV_DispatchThreadID)
{
    GroomInterpolateStrandsParams p = getParameters<GroomInterpolateStrandsParams>();
    uint segIdx = tid.x;
    if (segIdx >= p.segmentCount) {
        return;
    }

    StrandSegmentHot hot = p.restHot.load(segIdx);
    StrandSegmentCold cold = p.restCold.load(segIdx);

    if (p.guideCount > 0u) {
        GroomSimSegmentBinding bind = p.segmentBindings.load(segIdx);
        if ((bind.guideIndices.w & 1u) != 0u) {
            float uA = hot.params.x;
            float uB = hot.params.y;
            float w0 = bind.guideWeightsClump.x;
            float w1 = bind.guideWeightsClump.y;
            float w2 = bind.guideWeightsClump.z;
            float clump = saturate(bind.guideWeightsClump.w * p.interpParams.x);

            float3 restG0A, currDisp0A, prevDisp0A;
            float3 restG1A, currDisp1A, prevDisp1A;
            float3 restG2A, currDisp2A, prevDisp2A;
            sampleGuideAtU(p, bind.guideIndices.x, uA, restG0A, currDisp0A, prevDisp0A);
            sampleGuideAtU(p, bind.guideIndices.y, uA, restG1A, currDisp1A, prevDisp1A);
            sampleGuideAtU(p, bind.guideIndices.z, uA, restG2A, currDisp2A, prevDisp2A);

            float3 restG0B, currDisp0B, prevDisp0B;
            float3 restG1B, currDisp1B, prevDisp1B;
            float3 restG2B, currDisp2B, prevDisp2B;
            sampleGuideAtU(p, bind.guideIndices.x, uB, restG0B, currDisp0B, prevDisp0B);
            sampleGuideAtU(p, bind.guideIndices.y, uB, restG1B, currDisp1B, prevDisp1B);
            sampleGuideAtU(p, bind.guideIndices.z, uB, restG2B, currDisp2B, prevDisp2B);

            float3 currDispA = currDisp0A * w0 + currDisp1A * w1 + currDisp2A * w2;
            float3 prevDispA = prevDisp0A * w0 + prevDisp1A * w1 + prevDisp2A * w2;
            float3 currDispB = currDisp0B * w0 + currDisp1B * w1 + currDisp2B * w2;
            float3 prevDispB = prevDisp0B * w0 + prevDisp1B * w1 + prevDisp2B * w2;

            float3 baseA = lerp(hot.a.xyz, restG0A, clump * uA);
            float3 baseB = lerp(hot.b.xyz, restG0B, clump * uB);
            float3 simA = baseA + currDispA;
            float3 simB = baseB + currDispB;
            float3 prevA = baseA + prevDispA;
            float3 prevB = baseB + prevDispB;

            cold.normal.xyz = rotateNormalForTangentChange(cold.normal.xyz, hot.b.xyz - hot.a.xyz, simB - simA);
            hot.a.xyz = simA;
            hot.b.xyz = simB;
            cold.previousA.xyz = prevA;
            cold.previousB.xyz = prevB;
        }
    }

    p.outHot.store(segIdx, hot);
    p.outCold.store(segIdx, cold);
}
