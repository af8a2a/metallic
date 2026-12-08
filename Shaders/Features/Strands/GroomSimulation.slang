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

struct GroomScalpFrame
{
    float3 position;
    float3 tangent;
    float3 bitangent;
    float3 normal;
    bool valid;
};

GroomScalpFrame groomEvalScalpFrame(
    GroomSimScalpBinding bind,
    BufferSpan<uint> scalpIndices,
    BufferSpan<float4> scalpVertices,
    uint vertexOffset)
{
    GroomScalpFrame f;
    f.position = float3(0.0);
    f.tangent = float3(1.0, 0.0, 0.0);
    f.bitangent = float3(0.0, 0.0, 1.0);
    f.normal = float3(0.0, 1.0, 0.0);
    f.valid = false;
    if ((bind.triMeta.w & 1u) == 0u) {
        return f;
    }
    uint idxBase = bind.triMeta.z + bind.triMeta.x * 3u;
    uint vBase = vertexOffset + bind.triMeta.y;
    uint i0 = scalpIndices.load(idxBase + 0u);
    uint i1 = scalpIndices.load(idxBase + 1u);
    uint i2 = scalpIndices.load(idxBase + 2u);
    float3 a = scalpVertices.load(vBase + i0).xyz;
    float3 b = scalpVertices.load(vBase + i1).xyz;
    float3 c = scalpVertices.load(vBase + i2).xyz;

    float3 ab = b - a;
    float3 ac = c - a;
    float3 nRaw = cross(ab, ac);
    if (dot(nRaw, nRaw) <= 1e-14) {
        return f;
    }
    f.normal = groomSafeNormalize(nRaw, float3(0.0, 1.0, 0.0));
    float3 tRaw = ab - f.normal * dot(ab, f.normal);
    if (dot(tRaw, tRaw) <= 1e-14) {
        tRaw = ac - f.normal * dot(ac, f.normal);
    }
    if (dot(tRaw, tRaw) <= 1e-14) {
        float3 axis = abs(f.normal.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        tRaw = cross(axis, f.normal);
    }
    f.tangent = groomSafeNormalize(tRaw, float3(1.0, 0.0, 0.0));
    f.bitangent = groomSafeNormalize(cross(f.normal, f.tangent), float3(0.0, 0.0, 1.0));
    float u = bind.baryOffset.x;
    float v = bind.baryOffset.y;
    float w0 = 1.0 - u - v;
    f.position = a * w0 + b * u + c * v;
    f.valid = true;
    return f;
}

float3 groomTransformPointByScalp(
    float3 restPoint,
    float3 restPos,
    float3 restT,
    float3 restB,
    float3 restN,
    GroomScalpFrame cur)
{
    float3 rel = restPoint - restPos;
    return cur.position + cur.tangent * dot(rel, restT) + cur.bitangent * dot(rel, restB) + cur.normal * dot(rel, restN);
}

float3 groomTransformNormalByScalp(
    float3 oldNormal,
    float3 restT,
    float3 restB,
    float3 restN,
    GroomScalpFrame cur)
{
    float3 moved = cur.tangent * dot(oldNormal, restT) + cur.bitangent * dot(oldNormal, restB) + cur.normal * dot(oldNormal, restN);
    return groomSafeNormalize(moved, cur.normal);
}

float3 groomRotateEulerYXZ(float3 v, float yaw, float pitch, float roll)
{
    float cy = cos(yaw), sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);
    float cr = cos(roll), sr = sin(roll);
    // Roll (Z) -> Pitch (X) -> Yaw (Y)
    float3 r0 = float3(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);
    float3 r1 = float3(r0.x, r0.y * cp - r0.z * sp, r0.y * sp + r0.z * cp);
    return float3(r1.x * cy + r1.z * sy, r1.y, -r1.x * sy + r1.z * cy);
}

// ============================================================================
// Pass 0: Real-Time GPU Scalp Mesh Deformer (double-buffered curr + prev vertices)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void groomDeformScalpMain(uint3 tid : SV_DispatchThreadID)
{
    GroomDeformScalpParams p = getParameters<GroomDeformScalpParams>();
    uint vIdx = tid.x;
    if (vIdx >= p.vertexCount) {
        return;
    }

    float3 restP = p.restVertices.load(vIdx).xyz;
    float3 prevP = (p.resetState != 0u) ? restP : p.outVertices.load(vIdx).xyz;
    float3 currP = restP;

    if (p.deformEnabled != 0u) {
        float t = p.pitchRollBulgeT.w;
        float w = p.motionAmpSpeed.w;
        float yaw = p.pivotYaw.w + p.motionAmpSpeed.x * sin(t * w);
        float pitch = p.pitchRollBulgeT.x + p.motionAmpSpeed.y * sin(t * w * 0.7);
        float roll = p.pitchRollBulgeT.y + p.motionAmpSpeed.z * cos(t * w * 0.5);
        float bulge = p.pitchRollBulgeT.z;

        float3 pivot = p.pivotYaw.xyz;
        float3 rel = restP - pivot;
        if (abs(bulge) > 1e-6) {
            float3 radialDir = groomSafeNormalize(float3(rel.x, rel.y * 0.4, rel.z), float3(0.0, 0.0, 1.0));
            float wave = 0.5 + 0.5 * sin(t * max(w, 1.0) * 1.5 + rel.y * 5.0);
            rel += radialDir * (bulge * wave);
        }
        currP = pivot + groomRotateEulerYXZ(rel, yaw, pitch, roll);
        if (p.resetState != 0u) {
            prevP = currP;
        }
    }

    p.outVertices.store(vIdx, float4(currP, 1.0));
    p.outVertices.store(p.vertexCount + vIdx, float4(prevP, 1.0));
}

// Evaluates analytical signed distance and outward unit normal for either a tapered capsule/sphere
// (p0Radius.w > 0) or an ellipsoid (p0Radius.w < 0, p1Radius.xyz = semi-axes).
bool groomEvalColliderSdf(float3 pos, GroomSimColliderCapsule col, out float outSdf, out float3 outNormal)
{
    float r0 = col.p0Radius.w;
    float r1 = col.p1Radius.w;
    if (r0 < 0.0) {
        // Ellipsoid collider (Inigo Quilez exact-gradient SDF approximation)
        float3 c = col.p0Radius.xyz;
        float3 r = max(col.p1Radius.xyz, float3(1e-4));
        float3 d = pos - c;
        float3 invR = float3(1.0) / r;
        float3 q0 = d * invR;
        float k0 = length(q0);
        float3 q1 = q0 * invR;
        float k1 = length(q1);
        if (k1 > 1e-8) {
            outSdf = k0 * (k0 - 1.0) / k1;
            outNormal = q1 / k1;
        } else {
            outSdf = -min(r.x, min(r.y, r.z));
            outNormal = float3(0.0, 1.0, 0.0);
        }
        return true;
    }
    if (r0 <= 0.0 && r1 <= 0.0) {
        outSdf = 1e6;
        outNormal = float3(0.0, 1.0, 0.0);
        return false;
    }
    float3 a = col.p0Radius.xyz;
    float3 b = col.p1Radius.xyz;
    float3 ab = b - a;
    float abLen2 = dot(ab, ab);
    float t = (abLen2 > 1e-10) ? saturate(dot(pos - a, ab) / abLen2) : 0.0;
    float3 q = a + ab * t;
    float rEff = lerp(r0, r1, t);
    float3 diff = pos - q;
    float dist = length(diff);
    outSdf = dist - rEff;
    outNormal = (dist > 1e-6) ? (diff / dist) : float3(0.0, 1.0, 0.0);
    return true;
}

float groomMinColliderSdf(float3 pos, uint colCount, GroomSimColliderCapsule colliders[kGroomMaxColliders])
{
    float minSdf = 1e6;
    for (uint c = 0u; c < colCount; ++c) {
        float sdf;
        float3 n;
        if (groomEvalColliderSdf(pos, colliders[c], sdf, n)) {
            minSdf = min(minSdf, sdf);
        }
    }
    return minSdf;
}

void groomResolveCollider(
    inout float3 pos,
    float3 prevSubPos,
    float clearance,
    GroomSimColliderCapsule col,
    float friction)
{
    float sdf;
    float3 n;
    if (!groomEvalColliderSdf(pos, col, sdf, n)) {
        return;
    }
    if (sdf < clearance) {
        float3 pushed = pos + n * (clearance - sdf);
        if (friction > 0.0) {
            float3 stepDisp = pushed - prevSubPos;
            float3 normalDisp = n * dot(stepDisp, n);
            float3 tangentDisp = stepDisp - normalDisp;
            pos = prevSubPos + normalDisp + tangentDisp * (1.0 - saturate(friction));
            // Re-project once after tangential friction damping so the particle stays strictly outside.
            float sdf2;
            float3 n2;
            if (groomEvalColliderSdf(pos, col, sdf2, n2) && sdf2 < clearance) {
                pos += n2 * (clearance - sdf2);
            }
        } else {
            pos = pushed;
        }
    }
}

void groomProjectStrandEndpoint(
    inout float3 pos,
    float3 rawRestPos,
    float radius,
    float uParam,
    float colMargin,
    uint colCount,
    GroomSimColliderCapsule colliders[kGroomMaxColliders])
{
    if (colCount == 0u || uParam <= 1e-4) {
        return;
    }
    float uFade = smoothstep(0.0, 0.16, uParam);
    float targetClear = radius + colMargin * uFade;
    float restMinSdf = groomMinColliderSdf(rawRestPos, colCount, colliders);
    float clearance = min(targetClear, restMinSdf - 0.0005);
    for (uint c = 0u; c < colCount; ++c) {
        float sdf;
        float3 n;
        if (groomEvalColliderSdf(pos, colliders[c], sdf, n) && sdf < clearance) {
            pos += n * (clearance - sdf);
        }
    }
}

// Zero-spill groupshared storage for 1-warp-per-guide XPBD solving (~4.0 KB per workgroup).
groupshared float3 gsPos[kGroomMaxGuidePoints];
groupshared float3 gsPrevSub[kGroomMaxGuidePoints];
groupshared float3 gsVel[kGroomMaxGuidePoints];
groupshared float3 gsRestPos[kGroomMaxGuidePoints];
groupshared float3 gsFrameStart[kGroomMaxGuidePoints];
groupshared float4 gsRestMeta[kGroomMaxGuidePoints]; // x: L1, y: L2, z: radius, w: u
groupshared float gsInvMass[kGroomMaxGuidePoints];
groupshared float gsRestClearance[kGroomMaxGuidePoints];

groupshared uint gsHasScalpFrame;
groupshared float3 gsScalpRestPos;
groupshared float3 gsScalpRestT;
groupshared float3 gsScalpRestB;
groupshared float3 gsScalpRestN;
groupshared float3 gsScalpCurPos;
groupshared float3 gsScalpCurT;
groupshared float3 gsScalpCurB;
groupshared float3 gsScalpCurN;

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

    if (lane == 0u) {
        gsHasScalpFrame = 0u;
        if (p.hasScalpDeform != 0u) {
            GroomSimScalpBinding sb = p.guideScalpBindings.load(guideIdx);
            GroomScalpFrame cf = groomEvalScalpFrame(sb, p.scalpIndices, p.scalpVertices, 0u);
            if (cf.valid) {
                float3 rN = groomSafeNormalize(sb.restNormal.xyz, float3(0.0, 1.0, 0.0));
                float3 rT = groomSafeNormalize(sb.restTangent.xyz, float3(1.0, 0.0, 0.0));
                float3 rB = groomSafeNormalize(cross(rN, rT), float3(0.0, 0.0, 1.0));
                gsScalpRestPos = sb.restPosition.xyz;
                gsScalpRestT = rT;
                gsScalpRestB = rB;
                gsScalpRestN = rN;
                gsScalpCurPos = cf.position;
                gsScalpCurT = cf.tangent;
                gsScalpCurB = cf.bitangent;
                gsScalpCurN = cf.normal;
                gsHasScalpFrame = 1u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    GroomScalpFrame curScalp;
    curScalp.position = gsScalpCurPos;
    curScalp.tangent = gsScalpCurT;
    curScalp.bitangent = gsScalpCurB;
    curScalp.normal = gsScalpCurN;
    curScalp.valid = (gsHasScalpFrame != 0u);

    float colMarginInit = max(p.simParams1.y, 0.0);
    uint colCountInit = min(p.colliderCount, kGroomMaxColliders);

    for (uint i = lane; i < ptCount; i += 32u) {
        GroomSimGuidePoint rp = p.guideRestPoints.load(baseOff + i);
        float3 rawRest = rp.restPosInvMass.xyz;
        float3 targetRest = rawRest;
        if (curScalp.valid) {
            targetRest = groomTransformPointByScalp(
                rawRest, gsScalpRestPos, gsScalpRestT, gsScalpRestB, gsScalpRestN, curScalp);
        }
        gsRestPos[i] = targetRest;
        gsInvMass[i] = rp.restPosInvMass.w;
        gsRestMeta[i] = rp.restMeta;

        // Precompute rest-pose clearance clamping on authored rest pose so roots/eyebrows/eyelashes never pop,
        // while free-hanging cheek/jaw/neck/shoulder strands strictly enforce full radius + margin clearance.
        float uFade = smoothstep(0.0, 0.16, rp.restMeta.w);
        float targetClear = rp.restMeta.z + colMarginInit * uFade;
        float restMinSdf = (colCountInit > 0u) ? groomMinColliderSdf(rawRest, colCountInit, p.colliders) : 1e6;
        gsRestClearance[i] = min(targetClear, restMinSdf - 0.0005);

        GroomSimGuideState st = p.guideState.load(baseOff + i);
        if (p.resetState != 0u || st.currPos.w < 0.5) {
            gsPos[i] = targetRest;
            gsVel[i] = float3(0.0, 0.0, 0.0);
            gsFrameStart[i] = targetRest;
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
            for (uint i = 1u + lane * 2u; i < ptCount; i += 64u) {
                projectDistanceEdge(i - 1u, i, gsRestMeta[i].x, stretchAlpha);
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint i = 2u + lane * 2u; i < ptCount; i += 64u) {
                projectDistanceEdge(i - 1u, i, gsRestMeta[i].x, stretchAlpha);
            }
            GroupMemoryBarrierWithGroupSync();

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
                    float clearDist = gsRestClearance[i];
                    float3 prevP = gsPrevSub[i];
                    for (uint c = 0u; c < colCount; ++c) {
                        groomResolveCollider(curP, prevP, clearDist, p.colliders[c], friction);
                    }
                    gsPos[i] = curP;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Final post-constraint collision projection prevents distance/bend iterations from pulling vertices into cheeks/neck.
        if (colCount > 0u) {
            for (uint i = 1u + lane; i < ptCount; i += 32u) {
                float3 curP = gsPos[i];
                float clearDist = gsRestClearance[i];
                float3 prevP = gsPrevSub[i];
                for (uint c = 0u; c < colCount; ++c) {
                    groomResolveCollider(curP, prevP, clearDist, p.colliders[c], friction);
                }
                gsPos[i] = curP;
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
    out float3 outRestCurr,
    out float3 outRestPrev,
    out float3 outCurrDisp,
    out float3 outPrevDisp)
{
    if (guideIdx >= p.guideCount) {
        outRestCurr = float3(0.0);
        outRestPrev = float3(0.0);
        outCurrDisp = float3(0.0);
        outPrevDisp = float3(0.0);
        return;
    }
    GroomSimGuideCurve curve = p.guideCurves.load(guideIdx);
    uint ptCount = curve.pointCount;
    if (ptCount < 2u) {
        outRestCurr = float3(0.0);
        outRestPrev = float3(0.0);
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

    float3 rawRest = lerp(r0, r1, alpha);
    outRestCurr = rawRest;
    outRestPrev = rawRest;
    if (p.hasScalpDeform != 0u) {
        GroomSimScalpBinding gsb = p.guideScalpBindings.load(guideIdx);
        GroomScalpFrame cfCurr = groomEvalScalpFrame(gsb, p.scalpIndices, p.scalpVertices, 0u);
        GroomScalpFrame cfPrev = groomEvalScalpFrame(gsb, p.scalpIndices, p.scalpVertices, p.scalpVertexCount);
        if (cfCurr.valid && cfPrev.valid) {
            float3 rN = groomSafeNormalize(gsb.restNormal.xyz, float3(0.0, 1.0, 0.0));
            float3 rT = groomSafeNormalize(gsb.restTangent.xyz, float3(1.0, 0.0, 0.0));
            float3 rB = groomSafeNormalize(cross(rN, rT), float3(0.0, 0.0, 1.0));
            outRestCurr = groomTransformPointByScalp(rawRest, gsb.restPosition.xyz, rT, rB, rN, cfCurr);
            outRestPrev = groomTransformPointByScalp(rawRest, gsb.restPosition.xyz, rT, rB, rN, cfPrev);
        }
    }

    float3 currP = lerp(s0.currPos.xyz, s1.currPos.xyz, alpha);
    float3 prevP = lerp(s0.prevPos.xyz, s1.prevPos.xyz, alpha);
    outCurrDisp = currP - outRestCurr;
    outPrevDisp = prevP - outRestPrev;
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

    GroomSimSegmentBinding bind = p.segmentBindings.load(segIdx);
    float3 baseCurrA = hot.a.xyz;
    float3 baseCurrB = hot.b.xyz;
    float3 basePrevA = cold.previousA.xyz;
    float3 basePrevB = cold.previousB.xyz;
    float3 baseNormal = cold.normal.xyz;

    // 1. Transform rest render strand by its bound .mgrm v2 scalp triangle frame (both curr & prev frames).
    if (p.hasScalpDeform != 0u && (bind.guideIndices.w & 0x80000000u) != 0u) {
        uint scalpIdx = (bind.guideIndices.w >> 1u) & 0x3FFFFFFFu;
        GroomSimScalpBinding ssb = p.strandScalpBindings.load(scalpIdx);
        GroomScalpFrame sfCurr = groomEvalScalpFrame(ssb, p.scalpIndices, p.scalpVertices, 0u);
        GroomScalpFrame sfPrev = groomEvalScalpFrame(ssb, p.scalpIndices, p.scalpVertices, p.scalpVertexCount);
        if (sfCurr.valid && sfPrev.valid) {
            float3 rN = groomSafeNormalize(ssb.restNormal.xyz, float3(0.0, 1.0, 0.0));
            float3 rT = groomSafeNormalize(ssb.restTangent.xyz, float3(1.0, 0.0, 0.0));
            float3 rB = groomSafeNormalize(cross(rN, rT), float3(0.0, 0.0, 1.0));
            baseCurrA = groomTransformPointByScalp(hot.a.xyz, ssb.restPosition.xyz, rT, rB, rN, sfCurr);
            baseCurrB = groomTransformPointByScalp(hot.b.xyz, ssb.restPosition.xyz, rT, rB, rN, sfCurr);
            basePrevA = groomTransformPointByScalp(hot.a.xyz, ssb.restPosition.xyz, rT, rB, rN, sfPrev);
            basePrevB = groomTransformPointByScalp(hot.b.xyz, ssb.restPosition.xyz, rT, rB, rN, sfPrev);
            baseNormal = groomTransformNormalByScalp(cold.normal.xyz, rT, rB, rN, sfCurr);
        }
    }

    // 2. Add 3-guide XPBD dynamic displacement relative to the deformed scalp frame.
    if (p.guideCount > 0u && (bind.guideIndices.w & 1u) != 0u) {
        float uA = hot.params.x;
        float uB = hot.params.y;
        float w0 = bind.guideWeightsClump.x;
        float w1 = bind.guideWeightsClump.y;
        float w2 = bind.guideWeightsClump.z;
        float clump = saturate(bind.guideWeightsClump.w * p.interpParams.x);

        float3 restG0AC, restG0AP, currDisp0A, prevDisp0A;
        float3 restG1AC, restG1AP, currDisp1A, prevDisp1A;
        float3 restG2AC, restG2AP, currDisp2A, prevDisp2A;
        sampleGuideAtU(p, bind.guideIndices.x, uA, restG0AC, restG0AP, currDisp0A, prevDisp0A);
        sampleGuideAtU(p, bind.guideIndices.y, uA, restG1AC, restG1AP, currDisp1A, prevDisp1A);
        sampleGuideAtU(p, bind.guideIndices.z, uA, restG2AC, restG2AP, currDisp2A, prevDisp2A);

        float3 restG0BC, restG0BP, currDisp0B, prevDisp0B;
        float3 restG1BC, restG1BP, currDisp1B, prevDisp1B;
        float3 restG2BC, restG2BP, currDisp2B, prevDisp2B;
        sampleGuideAtU(p, bind.guideIndices.x, uB, restG0BC, restG0BP, currDisp0B, prevDisp0B);
        sampleGuideAtU(p, bind.guideIndices.y, uB, restG1BC, restG1BP, currDisp1B, prevDisp1B);
        sampleGuideAtU(p, bind.guideIndices.z, uB, restG2BC, restG2BP, currDisp2B, prevDisp2B);

        float3 currDispA = currDisp0A * w0 + currDisp1A * w1 + currDisp2A * w2;
        float3 prevDispA = prevDisp0A * w0 + prevDisp1A * w1 + prevDisp2A * w2;
        float3 currDispB = currDisp0B * w0 + currDisp1B * w1 + currDisp2B * w2;
        float3 prevDispB = prevDisp0B * w0 + prevDisp1B * w1 + prevDisp2B * w2;

        float3 clumpedCurrA = lerp(baseCurrA, restG0AC, clump * uA);
        float3 clumpedCurrB = lerp(baseCurrB, restG0BC, clump * uB);
        float3 clumpedPrevA = lerp(basePrevA, restG0AP, clump * uA);
        float3 clumpedPrevB = lerp(basePrevB, restG0BP, clump * uB);
        float3 simA = clumpedCurrA + currDispA;
        float3 simB = clumpedCurrB + currDispB;
        float3 prevA = clumpedPrevA + prevDispA;
        float3 prevB = clumpedPrevB + prevDispB;

        // 3. Strand-level collider safety prevents linear 3-guide chord-cutting into convex cheeks/jaw/neck/shoulders.
        uint colCount = min(p.colliderCount, kGroomMaxColliders);
        if (colCount > 0u) {
            float colMargin = max(p.interpParams.z, 0.0);
            groomProjectStrandEndpoint(simA, hot.a.xyz, hot.a.w, uA, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(simB, hot.b.xyz, hot.b.w, uB, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(prevA, hot.a.xyz, hot.a.w, uA, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(prevB, hot.b.xyz, hot.b.w, uB, colMargin, colCount, p.colliders);
        }

        cold.normal.xyz = rotateNormalForTangentChange(baseNormal, baseCurrB - baseCurrA, simB - simA);
        hot.a.xyz = simA;
        hot.b.xyz = simB;
        cold.previousA.xyz = prevA;
        cold.previousB.xyz = prevB;
    } else if (p.hasScalpDeform != 0u) {
        uint colCount = min(p.colliderCount, kGroomMaxColliders);
        if (colCount > 0u) {
            float colMargin = max(p.interpParams.z, 0.0);
            groomProjectStrandEndpoint(baseCurrA, hot.a.xyz, hot.a.w, hot.params.x, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(baseCurrB, hot.b.xyz, hot.b.w, hot.params.y, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(basePrevA, hot.a.xyz, hot.a.w, hot.params.x, colMargin, colCount, p.colliders);
            groomProjectStrandEndpoint(basePrevB, hot.b.xyz, hot.b.w, hot.params.y, colMargin, colCount, p.colliders);
        }
        cold.normal.xyz = baseNormal;
        hot.a.xyz = baseCurrA;
        hot.b.xyz = baseCurrB;
        cold.previousA.xyz = basePrevA;
        cold.previousB.xyz = basePrevB;
    }

    p.outHot.store(segIdx, hot);
    p.outCold.store(segIdx, cold);
}
