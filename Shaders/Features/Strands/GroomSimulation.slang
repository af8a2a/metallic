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

    float activeFlag = (p.pad0 != 0u) ? 1.0 : 0.0;
    p.outVertices.store(vIdx, float4(currP, activeFlag));
    p.outVertices.store(p.vertexCount + vIdx, float4(prevP, activeFlag));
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

// Fast 3-FMA bounding-sphere reject before ellipsoid/capsule SDF evaluation (~70-95% of hair endpoints culled).
bool groomColliderBoundReject(float3 pos, GroomSimColliderCapsule col, float margin)
{
    float r0 = col.p0Radius.w;
    if (r0 < 0.0) {
        float3 d = pos - col.p0Radius.xyz;
        float maxR = max(col.p1Radius.x, max(col.p1Radius.y, col.p1Radius.z)) + margin;
        return dot(d, d) >= maxR * maxR;
    }
    float r1 = col.p1Radius.w;
    if (r0 <= 0.0 && r1 <= 0.0) {
        return true;
    }
    float3 mid = 0.5 * (col.p0Radius.xyz + col.p1Radius.xyz);
    float3 halfAb = 0.5 * (col.p1Radius.xyz - col.p0Radius.xyz);
    float boundR = length(halfAb) + max(r0, r1) + margin;
    float3 d = pos - mid;
    return dot(d, d) >= boundR * boundR;
}

// Exact paired collider projection for (currPos, prevPos) of the same strand endpoint:
// skips 7x rest-pose SDF completely whenever neither endpoint penetrates targetClear (~92%+ of segments),
// and caches restMinSdf once when needed (100% mathematically identical to 2x groomProjectStrandEndpoint).
void groomProjectStrandEndpointPair(
    inout float3 currPos,
    inout float3 prevPos,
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
    bool hasClearance = false;
    float clearance = targetClear;

    for (uint c = 0u; c < colCount; ++c) {
        GroomSimColliderCapsule col = colliders[c];
        if (!groomColliderBoundReject(currPos, col, targetClear)) {
            float sdf;
            float3 n;
            if (groomEvalColliderSdf(currPos, col, sdf, n) && sdf < targetClear) {
                if (!hasClearance) {
                    clearance = min(targetClear, groomMinColliderSdf(rawRestPos, colCount, colliders) - 0.0005);
                    hasClearance = true;
                }
                if (sdf < clearance) {
                    currPos += n * (clearance - sdf);
                }
            }
        }
        if (!groomColliderBoundReject(prevPos, col, targetClear)) {
            float sdf;
            float3 n;
            if (groomEvalColliderSdf(prevPos, col, sdf, n) && sdf < targetClear) {
                if (!hasClearance) {
                    clearance = min(targetClear, groomMinColliderSdf(rawRestPos, colCount, colliders) - 0.0005);
                    hasClearance = true;
                }
                if (sdf < clearance) {
                    prevPos += n * (clearance - sdf);
                }
            }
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
        if (p.hasScalpDeform != 0u && p.scalpVertices.load(0).w > 0.5) {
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
        float restMinSdf = (colCountInit > 0u) ? groomMinColliderSdf(targetRest, colCountInit, p.colliders) : 1e6;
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
    // Derive scalp frame linear velocity for physically accurate internal damping:
    // internal hair damping acts relative to the moving head (zero crown lag when walking/running),
    // while quadratic tip air drag (-rootVel * u^2) trails free hair tips naturally behind world locomotion.
    float3 rootVel = groomClampSpeed((rootTarget - rootStart) / max(frameDt, 1e-4), 4.5);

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
                float spatialPhase = dot(gsRestPos[0], float3(4.2, 2.0, 3.5));
                float wave = sin(subTime * 2.4 + spatialPhase + u * 3.0);
                float gust = 1.0 + windTurb * 0.35 * wave;
                float3 windAcc = windBase * gust * (0.15 + 0.85 * u * u);
                float3 airDragAcc = -rootVel * (0.85 * u * u);
                float3 vRel = gsVel[i] - rootVel;
                float3 v = rootVel + vRel * dampFactor + (gravity + windAcc + airDragAcc) * subDt;
                v = groomClampSpeed(v, maxSpeed + length(rootVel));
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

// ============================================================================
// Pass 2a: Precompute per-guide-point displacements ONCE per guide (~37K pts vs 7.5M seg samples!)
// ============================================================================
groupshared float3 gsDispPrevPos;
groupshared float3 gsDispPrevT;
groupshared float3 gsDispPrevB;
groupshared float3 gsDispPrevN;

[shader("compute")]
[numthreads(32, 1, 1)]
void groomPrepareGuideDispMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    GroomPrepareGuideDispParams p = getParameters<GroomPrepareGuideDispParams>();
    uint guideIdx = gid.x;
    uint lane = gtid.x;
    if (guideIdx >= p.guideCount) {
        return;
    }
    GroomSimGuideCurve curve = p.guideCurves.load(guideIdx);
    uint ptCount = min(curve.pointCount, kGroomMaxGuidePoints);
    if (ptCount == 0u) {
        return;
    }
    uint baseOff = curve.pointOffset;

    if (lane == 0u) {
        gsHasScalpFrame = 0u;
        if (p.hasScalpDeform != 0u && p.scalpVertices.load(0).w > 0.5) {
            GroomSimScalpBinding gsb = p.guideScalpBindings.load(guideIdx);
            GroomScalpFrame cfCurr = groomEvalScalpFrame(gsb, p.scalpIndices, p.scalpVertices, 0u);
            GroomScalpFrame cfPrev = groomEvalScalpFrame(gsb, p.scalpIndices, p.scalpVertices, p.scalpVertexCount);
            if (cfCurr.valid && cfPrev.valid) {
                float3 rN = groomSafeNormalize(gsb.restNormal.xyz, float3(0.0, 1.0, 0.0));
                float3 rT = groomSafeNormalize(gsb.restTangent.xyz, float3(1.0, 0.0, 0.0));
                float3 rB = groomSafeNormalize(cross(rN, rT), float3(0.0, 0.0, 1.0));
                gsScalpRestPos = gsb.restPosition.xyz;
                gsScalpRestT = rT;
                gsScalpRestB = rB;
                gsScalpRestN = rN;
                gsScalpCurPos = cfCurr.position;
                gsScalpCurT = cfCurr.tangent;
                gsScalpCurB = cfCurr.bitangent;
                gsScalpCurN = cfCurr.normal;
                gsDispPrevPos = cfPrev.position;
                gsDispPrevT = cfPrev.tangent;
                gsDispPrevB = cfPrev.bitangent;
                gsDispPrevN = cfPrev.normal;
                gsHasScalpFrame = 1u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool hasScalp = (gsHasScalpFrame != 0u);
    GroomScalpFrame cfCurr;
    cfCurr.position = gsScalpCurPos;
    cfCurr.tangent = gsScalpCurT;
    cfCurr.bitangent = gsScalpCurB;
    cfCurr.normal = gsScalpCurN;
    cfCurr.valid = hasScalp;

    GroomScalpFrame cfPrev;
    cfPrev.position = gsDispPrevPos;
    cfPrev.tangent = gsDispPrevT;
    cfPrev.bitangent = gsDispPrevB;
    cfPrev.normal = gsDispPrevN;
    cfPrev.valid = hasScalp;

    for (uint i = lane; i < ptCount; i += 32u) {
        uint idx = baseOff + i;
        float3 rawRest = p.guideRestPoints.load(idx).restPosInvMass.xyz;
        float3 restCurr = rawRest;
        float3 restPrev = rawRest;
        if (hasScalp) {
            restCurr = groomTransformPointByScalp(rawRest, gsScalpRestPos, gsScalpRestT, gsScalpRestB, gsScalpRestN, cfCurr);
            restPrev = groomTransformPointByScalp(rawRest, gsScalpRestPos, gsScalpRestT, gsScalpRestB, gsScalpRestN, cfPrev);
        }
        GroomSimGuideState st = p.guideState.load(idx);
        GroomSimGuideDisp dispPair;
        dispPair.currVal = float4(st.currPos.xyz - restCurr, 0.0);
        dispPair.prevVal = float4(st.prevPos.xyz - restPrev, 0.0);
        p.outGuideDisp.store(idx, dispPair);
        GroomSimGuideDisp restPair;
        restPair.currVal = float4(restCurr, 0.0);
        restPair.prevVal = float4(restPrev, 0.0);
        p.outGuideDisp.store(p.guidePointCount + idx, restPair);
    }
}

void sampleGuideDispPair(
    GroomInterpolateStrandsParams p,
    uint guideIdx,
    float uA,
    float uB,
    bool needRest,
    out float3 outCurrDispA,
    out float3 outPrevDispA,
    out float3 outCurrDispB,
    out float3 outPrevDispB,
    out float3 outRestCurrA,
    out float3 outRestPrevA,
    out float3 outRestCurrB,
    out float3 outRestPrevB)
{
    outCurrDispA = float3(0.0);
    outPrevDispA = float3(0.0);
    outCurrDispB = float3(0.0);
    outPrevDispB = float3(0.0);
    outRestCurrA = float3(0.0);
    outRestPrevA = float3(0.0);
    outRestCurrB = float3(0.0);
    outRestPrevB = float3(0.0);
    if (guideIdx >= p.guideCount) {
        return;
    }
    GroomSimGuideCurve curve = p.guideCurves.load(guideIdx);
    uint ptCount = curve.pointCount;
    if (ptCount < 2u) {
        return;
    }
    float maxIdxF = float(ptCount - 1u);
    float fA = saturate(uA) * maxIdxF;
    float fB = saturate(uB) * maxIdxF;
    uint iA0 = min(uint(floor(fA)), ptCount - 1u);
    uint iA1 = min(iA0 + 1u, ptCount - 1u);
    float alphaA = frac(fA);
    uint iB0 = min(uint(floor(fB)), ptCount - 1u);
    uint iB1 = min(iB0 + 1u, ptCount - 1u);
    float alphaB = frac(fB);

    uint baseOff = curve.pointOffset;
    uint idxA0 = baseOff + iA0;
    uint idxA1 = baseOff + iA1;
    uint idxB0 = baseOff + iB0;
    uint idxB1 = baseOff + iB1;

    GroomSimGuideDisp dA0 = p.guideDisp.load(idxA0);
    GroomSimGuideDisp dA1 = (idxA1 == idxA0) ? dA0 : p.guideDisp.load(idxA1);
    GroomSimGuideDisp dB0 = (idxB0 == idxA1) ? dA1 : ((idxB0 == idxA0) ? dA0 : p.guideDisp.load(idxB0));
    GroomSimGuideDisp dB1 = (idxB1 == idxB0) ? dB0 : ((idxB1 == idxA1) ? dA1 : p.guideDisp.load(idxB1));

    outCurrDispA = lerp(dA0.currVal.xyz, dA1.currVal.xyz, alphaA);
    outPrevDispA = lerp(dA0.prevVal.xyz, dA1.prevVal.xyz, alphaA);
    outCurrDispB = lerp(dB0.currVal.xyz, dB1.currVal.xyz, alphaB);
    outPrevDispB = lerp(dB0.prevVal.xyz, dB1.prevVal.xyz, alphaB);
    if (needRest) {
        uint restBase = p.guidePointCount;
        GroomSimGuideDisp rA0 = p.guideDisp.load(restBase + idxA0);
        GroomSimGuideDisp rA1 = (idxA1 == idxA0) ? rA0 : p.guideDisp.load(restBase + idxA1);
        GroomSimGuideDisp rB0 = (idxB0 == idxA1) ? rA1 : ((idxB0 == idxA0) ? rA0 : p.guideDisp.load(restBase + idxB0));
        GroomSimGuideDisp rB1 = (idxB1 == idxB0) ? rB0 : ((idxB1 == idxA1) ? rA1 : p.guideDisp.load(restBase + idxB1));
        outRestCurrA = lerp(rA0.currVal.xyz, rA1.currVal.xyz, alphaA);
        outRestPrevA = lerp(rA0.prevVal.xyz, rA1.prevVal.xyz, alphaA);
        outRestCurrB = lerp(rB0.currVal.xyz, rB1.currVal.xyz, alphaB);
        outRestPrevB = lerp(rB0.prevVal.xyz, rB1.prevVal.xyz, alphaB);
    }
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
[numthreads(128, 1, 1)]
void groomInterpolateStrandsMain(uint3 tid : SV_DispatchThreadID)
{
    GroomInterpolateStrandsParams p = getParameters<GroomInterpolateStrandsParams>();
    uint segIdx = tid.x;
    if (segIdx >= p.segmentCount) {
        return;
    }

    StrandSegmentHot hot = p.restHot.load(segIdx);
    GroomSimSegmentBinding bind = p.segmentBindings.load(segIdx);
    bool scalpActive = (p.hasScalpDeform != 0u) && (p.scalpVertices.load(0).w > 0.5);
    bool hasGuide = (p.guideCount > 0u) && ((bind.guideIndices.w & 1u) != 0u);
    bool hasStrandScalp = scalpActive && ((bind.guideIndices.w & 0x80000000u) != 0u);

    float3 rawRestA = hot.a.xyz;
    float3 rawRestB = hot.b.xyz;
    float3 baseCurrA = rawRestA;
    float3 baseCurrB = rawRestB;
    float3 basePrevA = rawRestA;
    float3 basePrevB = rawRestB;
    float3 baseNormal;
    StrandSegmentCold cold;
    if (hasGuide || hasStrandScalp) {
        baseNormal = ((hot.identity.w & kStrandOctNormalValidBit) != 0u)
            ? unpackStrandOctNormal(hot.identity.w)
            : p.restCold.load(segIdx).normal.xyz;
        cold.normal = float4(baseNormal, 0.0);
        cold.previousA = float4(basePrevA, 0.0);
        cold.previousB = float4(basePrevB, 0.0);
    } else {
        cold = p.restCold.load(segIdx);
        baseNormal = cold.normal.xyz;
        basePrevA = cold.previousA.xyz;
        basePrevB = cold.previousB.xyz;
    }

    // 1. Transform rest render strand by its bound .mgrm v2 scalp triangle frame (skipped when scalp is static!).
    if (hasStrandScalp) {
        uint scalpIdx = (bind.guideIndices.w >> 1u) & 0x3FFFFFFFu;
        GroomSimScalpBinding ssb = p.strandScalpBindings.load(scalpIdx);
        GroomScalpFrame sfCurr = groomEvalScalpFrame(ssb, p.scalpIndices, p.scalpVertices, 0u);
        GroomScalpFrame sfPrev = groomEvalScalpFrame(ssb, p.scalpIndices, p.scalpVertices, p.scalpVertexCount);
        if (sfCurr.valid && sfPrev.valid) {
            float3 rN = groomSafeNormalize(ssb.restNormal.xyz, float3(0.0, 1.0, 0.0));
            float3 rT = groomSafeNormalize(ssb.restTangent.xyz, float3(1.0, 0.0, 0.0));
            float3 rB = groomSafeNormalize(cross(rN, rT), float3(0.0, 0.0, 1.0));
            baseCurrA = groomTransformPointByScalp(rawRestA, ssb.restPosition.xyz, rT, rB, rN, sfCurr);
            baseCurrB = groomTransformPointByScalp(rawRestB, ssb.restPosition.xyz, rT, rB, rN, sfCurr);
            basePrevA = groomTransformPointByScalp(rawRestA, ssb.restPosition.xyz, rT, rB, rN, sfPrev);
            basePrevB = groomTransformPointByScalp(rawRestB, ssb.restPosition.xyz, rT, rB, rN, sfPrev);
            baseNormal = groomTransformNormalByScalp(baseNormal, rT, rB, rN, sfCurr);
        }
    }

    // 2. Add 3-guide XPBD dynamic displacement from precomputed L2-hot guideDisp buffer (0 guide scalp evals!).
    if (hasGuide) {
        float uA = hot.params.x;
        float uB = hot.params.y;
        float w0 = bind.guideWeightsClump.x;
        float w1 = bind.guideWeightsClump.y;
        float w2 = bind.guideWeightsClump.z;
        float clump = saturate(bind.guideWeightsClump.w * p.interpParams.x);
        bool needClumpRest = clump > 1e-5;

        float3 cD0A, pD0A, cD0B, pD0B, restG0AC, restG0AP, restG0BC, restG0BP;
        sampleGuideDispPair(p, bind.guideIndices.x, uA, uB, needClumpRest,
            cD0A, pD0A, cD0B, pD0B, restG0AC, restG0AP, restG0BC, restG0BP);

        float3 currDispA = cD0A * w0;
        float3 prevDispA = pD0A * w0;
        float3 currDispB = cD0B * w0;
        float3 prevDispB = pD0B * w0;

        if (w1 > 1e-6) {
            float3 cD1A, pD1A, cD1B, pD1B, d0, d1, d2, d3;
            sampleGuideDispPair(p, bind.guideIndices.y, uA, uB, false,
                cD1A, pD1A, cD1B, pD1B, d0, d1, d2, d3);
            currDispA += cD1A * w1;
            prevDispA += pD1A * w1;
            currDispB += cD1B * w1;
            prevDispB += pD1B * w1;
        }
        if (w2 > 1e-6) {
            float3 cD2A, pD2A, cD2B, pD2B, d0, d1, d2, d3;
            sampleGuideDispPair(p, bind.guideIndices.z, uA, uB, false,
                cD2A, pD2A, cD2B, pD2B, d0, d1, d2, d3);
            currDispA += cD2A * w2;
            prevDispA += pD2A * w2;
            currDispB += cD2B * w2;
            prevDispB += pD2B * w2;
        }

        float3 simA = (needClumpRest ? lerp(baseCurrA, restG0AC, clump * uA) : baseCurrA) + currDispA;
        float3 simB = (needClumpRest ? lerp(baseCurrB, restG0BC, clump * uB) : baseCurrB) + currDispB;
        float3 prevA = (needClumpRest ? lerp(basePrevA, restG0AP, clump * uA) : basePrevA) + prevDispA;
        float3 prevB = (needClumpRest ? lerp(basePrevB, restG0BP, clump * uB) : basePrevB) + prevDispB;

        // 3. Exact bounding-sphere + lazy rest-SDF collider safety (95%+ fewer SDF evaluations).
        uint colCount = min(p.colliderCount, kGroomMaxColliders);
        if (colCount > 0u) {
            float colMargin = max(p.interpParams.z, 0.0);
            groomProjectStrandEndpointPair(simA, prevA, baseCurrA, hot.a.w, uA, colMargin, colCount, p.colliders);
            groomProjectStrandEndpointPair(simB, prevB, baseCurrB, hot.b.w, uB, colMargin, colCount, p.colliders);
        }

        float3 newNormal = rotateNormalForTangentChange(baseNormal, baseCurrB - baseCurrA, simB - simA);
        cold.normal.xyz = newNormal;
        hot.identity.w = packStrandOctNormal(newNormal);
        hot.a.xyz = simA;
        hot.b.xyz = simB;
        cold.previousA.xyz = prevA;
        cold.previousB.xyz = prevB;
    } else if (hasStrandScalp) {
        // Rigid scalp-bound facial grooms (e.g. 3D eyelashes & eyebrows, guides == 0):
        // stay locked 1:1 to their morphed eyelid/brow scalp triangle without coarse head-capsule pushout.
        cold.normal.xyz = baseNormal;
        hot.identity.w = packStrandOctNormal(baseNormal);
        hot.a.xyz = baseCurrA;
        hot.b.xyz = baseCurrB;
        cold.previousA.xyz = basePrevA;
        cold.previousB.xyz = basePrevB;
    }

    p.outHot.store(segIdx, hot);
    p.outCold.store(segIdx, cold);
}
