module CharacterSkinning;

import ShaderCore;
using Metallic;
#include "../../../Source/Runtime/Render/Core/CharacterSkinningParameters.h"
import ParameterRoot;

static const uint kCharStreamPageStateMask = 0x7u;
static const uint kCharStreamPageOffsetMask = 0xfffffff8u;
static const uint kCharStreamPageResident = 2u;
static const uint kCharStreamPageLockedFallback = 3u;
static const uint kCharStreamAttrNormal = 1u << 1u;
static const uint kCharStreamAttrTangent = 1u << 4u;

float3 charSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-12 ? (v * rsqrt(l2)) : fallback;
}

float2 charEncodeOctahedron(float3 v)
{
    float l1 = abs(v.x) + abs(v.y) + abs(v.z);
    if (l1 < 1e-8) { return float2(0.0); }
    float3 n = v / l1;
    float2 oct = n.xy;
    if (n.z < 0.0) {
        oct = (1.0 - abs(oct.yx)) * select(oct >= float2(0.0), float2(1.0), float2(-1.0));
    }
    return clamp(oct, float2(-1.0), float2(1.0));
}

// Bit-exact inverse of GeometryEncoding.slang::decodeSceneNormal (format 5)
uint charEncodeSceneNormal(float3 n)
{
    float2 oct = charEncodeOctahedron(n);
    int2 q = clamp(int2(round(oct * 32767.0)), int2(-32767), int2(32767));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16u);
}

// Bit-exact inverse of GeometryEncoding.slang::decodeSceneTangent (format 6)
uint charEncodeSceneTangent(float4 t)
{
    float2 oct = charEncodeOctahedron(t.xyz);
    int2 q = clamp(int2(round(oct * 16383.0)), int2(-16383), int2(16383));
    uint signBit = t.w < 0.0 ? 0x40000000u : 0u;
    return 0x80000000u | signBit | (uint(q.x) & 0x7fffu) | ((uint(q.y) & 0x7fffu) << 15u);
}

float3 charQuatRotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void charEvaluateSkin(
    BufferSpan<CharacterBoneSkinData> bones,
    uint boneCount,
    uint4 j,
    float4 w,
    uint useDqs,
    float3 restPos,
    float3 restNrm,
    float3 restTan,
    out float3 outPos,
    out float3 outNrm,
    out float3 outTan)
{
    uint4 jc = min(j, uint4(max(boneCount, 1u) - 1u));
    float wSum = w.x + w.y + w.z + w.w;
    if (wSum < 1e-6) {
        outPos = restPos;
        outNrm = restNrm;
        outTan = restTan;
        return;
    }
    w /= wSum;

    if (useDqs != 0u) {
        CharacterBoneSkinData b0 = bones.load(jc.x);
        float4 q0 = b0.dqReal;
        float4 dqR = q0 * w.x;
        float4 dqD = b0.dqDual * w.x;

        if (w.y > 0.0) {
            CharacterBoneSkinData b1 = bones.load(jc.y);
            float s1 = dot(q0, b1.dqReal) < 0.0 ? -w.y : w.y;
            dqR += b1.dqReal * s1;
            dqD += b1.dqDual * s1;
        }
        if (w.z > 0.0) {
            CharacterBoneSkinData b2 = bones.load(jc.z);
            float s2 = dot(q0, b2.dqReal) < 0.0 ? -w.z : w.z;
            dqR += b2.dqReal * s2;
            dqD += b2.dqDual * s2;
        }
        if (w.w > 0.0) {
            CharacterBoneSkinData b3 = bones.load(jc.w);
            float s3 = dot(q0, b3.dqReal) < 0.0 ? -w.w : w.w;
            dqR += b3.dqReal * s3;
            dqD += b3.dqDual * s3;
        }

        float invLen = rsqrt(max(dot(dqR, dqR), 1e-12));
        dqR *= invLen;
        dqD *= invLen;
        // Re-orthogonalize dual part: dqD -= dot(dqR, dqD) * dqR
        dqD -= dot(dqR, dqD) * dqR;

        // Translation t = 2 * (dqD * conj(dqR)).xyz
        float3 trans = 2.0 * (dqR.w * dqD.xyz - dqD.w * dqR.xyz + cross(dqR.xyz, dqD.xyz));
        outPos = charQuatRotate(dqR, restPos) + trans;
        outNrm = charSafeNormalize(charQuatRotate(dqR, restNrm), restNrm);
        outTan = charSafeNormalize(charQuatRotate(dqR, restTan), restTan);
    } else {
        CharacterBoneSkinData b0 = bones.load(jc.x);
        float4 r0 = b0.row0 * w.x;
        float4 r1 = b0.row1 * w.x;
        float4 r2 = b0.row2 * w.x;
        if (w.y > 0.0) {
            CharacterBoneSkinData b1 = bones.load(jc.y);
            r0 += b1.row0 * w.y; r1 += b1.row1 * w.y; r2 += b1.row2 * w.y;
        }
        if (w.z > 0.0) {
            CharacterBoneSkinData b2 = bones.load(jc.z);
            r0 += b2.row0 * w.z; r1 += b2.row1 * w.z; r2 += b2.row2 * w.z;
        }
        if (w.w > 0.0) {
            CharacterBoneSkinData b3 = bones.load(jc.w);
            r0 += b3.row0 * w.w; r1 += b3.row1 * w.w; r2 += b3.row2 * w.w;
        }
        float4 p4 = float4(restPos, 1.0);
        outPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
        outNrm = charSafeNormalize(float3(dot(r0.xyz, restNrm), dot(r1.xyz, restNrm), dot(r2.xyz, restNrm)), restNrm);
        outTan = charSafeNormalize(float3(dot(r0.xyz, restTan), dot(r1.xyz, restTan), dot(r2.xyz, restTan)), restTan);
    }
}

// ============================================================================
// Stage A+B1: Skin bound vertices directly into resident MeshletStream pages
//             and record previous-frame local positions for DLSS/Lumen motion.
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void characterSkinStreamPagesMain(uint3 tid : SV_DispatchThreadID)
{
    CharacterSkinStreamParams p = getParameters<CharacterSkinStreamParams>();
    uint idx = tid.x;
    if (idx >= p.vertexCount) { return; }

    CharacterSkinnedStreamVertex v = p.vertices.load(idx);
    uint pageIndex = v.meta0.z;
    uint pageVert = v.meta0.w;
    if (pageIndex >= p.pageCount) { return; }

    uint entry = p.streamPageTable.load(pageIndex).x;
    uint state = entry & kCharStreamPageStateMask;
    if (state != kCharStreamPageResident && state != kCharStreamPageLockedFallback) { return; }

    uint pageWord = (entry & kCharStreamPageOffsetMask) >> 2u;
    if (pageWord + 28u > p.pageWordCount) { return; }

    uint pageBytes = p.streamPages.load(pageWord + 12u);
    uint pageFlags = p.streamPages.load(pageWord + 14u);
    uint posOff = p.streamPages.load(pageWord + 10u);
    uint posFmt = p.streamPages.load(pageWord + 20u);
    uint posStrideWords = (posFmt == 4u) ? 3u : 4u;
    uint posWord = pageWord + (posOff >> 2u) + pageVert * posStrideWords;
    if (posWord + 3u > p.pageWordCount || posOff + (pageVert + 1u) * posStrideWords * 4u > pageBytes) { return; }

    uint4 joints = uint4(
        v.meta0.x & 0xffffu,
        (v.meta0.x >> 16u) & 0xffffu,
        v.meta0.y & 0xffffu,
        (v.meta0.y >> 16u) & 0xffffu);

    // Fused M2.2 GPU sparse morph target evaluation (0 overhead when morphActive == 0)
    float3 basePos = v.restPos.xyz;
    float3 baseNrm = v.restNormal.xyz;
    float3 baseTan = v.restTangent.xyz;
    if (p.morphActive != 0u) {
        uint mOff = v.meta1.y;
        uint mCnt = v.meta1.z;
        if (mCnt > 0u) {
            float3 dPos = float3(0.0);
            float3 dNrm = float3(0.0);
            for (uint mi = 0u; mi < mCnt; ++mi) {
                CharacterMorphEntry me = p.morphEntries.load(mOff + mi);
                uint sIdx = me.sliderAndNormal & 0xffu;
                if (sIdx < p.morphSliderCount) {
                    float sw = p.morphWeights.load(sIdx);
                    if (abs(sw) > 1e-5) {
                        dPos += float3(me.dx, me.dy, me.dz) * sw;
                        int dnx = int(me.sliderAndNormal << 16u) >> 24;
                        int dny = int(me.sliderAndNormal << 8u) >> 24;
                        int dnz = int(me.sliderAndNormal) >> 24;
                        dNrm += (float3(float(dnx), float(dny), float(dnz)) * (1.0 / 127.0)) * sw;
                    }
                }
            }
            basePos += dPos;
            baseNrm = charSafeNormalize(baseNrm + dNrm, baseNrm);
        }
    }

    float3 skinnedPos, skinnedNrm, skinnedTan;
    charEvaluateSkin(
        p.bones, p.boneCount, joints, v.weights, p.useDualQuaternion,
        basePos, baseNrm, baseTan,
        skinnedPos, skinnedNrm, skinnedTan);

    // Save previous-frame local position (on reset/first-resident frame, prev == curr for zero-spike start)
    uint prevSlot = v.meta1.x;
    float3 prevPos = skinnedPos;
    if (p.resetHistory == 0u && p.prevPositions.load(prevSlot).w > 0.5) {
        prevPos = asfloat(uint3(
            p.streamPages.load(posWord),
            p.streamPages.load(posWord + 1u),
            p.streamPages.load(posWord + 2u)));
    }
    p.prevPositions.store(prevSlot, float4(prevPos, 1.0));

    // Write new deformed position in-place
    p.streamPages.store(posWord + 0u, asuint(skinnedPos.x));
    p.streamPages.store(posWord + 1u, asuint(skinnedPos.y));
    p.streamPages.store(posWord + 2u, asuint(skinnedPos.z));

    // Write deformed normal (supports both OctahedralNormal format 5 and Float32x4 format 2)
    if ((pageFlags & kCharStreamAttrNormal) != 0u) {
        uint nrmOff = p.streamPages.load(pageWord + 16u);
        uint nrmFmt = p.streamPages.load(pageWord + 21u);
        if (nrmFmt == 5u) {
            uint nw = pageWord + (nrmOff >> 2u) + pageVert;
            if (nw < p.pageWordCount) {
                p.streamPages.store(nw, charEncodeSceneNormal(skinnedNrm));
            }
        } else if (nrmFmt == 2u) {
            uint nw = pageWord + (nrmOff >> 2u) + pageVert * 4u;
            if (nw + 3u < p.pageWordCount) {
                p.streamPages.store(nw + 0u, asuint(skinnedNrm.x));
                p.streamPages.store(nw + 1u, asuint(skinnedNrm.y));
                p.streamPages.store(nw + 2u, asuint(skinnedNrm.z));
            }
        }
    }

    // Write deformed tangent (supports both OctahedralTangent format 6 and Float32x4 format 2)
    if ((pageFlags & kCharStreamAttrTangent) != 0u) {
        uint tanOff = p.streamPages.load(pageWord + 24u);
        uint tanFmt = p.streamPages.load(pageWord + 25u);
        float3 orthoTan = charSafeNormalize(skinnedTan - skinnedNrm * dot(skinnedNrm, skinnedTan), skinnedTan);
        float4 t4 = float4(orthoTan, v.restTangent.w);
        if (tanFmt == 6u) {
            uint tw = pageWord + (tanOff >> 2u) + pageVert;
            if (tw < p.pageWordCount) {
                p.streamPages.store(tw, charEncodeSceneTangent(t4));
            }
        } else if (tanFmt == 2u) {
            uint tw = pageWord + (tanOff >> 2u) + pageVert * 4u;
            if (tw + 3u < p.pageWordCount) {
                p.streamPages.store(tw + 0u, asuint(t4.x));
                p.streamPages.store(tw + 1u, asuint(t4.y));
                p.streamPages.store(tw + 2u, asuint(t4.z));
                p.streamPages.store(tw + 3u, asuint(t4.w));
            }
        }
    }
}

// ============================================================================
// Stage B2: Tightly refit deformed cluster bounding spheres & relax backface cones
//           in resident streamPages so VBuffer culling never drops animated limbs.
// ============================================================================
groupshared float3 gsMinPos[64];
groupshared float3 gsMaxPos[64];
groupshared float gsMaxRadSq[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void characterRefitStreamClustersMain(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID)
{
    CharacterRefitClustersParams p = getParameters<CharacterRefitClustersParams>();
    uint cidx = gid.x;
    uint lane = ltid.x;
    if (cidx >= p.clusterCount) { return; }

    CharacterSkinnedCluster cl = p.clusters.load(cidx);
    bool active = false;
    uint pageWord = 0u;
    uint clusterWord = 0u;
    uint vOff = 0u;
    uint vCnt = 0u;
    uint posBase = 0u;
    uint posStride = 3u;

    if (cl.pageIndex < p.pageCount) {
        uint entry = p.streamPageTable.load(cl.pageIndex).x;
        uint state = entry & kCharStreamPageStateMask;
        if (state == kCharStreamPageResident || state == kCharStreamPageLockedFallback) {
            pageWord = (entry & kCharStreamPageOffsetMask) >> 2u;
            if (pageWord + 28u <= p.pageWordCount) {
                uint clCount = p.streamPages.load(pageWord + 2u);
                if (cl.clusterIndex < clCount) {
                    uint clOff = p.streamPages.load(pageWord + 9u);
                    uint posOff = p.streamPages.load(pageWord + 10u);
                    uint posFmt = p.streamPages.load(pageWord + 20u);
                    posStride = (posFmt == 4u) ? 3u : 4u;
                    clusterWord = pageWord + (clOff >> 2u) + cl.clusterIndex * 24u;
                    if (clusterWord + 24u <= p.pageWordCount) {
                        vOff = p.streamPages.load(clusterWord + 0u);
                        vCnt = p.streamPages.load(clusterWord + 1u);
                        posBase = pageWord + (posOff >> 2u) + vOff * posStride;
                        if (vCnt > 0u && posBase + vCnt * posStride <= p.pageWordCount) {
                            active = true;
                        }
                    }
                }
            }
        }
    }

    float3 bmin = float3(1e30, 1e30, 1e30);
    float3 bmax = float3(-1e30, -1e30, -1e30);
    if (active) {
        for (uint vi = lane; vi < vCnt; vi += 64u) {
            uint pw = posBase + vi * posStride;
            float3 pos = asfloat(uint3(
                p.streamPages.load(pw),
                p.streamPages.load(pw + 1u),
                p.streamPages.load(pw + 2u)));
            bmin = min(bmin, pos);
            bmax = max(bmax, pos);
        }
    }
    gsMinPos[lane] = bmin;
    gsMaxPos[lane] = bmax;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) {
            gsMinPos[lane] = min(gsMinPos[lane], gsMinPos[lane + s]);
            gsMaxPos[lane] = max(gsMaxPos[lane], gsMaxPos[lane + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float3 center = 0.5 * (gsMinPos[0] + gsMaxPos[0]);
    float maxR2 = 0.0;
    if (active) {
        for (uint vi = lane; vi < vCnt; vi += 64u) {
            uint pw = posBase + vi * posStride;
            float3 pos = asfloat(uint3(
                p.streamPages.load(pw),
                p.streamPages.load(pw + 1u),
                p.streamPages.load(pw + 2u)));
            float3 d = pos - center;
            maxR2 = max(maxR2, dot(d, d));
        }
    }
    gsMaxRadSq[lane] = maxR2;
    GroupMemoryBarrierWithGroupSync();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) {
            gsMaxRadSq[lane] = max(gsMaxRadSq[lane], gsMaxRadSq[lane + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active && lane == 0u) {
        float radius = sqrt(gsMaxRadSq[0]) + 1e-4;
        // MeshletStreamPayloadCluster::boundingSphere is at words [12..15]
        p.streamPages.store(clusterWord + 12u, asuint(center.x));
        p.streamPages.store(clusterWord + 13u, asuint(center.y));
        p.streamPages.store(clusterWord + 14u, asuint(center.z));
        p.streamPages.store(clusterWord + 15u, asuint(radius));
        // Disable stale rest-pose backface cone culling on dynamically skinned clusters
        p.streamPages.store(clusterWord + 19u, asuint(1.0f));
    }
}

// ============================================================================
// Stage C: Zero-readback GPU Head scalp publisher for GroomSimulationPass
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void characterPublishGroomScalpMain(uint3 tid : SV_DispatchThreadID)
{
    CharacterPublishScalpParams p = getParameters<CharacterPublishScalpParams>();
    uint idx = tid.x;
    if (idx >= p.vertexCount) { return; }

    CharacterSkinnedScalpVertex v = p.scalpVertices.load(idx);
    uint4 joints = uint4(
        v.jointsPad.x & 0xffffu,
        (v.jointsPad.x >> 16u) & 0xffffu,
        v.jointsPad.y & 0xffffu,
        (v.jointsPad.y >> 16u) & 0xffffu);

    // Fused M3.1 facial morph evaluation on Head scalp so 3D Groom eyelashes & eyebrows track eyelids & brows 1:1
    float3 basePos = v.restPos.xyz;
    if (p.morphActive != 0u) {
        uint mOff = v.morphMeta.x;
        uint mCnt = v.morphMeta.y;
        if (mCnt > 0u) {
            float3 dPos = float3(0.0);
            for (uint mi = 0u; mi < mCnt; ++mi) {
                CharacterMorphEntry me = p.morphEntries.load(mOff + mi);
                uint sIdx = me.sliderAndNormal & 0xffu;
                if (sIdx < p.morphSliderCount) {
                    float sw = p.morphWeights.load(sIdx);
                    if (abs(sw) > 1e-5) {
                        dPos += float3(me.dx, me.dy, me.dz) * sw;
                    }
                }
            }
            basePos += dPos;
        }
    }

    float3 localPos, dummyN, dummyT;
    charEvaluateSkin(
        p.bones, p.boneCount, joints, v.weights, p.useDualQuaternion,
        basePos, float3(0.0, 1.0, 0.0), float3(1.0, 0.0, 0.0),
        localPos, dummyN, dummyT);

    float4 lp4 = float4(localPos, 1.0);
    float3 worldPos = float3(
        dot(p.headWorldRow0, lp4),
        dot(p.headWorldRow1, lp4),
        dot(p.headWorldRow2, lp4));

    uint dstIdx = v.jointsPad.z;
    float4 prevWorld = (p.resetHistory != 0u) ? float4(worldPos, 1.0) : p.outScalpCurrPrev.load(dstIdx);
    p.outScalpCurrPrev.store(p.vertexCount + dstIdx, prevWorld);
    p.outScalpCurrPrev.store(dstIdx, float4(worldPos, 1.0));
}
