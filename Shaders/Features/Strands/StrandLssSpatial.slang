#language slang 2026
module StrandLssSpatial;

import ShaderCore;
import Material;
import NeuralHairShading;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandLssShadowParameters.h"
import ParameterRoot;

float3 spSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-16f ? (v * rsqrt(l2)) : fallback;
}

float3 spStrandPosition(float3 basePos, float u, float phase, float amplitude)
{
    float sway = u * u * amplitude;
    return basePos + float3(sin(phase + basePos.y * 2.5f) * sway, 0.0f, cos(phase * 0.7f + basePos.x * 2.5f) * sway * 0.5f);
}

float spUnpackU(uint packed)
{
    return float(packed & 0xffffu) * (1.0f / 65535.0f);
}

float spResolveOpaqueViewZ(StrandLssShadowParams p, StrandFrame f, uint2 px)
{
    if ((p.flags.z & kStrandLssDynFlagHasOpaqueDepth) == 0u) {
        return f.camera.forwardFar.w;
    }
    float raw = resolveUniform(p.opaqueDepth).Load(int3(px, 0));
    if ((p.flags.z & kStrandLssDynFlagOpaqueDepthLinear) != 0u) {
        return (raw > 0.0f) ? raw : f.camera.forwardFar.w;
    }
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

float3 spReconstructWorldPos(StrandCamera cam, uint2 px, uint2 extent, float viewZ)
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

float3 spReconstructOpaqueNormal(StrandLssShadowParams p, StrandFrame f, uint2 px, float centerZ, float3 centerPos)
{
    uint2 extent = uint2(f.width, f.height);
    uint2 pxL = uint2(px.x > 0u ? (px.x - 1u) : px.x, px.y);
    uint2 pxR = uint2((px.x + 1u) < f.width ? (px.x + 1u) : px.x, px.y);
    uint2 pxU = uint2(px.x, px.y > 0u ? (px.y - 1u) : px.y);
    uint2 pxD = uint2(px.x, (px.y + 1u) < f.height ? (px.y + 1u) : px.y);

    float zL = spResolveOpaqueViewZ(p, f, pxL);
    float zR = spResolveOpaqueViewZ(p, f, pxR);
    float zU = spResolveOpaqueViewZ(p, f, pxU);
    float zD = spResolveOpaqueViewZ(p, f, pxD);

    float3 posX = (abs(zR - centerZ) <= abs(zL - centerZ))
        ? (spReconstructWorldPos(f.camera, pxR, extent, zR) - centerPos)
        : (centerPos - spReconstructWorldPos(f.camera, pxL, extent, zL));
    float3 posY = (abs(zD - centerZ) <= abs(zU - centerZ))
        ? (spReconstructWorldPos(f.camera, pxD, extent, zD) - centerPos)
        : (centerPos - spReconstructWorldPos(f.camera, pxU, extent, zU));

    float3 n = spSafeNormalize(cross(posY, posX), -f.camera.forwardFar.xyz);
    float3 wo = spSafeNormalize(f.camera.eyeNear.xyz - centerPos, -f.camera.forwardFar.xyz);
    if (dot(n, wo) < 0.0f) { n = -n; }
    return n;
}

float4 decodeSpatialByMat(float4 enc, bool isHair)
{
    return isHair ? Metallic.Hair.decodeHairLssTupleUnorm8(enc) : saturate(enc);
}

void filterSample3x3(
    StrandLssShadowParams p,
    StrandFrame f,
    int2 px,
    bool isHair,
    uint auxLayers,
    float3 worldPos,
    float3 curDir,
    float4 cKey,
    bool filterAux,
    bool hasRim,
    bool hasSeparateSun,
    float4 cAux0,
    float4 cAux1,
    out float4 outKey,
    out float4 outAux0,
    out float4 outAux1)
{
    int width = int(f.width);
    int height = int(f.height);
    int histLayer = isHair ? 0 : 1;
    uint expectedMatId = isHair ? 1u : 2u;
    float2 invDims = 1.0f / float2(max(float(width), 1.0f), max(float(height), 1.0f));

    float dGroom = max(f.optBoundsMinCharD.w, 0.1f);
    float viewZ = max(dot(worldPos - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.05f);
    float halfH = (f.camera.rightTan.w <= 0.0f) ? (-f.camera.rightTan.w) : (viewZ * f.camera.rightTan.w);
    float pixW = (2.0f * halfH) * invDims.y;

    Texture2DArray<uint2> metaTex = resolveUniform(p.lssHistMetaPrev);
    Texture2DArray<float4> histKeyTex = resolveUniform(p.lssHistKeyPrev);
    Texture2DArray<float4> histAuxTex = resolveUniform(p.lssHistAuxPrev);

    // Center history length for history-aware channel split (zero over-blur on converged static pixels)
    uint effHistLen = 1u;
    {
        uint2 cMeta = metaTex.Load(int4(px, histLayer, 0));
        float3 cWorldPos, cDir;
        uint cHistLen;
        if (Metallic.Hair.unpackHairLssHistMetaRG32Match(
                cMeta, expectedMatId, px, invDims,
                f.camera.eyeNear, f.camera.rightTan, f.camera.upAspect, f.camera.forwardFar,
                cWorldPos, cDir, cHistLen)) {
            float matchThresh = isHair ? max(0.014f * dGroom, 1.5f * pixW) : max(0.050f * dGroom, 3.0f * pixW);
            if (length(worldPos - cWorldPos) < matchThresh) {
                effHistLen = max(cHistLen, 1u);
            }
        }
    }

    float sigmaP = max(0.010f * dGroom, 1.5f * pixW);
    float invTwoSigP = 1.0f / max(2.0f * sigmaP * sigmaP, 1e-10f);
    float sigmaPlane = max(0.005f * dGroom, 0.75f * pixW);
    float sigmaDist = max(0.035f * dGroom, 3.0f * pixW);
    float invSigPl2 = 1.0f / max(sigmaPlane * sigmaPlane, 1e-10f);
    float invSigD2 = 1.0f / max(sigmaDist * sigmaDist, 1e-10f);

    float4 sumKey = 0.25f * cKey;
    float4 sumAux0 = 0.25f * cAux0;
    float4 sumAux1 = 0.25f * cAux1;
    float sumW = 0.25f;

    bool doAux0 = filterAux && hasRim && (auxLayers >= 1u);
    bool doAux1 = filterAux && hasSeparateSun && (auxLayers >= 2u);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            int2 q = px + int2(dx, dy);
            if (q.x < 0 || q.x >= width || q.y < 0 || q.y >= height) { continue; }

            uint2 qMeta = metaTex.Load(int4(q, histLayer, 0));
            float3 qWorldPos, qDir;
            uint qHistLen;
            if (!Metallic.Hair.unpackHairLssHistMetaRG32Match(
                    qMeta, expectedMatId, q, invDims,
                    f.camera.eyeNear, f.camera.rightTan, f.camera.upAspect, f.camera.forwardFar,
                    qWorldPos, qDir, qHistLen)) {
                continue;
            }

            float3 dp = qWorldPos - worldPos;
            float dist2 = dot(dp, dp);
            float wBase = ((dx == 0) || (dy == 0)) ? 0.125f : 0.0625f;
            float wPos;
            float wDir;
            if (isHair) {
                wPos = exp(-dist2 * invTwoSigP);
                float dt = abs(dot(curDir, qDir));
                wDir = dt * dt;
            } else {
                float dPlane = abs(dot(dp, curDir));
                wPos = exp(-0.5f * (dPlane * dPlane * invSigPl2 + dist2 * invSigD2));
                wDir = pow(saturate(dot(curDir, qDir)), 12.0f);
            }

            float wQ = wBase * wPos * wDir;
            if (wQ <= 1e-5f) { continue; }

            sumKey += wQ * decodeSpatialByMat(histKeyTex.Load(int4(q, histLayer, 0)), isHair);
            if (doAux0) { sumAux0 += wQ * Metallic.Hair.decodeHairLssTupleUnorm8(histAuxTex.Load(int4(q, 0, 0))); }
            if (doAux1) { sumAux1 += wQ * Metallic.Hair.decodeHairLssTupleUnorm8(histAuxTex.Load(int4(q, 1, 0))); }
            sumW += wQ;
        }
    }

    static const float kRadToDeg = 57.2957795f;
    float invW = 1.0f / max(sumW, 1e-5f);
    float4 filtKey = sumKey * invW;
    float conv = saturate((float(effHistLen) - 1.0f) / 11.0f);
    float sunSoftK = saturate((p.sunAngleParams.x * kRadToDeg) / 2.5f);

    if (isHair) {
        // §10.3.4 History-aware channel split:
        //   - visKeySs tightens as histLen -> 12 to preserve crisp specular & strand silhouettes
        //   - (tauHair, tauNear, headFrac) keep full gainTau = 1.0 to eliminate Poisson Jensen bias!
        float gainVisK = lerp(1.00f, lerp(0.20f, 0.55f, sunSoftK), conv);
        outKey = float4(lerp(cKey.x, filtKey.x, gainVisK), filtKey.yzw);

        if (doAux0) {
            float4 filtA0 = sumAux0 * invW;
            float sunSoftR = saturate((p.sunAngleParams.y * kRadToDeg) / 2.5f);
            float gainVisR = lerp(1.00f, lerp(0.20f, 0.55f, sunSoftR), conv);
            outAux0 = float4(lerp(cAux0.x, filtA0.x, gainVisR), filtA0.yzw);
        } else {
            outAux0 = cAux0;
        }
        if (doAux1) {
            float4 filtA1 = sumAux1 * invW;
            float sunSoftS = saturate((p.sunAngleParams.z * kRadToDeg) / 2.5f);
            float gainVisS = lerp(1.00f, lerp(0.20f, 0.55f, sunSoftS), conv);
            outAux1 = float4(lerp(cAux1.x, filtA1.x, gainVisS), filtA1.yzw);
        } else {
            outAux1 = cAux1;
        }
    } else {
        float gainNonHair = lerp(1.00f, lerp(0.05f, 0.45f, sunSoftK), conv);
        outKey = float4(lerp(cKey.xyz, filtKey.xyz, gainNonHair), 1.0f);
        outAux0 = cAux0;
        outAux1 = cAux1;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLssSpatialMain(uint3 tid : SV_DispatchThreadID)
{
    StrandLssShadowParams p = getParameters<StrandLssShadowParams>();
    StrandFrame f = p.frame.load(0);
    if (tid.x >= f.width || tid.y >= f.height) {
        return;
    }

    uint2 px = tid.xy;
    int2 ipx = int2(px);
    uint dynFlags = p.flags.z;
    uint auxLayers = (p.flags.w >> 8u) & 3u;
    bool hasRim = (p.rimDirIntensity.w > 0.5f);
    bool hasSeparateSun = (p.sunDirIntensity.w > 0.5f);

    uint4 counts = resolveUniform(p.counts)[px];
    bool hasHair = (counts.x > 0u);
    float opaqueViewZ = spResolveOpaqueViewZ(p, f, px);
    bool hasOpaque = ((dynFlags & kStrandLssDynFlagHasOpaqueDepth) != 0u) &&
        (opaqueViewZ < f.camera.forwardFar.w * 0.985f) &&
        (p.filterParams.w > 1e-4f);

    if (!hasHair && !hasOpaque) {
        return;
    }

    Texture2DArray<float4> keyIn = resolveUniform(p.lssKeyIn);
    Texture2DArray<float4> auxIn = resolveUniform(p.lssAuxIn);
    RWTexture2DArray<float4> outKey = resolveUniform(p.outLssKey);

    if (hasHair) {
        uint pixelTotal = f.width * f.height;
        uint pixelIdx = px.y * f.width + px.x;

        StrandVisibilityRecord r0 = p.records.load(pixelIdx);
        StrandSegmentHot s0 = p.segmentsHot.load(r0.segment);
        float u0 = spUnpackU(r0.uCoverage);
        float3 a0 = spStrandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude);
        float3 b0 = spStrandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude);
        float3 pos0 = lerp(a0, b0, u0);
        float3 tan0 = spSafeNormalize(b0 - a0, float3(0.0f, -1.0f, 0.0f));

        float4 cK0 = Metallic.Hair.decodeHairLssTupleUnorm8(keyIn.Load(int4(ipx, 0, 0)));
        float4 cA0 = (auxLayers >= 1u) ? Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(ipx, 0, 0))) : float4(1.0f, 0.0f, 0.0f, 0.0f);
        float4 cA1 = (auxLayers >= 2u) ? Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(ipx, 1, 0))) : float4(1.0f, 0.0f, 0.0f, 0.0f);

        float4 outK0, outA0, outA1;
        filterSample3x3(
            p, f, ipx, true, auxLayers, pos0, tan0, cK0,
            (auxLayers > 0u) && (hasRim || hasSeparateSun), hasRim, hasSeparateSun, cA0, cA1,
            outK0, outA0, outA1);
        float4 encK0 = Metallic.Hair.encodeHairLssTupleUnorm8(outK0);
        outKey[uint3(px, 0u)] = encK0;

        float4 encK1 = encK0;
        if (counts.x > 1u) {
            uint maxLayer = min(counts.x, 8u);
            for (uint l = 1u; l < maxLayer; ++l) {
                StrandVisibilityRecord rl = p.records.load(l * pixelTotal + pixelIdx);
                if (abs(rl.depth - r0.depth) > 0.006f) {
                    StrandSegmentHot sl = p.segmentsHot.load(rl.segment);
                    float ul = spUnpackU(rl.uCoverage);
                    float3 al = spStrandPosition(sl.a.xyz, sl.params.x, f.phase, f.amplitude);
                    float3 bl = spStrandPosition(sl.b.xyz, sl.params.y, f.phase, f.amplitude);
                    float3 posl = lerp(al, bl, ul);
                    float3 tanl = spSafeNormalize(bl - al, float3(0.0f, -1.0f, 0.0f));
                    float4 cK1 = Metallic.Hair.decodeHairLssTupleUnorm8(keyIn.Load(int4(ipx, 1, 0)));
                    float4 outK1, dA0, dA1;
                    filterSample3x3(
                        p, f, ipx, true, 0u, posl, tanl, cK1,
                        false, false, false, cA0, cA1,
                        outK1, dA0, dA1);
                    encK1 = Metallic.Hair.encodeHairLssTupleUnorm8(outK1);
                    break;
                }
            }
        }
        outKey[uint3(px, 1u)] = encK1;

        if (auxLayers >= 1u) {
            RWTexture2DArray<float4> outAux = resolveUniform(p.outLssAux);
            outAux[uint3(px, 0u)] = Metallic.Hair.encodeHairLssTupleUnorm8(outA0);
            if (auxLayers >= 2u) {
                outAux[uint3(px, 1u)] = Metallic.Hair.encodeHairLssTupleUnorm8(outA1);
            }
        }
    }

    if (hasOpaque) {
        float3 opaquePos = spReconstructWorldPos(f.camera, px, uint2(f.width, f.height), opaqueViewZ);
        float3 opaqueN = spReconstructOpaqueNormal(p, f, px, opaqueViewZ, opaquePos);
        float4 cOpq = saturate(keyIn.Load(int4(ipx, 2, 0)));
        float4 outOpq, dA0, dA1;
        filterSample3x3(
            p, f, ipx, false, 0u, opaquePos, opaqueN, cOpq,
            false, false, false, float4(1.0f), float4(1.0f),
            outOpq, dA0, dA1);
        outKey[uint3(px, 2u)] = saturate(outOpq);
    }
}
