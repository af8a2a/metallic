#language slang 2026
module StrandLssTemporal;

import ShaderCore;
import Material;
import NeuralHairShading;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandLssShadowParameters.h"
import ParameterRoot;

float3 tmpSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-16f ? (v * rsqrt(l2)) : fallback;
}

float3 tmpStrandPosition(float3 basePos, float u, float phase, float amplitude)
{
    float sway = u * u * amplitude;
    return basePos + float3(sin(phase + basePos.y * 2.5f) * sway, 0.0f, cos(phase * 0.7f + basePos.x * 2.5f) * sway * 0.5f);
}

float tmpUnpackU(uint packed)
{
    return float(packed & 0xffffu) * (1.0f / 65535.0f);
}

float tmpResolveOpaqueViewZ(StrandLssShadowParams p, StrandFrame f, uint2 px)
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

float3 tmpReconstructWorldPos(StrandCamera cam, uint2 px, uint2 extent, float viewZ)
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

float3 tmpReconstructOpaqueNormal(StrandLssShadowParams p, StrandFrame f, uint2 px, float centerZ, float3 centerPos)
{
    uint2 extent = uint2(f.width, f.height);
    uint2 pxL = uint2(px.x > 0u ? (px.x - 1u) : px.x, px.y);
    uint2 pxR = uint2((px.x + 1u) < f.width ? (px.x + 1u) : px.x, px.y);
    uint2 pxU = uint2(px.x, px.y > 0u ? (px.y - 1u) : px.y);
    uint2 pxD = uint2(px.x, (px.y + 1u) < f.height ? (px.y + 1u) : px.y);

    float zL = tmpResolveOpaqueViewZ(p, f, pxL);
    float zR = tmpResolveOpaqueViewZ(p, f, pxR);
    float zU = tmpResolveOpaqueViewZ(p, f, pxU);
    float zD = tmpResolveOpaqueViewZ(p, f, pxD);

    float3 posX = (abs(zR - centerZ) <= abs(zL - centerZ))
        ? (tmpReconstructWorldPos(f.camera, pxR, extent, zR) - centerPos)
        : (centerPos - tmpReconstructWorldPos(f.camera, pxL, extent, zL));
    float3 posY = (abs(zD - centerZ) <= abs(zU - centerZ))
        ? (tmpReconstructWorldPos(f.camera, pxD, extent, zD) - centerPos)
        : (centerPos - tmpReconstructWorldPos(f.camera, pxU, extent, zU));

    float3 n = tmpSafeNormalize(cross(posY, posX), -f.camera.forwardFar.xyz);
    float3 wo = tmpSafeNormalize(f.camera.eyeNear.xyz - centerPos, -f.camera.forwardFar.xyz);
    if (dot(n, wo) < 0.0f) { n = -n; }
    return n;
}

bool tmpProjectToPrevUv(float3 worldPos, StrandCamera prevCam, out float2 outPrevUv)
{
    float3 rel = worldPos - prevCam.eyeNear.xyz;
    float z = dot(rel, prevCam.forwardFar.xyz);
    if (z <= 1e-4f) {
        outPrevUv = float2(-1.0f, -1.0f);
        return false;
    }
    float halfH = (prevCam.rightTan.w <= 0.0f) ? (-prevCam.rightTan.w) : (z * prevCam.rightTan.w);
    float halfW = max(halfH * prevCam.upAspect.w, 1e-6f);
    float ndcX = dot(rel, prevCam.rightTan.xyz) / halfW;
    float ndcY = -dot(rel, prevCam.upAspect.xyz) / max(halfH, 1e-6f);
    outPrevUv = float2(ndcX * 0.5f + 0.5f, ndcY * 0.5f + 0.5f);
    return (outPrevUv.x >= 0.0f && outPrevUv.x <= 1.0f && outPrevUv.y >= 0.0f && outPrevUv.y <= 1.0f);
}

float4 decodeLssByMat(float4 enc, bool isHair)
{
    return isHair ? Metallic.Hair.decodeHairLssTupleUnorm8(enc) : saturate(enc);
}

float4 encodeLssByMat(float4 lin, bool isHair)
{
    return isHair ? Metallic.Hair.encodeHairLssTupleUnorm8(lin) : saturate(lin);
}

void computeDynamic3x3ClampBounds(
    StrandLssShadowParams p,
    int2 px,
    int width,
    int height,
    int rawLayer,
    bool isHair,
    uint auxLayers,
    float4 centerRawKey,
    bool includeAux,
    float4 centerRawAux0,
    float4 centerRawAux1,
    out float4 outKeyMin,
    out float4 outKeyMax,
    out float4 outAux0Min,
    out float4 outAux0Max,
    out float4 outAux1Min,
    out float4 outAux1Max)
{
    RWTexture2D<uint4> countsTex = resolveUniform(p.counts);
    Texture2DArray<float4> keyIn = resolveUniform(p.lssKeyIn);
    Texture2DArray<float4> auxIn = resolveUniform(p.lssAuxIn);

    float4 kM1 = centerRawKey;
    float4 kM2 = centerRawKey * centerRawKey;
    float4 a0M1 = centerRawAux0;
    float4 a0M2 = centerRawAux0 * centerRawAux0;
    float4 a1M1 = centerRawAux1;
    float4 a1M2 = centerRawAux1 * centerRawAux1;
    float cnt = 1.0f;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            int2 q = clamp(px + int2(dx, dy), int2(0, 0), int2(width - 1, height - 1));
            if (isHair && countsTex[uint2(q)].x == 0u) { continue; }

            float4 qk = decodeLssByMat(keyIn.Load(int4(q, rawLayer, 0)), isHair);
            kM1 += qk;
            kM2 += qk * qk;
            if (includeAux) {
                if (auxLayers >= 1u) {
                    float4 qa0 = Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(q, 0, 0)));
                    a0M1 += qa0; a0M2 += qa0 * qa0;
                }
                if (auxLayers >= 2u) {
                    float4 qa1 = Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(q, 1, 0)));
                    a1M1 += qa1; a1M2 += qa1 * qa1;
                }
            }
            cnt += 1.0f;
        }
    }

    float invCnt = 1.0f / max(cnt, 1.0f);
    kM1 *= invCnt; kM2 *= invCnt;
    float4 sigmaMin = isHair ? float4(0.08f, 0.45f, 0.25f, 0.08f) : float4(0.06f, 0.06f, 0.06f, 0.0f);
    float4 kSig = max(sqrt(max(kM2 - kM1 * kM1, float4(0.0f))), sigmaMin);
    static const float kGamma = 1.35f;
    float4 limMax = isHair
        ? float4(1.0f, Metallic.Hair.kHairLssTauHairMax, Metallic.Hair.kHairLssTauNearMax, 1.0f)
        : float4(1.0f, 1.0f, 1.0f, 1.0f);
    outKeyMin = max(kM1 - kGamma * kSig, float4(0.0f));
    outKeyMax = min(kM1 + kGamma * kSig, limMax);

    if (includeAux && auxLayers >= 1u) {
        a0M1 *= invCnt; a0M2 *= invCnt;
        float4 a0Sig = max(sqrt(max(a0M2 - a0M1 * a0M1, float4(0.0f))), sigmaMin);
        outAux0Min = max(a0M1 - kGamma * a0Sig, float4(0.0f));
        outAux0Max = min(a0M1 + kGamma * a0Sig, float4(1.0f, Metallic.Hair.kHairLssTauHairMax, Metallic.Hair.kHairLssTauNearMax, 1.0f));
    } else {
        outAux0Min = float4(0.0f); outAux0Max = float4(100.0f);
    }
    if (includeAux && auxLayers >= 2u) {
        a1M1 *= invCnt; a1M2 *= invCnt;
        float4 a1Sig = max(sqrt(max(a1M2 - a1M1 * a1M1, float4(0.0f))), sigmaMin);
        outAux1Min = max(a1M1 - kGamma * a1Sig, float4(0.0f));
        outAux1Max = min(a1M1 + kGamma * a1Sig, float4(1.0f, Metallic.Hair.kHairLssTauHairMax, Metallic.Hair.kHairLssTauNearMax, 1.0f));
    } else {
        outAux1Min = float4(0.0f); outAux1Max = float4(100.0f);
    }
}

void evaluateTapReproj(
    StrandLssShadowParams p,
    StrandFrame f,
    int2 tapPx,
    float2 invDims,
    float wBilin,
    int histLayer,
    uint expectedMatId,
    uint auxLayers,
    float3 worldPos,
    float3 curDir,
    float posThresh,
    float planeThresh,
    float hairTanThresh,
    bool gatherAux,
    inout float4 sumKey,
    inout float4 sumAux0,
    inout float4 sumAux1,
    inout float sumHistLen,
    inout float sumW)
{
    uint2 pMeta = resolveUniform(p.lssHistMetaPrev).Load(int4(tapPx, histLayer, 0));
    float3 pWorldPos;
    float3 pDir;
    uint pHistLen;
    if (!Metallic.Hair.unpackHairLssHistMetaRG32Match(
            pMeta, expectedMatId, tapPx, invDims,
            f.previousCamera.eyeNear,
            f.previousCamera.rightTan,
            f.previousCamera.upAspect,
            f.previousCamera.forwardFar,
            pWorldPos, pDir, pHistLen) || pHistLen == 0u) {
        return;
    }

    float3 dp = worldPos - pWorldPos;
    float dist = length(dp);
    if (dist >= posThresh) {
        return;
    }

    bool isHair = (expectedMatId == 1u);
    if (isHair) {
        if (abs(dot(curDir, pDir)) < hairTanThresh) {
            return;
        }
    } else {
        if (abs(dot(dp, curDir)) >= planeThresh) {
            return;
        }
        if (dot(curDir, pDir) < 0.90f) {
            return;
        }
    }

    float wTap = wBilin * smoothstep(posThresh, 0.25f * posThresh, dist);
    if (wTap <= 1e-6f) {
        return;
    }

    sumKey += wTap * decodeLssByMat(resolveUniform(p.lssHistKeyPrev).Load(int4(tapPx, histLayer, 0)), isHair);
    if (gatherAux) {
        Texture2DArray<float4> histAux = resolveUniform(p.lssHistAuxPrev);
        if (auxLayers >= 1u) { sumAux0 += wTap * Metallic.Hair.decodeHairLssTupleUnorm8(histAux.Load(int4(tapPx, 0, 0))); }
        if (auxLayers >= 2u) { sumAux1 += wTap * Metallic.Hair.decodeHairLssTupleUnorm8(histAux.Load(int4(tapPx, 1, 0))); }
    }
    sumHistLen += wTap * float(pHistLen);
    sumW += wTap;
}

void temporalAccumulateSample(
    StrandLssShadowParams p,
    StrandFrame f,
    int2 px,
    int rawLayer,
    bool isHair,
    uint auxLayers,
    float3 worldPos,
    float3 curDir,
    float rootToTip,
    float4 rawKey,
    bool gatherAux,
    float4 rawAux0,
    float4 rawAux1,
    bool cameraMoved,
    float camMotion,
    float windMotion,
    float maxHistBase,
    out float4 outKey,
    out float4 outAux0,
    out float4 outAux1,
    out uint outHistLen)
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

    float hairPosMul = cameraMoved ? 0.006f : 0.014f;
    float hairPixMul = cameraMoved ? 1.25f : 1.50f;
    float hairTanThresh = cameraMoved ? 0.92f : 0.85f;
    float posThresh = isHair ? max(hairPosMul * dGroom, hairPixMul * pixW) : max(0.035f * dGroom, 2.5f * pixW);
    float planeThresh = max(0.006f * dGroom, 0.85f * pixW);

    float4 sumKey = float4(0.0f);
    float4 sumAux0 = float4(0.0f);
    float4 sumAux1 = float4(0.0f);
    float sumHistLen = 0.0f;
    float sumW = 0.0f;

    bool isDynamic = cameraMoved || (windMotion > 1e-5f);
    if (!cameraMoved && (!isHair || windMotion <= 1e-5f)) {
        evaluateTapReproj(
            p, f, px, invDims, 1.0f, histLayer, expectedMatId, auxLayers, worldPos, curDir,
            posThresh, planeThresh, hairTanThresh, gatherAux,
            sumKey, sumAux0, sumAux1, sumHistLen, sumW);
        if (sumW < 1e-4f) {
            static const int2 kCross[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
            [unroll]
            for (int k = 0; k < 4; ++k) {
                int2 q = px + kCross[k];
                if (q.x < 0 || q.x >= width || q.y < 0 || q.y >= height) { continue; }
                evaluateTapReproj(
                    p, f, q, invDims, 0.25f, histLayer, expectedMatId, auxLayers, worldPos, curDir,
                    posThresh, planeThresh, hairTanThresh, gatherAux,
                    sumKey, sumAux0, sumAux1, sumHistLen, sumW);
            }
        }
    } else {
        float2 prevUv;
        if (tmpProjectToPrevUv(worldPos, f.previousCamera, prevUv)) {
            float2 prevF = prevUv * float2(float(width), float(height)) - 0.5f;
            int2 p0 = int2(floor(prevF));
            float2 fracUv = prevF - float2(p0);
            int2 coords[4] = { p0 + int2(0, 0), p0 + int2(1, 0), p0 + int2(0, 1), p0 + int2(1, 1) };
            float weights[4] = {
                (1.0f - fracUv.x) * (1.0f - fracUv.y),
                fracUv.x          * (1.0f - fracUv.y),
                (1.0f - fracUv.x) * fracUv.y,
                fracUv.x          * fracUv.y
            };
            [unroll]
            for (int t = 0; t < 4; ++t) {
                if (coords[t].x < 0 || coords[t].x >= width || coords[t].y < 0 || coords[t].y >= height) { continue; }
                evaluateTapReproj(
                    p, f, coords[t], invDims, weights[t], histLayer, expectedMatId, auxLayers, worldPos, curDir,
                    posThresh, planeThresh, hairTanThresh, gatherAux,
                    sumKey, sumAux0, sumAux1, sumHistLen, sumW);
            }
        }
    }

    if (sumW < 1e-4f) {
        outKey = rawKey;
        outAux0 = rawAux0;
        outAux1 = rawAux1;
        outHistLen = 1u;
        return;
    }

    float invW = 1.0f / sumW;
    float4 histKey = sumKey * invW;
    float4 histAux0 = (gatherAux && auxLayers >= 1u) ? (sumAux0 * invW) : rawAux0;
    float4 histAux1 = (gatherAux && auxLayers >= 2u) ? (sumAux1 * invW) : rawAux1;
    float prevLen = sumHistLen * invW;

    float maxLen = maxHistBase;
    float alphaMin = 1.0f / max(maxHistBase, 1.0f);

    if (isDynamic) {
        if (cameraMoved) {
            float cDyn = saturate(0.35f + 0.65f * camMotion);
            if (isHair) {
                alphaMin = max(alphaMin, lerp(0.25f, 0.50f, cDyn));
                maxLen = min(maxLen, lerp(4.0f, 2.5f, cDyn));
            } else {
                alphaMin = max(alphaMin, lerp(0.20f, 0.40f, cDyn));
                maxLen = min(maxLen, lerp(5.0f, 3.0f, cDyn));
            }
        }
        if (windMotion > 1e-5f) {
            if (isHair) {
                float flex = saturate((rootToTip - 0.08f) / 0.92f);
                flex = flex * flex;
                float wDyn = saturate(windMotion * 30.0f * flex);
                alphaMin = max(alphaMin, lerp(1.0f / max(maxHistBase, 1.0f), 0.35f, wDyn));
                maxLen = min(maxLen, lerp(maxHistBase, 3.5f, wDyn));
            } else {
                float wDyn = saturate(windMotion * 30.0f);
                alphaMin = max(alphaMin, lerp(1.0f / max(maxHistBase, 1.0f), 0.30f, wDyn));
                maxLen = min(maxLen, lerp(maxHistBase, 4.0f, wDyn));
            }
        }

        float4 kMin, kMax, a0Min, a0Max, a1Min, a1Max;
        computeDynamic3x3ClampBounds(
            p, px, width, height, rawLayer, isHair, auxLayers, rawKey, gatherAux, rawAux0, rawAux1,
            kMin, kMax, a0Min, a0Max, a1Min, a1Max);
        histKey = clamp(histKey, kMin, kMax);
        if (gatherAux) {
            if (auxLayers >= 1u) { histAux0 = clamp(histAux0, a0Min, a0Max); }
            if (auxLayers >= 2u) { histAux1 = clamp(histAux1, a1Min, a1Max); }
        }
    }

    float nextLen = min(prevLen + 1.0f, maxLen);
    float alpha = max(1.0f / max(nextLen, 1.0f), alphaMin);

    outKey = lerp(histKey, rawKey, alpha);
    outAux0 = (gatherAux && auxLayers >= 1u) ? lerp(histAux0, rawAux0, alpha) : rawAux0;
    outAux1 = (gatherAux && auxLayers >= 2u) ? lerp(histAux1, rawAux1, alpha) : rawAux1;
    outHistLen = uint(clamp(round(nextLen), 1.0f, 63.0f));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLssTemporalMain(uint3 tid : SV_DispatchThreadID)
{
    StrandLssShadowParams p = getParameters<StrandLssShadowParams>();
    StrandFrame f = p.frame.load(0);
    if (tid.x >= f.width || tid.y >= f.height) {
        return;
    }

    uint2 px = tid.xy;
    int2 ipx = int2(px);
    uint frameIdx = p.flags.x;
    uint filterMode = p.flags.y;
    uint dynFlags = p.flags.z;
    bool historyReset = ((dynFlags & kStrandLssDynFlagHistoryReset) != 0u) || (f.historyValid == 0u);
    bool cameraMoved = (dynFlags & kStrandLssDynFlagCameraMoved) != 0u;
    float camMotion = saturate(p.filterParams.x);
    float windMotion = p.sunAngleParams.w;
    float maxHistBase = float(max(p.flags.w & 0xFFu, 1u));
    uint auxLayers = (p.flags.w >> 8u) & 3u;
    bool doTemporal = (filterMode == kStrandLssFilterTemporal || filterMode == kStrandLssFilterSpatiotemporal) && !historyReset;

    uint2 invalidMeta = uint2(0u, 0u);
    uint4 counts = resolveUniform(p.counts)[px];
    bool hasHair = (counts.x > 0u);
    float opaqueViewZ = tmpResolveOpaqueViewZ(p, f, px);
    bool hasOpaque = ((dynFlags & kStrandLssDynFlagHasOpaqueDepth) != 0u) &&
        (opaqueViewZ < f.camera.forwardFar.w * 0.985f) &&
        (p.filterParams.w > 1e-4f);

    RWTexture2DArray<uint2> outHistMeta = resolveUniform(p.outLssHistMetaCurr);
    if (!hasHair && !hasOpaque) {
        outHistMeta[uint3(px, 0u)] = invalidMeta;
        outHistMeta[uint3(px, 1u)] = invalidMeta;
        return;
    }

    Texture2DArray<float4> keyIn = resolveUniform(p.lssKeyIn);
    Texture2DArray<float4> auxIn = resolveUniform(p.lssAuxIn);
    RWTexture2DArray<float4> outKey = resolveUniform(p.outLssKey);
    RWTexture2DArray<float4> outHistKey = resolveUniform(p.outLssHistKeyCurr);

    if (hasHair) {
        uint pixelTotal = f.width * f.height;
        uint pixelIdx = px.y * f.width + px.x;

        StrandVisibilityRecord r0 = p.records.load(pixelIdx);
        StrandSegmentHot s0 = p.segmentsHot.load(r0.segment);
        float u0 = tmpUnpackU(r0.uCoverage);
        float3 a0 = tmpStrandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude);
        float3 b0 = tmpStrandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude);
        float3 pos0 = lerp(a0, b0, u0);
        float3 tan0 = tmpSafeNormalize(b0 - a0, float3(0.0f, -1.0f, 0.0f));
        float rootToTip0 = lerp(s0.params.x, s0.params.y, u0);

        float4 rawK0 = Metallic.Hair.decodeHairLssTupleUnorm8(keyIn.Load(int4(ipx, 0, 0)));
        float4 rawA0 = (auxLayers >= 1u) ? Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(ipx, 0, 0))) : float4(1.0f, 0.0f, 0.0f, 0.0f);
        float4 rawA1 = (auxLayers >= 2u) ? Metallic.Hair.decodeHairLssTupleUnorm8(auxIn.Load(int4(ipx, 1, 0))) : float4(1.0f, 0.0f, 0.0f, 0.0f);

        float4 accK0 = rawK0;
        float4 accA0 = rawA0;
        float4 accA1 = rawA1;
        uint accLen0 = 1u;
        if (doTemporal) {
            temporalAccumulateSample(
                p, f, ipx, 0, true, auxLayers, pos0, tan0, rootToTip0,
                rawK0, auxLayers > 0u, rawA0, rawA1,
                cameraMoved, camMotion, windMotion, maxHistBase,
                accK0, accA0, accA1, accLen0);
        }

        float4 encK0 = Metallic.Hair.encodeHairLssTupleUnorm8(accK0);
        outKey[uint3(px, 0u)] = encK0;

        // Layer 1 (deeper strand if > 6mm behind front strand)
        float4 encK1 = encK0;
        if (counts.x > 1u) {
            uint maxLayer = min(counts.x, 8u);
            for (uint l = 1u; l < maxLayer; ++l) {
                StrandVisibilityRecord rl = p.records.load(l * pixelTotal + pixelIdx);
                if (abs(rl.depth - r0.depth) > 0.006f) {
                    float4 rawK1 = Metallic.Hair.decodeHairLssTupleUnorm8(keyIn.Load(int4(ipx, 1, 0)));
                    float4 accK1 = rawK1;
                    if (doTemporal) {
                        StrandSegmentHot sl = p.segmentsHot.load(rl.segment);
                        float ul = tmpUnpackU(rl.uCoverage);
                        float3 al = tmpStrandPosition(sl.a.xyz, sl.params.x, f.phase, f.amplitude);
                        float3 bl = tmpStrandPosition(sl.b.xyz, sl.params.y, f.phase, f.amplitude);
                        float3 posl = lerp(al, bl, ul);
                        float3 tanl = tmpSafeNormalize(bl - al, float3(0.0f, -1.0f, 0.0f));
                        float rootToTipl = lerp(sl.params.x, sl.params.y, ul);
                        float4 dA0, dA1;
                        uint dLen;
                        temporalAccumulateSample(
                            p, f, ipx, 1, true, auxLayers, posl, tanl, rootToTipl,
                            rawK1, false, rawA0, rawA1,
                            cameraMoved, camMotion, windMotion, maxHistBase,
                            accK1, dA0, dA1, dLen);
                    }
                    encK1 = Metallic.Hair.encodeHairLssTupleUnorm8(accK1);
                    break;
                }
            }
        }
        outKey[uint3(px, 1u)] = encK1;

        outHistKey[uint3(px, 0u)] = Metallic.Hair.ditherHairLssUnorm8(encK0, px, 0u, frameIdx);
        outHistMeta[uint3(px, 0u)] = Metallic.Hair.packHairLssHistMetaRG32(
            pos0, f.camera.eyeNear.xyz, f.camera.forwardFar.xyz, tan0, accLen0, 1u, true);

        if (auxLayers >= 1u) {
            RWTexture2DArray<float4> outAux = resolveUniform(p.outLssAux);
            RWTexture2DArray<float4> outHistAux = resolveUniform(p.outLssHistAuxCurr);
            float4 encA0 = Metallic.Hair.encodeHairLssTupleUnorm8(accA0);
            outAux[uint3(px, 0u)] = encA0;
            outHistAux[uint3(px, 0u)] = Metallic.Hair.ditherHairLssUnorm8(encA0, px, 2u, frameIdx);
            if (auxLayers >= 2u) {
                float4 encA1 = Metallic.Hair.encodeHairLssTupleUnorm8(accA1);
                outAux[uint3(px, 1u)] = encA1;
                outHistAux[uint3(px, 1u)] = Metallic.Hair.ditherHairLssUnorm8(encA1, px, 3u, frameIdx);
            }
        }
    } else {
        outHistMeta[uint3(px, 0u)] = invalidMeta;
    }

    if (hasOpaque) {
        float3 opaquePos = tmpReconstructWorldPos(f.camera, px, uint2(f.width, f.height), opaqueViewZ);
        float3 opaqueN = tmpReconstructOpaqueNormal(p, f, px, opaqueViewZ, opaquePos);
        float4 rawOpq = saturate(keyIn.Load(int4(ipx, 2, 0)));
        float4 accOpq = rawOpq;
        uint accOpqLen = 1u;
        if (doTemporal) {
            float4 dA0, dA1;
            temporalAccumulateSample(
                p, f, ipx, 2, false, 0u, opaquePos, opaqueN, 0.0f,
                rawOpq, false, float4(1.0f), float4(1.0f),
                cameraMoved, camMotion, windMotion, maxHistBase,
                accOpq, dA0, dA1, accOpqLen);
        }
        float4 encOpq = saturate(accOpq);
        outKey[uint3(px, 2u)] = encOpq;
        outHistKey[uint3(px, 1u)] = Metallic.Hair.ditherHairLssUnorm8(encOpq, px, 1u, frameIdx);
        outHistMeta[uint3(px, 1u)] = Metallic.Hair.packHairLssHistMetaRG32(
            opaquePos, f.camera.eyeNear.xyz, f.camera.forwardFar.xyz, opaqueN, accOpqLen, 2u, true);
    } else {
        outHistMeta[uint3(px, 1u)] = invalidMeta;
    }
}
