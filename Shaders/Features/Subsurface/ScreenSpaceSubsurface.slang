#language slang 2026
module ScreenSpaceSubsurface;
import ShaderCore;
import Material;
import LumenShortRangeAOPacking;
using Metallic;
using Metallic.Material;
using Metallic.Lumen;
#include "../../../Source/Runtime/Render/Core/ScreenSpaceSubsurfaceParameters.h"
import ParameterRoot;

static const float kSSSPi = 3.14159265358979323846;

groupshared StrandDomView gsSSSDomViews[kStrandMaxDomViews];
groupshared uint gsSSSTileHasSkin;

float sssOrderedUintToFloat(uint u)
{
    uint mask = ((u >> 31u) != 0u) ? 0x80000000u : 0xffffffffu;
    return asfloat(u ^ mask);
}

float3 sssSafeNormalize(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return len2 > 1e-12 ? (v * rsqrt(len2)) : fallback;
}

float3 sssCameraRayDirection(StrandCamera c, float2 pixelSample, uint2 extent)
{
    float2 ndc = (pixelSample / max(float2(extent), float2(1.0))) * 2.0 - 1.0;
    if (c.rightTan.w <= 0.0) {
        return sssSafeNormalize(c.forwardFar.xyz, float3(0, 0, -1));
    }
    float3 dir = c.forwardFar.xyz +
        c.rightTan.xyz * (ndc.x * c.upAspect.w * c.rightTan.w) -
        c.upAspect.xyz * (ndc.y * c.rightTan.w);
    return sssSafeNormalize(dir, c.forwardFar.xyz);
}

float3 sssReconstructWorldPosition(StrandCamera c, float2 pixelSample, uint2 extent, float viewZ)
{
    float2 ndc = (pixelSample / max(float2(extent), float2(1.0))) * 2.0 - 1.0;
    if (c.rightTan.w <= 0.0) {
        float halfH = -c.rightTan.w;
        return c.eyeNear.xyz +
            c.rightTan.xyz * (ndc.x * c.upAspect.w * halfH) -
            c.upAspect.xyz * (ndc.y * halfH) +
            c.forwardFar.xyz * viewZ;
    }
    float3 rayDir = sssCameraRayDirection(c, pixelSample, extent);
    float cosForward = max(dot(rayDir, c.forwardFar.xyz), 1e-6);
    return c.eyeNear.xyz + rayDir * (viewZ / cosForward);
}

float sssConvertDeviceZToLinear(StrandCamera c, float deviceZ)
{
    float nearP = c.eyeNear.w;
    float farP = c.forwardFar.w;
    if (c.rightTan.w <= 0.0) {
        return lerp(farP, nearP, deviceZ);
    }
    return (nearP * farP) / max(nearP + deviceZ * (farP - nearP), 1e-6);
}

// Project a world-space point into jittered pixel coordinates and camera-forward linear depth.
float3 sssProjectWorldToPixel(StrandCamera c, float2 jitter, uint2 extent, float3 pWS)
{
    float3 rel = pWS - c.eyeNear.xyz;
    float rayZ = dot(rel, c.forwardFar.xyz);
    float2 ndc;
    if (c.rightTan.w <= 0.0) {
        float halfH = max(-c.rightTan.w, 1e-6);
        ndc.x = dot(rel, c.rightTan.xyz) / (max(c.upAspect.w, 1e-6) * halfH);
        ndc.y = -dot(rel, c.upAspect.xyz) / halfH;
    } else {
        float invScaleY = 1.0 / max(rayZ * c.rightTan.w, 1e-6);
        ndc.x = dot(rel, c.rightTan.xyz) * invScaleY / max(c.upAspect.w, 1e-6);
        ndc.y = -dot(rel, c.upAspect.xyz) * invScaleY;
    }
    float2 samplePx = (ndc * 0.5 + 0.5) * float2(extent) - jitter;
    return float3(samplePx, rayZ);
}

float3 sssProjectToDomView(float3 pWS, StrandDomView v)
{
    float3 rel = pWS - v.originSlab.xyz;
    float x = dot(rel, v.rightHalfX.xyz) / max(v.rightHalfX.w, 1e-6);
    float y = dot(rel, v.upHalfY.xyz) / max(v.upHalfY.w, 1e-6);
    float z = dot(rel, v.fwdHalfZ.xyz);
    return float3(x * 0.5 + 0.5, y * 0.5 + 0.5, z);
}

float sssSampleDomOpticalDepthCell(
    ScreenSpaceSubsurfaceParams p, uint domRes, float dzSlab, uint sliceOff, int2 cell, float z)
{
    int res = int(domRes);
    if (cell.x < 0 || cell.y < 0 || cell.x >= res || cell.y >= res) { return 0.0; }
    uint idx = sliceOff + uint(cell.y * res + cell.x);
    uint frontBits = p.domDepth.load(idx);
    if (frontBits == 0xffffffffu) { return 0.0; }
    float zFront = sssOrderedUintToFloat(frontBits);
    float dz = z - zFront;
    float selfFade = smoothstep(dzSlab * 0.04, dzSlab * 0.16, dz);
    if (selfFade <= 0.0) { return 0.0; }

    float4 layers = float4(p.domOpacity.load(idx)) * (1.0 / 1024.0);
    float tau;
    if (dz < dzSlab) {
        tau = layers.x * saturate(dz / dzSlab);
    } else if (dz < 2.0 * dzSlab) {
        tau = layers.x + layers.y * saturate((dz - dzSlab) / dzSlab);
    } else if (dz < 4.0 * dzSlab) {
        tau = layers.x + layers.y + layers.z * saturate((dz - 2.0 * dzSlab) / (2.0 * dzSlab));
    } else {
        tau = layers.x + layers.y + layers.z + layers.w * saturate((dz - 4.0 * dzSlab) / (4.0 * dzSlab));
    }
    return tau * selfFade;
}

float sssSampleDomVisibilityCell(
    ScreenSpaceSubsurfaceParams p, uint domRes, float dzSlab, uint sliceOff, int2 cell, float z, float opticalScale)
{
    float tau = sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, cell, z);
    return (tau > 0.0) ? exp(-tau * opticalScale) : 1.0;
}

// Smooth visibility-domain PCF query of a 4-layer Hair DOM view:
// - Primary light (soft4x4): C2-continuous 4x4 uniform cubic B-spline PCF (eliminates nearest-neighbor
//   blockiness, ±2 checkerboard echoes, and tau-domain penumbra bulging on close-up cheeks & eyeballs).
// - Secondary lights / backlit: C0-continuous 2x2 bilinear visibility PCF.
float sssSampleDomVisibilitySoft(
    ScreenSpaceSubsurfaceParams p, uint domRes, StrandDomView dv, uint viewIdx,
    float3 positionWS, float opticalScale, bool soft4x4)
{
    float3 domCoord = sssProjectToDomView(positionWS, dv);
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    float dzSlab = max(dv.originSlab.w, 1e-4);
    uint sliceOff = viewIdx * (domRes * domRes);
    float2 gf = domCoord.xy * float(domRes) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 f = frac(gf);
    if (soft4x4) {
        float2 omf = 1.0 - f;
        float2 f2 = f * f;
        float2 f3 = f2 * f;
        float4 wx = float4(
            omf.x * omf.x * omf.x,
            3.0 * f3.x - 6.0 * f2.x + 4.0,
            -3.0 * f3.x + 3.0 * f2.x + 3.0 * f.x + 1.0,
            f3.x) * (1.0 / 6.0);
        float4 wy = float4(
            omf.y * omf.y * omf.y,
            3.0 * f3.y - 6.0 * f2.y + 4.0,
            -3.0 * f3.y + 3.0 * f2.y + 3.0 * f.y + 1.0,
            f3.y) * (1.0 / 6.0);
        float vis = 0.0;
        [unroll] for (int dy = -1; dy <= 2; ++dy) {
            float rowVis = 0.0;
            [unroll] for (int dx = -1; dx <= 2; ++dx) {
                rowVis += wx[dx + 1] * sssSampleDomVisibilityCell(
                    p, domRes, dzSlab, sliceOff, c0 + int2(dx, dy), domCoord.z, opticalScale);
            }
            vis += wy[dy + 1] * rowVis;
        }
        return saturate(vis);
    }
    float v00 = sssSampleDomVisibilityCell(p, domRes, dzSlab, sliceOff, c0 + int2(0, 0), domCoord.z, opticalScale);
    float v10 = sssSampleDomVisibilityCell(p, domRes, dzSlab, sliceOff, c0 + int2(1, 0), domCoord.z, opticalScale);
    float v01 = sssSampleDomVisibilityCell(p, domRes, dzSlab, sliceOff, c0 + int2(0, 1), domCoord.z, opticalScale);
    float v11 = sssSampleDomVisibilityCell(p, domRes, dzSlab, sliceOff, c0 + int2(1, 1), domCoord.z, opticalScale);
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

// Hardware GatherRed bilinear PCF sample of the 2x2 opaqueDomDepth atlas for soft head self-shadowing.
float sssSampleOpaqueDomShadowBilinear(
    ScreenSpaceSubsurfaceParams p, uint domRes, uint viewIdx, float halfZ, float3 domCoord, float bias, float penumbra)
{
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    int res = int(domRes);
    float2 gf = domCoord.xy * float(res) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    int2 tileOrigin = int2(int((viewIdx & 1u) * domRes), int((viewIdx >> 1u) * domRes));
    float zSpan = max(halfZ * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueDomDepth);
    if (c0.x >= 0 && c0.y >= 0 && c0.x + 1 < res && c0.y + 1 < res) {
        float2 gatherUv = (float2(tileOrigin + c0) + 1.0) * (1.0 / float(domRes * 2u));
        float4 rawD = opaqueTex.GatherRed(resolveUniform(p.opaqueDomSampler), gatherUv);
        float4 zOpaque = (rawD * 2.0 - 1.0) * zSpan;
        float4 dz = float4(domCoord.z) - zOpaque;
        float4 vis4 = select(rawD < 0.999999, 1.0 - smoothstep(bias, bias + penumbra, dz), float4(1.0));
        return lerp(lerp(vis4.w, vis4.z, w.x), lerp(vis4.x, vis4.y, w.x), w.y);
    }
    return 1.0;
}

// Soft studio-softbox head self-shadowing (nose on cheek, chin on neck, brow on eye socket)
// reusing the existing 512x512 per-view opaqueDomDepth hardware atlas with normal-offset bias.
float sssSampleHeadSelfShadow(
    ScreenSpaceSubsurfaceParams p, uint domRes, StrandDomView dv, uint viewIdx,
    float3 posWS, float3 normalWS, float NoL, bool softMultiTap)
{
    float texelWorld = max(dv.rightHalfX.w, dv.upHalfY.w) * (2.0 / max(float(domRes), 1.0));
    float slope = 1.0 - saturate(NoL);
    float3 shadowPos = posWS + normalWS * (texelWorld * (1.45 + 1.85 * slope));
    float3 domCoord = sssProjectToDomView(shadowPos, dv);
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }

    float bias = max(texelWorld * 1.15, 0.005);
    float penumbra = max(texelWorld * 5.0, 0.026);
    if (!softMultiTap) {
        return sssSampleOpaqueDomShadowBilinear(p, domRes, viewIdx, dv.fwdHalfZ.w, domCoord, bias, penumbra);
    }
    // 4 diagonal GatherRed taps (~4x4 softbox PCF kernel in 4 TMU ops) for creamy penumbra edges.
    float dUv = 1.15 / max(float(domRes), 1.0);
    float v0 = sssSampleOpaqueDomShadowBilinear(p, domRes, viewIdx, dv.fwdHalfZ.w, domCoord + float3(-dUv, -dUv, 0.0), bias, penumbra);
    float v1 = sssSampleOpaqueDomShadowBilinear(p, domRes, viewIdx, dv.fwdHalfZ.w, domCoord + float3( dUv, -dUv, 0.0), bias, penumbra);
    float v2 = sssSampleOpaqueDomShadowBilinear(p, domRes, viewIdx, dv.fwdHalfZ.w, domCoord + float3(-dUv,  dUv, 0.0), bias, penumbra);
    float v3 = sssSampleOpaqueDomShadowBilinear(p, domRes, viewIdx, dv.fwdHalfZ.w, domCoord + float3( dUv,  dUv, 0.0), bias, penumbra);
    return 0.25 * (v0 + v1 + v2 + v3);
}

// Millimeter-scale screen-space contact shadow raymarch along the primary light direction
// to resolve upper eyelid on eyeball, nostril rims, lip crease, and ear folds below DOM texel size.
float sssComputeScreenSpaceContactShadow(
    ScreenSpaceSubsurfaceParams p, StrandCamera cam, float2 jitter, uint2 extent,
    float3 posWS, float3 normalWS, float3 lDir, float maxDist, float strength)
{
    if (strength <= 1e-4 || maxDist <= 1e-4) { return 1.0; }
    float NoL = dot(normalWS, lDir);
    if (NoL <= 0.03) { return 1.0; }

    Texture2D<float> depthTex = resolveUniform(p.sceneDepth);
    float3 rayOrigin = posWS + normalWS * 0.0022;
    float nearP = cam.eyeNear.w;
    float contactOcc = 0.0;

    [unroll] for (uint s = 0u; s < 6u; ++s) {
        float tFrac = (float(s) + 0.65) * (1.0 / 6.0);
        float stepDist = maxDist * (tFrac * tFrac * 0.65 + tFrac * 0.35);
        float3 sampleWS = rayOrigin + lDir * stepDist;
        float3 proj = sssProjectWorldToPixel(cam, jitter, extent, sampleWS);
        if (proj.z <= nearP) { break; }
        int2 spx = int2(floor(proj.xy));
        if (spx.x < 0 || spx.y < 0 || spx.x >= int(extent.x) || spx.y >= int(extent.y)) { break; }

        float deviceZ = depthTex.Load(int3(spx, 0));
        if (deviceZ > 0.0) {
            float sceneZ = sssConvertDeviceZToLinear(cam, deviceZ);
            float dz = proj.z - sceneZ;
            float minThick = 0.0016 + stepDist * 0.035;
            float maxThick = 0.022;
            if (dz > minThick && dz < maxThick) {
                float hitW = smoothstep(minThick, minThick + 0.0026, dz) * smoothstep(maxThick, maxThick * 0.45, dz);
                float distFade = 1.0 - smoothstep(0.65, 1.0, tFrac);
                contactOcc = max(contactOcc, hitW * distFade);
            }
        }
    }
    return 1.0 - contactOcc * strength * smoothstep(0.03, 0.16, NoL);
}

// Sample world-space tissue thickness from the existing 2x2 hardware D32Sfloat opaqueDomDepth atlas
// (reused directly from StrandVisibilityPass with zero extra shadow passes).
float sssSampleOpaqueThickness(
    ScreenSpaceSubsurfaceParams p, uint domRes, uint viewIdx, float halfZ, float3 domCoord)
{
    if ((p.flags & kSSSFlagHasOpaqueDom) == 0u) { return -1.0; }
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return -1.0; }
    int res = int(domRes);
    int2 tileOrigin = int2(int((viewIdx & 1u) * domRes), int((viewIdx >> 1u) * domRes));
    float zSpan = max(halfZ * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueDomDepth);

    float2 gf = domCoord.xy * float(res) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    float zSum = 0.0;
    float wSum = 0.0;
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        int2 cell = c0 + int2(int(i & 1u), int(i >> 1u));
        float bw = ((i & 1u) != 0u ? w.x : (1.0 - w.x)) * ((i >> 1u) != 0u ? w.y : (1.0 - w.y));
        if (cell.x >= 0 && cell.y >= 0 && cell.x < res && cell.y < res) {
            float rawDepth = opaqueTex.Load(int3(tileOrigin + cell, 0)).x;
            if (rawDepth < 0.999999) {
                float zOpaque = (rawDepth * 2.0 - 1.0) * zSpan;
                zSum += zOpaque * bw;
                wSum += bw;
            }
        }
    }
    if (wSum <= 1e-4) { return -1.0; }
    float zFront = zSum / wSum;
    return max(domCoord.z - zFront, 0.0);
}

// Lagarde (2014) analytical specular occlusion from horizon AO & view angle.
float sssComputeSpecularOcclusion(float NoV, float ao, float roughness)
{
    return saturate(pow(max(NoV + ao, 1e-4), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// Split-Albedo (Pre/Post sqrt(albedo)) factor: demodulated before Burley blur and re-multiplied on composite
// so lip boundaries, brows, freckles, and fine pigment stay crisp while illumination diffuses softly.
float3 sssSplitAlbedoFactor(ScreenSpaceSubsurfaceParams p, uint2 px)
{
    float splitStrength = saturate(p.detailParams.x);
    if ((p.flags & kSSSFlagHasDiffuseAlbedo) == 0u || splitStrength <= 1e-4) {
        return float3(1.0);
    }
    float4 alb = resolveUniform(p.diffuseAlbedo).Load(int3(px, 0));
    if (alb.a <= 0.5) { return float3(1.0); }
    float3 sqrtAlb = sqrt(max(alb.rgb, float3(0.015)));
    return lerp(float3(1.0), sqrtAlb, splitStrength);
}

// Screen-space hairline, eyebrow, and eyelash micro-contact AO using Strands.strandDepth.
// Grounds hair roots naturally into skin at millimeter precision below DOM texel size.
float sssComputeHairlineContactAO(
    ScreenSpaceSubsurfaceParams p, StrandCamera cam, uint2 px, float skinLinearZ)
{
    float aoStrength = saturate(p.detailParams.y);
    float maxGap = max(p.detailParams.z, 1e-4);
    if ((p.flags & kSSSFlagHasStrandDepth) == 0u || aoStrength <= 1e-4) { return 1.0; }

    Texture2D<float> strandDepthTex = resolveUniform(p.strandDepth);
    int2 maxCoord = int2(int(p.width) - 1, int(p.height) - 1);
    static const int2 kOffsets[5] = {
        int2(0, 0), int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2)
    };
    static const float kWeights[5] = { 0.40, 0.15, 0.15, 0.15, 0.15 };

    float occ = 0.0;
    [unroll] for (uint i = 0u; i < 5u; ++i) {
        int2 spx = clamp(int2(px) + kOffsets[i], int2(0, 0), maxCoord);
        float sDevZ = strandDepthTex.Load(int3(spx, 0));
        if (sDevZ > 0.0) {
            float strandZ = sssConvertDeviceZToLinear(cam, sDevZ);
            float gap = skinLinearZ - strandZ;
            if (gap > 0.0003 && gap < maxGap) {
                float prox = 1.0 - smoothstep(0.002, maxGap, gap);
                occ += kWeights[i] * prox;
            }
        }
    }
    return 1.0 - saturate(occ) * aoStrength;
}

// ============================================================================
// Stage 1: Pre-SSS Hair DOM + Head Self-Shadow + Contact Shadow + Lumen GI + Specular AO + Backlit Ears
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void sssPrepareMain(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID, uint gIndex : SV_GroupIndex)
{
    ScreenSpaceSubsurfaceParams p = getParameters<ScreenSpaceSubsurfaceParams>();
    bool hasHairDom = (p.flags & kSSSFlagHasHairDom) != 0u;
    bool hasOpaqueDom = (p.flags & kSSSFlagHasOpaqueDom) != 0u;
    bool hasLumenIndirect = (p.flags & kSSSFlagHasLumenIndirect) != 0u;
    bool hasShortRangeAO = (p.flags & kSSSFlagHasShortRangeAO) != 0u;
    bool hasSceneDepth = (p.flags & kSSSFlagHasSceneDepth) != 0u;
    bool hasStrandDepth = (p.flags & kSSSFlagHasStrandDepth) != 0u;
    bool hasDom = hasHairDom || hasOpaqueDom || hasSceneDepth || hasStrandDepth;

    StrandFrame f = (StrandFrame)0;
    if (gIndex == 0u) {
        gsSSSTileHasSkin = 0u;
    }
    if (hasDom) {
        f = p.strandFrame.load(0u);
        if (gIndex < kStrandMaxDomViews) {
            gsSSSDomViews[gIndex] = f.domViews[gIndex];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 px = tid.xy;
    bool inBounds = (px.x < p.width && px.y < p.height);
    bool preExposed = (p.flags & kSSSFlagPreExposedHdr) != 0u;
    float preExposure = preExposed ? max(p.hdrPreExposure, 1e-6) : 1.0;

    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueColor);
    Texture2D<float4> normDepthTex = resolveUniform(p.subsurfaceNormalDepth);
    RWTexture2D<float4> outDiff = resolveUniform(p.outDiffuse);
    RWTexture2D<float4> outColor = resolveUniform(p.outSpecularOrFinal);

    bool isSubsurface = false;
    float4 diffOutVal = float4(0.0);

    if (inBounds) {
        float4 normAndDepth = normDepthTex.Load(int3(px, 0));
        float linearZ = normAndDepth.w;
        if (linearZ <= 0.0) {
            float4 sky = opaqueTex.Load(int3(px, 0));
            outColor[px] = float4(preExposed ? min(max(sky.rgb, float3(0.0)), float3(65000.0)) : sky.rgb, sky.a);
        } else {
            Texture2D<float4> diffTex = resolveUniform(p.subsurfaceDiffuse);
            float4 specOrBase = opaqueTex.Load(int3(px, 0));
            float4 diffAndRadius = diffTex.Load(int3(px, 0));
            float lumenIndirectScale = max(p.detailParams.w, 0.0);
            float3 lumenIndirect = hasLumenIndirect
                ? max(resolveUniform(p.lumenIndirectDiffuse).Load(int3(px, 0)).rgb * lumenIndirectScale, float3(0.0))
                : float3(0.0);
            isSubsurface = diffAndRadius.w > 1e-4;
            bool isStylizedToon = false;
            if ((p.flags & kSSSFlagHasToonSurfaceMask) != 0u) {
                uint toonMask = resolveUniform(p.toonSurfaceMask).Load(int3(px, 0));
                isStylizedToon = (toonMask & 0x8u) != 0u;
            }

            if (!hasDom || f.hasDom == 0u || isStylizedToon) {
                if (isSubsurface) {
                    float3 postAlbedo = sssSplitAlbedoFactor(p, px);
                    float3 preDiff = ((diffAndRadius.rgb + lumenIndirect) * preExposure) / postAlbedo;
                    diffOutVal = float4(preExposed ? min(max(preDiff, float3(0.0)), float3(65000.0)) : max(preDiff, float3(0.0)), diffAndRadius.w);
                    outColor[px] = float4(preExposed ? min(max(specOrBase.rgb, float3(0.0)), float3(65000.0)) : specOrBase.rgb, specOrBase.a);
                } else {
                    float3 composed = specOrBase.rgb + lumenIndirect * preExposure;
                    outColor[px] = float4(preExposed ? min(max(composed, float3(0.0)), float3(65000.0)) : max(composed, float3(0.0)), specOrBase.a);
                }
            } else {
                float3 normalWS = sssSafeNormalize(normAndDepth.xyz, float3(0.0, 0.0, 1.0));
                uint2 extent = uint2(p.width, p.height);
                float2 samplePx = float2(px) + 0.5 + f.jitter.xy;
                float3 posWS = sssReconstructWorldPosition(f.camera, samplePx, extent, linearZ);
                float3 viewDir = sssSafeNormalize(f.camera.eyeNear.xyz - posWS, -f.camera.forwardFar.xyz);
                float NoV = saturate(dot(normalWS, viewDir));

                uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
                uint domRes = f.domResolution;

                float hairShadowStrength = saturate(p.hairShadowParams.x);
                float shadowDensity = p.hairShadowParams.y;
                float shadowFloor = saturate(p.hairShadowParams.z);
                float specShadowScale = saturate(p.hairShadowParams.w);

                float backlitStrength = max(p.backlitParams.x, 0.0);
                float backlitThicknessScale = max(p.backlitParams.y, 1e-4);
                float backlitPower = max(p.backlitParams.z, 0.5);

                float headSelfShadowStrength = saturate(p.headShadowParams.x);
                float headShadowFloor = saturate(p.headShadowParams.y);
                float contactShadowStrength = saturate(p.headShadowParams.z);
                float contactShadowDistance = max(p.headShadowParams.w, 0.0);
                float specOcclusionStrength = saturate(p.backlitTint.w);

                // Millimeter-scale screen-space contact shadow along the primary softbox direction
                float contactVis0 = 1.0;
                if (hasSceneDepth && contactShadowStrength > 0.0) {
                    float3 lDir0 = sssSafeNormalize(-gsSSSDomViews[0].fwdHalfZ.xyz, float3(0.0, 0.0, 1.0));
                    contactVis0 = sssComputeScreenSpaceContactShadow(
                        p, f.camera, f.jitter.xy, extent, posWS, normalWS, lDir0,
                        contactShadowDistance, contactShadowStrength);
                }

                float hairOcclusion = 0.0;
                float headOcclusion = 0.0;
                float combinedOcclusion = 0.0;
                float3 backlitAccum = float3(0.0);

                for (uint v = 0u; v < domViews; ++v) {
                    float lightWeight = f.domViewWeights[v];
                    if (lightWeight <= 1e-4) { continue; }
                    StrandDomView dv = gsSSSDomViews[v];
                    float3 lDir = sssSafeNormalize(-dv.fwdHalfZ.xyz, float3(0.0, 0.0, 1.0));
                    float NoL = dot(normalWS, lDir);

                    float shadowWeight = strandOpaqueShadowWeight(lightWeight, NoL);
                    float hairVisV = 1.0;
                    float headVisV = 1.0;

                    // 1. Hair -> Opaque Head DOM shadow (applied to skin diffuse BEFORE Burley SSSS blur!)
                    if (hasHairDom && hairShadowStrength > 0.0 && shadowWeight > 1e-4) {
                        float hairCastNudge = max(0.004, dv.originSlab.w * 0.12);
                        hairVisV = sssSampleDomVisibilitySoft(
                            p, domRes, dv, v, posWS - lDir * hairCastNudge, shadowDensity * 0.72, v == 0u);
                        hairOcclusion += shadowWeight * (1.0 - hairVisV);
                    }

                    // 2. Opaque Head -> Head soft self-shadow (nose on cheek, chin on neck, brow on eye socket)
                    if (hasOpaqueDom && headSelfShadowStrength > 0.0 && shadowWeight > 1e-4 && NoL > 0.02) {
                        headVisV = sssSampleHeadSelfShadow(p, domRes, dv, v, posWS, normalWS, NoL, v == 0u);
                    }
                    float contactV = (v == 0u) ? contactVis0 : 1.0;
                    float headAndContactV = lerp(1.0, headVisV, headSelfShadowStrength) * contactV;
                    if (shadowWeight > 1e-4) {
                        headOcclusion += shadowWeight * (1.0 - headAndContactV);
                        float hairTermV = lerp(1.0, hairVisV, hairShadowStrength);
                        combinedOcclusion += shadowWeight * (1.0 - hairTermV * headAndContactV);
                    }

                    // 3. Zero-cost backlit thin-tissue translucency (ears, nostril wings, lips) from opaqueDomDepth
                    if (isSubsurface && hasOpaqueDom && backlitStrength > 0.0) {
                        float backMask = smoothstep(0.30, -0.15, NoL);
                        if (backMask > 1e-4) {
                            float3 domCoord = sssProjectToDomView(posWS, dv);
                            float thickness = sssSampleOpaqueThickness(p, domRes, v, dv.fwdHalfZ.w, domCoord);
                            if (thickness > 0.008 && thickness < 0.32) {
                                float thinGate = smoothstep(0.008, 0.026, thickness);
                                float3 mfp = backlitThicknessScale * float3(1.0, 0.28, 0.11);
                                float3 transmit = exp(-thickness / mfp) * thinGate;

                                float hairBackTrans = 1.0;
                                if (hasHairDom && hairShadowStrength > 0.0) {
                                    float3 entryPosWS = posWS + lDir * (thickness + 0.012);
                                    hairBackTrans = sssSampleDomVisibilitySoft(
                                        p, domRes, dv, v, entryPosWS, shadowDensity * 0.55, false);
                                }

                                float phase = 0.28 + 0.72 * pow(saturate(dot(viewDir, -lDir + normalWS * 0.35)), backlitPower);
                                backlitAccum += transmit * (phase * backMask * hairBackTrans * lightWeight);
                            }
                        }
                    }
                }

                float hairTrans = saturate(1.0 - hairOcclusion);
                float headTrans = saturate(1.0 - headOcclusion);
                float directTrans = saturate(1.0 - combinedOcclusion);

                // In Lumen mode, Deferred.subsurfaceDiffuse holds pure direct diffuse while Lumen GI
                // provides the physical ambient/bounce fill — so direct shadow needs only a small softbox wrap floor.
                // In non-Lumen mode, Deferred.subsurfaceDiffuse includes HDRI ambient diffuse, so preserve shadowFloor.
                float directShadowFactor;
                if (hasLumenIndirect) {
                    directShadowFactor = lerp(0.08, 1.0, directTrans);
                } else {
                    float hairFactor = lerp(1.0, lerp(shadowFloor, 1.0, hairTrans), hairShadowStrength);
                    float headFactor = lerp(headShadowFloor, 1.0, headTrans);
                    directShadowFactor = max(hairFactor * headFactor, min(shadowFloor, headShadowFloor));
                }

                // ShortRangeAO Horizon Specular Occlusion (eliminates plastic sheen inside eye sockets, nostrils, ear folds)
                float specAO = 1.0;
                if (hasShortRangeAO && specOcclusionStrength > 0.0) {
                    uint packedAO = resolveUniform(p.shortRangeAO).Load(int3(px, 0));
                    float3 bentNormal = unpackLumenScreenBentNormal(packedAO);
                    float srao = saturate(length(bentNormal));
                    float effRough = isSubsurface ? 0.42 : 0.18;
                    specAO = lerp(1.0, sssComputeSpecularOcclusion(NoV, srao, effRough), specOcclusionStrength);
                }

                if (isSubsurface) {
                    float hairlineAO = sssComputeHairlineContactAO(p, f.camera, px, linearZ);
                    float3 shadowedDiff = (diffAndRadius.rgb * directShadowFactor + lumenIndirect) * hairlineAO;
                    float3 backlitGlow = backlitAccum * p.backlitTint.rgb * (backlitStrength * saturate(diffAndRadius.w));
                    float3 postAlbedo = sssSplitAlbedoFactor(p, px);
                    float hairSpecFactor = lerp(1.0, lerp(0.35, 1.0, hairTrans), hairShadowStrength * specShadowScale);
                    float headSpecFactor = lerp(1.0, lerp(0.30, 1.0, headTrans), specShadowScale);
                    float specFactor = specAO * hairSpecFactor * headSpecFactor * lerp(1.0, hairlineAO, 0.75);
                    float3 preDiff = ((shadowedDiff + backlitGlow) * preExposure) / postAlbedo;
                    float3 scaledSpec = specOrBase.rgb * specFactor;
                    diffOutVal = float4(preExposed ? min(max(preDiff, float3(0.0)), float3(65000.0)) : max(preDiff, float3(0.0)), diffAndRadius.w);
                    outColor[px] = float4(preExposed ? min(max(scaledSpec, float3(0.0)), float3(65000.0)) : max(scaledSpec, float3(0.0)), specOrBase.a);
                } else {
                    // Non-SSS recessed features (eyes: sclera/iris + cornea catchlight) preserve
                    // soft upper-eyelid shadow without crushing the glossy cornea catchlight or iris lumen.
                    float eyeDirectFactor = hasLumenIndirect
                        ? lerp(0.34, 1.0, directTrans)
                        : max(directShadowFactor, 0.34);
                    float nonSssDirectFactor = eyeDirectFactor * lerp(1.0, specAO, 0.25);
                    float3 composed = specOrBase.rgb * nonSssDirectFactor + lumenIndirect * preExposure;
                    outColor[px] = float4(preExposed ? min(max(composed, float3(0.0)), float3(65000.0)) : max(composed, float3(0.0)), specOrBase.a);
                }
            }
        }
    }

    if (WaveActiveAnyTrue(isSubsurface) && WaveIsFirstLane()) {
        InterlockedOr(gsSSSTileHasSkin, 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint tilesX = (p.width + 7u) >> 3u;
    uint tileHasSkin = gsSSSTileHasSkin;
    if (gIndex == 0u) {
        p.tileMask.store(gid.y * tilesX + gid.x, tileHasSkin);
    }
    // Only write diffA for 8x8 tiles that actually contain SSS skin (~12% of 1080p);
    // BurleyH & BurleyV gate on tileMask and never touch empty tiles.
    if (tileHasSkin != 0u && inBounds) {
        outDiff[px] = diffOutVal;
    }
}

// ============================================================================
// Christensen-Burley (2015) Physically-Based Normalized Diffusion Profile
// R(r, d) = (exp(-r / d) + exp(-r / (3d))) / (8 * pi * d * r)
// For 1D separable convolution, evaluate integrated slab profile ~ exp(-r/d) + exp(-r/(3d))
// per RGB channel with mean-free-path ratio d_rgb = (1.0, 0.37, 0.18).
// ============================================================================
float3 evalBurley1D(float normalizedR, float3 dRgb)
{
    // Scale normalized radius [0..1] into ~3.6 mean-free-paths of the red channel
    float r = max(normalizedR * 3.6, 1e-4);
    float3 invD = 1.0 / max(dRgb, float3(1e-3));
    return (exp(-r * invD) + exp(-r * (invD * (1.0 / 3.0)))) * invD;
}

void runSeparableBurley(uint3 gid, uint2 px, ScreenSpaceSubsurfaceParams p, int2 axis, bool finalComposite)
{
    uint tilesX = (p.width + 7u) >> 3u;
    // Uniform tile-level early exit: ~88% of 1080p tiles contain zero SSS skin and already have
    // their final color written into outColor by sssPrepareMain.
    if (p.tileMask.load(gid.y * tilesX + gid.x) == 0u) { return; }
    if (px.x >= p.width || px.y >= p.height) { return; }

    Texture2D<float4> diffIn = resolveUniform(p.tempDiffuseIn);
    Texture2D<float4> normDepthTex = resolveUniform(p.subsurfaceNormalDepth);
    float4 centerDiff = diffIn.Load(int3(px, 0));

    if (centerDiff.a <= 1e-4) {
        if (!finalComposite) {
            resolveUniform(p.outDiffuse)[px] = float4(0.0);
        }
        return;
    }

    float4 centerND = normDepthTex.Load(int3(px, 0));
    float centerZ = centerND.w;
    if (centerZ <= 0.0) {
        if (!finalComposite) {
            resolveUniform(p.outDiffuse)[px] = centerDiff;
        }
        return;
    }

    float3 centerN = sssSafeNormalize(centerND.xyz, float3(0.0, 0.0, 1.0));
    float worldRadius = p.worldRadiusAndProj.x;
    float projScale = p.worldRadiusAndProj.y;
    float maxKernelPx = p.worldRadiusAndProj.z;
    float depthFalloff = p.worldRadiusAndProj.w;
    float normalFalloff = max(p.backlitParams.w, 0.5);
    float3 dRgb = max(p.meanFreePathAndStrength.xyz, float3(0.02));
    float sssStrength = saturate(p.meanFreePathAndStrength.w);

    // Project physical world-space scatter radius into screen-space pixels (view-distance invariant!)
    bool preExposed = (p.flags & kSSSFlagPreExposedHdr) != 0u;
    float radiusPx = clamp(worldRadius * centerDiff.a * projScale / max(centerZ, 0.05), 0.0, maxKernelPx);

    if (radiusPx < 0.75 || sssStrength <= 1e-4) {
        if (finalComposite) {
            RWTexture2D<float4> outColor = resolveUniform(p.outSpecularOrFinal);
            float4 spec = outColor[px];
            float3 postAlbedo = sssSplitAlbedoFactor(p, px);
            float3 composed = centerDiff.rgb * postAlbedo + spec.rgb;
            outColor[px] = float4(preExposed ? min(max(composed, float3(0.0)), float3(65000.0)) : max(composed, float3(0.0)), spec.a);
        } else {
            resolveUniform(p.outDiffuse)[px] = centerDiff;
        }
        return;
    }

    // Importance-spaced deterministic 11-tap symmetric quadrature (higher density near center spike of Burley)
    // Zero per-frame random rotation -> rock-solid temporal stability under Hair-TAA and NVIDIA DLSS-DLAA.
    static const float kOffsets[11] = {
        -1.00, -0.72, -0.48, -0.28, -0.12, 0.0, 0.12, 0.28, 0.48, 0.72, 1.00
    };
    static const float kIntervalW[11] = {
        0.28, 0.26, 0.22, 0.18, 0.14, 0.12, 0.14, 0.18, 0.22, 0.26, 0.28
    };

    float3 accumRGB = float3(0.0);
    float3 weightSumRGB = float3(0.0);
    int2 maxCoord = int2(int(p.width) - 1, int(p.height) - 1);

    [unroll] for (uint i = 0u; i < 11u; ++i) {
        float u = kOffsets[i];
        int2 offsetPx = int2(round(float2(axis) * (u * radiusPx)));
        int2 spx = clamp(int2(px) + offsetPx, int2(0, 0), maxCoord);

        if (i != 5u) {
            uint sTileIdx = (uint(spx.y) >> 3u) * tilesX + (uint(spx.x) >> 3u);
            if (p.tileMask.load(sTileIdx) == 0u) { continue; }
        }
        float4 sDiff = (i == 5u) ? centerDiff : diffIn.Load(int3(spx, 0));
        if (sDiff.a <= 1e-4) { continue; }

        float bilateral = 1.0;
        if (i != 5u) {
            float4 sND = normDepthTex.Load(int3(spx, 0));
            float dz = abs(sND.w - centerZ);
            // Scale depth edge-stopping tolerance gently with view depth & world scatter radius
            float wDepth = exp(-dz * depthFalloff / max(worldRadius, 0.005));
            float3 sN = sssSafeNormalize(sND.xyz, centerN);
            float wNorm = pow(saturate(dot(sN, centerN)), normalFalloff);
            bilateral = wDepth * wNorm;
        }

        float3 profileW = evalBurley1D(abs(u), dRgb) * (kIntervalW[i] * bilateral);
        accumRGB += sDiff.rgb * profileW;
        weightSumRGB += profileW;
    }

    float3 blurred = accumRGB / max(weightSumRGB, float3(1e-5));
    float3 finalDiff = lerp(centerDiff.rgb, blurred, sssStrength);

    if (finalComposite) {
        RWTexture2D<float4> outColor = resolveUniform(p.outSpecularOrFinal);
        float4 spec = outColor[px];
        float3 postAlbedo = sssSplitAlbedoFactor(p, px);
        float3 composed = finalDiff * postAlbedo + spec.rgb;
        outColor[px] = float4(preExposed ? min(max(composed, float3(0.0)), float3(65000.0)) : max(composed, float3(0.0)), spec.a);
    } else {
        resolveUniform(p.outDiffuse)[px] = float4(preExposed ? min(max(finalDiff, float3(0.0)), float3(65000.0)) : max(finalDiff, float3(0.0)), centerDiff.a);
    }
}

// ============================================================================
// Stage 2: Separable Burley Horizontal Pass
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void sssBurleyHMain(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    ScreenSpaceSubsurfaceParams p = getParameters<ScreenSpaceSubsurfaceParams>();
    runSeparableBurley(gid, tid.xy, p, int2(1, 0), false);
}

// ============================================================================
// Stage 3: Separable Burley Vertical Pass + Specular Composite
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void sssBurleyVCompositeMain(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID)
{
    ScreenSpaceSubsurfaceParams p = getParameters<ScreenSpaceSubsurfaceParams>();
    runSeparableBurley(gid, tid.xy, p, int2(0, 1), true);
}
