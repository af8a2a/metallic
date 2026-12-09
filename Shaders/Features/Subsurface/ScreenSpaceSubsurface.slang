#language slang 2026
module ScreenSpaceSubsurface;
import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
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

float sssSampleDomOpticalDepthSoft(
    ScreenSpaceSubsurfaceParams p, uint domRes, StrandDomView dv, uint viewIdx, float3 positionWS, bool full9Tap)
{
    float3 domCoord = sssProjectToDomView(positionWS, dv);
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 0.0; }
    float dzSlab = max(dv.originSlab.w, 1e-4);
    uint sliceOff = viewIdx * (domRes * domRes);
    int2 center = int2(floor(domCoord.xy * float(domRes)));
    if (full9Tap) {
        float sum5 = 4.0 * sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center, domCoord.z);
        sum5 += sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center + int2(-2, 0), domCoord.z);
        sum5 += sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center + int2( 2, 0), domCoord.z);
        sum5 += sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center + int2( 0,-2), domCoord.z);
        sum5 += sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center + int2( 0, 2), domCoord.z);
        return sum5 * (1.0 / 8.0);
    }
    return sssSampleDomOpticalDepthCell(p, domRes, dzSlab, sliceOff, center, domCoord.z);
}

// Sample world-space tissue thickness from the existing 2x2 hardware D32Sfloat opaqueDomDepth atlas
// (reused directly from StrandVisibilityPass with zero extra shadow passes).
float sssSampleOpaqueThickness(
    ScreenSpaceSubsurfaceParams p, uint domRes, uint viewIdx, float halfZ, float3 domCoord)
{
    if (p.hasOpaqueDom == 0u) { return -1.0; }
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

// ============================================================================
// Stage 1: Pre-SSS Hair DOM Shadow Injection + opaqueDomDepth Backlit Ear/Nose Translucency
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void sssPrepareMain(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID, uint gIndex : SV_GroupIndex)
{
    ScreenSpaceSubsurfaceParams p = getParameters<ScreenSpaceSubsurfaceParams>();
    bool hasDom = (p.hasHairDom != 0u || p.hasOpaqueDom != 0u);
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
            outColor[px] = opaqueTex.Load(int3(px, 0));
        } else {
            Texture2D<float4> diffTex = resolveUniform(p.subsurfaceDiffuse);
            float4 specOrBase = opaqueTex.Load(int3(px, 0));
            float4 diffAndRadius = diffTex.Load(int3(px, 0));
            isSubsurface = diffAndRadius.w > 1e-4;
            if (!hasDom || f.hasDom == 0u) {
                diffOutVal = isSubsurface ? diffAndRadius : float4(0.0);
                outColor[px] = specOrBase;
            } else {
                float3 normalWS = sssSafeNormalize(normAndDepth.xyz, float3(0.0, 0.0, 1.0));
                uint2 extent = uint2(p.width, p.height);
                float2 samplePx = float2(px) + 0.5 + f.jitter.xy;
                float3 posWS = sssReconstructWorldPosition(f.camera, samplePx, extent, linearZ);
                float3 viewDir = sssSafeNormalize(f.camera.eyeNear.xyz - posWS, -f.camera.forwardFar.xyz);

                uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
                uint domRes = f.domResolution;
                float4 domWeights = f.domViewWeights;

                float hairShadowStrength = saturate(p.hairShadowParams.x);
                float shadowDensity = p.hairShadowParams.y;
                float shadowFloor = saturate(p.hairShadowParams.z);
                float specShadowScale = saturate(p.hairShadowParams.w);

                float backlitStrength = max(p.backlitParams.x, 0.0);
                float backlitThicknessScale = max(p.backlitParams.y, 1e-4);
                float backlitPower = max(p.backlitParams.z, 0.5);

                float shadowOcclusion = 0.0;
                float3 backlitAccum = float3(0.0);

                for (uint v = 0u; v < domViews; ++v) {
                    float w = (v == 0u) ? domWeights.x : ((v == 1u) ? domWeights.y : ((v == 2u) ? domWeights.z : domWeights.w));
                    if (w <= 1e-4 && domViews > 1u) { continue; }
                    float useW = (domViews == 1u) ? 1.0 : w;
                    StrandDomView dv = gsSSSDomViews[v];
                    float3 lDir = sssSafeNormalize(-dv.fwdHalfZ.xyz, float3(0.0, 0.0, 1.0));
                    float NoL = dot(normalWS, lDir);

                    // 1. Hair -> Opaque Head DOM shadow (applied to skin diffuse BEFORE Burley SSSS blur!)
                    if (p.hasHairDom != 0u && hairShadowStrength > 0.0) {
                        float surfaceLitVis = (domViews > 1u) ? smoothstep(0.0, 0.35, NoL) : 1.0;
                        float effW = useW * surfaceLitVis;
                        if (effW > 1e-4) {
                            float hairCastNudge = max(0.016, dv.originSlab.w * 0.12);
                            float hairTau = sssSampleDomOpticalDepthSoft(p, domRes, dv, v, posWS - lDir * hairCastNudge, v == 0u);
                            shadowOcclusion += effW * (1.0 - exp(-hairTau * shadowDensity * 0.72));
                        }
                    }

                    // 2. Zero-cost backlit thin-tissue translucency (ears, nostril wings, lips) from opaqueDomDepth
                    if (isSubsurface && p.hasOpaqueDom != 0u && backlitStrength > 0.0) {
                        float backMask = smoothstep(0.30, -0.15, NoL);
                        if (backMask > 1e-4) {
                            float3 domCoord = sssProjectToDomView(posWS, dv);
                            float thickness = sssSampleOpaqueThickness(p, domRes, v, dv.fwdHalfZ.w, domCoord);
                            if (thickness > 0.008 && thickness < 0.32) {
                                float thinGate = smoothstep(0.008, 0.026, thickness);
                                float3 mfp = backlitThicknessScale * float3(1.0, 0.28, 0.11);
                                float3 transmit = exp(-thickness / mfp) * thinGate;

                                float hairBackTrans = 1.0;
                                if (p.hasHairDom != 0u && hairShadowStrength > 0.0) {
                                    float3 entryPosWS = posWS + lDir * (thickness + 0.012);
                                    float backTau = sssSampleDomOpticalDepthSoft(p, domRes, dv, v, entryPosWS, false);
                                    hairBackTrans = exp(-backTau * shadowDensity * 0.55);
                                }

                                float phase = 0.28 + 0.72 * pow(saturate(dot(viewDir, -lDir + normalWS * 0.35)), backlitPower);
                                backlitAccum += transmit * (phase * backMask * hairBackTrans * useW);
                            }
                        }
                    }
                }

                float hairTrans = saturate(1.0 - shadowOcclusion);
                float shadowFactor = lerp(1.0, lerp(shadowFloor, 1.0, hairTrans), hairShadowStrength);

                if (isSubsurface) {
                    float3 shadowedDiff = diffAndRadius.rgb * shadowFactor;
                    float3 backlitGlow = backlitAccum * p.backlitTint.rgb * (backlitStrength * saturate(diffAndRadius.w));
                    float specFactor = lerp(1.0, lerp(0.35, 1.0, hairTrans), hairShadowStrength * specShadowScale);
                    diffOutVal = float4(max(shadowedDiff + backlitGlow, float3(0.0)), diffAndRadius.w);
                    outColor[px] = float4(max(specOrBase.rgb * specFactor, float3(0.0)), specOrBase.a);
                } else {
                    outColor[px] = float4(max(specOrBase.rgb * shadowFactor, float3(0.0)), specOrBase.a);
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
    float radiusPx = clamp(worldRadius * centerDiff.a * projScale / max(centerZ, 0.05), 0.0, maxKernelPx);

    if (radiusPx < 0.75 || sssStrength <= 1e-4) {
        if (finalComposite) {
            RWTexture2D<float4> outColor = resolveUniform(p.outSpecularOrFinal);
            float4 spec = outColor[px];
            outColor[px] = float4(max(centerDiff.rgb + spec.rgb, float3(0.0)), spec.a);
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
        outColor[px] = float4(max(finalDiff + spec.rgb, float3(0.0)), spec.a);
    } else {
        resolveUniform(p.outDiffuse)[px] = float4(max(finalDiff, float3(0.0)), centerDiff.a);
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
