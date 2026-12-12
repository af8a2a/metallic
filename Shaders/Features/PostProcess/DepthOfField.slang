module DepthOfField;

import ShaderCore;
import ParameterRoot;
using Metallic;

#include "../../../Source/Runtime/Render/RenderPass/BuiltinPass/DepthOfFieldParameters.h"

static const float kDofTwoPi = 6.28318530718f;
static const float kDofPi = 3.14159265359f;
static const float kDofMaxHdrRadiance = 48.0f;

float3 dofSanitizeColor(float3 c)
{
    return float3(
        isfinite(c.x) ? clamp(c.x, 0.0f, kDofMaxHdrRadiance) : 0.0f,
        isfinite(c.y) ? clamp(c.y, 0.0f, kDofMaxHdrRadiance) : 0.0f,
        isfinite(c.z) ? clamp(c.z, 0.0f, kDofMaxHdrRadiance) : 0.0f);
}

// 7-blade cinema diaphragm: wide-open (bladeFactor = 0) yields a pure circle;
// stopped down softly shapes the bokeh disc into a rounded heptagon.
float dofIrisRadiusScale(float angle, float bladeFactor)
{
    if (bladeFactor <= 1e-4f) { return 1.0f; }
    const float kBlades = 7.0f;
    const float kSector = kDofTwoPi / kBlades;
    const float kHalfSector = kDofPi / kBlades;
    float a = angle - kSector * floor(angle / kSector) - kHalfSector;
    float poly = cos(kHalfSector) / max(cos(a), 0.5f);
    return lerp(1.0f, poly, bladeFactor);
}

uint dofChooseRingCount(float radiusHalfPx)
{
    if (radiusHalfPx > 9.5f) { return 5u; } // 91 taps (1 + 6 + 12 + 18 + 24 + 30)
    if (radiusHalfPx > 5.5f) { return 4u; } // 61 taps (1 + 6 + 12 + 18 + 24)
    if (radiusHalfPx > 2.5f) { return 3u; } // 37 taps (1 + 6 + 12 + 18)
    return 2u;                              // 19 taps (1 + 6 + 12)
}

// Stage 0: Bit-exact passthrough when DoF is disabled.
[shader("compute")]
[numthreads(8, 8, 1)]
void dofPassthroughMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.outputExtent)) { return; }
    resolveUniform(p.outputColor)[id.xy] = resolveUniform(p.source).Load(int3(id.xy, 0));
}

// Stage 1: Full-resolution physical thin-lens signed CoC (negative = near/foreground, positive = far/background).
[shader("compute")]
[numthreads(8, 8, 1)]
void dofCocMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.outputExtent)) { return; }

    float cocPx = 0.0f;
    if ((p.flags & kDofFlagOrthographic) == 0u) {
        float2 uv = (float2(id.xy) + 0.5f) / float2(p.outputExtent);
        float2 rasterSize = max(float2(p.rasterExtent), float2(1.0f));
        float2 jitter = (p.flags & kDofFlagUseJitter) != 0u ? p.depthClipJitter.zw : float2(0.0f);
        float2 rasterUv = saturate(uv - jitter / rasterSize);
        int2 rPx = clamp(int2(floor(rasterUv * rasterSize)), int2(0, 0), int2(p.rasterExtent) - 1);

        // Closest visible reversed-Z surface across opaque geometry, dense 3D hair strands, and OIT sheer/eyelash layers.
        float revZ = resolveUniform(p.opaqueDepth).Load(int3(rPx, 0));
        if ((p.flags & kDofFlagHasStrandDepth) != 0u) {
            revZ = max(revZ, resolveUniform(p.strandDepth).Load(int3(rPx, 0)));
        }
        if ((p.flags & kDofFlagHasTransparentDepth) != 0u) {
            revZ = max(revZ, resolveUniform(p.transparentDepth).Load(int3(rPx, 0)));
        }

        float cocScale = p.opticalParams.x;
        float focusDist = p.opticalParams.y;
        float maxR = p.opticalParams.z;
        float depthRatio = 1.0f; // Sky / optical infinity: (d - S1) / d -> 1.0
        if (revZ > 1e-7f) {
            float nearZ = p.depthClipJitter.x;
            float farZ = p.depthClipJitter.y;
            float viewDepth = (nearZ * farZ) / max(nearZ + revZ * (farZ - nearZ), 1e-7f);
            depthRatio = (viewDepth - focusDist) / max(viewDepth, 1e-4f);
        }
        cocPx = clamp(cocScale * depthRatio, -maxR, maxR);
    }

    resolveUniform(p.fullCocOut)[id.xy] = cocPx;
}

// Stage 2: CoC-aware 2x2 half-resolution pre-split into pure far-field and pure near-field buffers
// so sharp dark hair/skin silhouettes never contaminate background blur and backgrounds never dilute foreground blur.
[shader("compute")]
[numthreads(8, 8, 1)]
void dofDownsampleMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.halfExtent)) { return; }

    let sourceTex = resolveUniform(p.source);
    let cocTex = resolveUniform(p.fullCocIn);
    int2 maxFullPx = int2(p.outputExtent) - 1;
    int2 basePx = int2(id.xy) * 2;
    float highlightBoost = p.opticalParams.w;

    float3 farColorSum = float3(0.0f);
    float farCocSum = 0.0f;
    float farWeightSum = 0.0f;

    float3 nearColorSum = float3(0.0f);
    float nearCocSum = 0.0f;
    float nearWeightSum = 0.0f;

    float3 nonNearColorSum = float3(0.0f);
    float nonNearCocSum = 0.0f;
    float nonNearCount = 0.0f;

    [unroll] for (int dy = 0; dy < 2; ++dy) {
        [unroll] for (int dx = 0; dx < 2; ++dx) {
            int2 fPx = min(basePx + int2(dx, dy), maxFullPx);
            float3 c = dofSanitizeColor(sourceTex.Load(int3(fPx, 0)).rgb);
            float k = cocTex.Load(int3(fPx, 0));

            // Smooth photographic bokeh highlight preservation (strictly on out-of-focus specular energy).
            float luma = Metallic.WorkingColor::luminance(c);
            float hiMask = smoothstep(0.85f, 3.5f, luma);
            float oofMask = saturate((abs(k) - 1.0f) / 3.0f);
            float boost = 1.0f + highlightBoost * hiMask * oofMask;
            float3 cBoosted = min(c * boost, float3(kDofMaxHdrRadiance));

            float farMask = smoothstep(0.15f, 1.0f, k);
            if (farMask > 0.0f) {
                farColorSum += cBoosted * farMask;
                farCocSum += max(k, 0.0f) * farMask;
                farWeightSum += farMask;
            }

            float nearCoc = max(-k, 0.0f);
            float nearMask = smoothstep(0.4f, 1.2f, nearCoc);
            if (nearMask > 0.0f) {
                float nw = nearMask * (0.5f + nearCoc);
                nearColorSum += cBoosted * nw;
                nearCocSum += nearCoc * nw;
                nearWeightSum += nw;
            } else {
                nonNearColorSum += cBoosted;
                nonNearCocSum += max(k, 0.0f);
                nonNearCount += 1.0f;
            }
        }
    }

    float4 halfFar = (farWeightSum > 1e-5f)
        ? float4(farColorSum / farWeightSum, farCocSum / farWeightSum)
        : float4(0.0f);
    // Encode pure foreground (a < 0) OR pure non-foreground background/in-focus color (a >= 0) so
    // near-field gather can reconstruct occluded background behind foreground silhouettes with zero extra fetches.
    float4 halfNear = (nearWeightSum > 1e-5f)
        ? float4(nearColorSum / nearWeightSum, -(nearCocSum / nearWeightSum))
        : ((nonNearCount > 0.0f)
            ? float4(nonNearColorSum / nonNearCount, nonNearCocSum / nonNearCount)
            : float4(0.0f));

    resolveUniform(p.halfFarOut)[id.xy] = halfFar;
    resolveUniform(p.halfNearOut)[id.xy] = halfNear;
}

groupshared float gsMinNearCoc[64];
groupshared float gsMaxFarCoc[64];

// Stage 3A: 8x8 half-res tile min-near / max-far CoC reduction.
[shader("compute")]
[numthreads(8, 8, 1)]
void dofTileReduceMain(uint3 id : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex, uint3 groupId : SV_GroupID)
{
    let p = getParameters<DepthOfFieldParams>();
    float nearCoc = 0.0f;
    float farCoc = 0.0f;
    if (all(id.xy < p.halfExtent)) {
        nearCoc = min(resolveUniform(p.halfNearIn).Load(int3(id.xy, 0)).a, 0.0f);
        farCoc = max(resolveUniform(p.halfFarIn).Load(int3(id.xy, 0)).a, 0.0f);
    }
    gsMinNearCoc[groupIndex] = nearCoc;
    gsMaxFarCoc[groupIndex] = farCoc;
    GroupMemoryBarrierWithGroupSync();

    [unroll] for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (groupIndex < stride) {
            gsMinNearCoc[groupIndex] = min(gsMinNearCoc[groupIndex], gsMinNearCoc[groupIndex + stride]);
            gsMaxFarCoc[groupIndex] = max(gsMaxFarCoc[groupIndex], gsMaxFarCoc[groupIndex + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupIndex == 0u && all(groupId.xy < p.tileExtent)) {
        resolveUniform(p.tileCocOut)[groupId.xy] = float2(gsMinNearCoc[0], gsMaxFarCoc[0]);
    }
}

// Stage 3B: Distance-aware tile CoC dilation so foreground bokeh scatters smoothly over in-focus/background silhouettes.
[shader("compute")]
[numthreads(8, 8, 1)]
void dofTileDilateMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.tileExtent)) { return; }

    let tileTex = resolveUniform(p.tileCocIn);
    int2 maxTile = int2(p.tileExtent) - 1;
    int radius = int(p.tileDilateRadius);

    float2 center = tileTex.Load(int3(id.xy, 0));
    float minNear = center.x;
    float maxFar = center.y;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            int2 nt = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), maxTile);
            float2 n = tileTex.Load(int3(nt, 0));
            // Minimum full-res pixel distance between any pixel in this tile and the neighbor tile.
            float2 tileGap = max(abs(float2(float(dx), float(dy))) - 1.0f, float2(0.0f)) * 16.0f;
            float minDistPx = length(tileGap);
            if (-n.x > minDistPx) {
                minNear = min(minNear, n.x);
            }
            if (n.y > minDistPx) {
                maxFar = max(maxFar, n.y);
            }
        }
    }

    resolveUniform(p.tileCocDilatedOut)[id.xy] = float2(minNear, maxFar);
}

// Stage 4A: Dual-layer area-normalized concentric scatter-as-gather bokeh (half resolution).
[shader("compute")]
[numthreads(8, 8, 1)]
void dofBokehGatherMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.halfExtent)) { return; }

    int2 tileCoord = min(int2(id.xy) / 8, int2(p.tileExtent) - 1);
    float2 tile = resolveUniform(p.tileCocDilatedIn).Load(int3(tileCoord, 0));
    float maxNearR = max(-tile.x, 0.0f);
    float maxFarR = max(tile.y, 0.0f);

    let halfFarTex = resolveUniform(p.halfFarIn);
    let halfNearTex = resolveUniform(p.halfNearIn);
    int2 maxHalfPx = int2(p.halfExtent) - 1;
    float2 centerPos = float2(id.xy);

    if (maxNearR < 0.6f && maxFarR < 0.25f) {
        float4 cf = halfFarTex.Load(int3(id.xy, 0));
        resolveUniform(p.bokehFarOut)[id.xy] = (cf.a > 0.25f) ? float4(cf.rgb, 1.0f) : float4(0.0f);
        resolveUniform(p.bokehNearOut)[id.xy] = float4(0.0f);
        resolveUniform(p.bokehNearBgOut)[id.xy] = float4(0.0f);
        return;
    }

    // --- Far-field gather (background behind focus plane) ---
    // Point-load half-res taps so sharp dark hair texels (a == 0) never bilinearly bleed into bright sky taps.
    float4 centerFar = halfFarTex.Load(int3(id.xy, 0));
    float centerFarCoc = centerFar.a;
    float4 outFar = float4(0.0f);
    if (centerFarCoc > 0.25f) {
        float gatherHalf = centerFarCoc * 0.5f;
        uint rings = dofChooseRingCount(gatherHalf);
        float totalSamplesF = float(1u + 3u * rings * (rings + 1u));
        float centerAreaW = 1.0f / (centerFarCoc * centerFarCoc + 1.0f);
        float3 farSum = centerFar.rgb * centerAreaW;
        float farWeight = centerAreaW;

        for (uint ring = 1u; ring <= rings; ++ring) {
            uint count = ring * 6u;
            // Exact equal-area concentric ring radius so every sample covers 1/N of the bokeh disc.
            float ringFrac = sqrt(float(1u + 3u * ring * ring) / totalSamplesF);
            float invCount = 1.0f / float(count);
            float angleOffset = 0.5f * float(ring & 1u);
            for (uint i = 0u; i < count; ++i) {
                float angle = (float(i) + angleOffset) * (kDofTwoPi * invCount);
                float rHalf = gatherHalf * ringFrac * dofIrisRadiusScale(angle, p.bladeFactor);
                float2 ofsHalf = float2(cos(angle), sin(angle)) * rHalf;
                int2 tapPx = clamp(int2(round(centerPos + ofsHalf)), int2(0, 0), maxHalfPx);
                float4 tap = halfFarTex.Load(int3(tapPx, 0));
                float tapCoc = tap.a;
                float isFar = smoothstep(0.25f, 1.0f, tapCoc);
                float sampleDistFull = rHalf * 2.0f;
                // Clamp tap scattering radius against center CoC to prevent distant sky bleeding onto near-focus silhouettes.
                float effCoc = min(tapCoc, centerFarCoc * 1.15f);
                float scatterW = smoothstep(sampleDistFull - 1.5f, sampleDistFull + 1.5f, effCoc);
                float areaW = 1.0f / (tapCoc * tapCoc + 1.0f);
                float w = isFar * scatterW * areaW;
                farSum += tap.rgb * w;
                farWeight += w;
            }
        }
        if (farWeight > 1e-7f) {
            outFar = float4(farSum / farWeight, 1.0f);
        }
    }

    // --- Near-field gather (foreground closer than focus plane, physically ordered over background) ---
    // Simultaneously reconstructs the occluded non-near background behind foreground silhouettes from the
    // non-foreground taps in the same aperture disc so foreground edges feather smoothly 1.0 -> 0.5 -> 0.0.
    float4 outNear = float4(0.0f);
    float4 outNearBg = float4(0.0f);
    if (maxNearR >= 0.6f) {
        float gatherHalf = maxNearR * 0.5f;
        float gatherFull = maxNearR;
        uint rings = dofChooseRingCount(gatherHalf);
        uint totalSamples = 1u + 3u * rings * (rings + 1u);
        float totalSamplesF = float(totalSamples);
        float invSamples = 1.0f / totalSamplesF;

        float3 nearSum = float3(0.0f);
        float nearAlphaSum = 0.0f;
        float3 bgBehindSum = float3(0.0f);
        float bgBehindWeight = 0.0f;

        // Center sample
        {
            float4 tap = halfNearTex.Load(int3(id.xy, 0));
            if (tap.a < -0.4f) {
                float tapNearCoc = -tap.a;
                float isNear = smoothstep(0.6f, 2.4f, tapNearCoc);
                float ratio = gatherFull / max(tapNearCoc, 1.5f);
                float ratioSq = min(ratio * ratio, 16.0f);
                float a = isNear * ratioSq * invSamples;
                nearSum += tap.rgb * a;
                nearAlphaSum += a;
            } else {
                bgBehindSum += tap.rgb;
                bgBehindWeight += 1.0f;
            }
        }

        for (uint ring = 1u; ring <= rings; ++ring) {
            uint count = ring * 6u;
            // Exact equal-area ring radius guarantees solid foreground coverage sums to 1.0 and straight edges sum to 0.5.
            float ringFrac = sqrt(float(1u + 3u * ring * ring) / totalSamplesF);
            float invCount = 1.0f / float(count);
            float angleOffset = 0.5f * float(ring & 1u);
            for (uint i = 0u; i < count; ++i) {
                float angle = (float(i) + angleOffset) * (kDofTwoPi * invCount);
                float rHalf = gatherHalf * ringFrac * dofIrisRadiusScale(angle, p.bladeFactor);
                float2 ofsHalf = float2(cos(angle), sin(angle)) * rHalf;
                int2 tapPx = clamp(int2(round(centerPos + ofsHalf)), int2(0, 0), maxHalfPx);
                float4 tap = halfNearTex.Load(int3(tapPx, 0));
                if (tap.a < -0.4f) {
                    float tapNearCoc = -tap.a;
                    float isNear = smoothstep(0.6f, 2.4f, tapNearCoc);
                    float sampleDistFull = rHalf * 2.0f;
                    float coverW = smoothstep(sampleDistFull - 1.5f, sampleDistFull + 1.5f, tapNearCoc);
                    float ratio = gatherFull / max(tapNearCoc, 1.5f);
                    float ratioSq = min(ratio * ratio, 16.0f);
                    float a = isNear * coverW * ratioSq * invSamples;
                    nearSum += tap.rgb * a;
                    nearAlphaSum += a;
                } else {
                    float bgSpread = max(tap.a * 0.5f, 2.0f);
                    float normDist = rHalf / bgSpread;
                    float bgW = 1.0f / (1.0f + normDist * normDist);
                    bgBehindSum += tap.rgb * bgW;
                    bgBehindWeight += bgW;
                }
            }
        }

        if (nearAlphaSum > 1e-5f) {
            float alpha = saturate(nearAlphaSum);
            float3 rgb = nearSum / nearAlphaSum;
            outNear = float4(rgb * alpha, alpha);
        }
        if (bgBehindWeight > 1e-5f) {
            outNearBg = float4(bgBehindSum / bgBehindWeight, 1.0f);
        }
    }

    resolveUniform(p.bokehFarOut)[id.xy] = outFar;
    resolveUniform(p.bokehNearOut)[id.xy] = outNear;
    resolveUniform(p.bokehNearBgOut)[id.xy] = outNearBg;
}

// Stage 4B: 3x3 tent flood-fill post-filter (closes concentric sample gaps on pinpoint specular bokeh orbs).
[shader("compute")]
[numthreads(8, 8, 1)]
void dofPostFilterMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.halfExtent)) { return; }

    int2 maxPx = int2(p.halfExtent) - 1;
    let farTex = resolveUniform(p.bokehFarIn);
    let nearTex = resolveUniform(p.bokehNearIn);

    float4 centerFar = farTex.Load(int3(id.xy, 0));
    float4 filteredFar = float4(0.0f);
    if (centerFar.a > 0.5f) {
        float3 sumRgb = float3(0.0f);
        float sumW = 0.0f;
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            float wy = (dy == 0) ? 2.0f : 1.0f;
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                float wx = (dx == 0) ? 2.0f : 1.0f;
                int2 sp = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), maxPx);
                float4 s = farTex.Load(int3(sp, 0));
                float w = (wx * wy) * s.a;
                sumRgb += s.rgb * w;
                sumW += w;
            }
        }
        filteredFar = (sumW > 1e-5f) ? float4(sumRgb / sumW, 1.0f) : centerFar;
    }

    int2 tileCoord = min(int2(id.xy) / 8, int2(p.tileExtent) - 1);
    float2 tile = resolveUniform(p.tileCocDilatedIn).Load(int3(tileCoord, 0));
    float4 filteredNear = float4(0.0f);
    float4 filteredNearBg = float4(0.0f);
    if (-tile.x >= 0.6f) {
        let nearBgTex = resolveUniform(p.bokehNearBgIn);
        float4 sumNear = float4(0.0f);
        float3 sumBgRgb = float3(0.0f);
        float sumBgW = 0.0f;
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            float wy = (dy == 0) ? 2.0f : 1.0f;
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                float wx = (dx == 0) ? 2.0f : 1.0f;
                float tw = wx * wy;
                int2 sp = clamp(int2(id.xy) + int2(dx, dy), int2(0, 0), maxPx);
                sumNear += nearTex.Load(int3(sp, 0)) * tw;
                float4 bg = nearBgTex.Load(int3(sp, 0));
                float bgW = tw * bg.a;
                sumBgRgb += bg.rgb * bgW;
                sumBgW += bgW;
            }
        }
        filteredNear = sumNear * (1.0f / 16.0f);
        if (sumBgW > 1e-5f) {
            filteredNearBg = float4(sumBgRgb / sumBgW, 1.0f);
        }
    }

    resolveUniform(p.bokehFarFilteredOut)[id.xy] = filteredFar;
    resolveUniform(p.bokehNearFilteredOut)[id.xy] = filteredNear;
    resolveUniform(p.bokehNearBgFilteredOut)[id.xy] = filteredNearBg;
}

// Stage 5: Full-resolution halo-free composite preserving native-pixel in-focus sharpness on eyes, lashes & 3D hair.
[shader("compute")]
[numthreads(8, 8, 1)]
void dofCompositeMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<DepthOfFieldParams>();
    if (any(id.xy >= p.outputExtent)) { return; }

    float4 sharp = resolveUniform(p.source).Load(int3(id.xy, 0));
    float coc = resolveUniform(p.fullCocIn).Load(int3(id.xy, 0));
    float2 uv = (float2(id.xy) + 0.5f) / float2(p.outputExtent);
    SamplerState linSamp = resolveUniform(p.linearClamp);

    float farBlend = smoothstep(0.6f, 2.4f, coc);
    float4 nearSample = resolveUniform(p.bokehNearFilteredIn).SampleLevel(linSamp, uv, 0.0f);
    float nearAlpha = saturate(nearSample.a);

    // Preserve in-focus pixels (eyes, eyelashes, fine hair) bit-identically with full HDR range.
    if (farBlend <= 1e-4f && nearAlpha <= 1e-4f) {
        resolveUniform(p.outputColor)[id.xy] = sharp;
        return;
    }

    float3 result = float3(
        isfinite(sharp.x) ? clamp(sharp.x, 0.0f, 65504.0f) : 0.0f,
        isfinite(sharp.y) ? clamp(sharp.y, 0.0f, 65504.0f) : 0.0f,
        isfinite(sharp.z) ? clamp(sharp.z, 0.0f, 65504.0f) : 0.0f);

    // 1. Far-field blend with premultiplied validity renormalization (eliminates dark edge halos next to sharp hair).
    if (farBlend > 1e-4f) {
        float4 farSample = resolveUniform(p.bokehFarFilteredIn).SampleLevel(linSamp, uv, 0.0f);
        if (farSample.a > 1e-4f) {
            float3 farRgb = farSample.rgb / farSample.a;
            result = lerp(result, farRgb, farBlend);
        }
    }

    // 2. Near-field over-composite (smooth optical foreground blur over sharp subject and background).
    if (nearAlpha > 1e-4f) {
        float3 nearRgb = nearSample.rgb / nearAlpha;
        float selfNearBlend = smoothstep(0.6f, 2.4f, -coc);
        if (selfNearBlend > 1e-4f) {
            float4 bgSample = resolveUniform(p.bokehNearBgFilteredIn).SampleLevel(linSamp, uv, 0.0f);
            if (bgSample.a > 1e-4f) {
                // Reconstruct occluded background behind foreground silhouettes so opacity transitions
                // continuously 1.0 (interior) -> 0.5 (exact silhouette) -> 0.0 (exterior) with zero cutout seam.
                float3 bgBehindRgb = bgSample.rgb / bgSample.a;
                float3 behindRgb = lerp(result, bgBehindRgb, selfNearBlend);
                result = lerp(behindRgb, nearRgb, nearAlpha);
            } else {
                result = lerp(result, nearRgb, max(nearAlpha, selfNearBlend));
            }
        } else {
            result = lerp(result, nearRgb, nearAlpha);
        }
    }

    result = float3(
        isfinite(result.x) ? clamp(result.x, 0.0f, 65504.0f) : 0.0f,
        isfinite(result.y) ? clamp(result.y, 0.0f, 65504.0f) : 0.0f,
        isfinite(result.z) ? clamp(result.z, 0.0f, 65504.0f) : 0.0f);
    resolveUniform(p.outputColor)[id.xy] = float4(result, sharp.a);
}
