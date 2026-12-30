module TemporalAA;

import ShaderCore;
using Metallic;
#include "../../../Source/Runtime/Render/Core/TemporalAAParameters.h"

[[vk::push_constant]] ConstantBuffer<TemporalAAParams> gParams;

groupshared float3 gTileColor[10][10];
groupshared float gTileDepth[10][10];

float3 taaSanitizeRgb(float3 c)
{
    return float3(
        isfinite(c.x) ? max(c.x, 0.0) : 0.0,
        isfinite(c.y) ? max(c.y, 0.0) : 0.0,
        isfinite(c.z) ? max(c.z, 0.0) : 0.0);
}

// Exposure-adaptive Y-normalized YCoCg compression:
//   ycc = rgbToYCoCg(c) / (scale + Y(c)),  so ycc.x = Y(c) / (scale + Y(c)) in [0, 1).
// Because inversion depends solely on ycc.x (never max(r,g,b)), cross-channel YCoCg
// variance clipping cannot blow up 1/(1-ycc.x) or collapse contrasting hues at high HDR radiance.
float taaY(float3 c)
{
    return 0.25 * c.r + 0.50 * c.g + 0.25 * c.b;
}

float3 taaRgbToCompressedYCoCg(float3 c, float scale)
{
    float3 safe = max(c, float3(0.0));
    float y = taaY(safe);
    float invDenom = 1.0 / max(scale + y, 1e-6);
    float3 t = safe * invDenom;
    float ty = y * invDenom;
    float co = 0.50 * t.r - 0.50 * t.b;
    float cg = -0.25 * t.r + 0.50 * t.g - 0.25 * t.b;
    return float3(ty, co, cg);
}

float3 taaCompressedYCoCgToRgb(float3 ycc, float scale)
{
    float ty = clamp(ycc.x, 0.0, 0.9999);
    float t = ty - ycc.z;
    float3 rgbNorm = max(float3(t + ycc.y, ty + ycc.z, t - ycc.y), float3(0.0));
    float invScale = scale / max(1.0 - ty, 1e-4);
    return rgbNorm * invScale;
}

float3 taaClipHistoryAabb(float3 aabbMin, float3 aabbMax, float3 history)
{
    float3 boxCenter = 0.5 * (aabbMax + aabbMin);
    float3 boxExtent = max(0.5 * (aabbMax - aabbMin), float3(1e-5));
    float3 vClip = history - boxCenter;
    float3 vUnit = vClip / boxExtent;
    float maxUnit = max(abs(vUnit.x), max(abs(vUnit.y), abs(vUnit.z)));
    if (maxUnit > 1.0) {
        return boxCenter + vClip / maxUnit;
    }
    return history;
}

// Sharp 5-tap Catmull-Rom bicubic history fetch (DC-normalized, edge-clamped).
float3 taaSampleHistoryCatmullRom(
    Texture2D<float4> historyTex,
    SamplerState linearSampler,
    float2 uv,
    float2 texSize,
    float2 invTexSize)
{
    float2 samplePos = uv * texSize;
    float2 texPos1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - texPos1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5));

    float2 minUv = 0.5 * invTexSize;
    float2 maxUv = 1.0 - minUv;
    float2 tc0 = clamp((texPos1 - 1.0) * invTexSize, minUv, maxUv);
    float2 tc3 = clamp((texPos1 + 2.0) * invTexSize, minUv, maxUv);
    float2 tc12 = clamp((texPos1 + offset12) * invTexSize, minUv, maxUv);

    float wTop = w12.x * w0.y;
    float wLeft = w0.x * w12.y;
    float wCenter = w12.x * w12.y;
    float wRight = w3.x * w12.y;
    float wBottom = w12.x * w3.y;

    float3 result = float3(0.0);
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc0.y), 0.0).rgb * wTop;
    result += historyTex.SampleLevel(linearSampler, float2(tc0.x, tc12.y), 0.0).rgb * wLeft;
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc12.y), 0.0).rgb * wCenter;
    result += historyTex.SampleLevel(linearSampler, float2(tc3.x, tc12.y), 0.0).rgb * wRight;
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc3.y), 0.0).rgb * wBottom;
    float weightSum = wTop + wLeft + wCenter + wRight + wBottom;
    return taaSanitizeRgb(result / max(weightSum, 1e-5));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void temporalAAMain(
    uint3 tid : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint3 localId : SV_GroupThreadID,
    uint groupIndex : SV_GroupIndex)
{
    uint width = gParams.width;
    uint height = gParams.height;
    bool historyValid = (gParams.flags & kTemporalAAFlagHistoryValid) != 0u;
    bool preExposedHdr = (gParams.flags & kTemporalAAFlagPreExposedHdr) != 0u;

    // Group-uniform fast path for frame 0 / history reset: exact passthrough preserves
    // full FP32 solar-range radiance and seeds history cleanly.
    if (!historyValid) {
        if (tid.x < width && tid.y < height) {
            float4 raw = resolveUniform(gParams.inputColor).Load(int3(int2(tid.xy), 0));
            resolveUniform(gParams.outputColor)[tid.xy] = raw;
            if (preExposedHdr) {
                float3 safeHist = clamp(taaSanitizeRgb(raw.rgb), float3(0.0), float3(65000.0));
                resolveUniform(gParams.outHistory)[tid.xy] = float4(safeHist, 1.0);
            } else {
                resolveUniform(gParams.outHistory)[tid.xy] = raw;
            }
        }
        return;
    }

    int2 maxPx = max(int2(int(width) - 1, int(height) - 1), int2(0, 0));
    int2 tileOrigin = int2(groupId.xy) * 8 - int2(1, 1);
    bool hasDepth = (gParams.flags & kTemporalAAFlagHasDepth) != 0u;
    Texture2D<float4> inputTex = resolveUniform(gParams.inputColor);

    // Cooperatively load the 10x10 neighborhood tile once per 8x8 workgroup into LDS.
    for (uint flatIdx = groupIndex; flatIdx < 100u; flatIdx += 64u) {
        uint ty = flatIdx / 10u;
        uint tx = flatIdx - ty * 10u;
        int2 sp = clamp(tileOrigin + int2(int(tx), int(ty)), int2(0, 0), maxPx);
        gTileColor[ty][tx] = taaSanitizeRgb(inputTex.Load(int3(sp, 0)).rgb);
        gTileDepth[ty][tx] = hasDepth ? resolveUniform(gParams.depth).Load(int3(sp, 0)) : 1.0;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= width || tid.y >= height) {
        return;
    }

    int2 px = int2(tid.xy);
    int lx = int(localId.x) + 1;
    int ly = int(localId.y) + 1;
    float2 texSize = float2(float(width), float(height));
    float2 invTexSize = 1.0 / max(texSize, float2(1.0));
    float2 uv = (float2(tid.xy) + 0.5) * invTexSize;

    // 1. 3x3 closest-depth velocity dilation (standard depth contract: 0 near, 1 far).
    int2 bestOffset = int2(0, 0);
    if (hasDepth) {
        float minDepth = 2.0;
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                float d = gTileDepth[ly + dy][lx + dx];
                if (d < minDepth) {
                    minDepth = d;
                    bestOffset = int2(dx, dy);
                }
            }
        }
    }

    float2 mv = float2(0.0, 0.0);
    if ((gParams.flags & kTemporalAAFlagHasMotion) != 0u) {
        int2 mvPx = clamp(px + bestOffset, int2(0, 0), maxPx);
        float2 rawMv = resolveUniform(gParams.motionVectors).Load(int3(mvPx, 0));
        if (all(isfinite(rawMv))) {
            mv = rawMv;
        }
    }
    float3 currRgb = gTileColor[ly][lx];
    float3 resolvedRgb = currRgb;
    float2 prevUv = uv + mv;

    if (prevUv.x >= 0.0 && prevUv.y >= 0.0 && prevUv.x <= 1.0 && prevUv.y <= 1.0) {
        // Fetch history before choosing compression scale so high-contrast sunlit/shadowed
        // foliage pixels keep a stable tone curve when jitter steps across subpixel gaps.
        Texture2D<float4> histTex = resolveUniform(gParams.historyColor);
        SamplerState linSamp = resolveUniform(gParams.linearSampler);
        float3 histRgb = taaSampleHistoryCatmullRom(histTex, linSamp, prevUv, texSize, invTexSize);
        if (preExposedHdr) {
            histRgb *= max(gParams.prevToCurrExposureScale, 1e-6);
        }

        // Compute local exposure scale symmetrically from current 5-tap cross and history
        // so compression stays centered around ycc.x ~ 0.5 regardless of HDR radiance scale.
        float localY =
            taaY(gTileColor[ly][lx]) +
            taaY(gTileColor[ly][lx - 1]) + taaY(gTileColor[ly][lx + 1]) +
            taaY(gTileColor[ly - 1][lx]) + taaY(gTileColor[ly + 1][lx]);
        float compressScale = max(max(localY * 0.2, taaY(histRgb) * 0.35), 0.25);

        // 2. 3x3 Y-normalized YCoCg neighborhood moments + cross bounds from LDS.
        float3 m1 = float3(0.0);
        float3 m2 = float3(0.0);
        float3 boxMin = float3(1e9);
        float3 boxMax = float3(-1e9);
        float3 crossMin = float3(1e9);
        float3 crossMax = float3(-1e9);
        float3 currYcc = float3(0.0);
        float minLinearY = 1e20;
        float maxLinearY = 0.0;

        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                float3 tapRgb = gTileColor[ly + dy][lx + dx];
                float tapY = taaY(tapRgb);
                minLinearY = min(minLinearY, tapY);
                maxLinearY = max(maxLinearY, tapY);
                float3 ycc = taaRgbToCompressedYCoCg(tapRgb, compressScale);
                if (dx == 0 && dy == 0) {
                    currYcc = ycc;
                }
                m1 += ycc;
                m2 += ycc * ycc;
                boxMin = min(boxMin, ycc);
                boxMax = max(boxMax, ycc);
                if (abs(dx) + abs(dy) <= 1) {
                    crossMin = min(crossMin, ycc);
                    crossMax = max(crossMax, ycc);
                }
            }
        }

        float3 mean = m1 * (1.0 / 9.0);
        float3 stddev = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, float3(0.0)));

        float pixelSpeed = length(mv * texSize);
        float motionRej = saturate(gParams.motionRejection);
        float speedFactor = saturate(pixelSpeed * 0.20) * motionRej;

        // Preserve full 3x3 diagonal support on stationary foliage; smoothly tighten
        // toward a rounded cross-box when moving to prevent thin-silhouette ghosting.
        float roundBlend = 0.5 * speedFactor;
        float3 tightMin = lerp(boxMin, 0.5 * (boxMin + crossMin), roundBlend);
        float3 tightMax = lerp(boxMax, 0.5 * (boxMax + crossMax), roundBlend);

        float baseGamma = max(gParams.varianceGamma, 0.5);
        float gamma = lerp(max(baseGamma * 1.8, 2.25), max(0.70, baseGamma * 0.62), speedFactor);
        float3 clipMin = max(tightMin, mean - gamma * stddev);
        float3 clipMax = min(tightMax, mean + gamma * stddev);

        // Scale-invariant 3x3 relative contrast distinguishes textured/organic foliage
        // (relContrast > 0.15 even on a 1-frame Halton miss) from uniform vacated
        // backgrounds behind moving objects (relContrast == 0 -> exact 100% hard clamp).
        float relContrast = (maxLinearY - minLinearY) / max(maxLinearY, 1e-4);
        float staticDetail = saturate((relContrast - 0.12) * 3.0) * (1.0 - speedFactor);
        float localRange = max(boxMax.x - boxMin.x, 0.0);
        float3 staticMargin = float3(0.25, 0.12, 0.12) * (localRange * staticDetail);
        clipMin -= staticMargin;
        clipMax += staticMargin;

        // 3. Ray-AABB YCoCg history clipping (softened on stationary high-contrast detail
        //    so 1-frame Halton subpixel misses don't pop converged foliage silhouettes).
        float3 histYcc = taaRgbToCompressedYCoCg(histRgb, compressScale);
        float3 hardClippedYcc = taaClipHistoryAabb(clipMin, clipMax, histYcc);
        float clampStrength = lerp(1.0, 0.45, staticDetail);
        float3 clippedYcc = lerp(histYcc, hardClippedYcc, clampStrength);

        // 4. Adaptive blend factor: Blackman-Harris subpixel jitter weighting + gentle
        //    Karis luma-contrast anti-flicker attenuation on stationary high-contrast detail.
        float2 clampedJitter = clamp(float2(gParams.jitterX, gParams.jitterY), float2(-0.5), float2(0.5));
        float jitterWeight = lerp(exp(-2.29 * dot(clampedJitter, clampedJitter)), 1.0, speedFactor);
        float baseAlpha = clamp(gParams.blendAlpha * jitterWeight, 0.02, 1.0);
        float alpha = lerp(baseAlpha, min(max(gParams.blendAlpha * 2.4, 0.22), 0.45), speedFactor);
        float lumaContrast = abs(histYcc.x - currYcc.x);
        float antiFlicker = lerp(1.0 - 0.30 * saturate(lumaContrast * 2.5) * staticDetail, 1.0, speedFactor);
        alpha = max(alpha * antiFlicker, 0.025);

        if (speedFactor > 0.01) {
            float3 halfExtent = max(0.5 * (clipMax - clipMin), float3(0.02));
            float clipDist = length(abs(histYcc - clippedYcc) / halfExtent);
            float disocc = saturate((clipDist - 0.25) * 0.25) * speedFactor;
            alpha = max(alpha, lerp(alpha, 0.45, disocc));

            if ((gParams.flags & kTemporalAAFlagHasAlphaMask) != 0u) {
                float alphaMask = resolveUniform(gParams.alphaBlendMask).Load(int3(px, 0));
                alpha = max(alpha, saturate(alphaMask) * speedFactor * 0.55);
            }
        }

        float3 blendedYcc = lerp(clippedYcc, currYcc, alpha);
        resolvedRgb = taaSanitizeRgb(taaCompressedYCoCgToRgb(blendedYcc, compressScale));
    }

    if (preExposedHdr) {
        resolvedRgb = min(resolvedRgb, float3(65000.0));
    }
    float4 outColor = float4(resolvedRgb, 1.0);
    resolveUniform(gParams.outputColor)[tid.xy] = outColor;
    resolveUniform(gParams.outHistory)[tid.xy] = outColor;
}
