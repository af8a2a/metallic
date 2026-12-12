module StreamlineDLSSSupport;

import ShaderCore;
using Metallic;

struct StreamlineDLSSVertexOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

struct SampledImagePush
{
    uint sourceImage;
};

struct StreamlineDLSSAlphaPush
{
    uint outputImage;
};

struct StreamlineDLSSBiasMaskPush
{
    uint alphaBlendMask;
    uint motionVectors;
    uint depth;
    uint prevContam;
    uint prevDepth;
    uint outBiasMask;
    uint outCurrContam;
    uint outCurrDepth;
    float antiGhostingStrength;
    float movingBlendBias;
    uint historyValid;
    uint reserved;
};

static const float2 kFullscreenTrianglePositions[3] =
{
    float2(-1.0, -1.0),
    float2(3.0, -1.0),
    float2(-1.0, 3.0),
};

static const float2 kFullscreenTriangleUvs[3] =
{
    float2(0.0, 0.0),
    float2(2.0, 0.0),
    float2(0.0, 2.0),
};

[shader("vertex")]
StreamlineDLSSVertexOutput streamlineDlssDepthVertexMain(uint vertexIndex : SV_VertexID)
{
    StreamlineDLSSVertexOutput output;
    output.position = float4(kFullscreenTrianglePositions[vertexIndex], 0.0, 1.0);
    output.uv = kFullscreenTriangleUvs[vertexIndex];
    return output;
}

[shader("fragment")]
float streamlineDlssDepthFragmentMain(
    StreamlineDLSSVertexOutput input,
    uniform SampledImagePush bindless) : SV_Depth
{
    Texture2D<float> depthHandle =
        resolveUniform(ResourceHandle<Texture2D<float>>(bindless.sourceImage));
    Texture2D<float> depthGuide = depthHandle;

    uint width = 1;
    uint height = 1;
    depthGuide.GetDimensions(width, height);
    float2 uv = saturate(input.uv);
    uint2 texel = min(uint2(uv * float2(width, height)), uint2(width - 1, height - 1));
    return saturate(depthGuide.Load(int3(texel, 0)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void streamlineDlssAlphaMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform StreamlineDLSSAlphaPush push)
{
    RWTexture2D<float4> outputHandle =
        resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.outputImage));
    RWTexture2D<float4> outputImage = outputHandle;

    uint width = 1;
    uint height = 1;
    outputImage.GetDimensions(width, height);
    if (dispatchThreadId.x >= width || dispatchThreadId.y >= height) {
        return;
    }

    float4 color = outputImage[dispatchThreadId.xy];
    color.a = 1.0;
    outputImage[dispatchThreadId.xy] = color;
}

float2 sampleBilinearRG(Texture2D<float2> tex, float2 coordPx, int2 maxCoord)
{
    float2 f = coordPx - 0.5;
    int2 p0 = int2(floor(f));
    float2 w = frac(f);
    int2 c00 = clamp(p0, int2(0, 0), maxCoord);
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), maxCoord);
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), maxCoord);
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), maxCoord);
    float2 v00 = tex.Load(int3(c00, 0));
    float2 v10 = tex.Load(int3(c10, 0));
    float2 v01 = tex.Load(int3(c01, 0));
    float2 v11 = tex.Load(int3(c11, 0));
    return lerp(lerp(v00, v10, w.x), lerp(v01, v11, w.x), w.y);
}

float2 sampleMaxFootprintRG(Texture2D<float2> tex, float2 coordPx, int2 maxCoord)
{
    float2 f = coordPx - 0.5;
    int2 p0 = int2(floor(f));
    int2 c00 = clamp(p0, int2(0, 0), maxCoord);
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), maxCoord);
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), maxCoord);
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), maxCoord);
    float2 v00 = tex.Load(int3(c00, 0));
    float2 v10 = tex.Load(int3(c10, 0));
    float2 v01 = tex.Load(int3(c01, 0));
    float2 v11 = tex.Load(int3(c11, 0));
    return max(max(v00, v10), max(v01, v11));
}

float sampleMinDepthFootprint(Texture2D<float> tex, float2 coordPx, int2 maxCoord)
{
    float2 f = coordPx - 0.5;
    int2 p0 = int2(floor(f));
    int2 c00 = clamp(p0, int2(0, 0), maxCoord);
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), maxCoord);
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), maxCoord);
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), maxCoord);
    float d00 = tex.Load(int3(c00, 0));
    float d10 = tex.Load(int3(c10, 0));
    float d01 = tex.Load(int3(c01, 0));
    float d11 = tex.Load(int3(c11, 0));
    return min(min(d00, d10), min(d01, d11));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void streamlineDlssBiasMaskMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform StreamlineDLSSBiasMaskPush push)
{
    Texture2D<float> alphaBlendTex =
        resolveUniform(ResourceHandle<Texture2D<float>>(push.alphaBlendMask));
    Texture2D<float2> motionTex =
        resolveUniform(ResourceHandle<Texture2D<float2>>(push.motionVectors));
    Texture2D<float> depthTex =
        resolveUniform(ResourceHandle<Texture2D<float>>(push.depth));
    RWTexture2D<float> outBiasMask =
        resolveUniform(ResourceHandle<RWTexture2D<float>>(push.outBiasMask));
    RWTexture2D<float2> outCurrContam =
        resolveUniform(ResourceHandle<RWTexture2D<float2>>(push.outCurrContam));
    RWTexture2D<float> outCurrDepth =
        resolveUniform(ResourceHandle<RWTexture2D<float>>(push.outCurrDepth));

    uint width = 1;
    uint height = 1;
    outBiasMask.GetDimensions(width, height);
    if (dispatchThreadId.x >= width || dispatchThreadId.y >= height) {
        return;
    }

    int2 pixel = int2(dispatchThreadId.xy);
    int2 maxCoord = int2(int(width) - 1, int(height) - 1);
    float2 resolution = float2(width, height);

    float currZ = saturate(depthTex.Load(int3(pixel, 0)));
    outCurrDepth[pixel] = currZ;

    float2 currMvPx = motionTex.Load(int3(pixel, 0)) * resolution;

    // 3x3 neighborhood scan for stochastic ALPHA_BLEND coverage and layer-slip velocity.
    uint blendCount3x3 = 0u;
    uint opaqueCount3x3 = 0u;
    float2 blendMvSum = float2(0.0, 0.0);
    float2 opaqueMvSum = float2(0.0, 0.0);
    float maxBlendSpeedPx = 0.0;
    float maxMvDiff3x3 = 0.0;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(pixel + int2(dx, dy), int2(0, 0), maxCoord);
            float b = alphaBlendTex.Load(int3(q, 0));
            float2 mv = motionTex.Load(int3(q, 0)) * resolution;
            maxMvDiff3x3 = max(maxMvDiff3x3, length(mv - currMvPx));
            if (b > 0.5) {
                blendCount3x3 += 1u;
                blendMvSum += mv;
                maxBlendSpeedPx = max(maxBlendSpeedPx, length(mv));
            } else {
                opaqueCount3x3 += 1u;
                opaqueMvSum += mv;
            }
        }
    }

    // Sparse radius-2 ring (8 taps) to stabilize low-opacity stochastic sheer interiors
    // without dilating vacated wake edges.
    static const int2 kRingOffsets[8] = {
        int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2),
        int2(-2, -2), int2(2, -2), int2(-2, 2), int2(2, 2),
    };
    uint blendCountRing = 0u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        int2 q = clamp(pixel + kRingOffsets[i], int2(0, 0), maxCoord);
        float b = alphaBlendTex.Load(int3(q, 0));
        if (b > 0.5) {
            float2 mv = motionTex.Load(int3(q, 0)) * resolution;
            blendCountRing += 1u;
            blendMvSum += mv;
            maxBlendSpeedPx = max(maxBlendSpeedPx, length(mv));
        }
    }

    uint totalBlendCount = blendCount3x3 + blendCountRing;
    bool anyBlend3x3 = blendCount3x3 > 0u;
    bool insideSparseBlend = anyBlend3x3 || (blendCountRing >= 2u);

    float relSlipPx = maxMvDiff3x3;
    if (totalBlendCount > 0u && opaqueCount3x3 > 0u) {
        float2 blendMvAvg = blendMvSum / float(totalBlendCount);
        float2 opaqueMvAvg = opaqueMvSum / float(opaqueCount3x3);
        relSlipPx = max(relSlipPx, length(blendMvAvg - opaqueMvAvg));
    }

    bool movingBlendPresent = insideSparseBlend && (relSlipPx > 0.35 || maxBlendSpeedPx > 0.45);

    if (push.historyValid == 0u) {
        outCurrContam[pixel] = float2(movingBlendPresent ? 1.0 : 0.0, anyBlend3x3 ? 1.0 : 0.0);
        outBiasMask[pixel] = 0.0;
        return;
    }

    Texture2D<float2> prevContamTex =
        resolveUniform(ResourceHandle<Texture2D<float2>>(push.prevContam));
    Texture2D<float> prevDepthTex =
        resolveUniform(ResourceHandle<Texture2D<float>>(push.prevDepth));

    // Reproject using the exact pixel coordinate DLSS samples from its temporal history.
    float2 reprojPx = (float2(pixel) + 0.5) + currMvPx;
    bool inBounds = all(reprojPx >= float2(0.0, 0.0)) && all(reprojPx < resolution);

    float reprojMovingContam = 0.0;
    float reprojAnyBlend = 0.0;
    float reprojPrevZ = 1.0;
    if (inBounds) {
        float2 maxFootprint = sampleMaxFootprintRG(prevContamTex, reprojPx, maxCoord);
        float2 bilinear = sampleBilinearRG(prevContamTex, reprojPx, maxCoord);
        reprojMovingContam = max(bilinear.x, maxFootprint.x * 0.92);
        reprojAnyBlend = bilinear.y;
        reprojPrevZ = sampleMinDepthFootprint(prevDepthTex, reprojPx, maxCoord);
    }

    float wakeBias = 0.0;
    float slipBias = 0.0;
    float disocclusionBias = 0.0;
    float nextMovingContam = 0.0;

    if (!insideSparseBlend) {
        // Term A: Vacated wake on now-opaque/sky pixels whose reprojected history was
        // contaminated by a moving stochastic ALPHA_BLEND fabric. Flush cleanly over ~3 frames
        // with zero stipple penalty since the current pixel is non-stochastic.
        if (reprojMovingContam > 0.05) {
            wakeBias = saturate(reprojMovingContam * 1.45);
        }
        nextMovingContam = max(0.0, reprojMovingContam - 0.34);
    } else {
        // Inside or immediately bordering a stochastic ALPHA_BLEND surface.
        // Only charge movingBlendContam when the sheer surface is actually moving or slipping,
        // keeping completely static sheer fabrics bit-exact with zero flicker.
        nextMovingContam = movingBlendPresent ? 1.0 : max(0.0, reprojMovingContam - 0.50);

        // Term B: Sliding sheer fabric interior (fabric moving relative to background or another layer).
        // Shortens DLSS temporal window proportionally to layer slip speed without breaking static convergence.
        if (relSlipPx > 0.40) {
            float slipT = smoothstep(0.40, 3.50, relSlipPx);
            slipBias = slipT * saturate(push.movingBlendBias);
        }

        // Term C: Closer opaque foreground occluder (e.g. swinging hand/arm) moving away to uncover
        // a stochastic ALPHA_BLEND stocking/skirt. Standard depth -> revZ = 1 - z ~ zNear / linearZ.
        if (inBounds && reprojAnyBlend < 0.35) {
            float currRevZ = max(1.0 - currZ, 1e-6);
            float prevRevZ = max(1.0 - reprojPrevZ, 1e-6);
            if (prevRevZ > currRevZ * 1.025) {
                disocclusionBias = 0.96;
            }
        }
    }

    float finalBias = saturate(max(wakeBias, max(slipBias, disocclusionBias)) * saturate(push.antiGhostingStrength));
    outBiasMask[pixel] = finalBias;
    outCurrContam[pixel] = float2(nextMovingContam, anyBlend3x3 ? 1.0 : 0.0);
}
