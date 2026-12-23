#language slang 2026
implementing ShellFur;

import LumenTranslucencyVolumeEncoding;

static const float kShellFurPi = 3.14159265359;
static const float kShellFurInvPi = 0.31830988618;
static const uint kShellFurEnvFilterLayers = 8u;

float3 sfSafeNormalize(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return (len2 > 1e-12 && isfinite(len2)) ? (v * rsqrt(len2)) : fallback;
}

float3 sfTransformPoint(float4 r0, float4 r1, float4 r2, float3 p)
{
    return float3(
        dot(r0.xyz, p) + r0.w,
        dot(r1.xyz, p) + r1.w,
        dot(r2.xyz, p) + r2.w);
}

float3 sfTransformVector(float4 r0, float4 r1, float4 r2, float3 v)
{
    return float3(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

float sfMaxScale3(float4 r0, float4 r1, float4 r2)
{
    float sx = length(float3(r0.x, r1.x, r2.x));
    float sy = length(float3(r0.y, r1.y, r2.y));
    float sz = length(float3(r0.z, r1.z, r2.z));
    return max(max(sx, sy), max(sz, 1e-4));
}

// Reversed-Z Vulkan clip projection matching VisibilityBufferPass / StreamDecode.slang.
float4 sfProjectClip(float3 worldPos, ShellFurCamera cam, float2 pixelJitter, uint2 extent)
{
    float4 clip = float4(
        dot(cam.viewProjRow0, float4(worldPos, 1.0)),
        dot(cam.viewProjRow1, float4(worldPos, 1.0)),
        dot(cam.viewProjRow2, float4(worldPos, 1.0)),
        dot(cam.viewProjRow3, float4(worldPos, 1.0)));
    if (extent.x > 0u && extent.y > 0u) {
        clip.xy -= (2.0 * pixelJitter / float2(extent)) * clip.w;
    }
    return clip;
}

float4 sfProjectPrevClipUnjittered(float3 prevWorldPos, ShellFurCamera cam)
{
    return float4(
        dot(cam.prevViewProjRow0, float4(prevWorldPos, 1.0)),
        dot(cam.prevViewProjRow1, float4(prevWorldPos, 1.0)),
        dot(cam.prevViewProjRow2, float4(prevWorldPos, 1.0)),
        dot(cam.prevViewProjRow3, float4(prevWorldPos, 1.0)));
}

float2 sfComputeMotionVectorUV(float3 currWorldPos, float3 prevWorldPos, ShellFurCamera cam)
{
    float4 currClip = sfProjectClip(currWorldPos, cam, float2(0.0, 0.0), uint2(0u, 0u));
    float4 prevClip = sfProjectPrevClipUnjittered(prevWorldPos, cam);
    if (abs(currClip.w) < 1e-6 || abs(prevClip.w) < 1e-6) {
        return float2(0.0, 0.0);
    }
    float2 currUv = (currClip.xy / currClip.w) * 0.5 + 0.5;
    float2 prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
    return prevUv - currUv;
}

// Conservative cluster normal-cone backface culling in world space.
// Returns true ONLY when every triangle normal in the cluster points strictly away from the camera
// by more than extraAngleMargin (accounting for perspective bounding-sphere opening angle).
bool sfIsNormalConeBackfacing(
    float3 worldCenter,
    float worldRadius,
    float3 coneAxisW,
    float halfAngle,
    float3 camEye,
    float extraAngleMargin)
{
    if (halfAngle >= 1.45) {
        return false;
    }
    float3 toCluster = worldCenter - camEye;
    float dist = length(toCluster);
    if (dist <= worldRadius * 1.05) {
        return false;
    }
    float sphereAngle = asin(min(worldRadius / dist, 1.0));
    float totalAngle = halfAngle + sphereAngle + extraAngleMargin;
    if (totalAngle >= 1.50) {
        return false;
    }
    return dot(toCluster / dist, coneAxisW) > sin(totalAngle);
}

// Conservative previous-frame Reversed-Z min-depth HZB occlusion culling.
// Projects the 8 corners of the fur-expanded previous-frame bounding box through prevViewProj
// and rejects the cluster only when its nearest corner depth is strictly behind the farthest HZB depth.
bool sfIsOccludedByPrevHzb(
    ShellFurPassParams p,
    ShellFurCamera cam,
    float3 prevWorldCenter,
    float worldRadius)
{
    if (p.enableHzbCull == 0u || p.hasPrevHzb == 0u || p.hzbSizeMipCount.z == 0u) {
        return false;
    }
    float zNear = max(cam.eyeNear.w, 1e-4);
    float2 minUv = float2(1.0, 1.0);
    float2 maxUv = float2(0.0, 0.0);
    float maxZ = 0.0; // Reversed-Z: 1.0 = near, 0.0 = far

    [unroll] for (uint c = 0u; c < 8u; ++c) {
        float3 s = float3(
            (c & 1u) != 0u ? 1.0 : -1.0,
            (c & 2u) != 0u ? 1.0 : -1.0,
            (c & 4u) != 0u ? 1.0 : -1.0);
        float3 corner = prevWorldCenter + s * worldRadius;
        float4 clip = sfProjectPrevClipUnjittered(corner, cam);
        if (clip.w <= zNear) {
            return false; // Straddles near plane -> conservatively visible
        }
        float invW = 1.0 / clip.w;
        float3 ndc = clip.xyz * invW;
        float2 uv = ndc.xy * 0.5 + 0.5;
        minUv = min(minUv, uv);
        maxUv = max(maxUv, uv);
        maxZ = max(maxZ, ndc.z);
    }

    if (maxUv.x < 0.0 || minUv.x > 1.0 || maxUv.y < 0.0 || minUv.y > 1.0) {
        return false; // Offscreen in previous frame -> conservatively keep
    }
    minUv = saturate(minUv);
    maxUv = saturate(maxUv);

    float2 hzbSize = float2(max(p.hzbSizeMipCount.x, 1u), max(p.hzbSizeMipCount.y, 1u));
    float2 spanPx = (maxUv - minUv) * hzbSize;
    float maxSpan = max(spanPx.x, spanPx.y);
    uint mipCount = p.hzbSizeMipCount.z;
    uint mip = clamp(uint(ceil(log2(max(maxSpan, 1.0)))), 0u, mipCount - 1u);

    uint mipW = max(p.hzbSizeMipCount.x >> mip, 1u);
    uint mipH = max(p.hzbSizeMipCount.y >> mip, 1u);
    int2 tc0 = clamp(int2(floor(minUv * float2(mipW, mipH))), int2(0, 0), int2(int(mipW) - 1, int(mipH) - 1));
    int2 tc1 = clamp(int2(floor(maxUv * float2(mipW, mipH))), int2(0, 0), int2(int(mipW) - 1, int(mipH) - 1));

    Texture2D<float> hzb = resolveUniform(p.prevHzb);
    float z00 = hzb.Load(int3(tc0.x, tc0.y, int(mip)));
    float z10 = hzb.Load(int3(tc1.x, tc0.y, int(mip)));
    float z01 = hzb.Load(int3(tc0.x, tc1.y, int(mip)));
    float z11 = hzb.Load(int3(tc1.x, tc1.y, int(mip)));
    float hzbFarthestZ = min(min(z00, z10), min(z01, z11));

    return (maxZ + 0.00025) < hzbFarthestZ;
}

// Conservative current-frame Reversed-Z min-depth HZB occlusion test (built from current-frame opaqueDepth).
// Projects 8 corners of the shell-height-specific bounding box via current viewProj with 1-texel jitter padding.
bool sfIsOccludedByCurrentHzb(
    ShellFurSampledDepth hzbHandle,
    uint4 hzbSizeMipCount,
    ShellFurCamera cam,
    float3 worldCenter,
    float worldRadius)
{
    if (hzbSizeMipCount.z == 0u) {
        return false;
    }
    float zNear = max(cam.eyeNear.w, 1e-4);
    float2 minUv = float2(1.0, 1.0);
    float2 maxUv = float2(0.0, 0.0);
    float maxZ = 0.0; // Reversed-Z: 1.0 = near, 0.0 = far

    [unroll] for (uint c = 0u; c < 8u; ++c) {
        float3 s = float3(
            (c & 1u) != 0u ? 1.0 : -1.0,
            (c & 2u) != 0u ? 1.0 : -1.0,
            (c & 4u) != 0u ? 1.0 : -1.0);
        float3 corner = worldCenter + s * worldRadius;
        float4 clip = sfProjectClip(corner, cam, float2(0.0, 0.0), uint2(0u, 0u));
        if (clip.w <= zNear) {
            return false; // Straddles near plane -> conservatively visible
        }
        float invW = 1.0 / clip.w;
        float3 ndc = clip.xyz * invW;
        float2 uv = ndc.xy * 0.5 + 0.5;
        minUv = min(minUv, uv);
        maxUv = max(maxUv, uv);
        maxZ = max(maxZ, ndc.z);
    }

    if (maxUv.x < 0.0 || minUv.x > 1.0 || maxUv.y < 0.0 || minUv.y > 1.0) {
        return false;
    }

    float2 hzbSize = float2(max(hzbSizeMipCount.x, 1u), max(hzbSizeMipCount.y, 1u));
    float2 jitterPad = 1.0 / hzbSize;
    minUv = saturate(minUv - jitterPad);
    maxUv = saturate(maxUv + jitterPad);

    float2 spanPx = (maxUv - minUv) * hzbSize;
    float maxSpan = max(spanPx.x, spanPx.y);
    uint mipCount = hzbSizeMipCount.z;
    uint mip = clamp(uint(ceil(log2(max(maxSpan, 1.0)))), 0u, mipCount - 1u);

    uint mipW = max(hzbSizeMipCount.x >> mip, 1u);
    uint mipH = max(hzbSizeMipCount.y >> mip, 1u);
    int2 tc0 = clamp(int2(floor(minUv * float2(mipW, mipH))), int2(0, 0), int2(int(mipW) - 1, int(mipH) - 1));
    int2 tc1 = clamp(int2(floor(maxUv * float2(mipW, mipH))), int2(0, 0), int2(int(mipW) - 1, int(mipH) - 1));

    Texture2D<float> hzb = resolveUniform(hzbHandle);
    float z00 = hzb.Load(int3(tc0.x, tc0.y, int(mip)));
    float z10 = hzb.Load(int3(tc1.x, tc0.y, int(mip)));
    float z01 = hzb.Load(int3(tc0.x, tc1.y, int(mip)));
    float z11 = hzb.Load(int3(tc1.x, tc1.y, int(mip)));
    float hzbFarthestZ = min(min(z00, z10), min(z01, z11));

    return (maxZ + 0.00025) < hzbFarthestZ;
}

// Conservative bounding-sphere radius for a cluster extruded to normalized shell height h in [0, 1].
float sfShellLayerBoundingRadius(
    float baseWorldRadius,
    float effectiveFurLen,
    float h,
    float combStrength,
    float maxDisplacement,
    float proxyNormalBias = 0.0)
{
    float h2 = h * h;
    float normalDisp = effectiveFurLen * h + max(proxyNormalBias, 0.0) * (1.0 - saturate(h));
    float combDisp = effectiveFurLen * max(combStrength, 0.0) * h2;
    float forceDisp = max(maxDisplacement * effectiveFurLen, effectiveFurLen * 0.25) * h2;
    return baseWorldRadius + sqrt(normalDisp * normalDisp + combDisp * combDisp) + forceDisp + 0.002;
}

// Compute nonlinear normalized shell height h in (0, 1] for layer index [0..activeShells-1].
float sfShellHeight(uint layerIdx, uint activeShells, float distPower)
{
    float u = (float(layerIdx) + 0.5) / max(float(activeShells), 1.0);
    return clamp(pow(saturate(u), max(distPower, 0.25)), 0.002, 1.0);
}

// Project comb direction onto the tangent plane of smoothNormal for natural fur grooming.
float3 sfTangentCombDir(float3 smoothNormalW, float3 combDirW)
{
    float3 projected = combDirW - smoothNormalW * dot(combDirW, smoothNormalW);
    return sfSafeNormalize(projected, float3(0.0, 0.0, 0.0));
}

// Bindless fur control map sampling helpers.
float4 sfSampleFurTexture(ShellFurPassParams p, uint slot, float2 uv)
{
    if (slot == kShellFurInvalidTextureSlot || slot >= p.furTextureCount) {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    uint handleIndex = p.furTextureHandles.load(slot);
    Texture2D<float4> tex = resolveNonUniform(ResourceHandle<Texture2D<float4>>(handleIndex));
    SamplerState samp = resolveUniform(p.furTextureSampler);
    return tex.SampleLevel(samp, uv, 0.0);
}

// Returns (lengthScale, densityScale, curlScale, coverageMask).
float4 sfSampleLengthDensityMap(ShellFurPassParams p, ShellFurInstanceGPU inst, float2 uv)
{
    if ((inst.textureSlots.w & kShellFurTexFlagLengthDensity) == 0u) {
        return float4(1.0, 1.0, 0.5, 1.0);
    }
    return sfSampleFurTexture(p, inst.textureSlots.x, uv);
}

// Evaluates tangent-space comb flow direction & compliance from combFlowMap (or falls back to global combDirection).
void sfSampleCombFlow(
    ShellFurPassParams p,
    ShellFurInstanceGPU inst,
    float2 uv,
    float3 smoothNormalW,
    float3 tangentW,
    float3 bitangentW,
    out float3 outCombDirW,
    out float outCombStrengthScale,
    out float outGravityScale)
{
    if ((inst.textureSlots.w & kShellFurTexFlagCombFlow) == 0u) {
        outCombDirW = sfTangentCombDir(smoothNormalW, inst.combDirWindFreq.xyz);
        outCombStrengthScale = 1.0;
        outGravityScale = 1.0;
        return;
    }
    float4 flow = sfSampleFurTexture(p, inst.textureSlots.y, uv);
    float2 dirTS = flow.rg * 2.0 - 1.0;
    float dirLen = length(dirTS);
    if (dirLen > 1e-3) {
        float3 worldFlow = tangentW * dirTS.x + bitangentW * dirTS.y;
        outCombDirW = sfTangentCombDir(smoothNormalW, worldFlow);
    } else {
        outCombDirW = sfTangentCombDir(smoothNormalW, inst.combDirWindFreq.xyz);
    }
    outCombStrengthScale = saturate(flow.b) * saturate(dirLen);
    outGravityScale = saturate(flow.a);
}

// Returns (rgb tint linear, tint mask alpha). Alpha = 0 when unbound.
float4 sfSampleColorTintMap(ShellFurPassParams p, ShellFurInstanceGPU inst, float2 uv)
{
    if ((inst.textureSlots.w & kShellFurTexFlagColorTint) == 0u) {
        return float4(1.0, 1.0, 1.0, 0.0);
    }
    return sfSampleFurTexture(p, inst.textureSlots.z, uv);
}

// Spatial turbulent wind flutter shared by vertex displacement and lighting motion-vector reconstruction.
float3 sfEvaluateSpatialWindFlutter(
    ShellFurInstanceGPU inst,
    float3 worldPos,
    float3 smoothNormalW,
    float3 combDirW,
    float gravityScale,
    float timeVal)
{
    float windStrength = inst.shellParams2.w * gravityScale;
    float windTurb = inst.windDirTurbulence.w;
    if (windStrength <= 1e-6 || windTurb <= 1e-4) {
        return float3(0.0, 0.0, 0.0);
    }
    float3 windDir = sfSafeNormalize(inst.windDirTurbulence.xyz, float3(1.0, 0.0, 0.0));
    float freq = max(inst.combDirWindFreq.w, 0.0);
    float phase1 = dot(worldPos, windDir * 4.8 + float3(1.7, 2.3, -1.9)) - timeVal * freq * 2.4;
    float phase2 = dot(worldPos, float3(-3.1, 5.2, 4.4)) - timeVal * freq * 4.1;
    float3 flutterDir = sfSafeNormalize(cross(windDir, smoothNormalW), combDirW);
    return windDir * (sin(phase1) * 0.45 * windStrength * windTurb) +
           flutterDir * (cos(phase2) * 0.25 * windStrength * windTurb);
}

// Evaluates displaced world position P(h) and exact analytical hair tangent dP/dh.
void sfEvaluateShellDisplacement(
    ShellFurInstanceGPU inst,
    float3 baseWorldPos,
    float3 smoothNormalW,
    float lengthWeight,
    float3 combDirW,
    float combStrengthScale,
    float gravityScale,
    float h,
    bool usePrevFrame,
    out float3 outWorldPos,
    out float3 outHairTangent)
{
    float furLen = inst.shellParams0.x * max(lengthWeight, 0.0);
    float combStrength = inst.shellParams2.y * combStrengthScale;
    float3 dynForce = (usePrevFrame ? inst.prevForcePrevTime.xyz : inst.gravityTime.xyz) * gravityScale;
    float timeVal = usePrevFrame ? inst.prevForcePrevTime.w : inst.gravityTime.w;

    float3 spatialFlutter = sfEvaluateSpatialWindFlutter(
        inst, baseWorldPos, smoothNormalW, combDirW, gravityScale, timeVal);
    float3 localForce = dynForce + spatialFlutter;

    // Keep force mostly tangential/outward so fur bends over the skin without sinking into it.
    float normalPush = max(dot(localForce, smoothNormalW), -furLen * 0.35);
    float3 tangForce = localForce - smoothNormalW * dot(localForce, smoothNormalW);
    float3 clampedForce = tangForce + smoothNormalW * normalPush;

    float maxDisp = max(inst.shadingParams1.w * max(furLen, 1e-4), furLen * 0.25);
    float dispMag = length(clampedForce);
    if (dispMag > maxDisp) {
        clampedForce *= (maxDisp / dispMag);
    }

    float h2 = h * h;
    float combScale = furLen * combStrength;
    // Tapered outward normal anti-penetration bias for simplified Proxy meshes:
    // lifts root/undercoat chords cleanly above full-res opaqueDepth while fading out on bald rims & fur tips.
    float proxyBias = max(asfloat(inst.ranges.w), 0.0);
    float furMaskFade = smoothstep(0.12, 0.145, lengthWeight);
    float rootBias = min(proxyBias, furLen * 0.25) * furMaskFade * (1.0 - saturate(h));
    float3 offset = smoothNormalW * (furLen * h + rootBias) +
                    combDirW * (combScale * h2) +
                    clampedForce * h2;
    outWorldPos = baseWorldPos + offset;

    // Analytical derivative dP/dh gives the true curved hair strand tangent.
    float3 dPdh = smoothNormalW * max(furLen, 1e-4) +
                  combDirW * (2.0 * combScale * h) +
                  clampedForce * (2.0 * h);
    outHairTangent = sfSafeNormalize(dPdh, smoothNormalW);
}

// Optical-depth-preserving alpha compensation when adaptive LOD reduces active shell count.
float sfCompensateLodAlpha(float baseAlpha, float lodRatio)
{
    if (lodRatio <= 1.001) {
        return saturate(baseAlpha);
    }
    return 1.0 - pow(saturate(1.0 - saturate(baseAlpha)), min(lodRatio, 6.0));
}

// Procedural grazing-angle Silhouette Fin vertical fiber pattern.
void sfSampleFinDensity(
    ShellFurPassParams p,
    ShellFurInstanceGPU inst,
    float2 uv,
    float finArcCoord,
    float h,
    float arcFootprint,
    out float outCoverage,
    out float outVariation)
{
    float4 ldMap = sfSampleLengthDensityMap(p, inst, uv);
    float lenScale = max(ldMap.r, 0.05);
    float denScale = lerp(0.65, 1.35, ldMap.g);
    float curlScale = lerp(0.25, 1.75, ldMap.b);
    float covMask = ldMap.a;

    if (covMask <= 0.02 || h > lenScale) {
        outCoverage = 0.0;
        outVariation = 0.5;
        return;
    }

    float hLocal = saturate(h / lenScale);
    float density = max(inst.shellParams0.z, 8.0) * 0.26 * denScale;
    float strandRadius = clamp(inst.shellParams0.w, 0.08, 0.95) * lerp(0.82, 1.18, ldMap.g);
    float taperPower = max(inst.shellParams1.x, 0.15);
    float curlAmp = inst.shellParams1.w * curlScale;
    float curlFreq = inst.shellParams2.x;

    float s = finArcCoord * density;
    float aaWidth = clamp(arcFootprint * density * 0.75, 0.035, 0.40);
    float bestCov = 0.0;
    float bestVar = 0.5;

    // Two overlapping vertical fiber columns for rich silhouette breakup without periodic gaps.
    [unroll] for (int layer = 0; layer < 2; ++layer) {
        float shifted = s + float(layer) * 0.53;
        int cell = int(floor(shifted));
        float fracPos = shifted - floor(shifted) - 0.5;
        float2 rnd = sfHash22(int2(cell, layer * 97 + 13));
        float strandLen = lerp(0.58, 1.0, rnd.x);
        if (hLocal <= strandLen) {
            float hn = saturate(hLocal / max(strandLen, 0.05));
            float curlOffset = sin(hn * curlFreq + rnd.y * 6.2831853) * (curlAmp * 8.0 * hn);
            float center = (rnd.y - 0.5) * 0.34 + curlOffset;
            float dist = abs(fracPos - center);
            float halfW = strandRadius * 0.46 * pow(saturate(1.0 - hn * 0.96), taperPower);
            float cov = 1.0 - smoothstep(max(halfW - aaWidth, 0.0), halfW + aaWidth, dist);
            // Soft root anchor so fins seat invisibly onto the base mesh.
            cov *= smoothstep(0.0, 0.06, hLocal);
            if (cov > bestCov) {
                bestCov = cov;
                bestVar = rnd.y;
            }
        }
    }

    outCoverage = saturate(bestCov * covMask);
    outVariation = bestVar;
}

// Octahedral packing for unit vectors (16+16 bits per uint).
uint sfPackOctUnit(float3 n)
{
    n = sfSafeNormalize(n, float3(0.0, 1.0, 0.0));
    float invL1 = 1.0 / (abs(n.x) + abs(n.y) + abs(n.z) + 1e-12);
    float2 p = n.xy * invL1;
    if (n.z < 0.0) {
        float2 s = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    uint x = uint(round(saturate(p.x * 0.5 + 0.5) * 65535.0));
    uint y = uint(round(saturate(p.y * 0.5 + 0.5) * 65535.0));
    return (x & 0xFFFFu) | ((y & 0xFFFFu) << 16u);
}

float3 sfUnpackOctUnit(uint packed)
{
    float2 p = float2(float(packed & 0xFFFFu), float(packed >> 16u)) / 65535.0;
    p = p * 2.0 - 1.0;
    float3 n = float3(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return sfSafeNormalize(n, float3(0.0, 1.0, 0.0));
}

// Deterministic PCG / hash helpers for procedural fur strands & clumps.
uint sfHashU32(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float2 sfHash22(int2 cell)
{
    uint h0 = sfHashU32(asuint(cell.x) * 1664525u + asuint(cell.y) * 1013904223u + 374761393u);
    uint h1 = sfHashU32(h0 ^ 0x9e3779b9u);
    return float2(float(h0 & 0xFFFFFFu) / 16777216.0, float(h1 & 0xFFFFFFu) / 16777216.0);
}

float3 sfHash23(int2 cell)
{
    uint h0 = sfHashU32(asuint(cell.x) * 374761393u + asuint(cell.y) * 668265263u + 1442695041u);
    uint h1 = sfHashU32(h0 ^ 0x9e3779b9u);
    uint h2 = sfHashU32(h1 ^ 0x85ebca6bu);
    return float3(
        float(h0 & 0xFFFFFFu) / 16777216.0,
        float(h1 & 0xFFFFFFu) / 16777216.0,
        float(h2 & 0xFFFFFFu) / 16777216.0);
}

// Spatio-temporal golden-ratio interleaved gradient noise (blue-noise-like temporal distribution).
float sfTemporalNoise(uint2 pixel, uint frameIndex)
{
    float2 p = float2(pixel) + 5.588238 * float(frameIndex & 63u);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

struct ShellFurDensitySample
{
    float coverage;      // [0..1] anti-aliased strand cross-section coverage
    float strandHeight;  // [0..1] max normalized height of the hit strand
    float variation;     // [0..1] per-strand + per-clump random variation
    float clumpDensity;  // [0..1] local clump modulation
    float2 curlSlope;    // local tangent-plane curl direction perturbation
    float guardWeight;   // [0..1] 0 = dense plush undercoat, 1 = sparse protruding glossy guard hair
};

// Computes isotropic-clamped UV footprint from screen derivatives so grazing silhouette edges do not over-blur.
float sfComputeUvFootprint(float2 duvdx, float2 duvdy)
{
    float lx = length(duvdx);
    float ly = length(duvdy);
    float maxAxis = max(lx, ly);
    float minAxis = min(lx, ly);
    float area = sqrt(abs(duvdx.x * duvdy.y - duvdx.y * duvdy.x));
    return min(maxAxis, max(area * 1.45, minAxis * 1.55));
}

// Evaluates dual-frequency Undercoat + Guard Hair strand cross-section using exact 2x2 quadrant Voronoi
// with band-limited UV-derivative (ddx/ddy) analytical anti-flicker filtering.
ShellFurDensitySample sfSampleStrandCrossSection(
    ShellFurInstanceGPU inst,
    float2 uv,
    float h,
    float uvFootprint,
    float lenScale,
    float baseRadius,
    float curlAmp,
    float coverageMask,
    float2 clumpUvOffset,
    float3 clumpRand,
    float clumpDensity,
    float absNdv = 1.0)
{
    ShellFurDensitySample s;
    s.coverage = 0.0;
    s.strandHeight = 0.0;
    s.variation = 0.5;
    s.clumpDensity = clumpDensity;
    s.curlSlope = float2(0.0, 0.0);
    s.guardWeight = 0.0;

    if (h > lenScale + 0.02) {
        return s;
    }

    float strandDensity = max(inst.shellParams0.z, 1.0);
    float taperPower = max(inst.shellParams1.x, 0.15);
    float clumpStrength = saturate(inst.shellParams1.z);
    float curlFreq = inst.shellParams2.x;
    float guardStr = saturate(inst.guardFilterParams.x);
    float guardFreqRatio = clamp(inst.guardFilterParams.y, 0.15, 0.85);
    float uvFilterStr = clamp(inst.guardFilterParams.w, 0.0, 2.0);

    // 1. Apply pre-computed macro clump pull + helical micro-curl offset along height.
    float2 clumpedUv = uv + clumpUvOffset * (clumpStrength * (h * h) * 0.24);
    float curlPhase = h * curlFreq + clumpRand.x * 6.2831853;
    float sCurl, cCurl;
    sincos(curlPhase, sCurl, cCurl);
    float2 strandUv = clumpedUv + float2(cCurl, sCurl) * (curlAmp * 1.35 * h);
    float2 rawCurlSlope = float2(-sCurl, cCurl) * (curlAmp * curlFreq);

    // Dense undercoat base layer scales with local lenScale & coverageMask so bald spots cleanly expose base skin.
    float undercoatTop = 0.24 * lenScale;
    float undercoatFill = (lenScale > 0.08) ? smoothstep(undercoatTop, undercoatTop * 0.18, h) * coverageMask : 0.0;

    // 2. High-frequency Undercoat 2x2 quadrant Voronoi + UV-derivative band-limited anti-flicker filter.
    float ucCellFootprint = uvFootprint * strandDensity * uvFilterStr;
    float ucFilterT = (uvFilterStr > 1e-4) ? smoothstep(0.38, 1.85, ucCellFootprint) : 0.0;
    float clumpLenMod = lerp(1.0, 0.72 + 0.28 * clumpRand.y, clumpStrength);
    float ucHeightCap = lerp(1.0, 0.80, guardStr);
    float ucBaseRadius = clamp(baseRadius * lerp(1.0, 1.06, guardStr), 0.05, 0.96);

    float ucCov = 0.0;
    float ucStrandH = 0.0;
    float ucVar = 0.5;
    if (ucFilterT < 0.995) {
        float2 grid = strandUv * strandDensity;
        int2 gBase = int2(floor(grid));
        float2 gFrac = frac(grid);
        int2 qDir = int2(gFrac.x < 0.5 ? -1 : 1, gFrac.y < 0.5 ? -1 : 1);
        int2 offsets[4] = { int2(0, 0), int2(qDir.x, 0), int2(0, qDir.y), qDir };

        float minDist2 = 1e9;
        int2 bestCell = gBase;
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            int2 nOff = offsets[k];
            int2 cell = gBase + nOff;
            float2 cellPos = sfHash22(cell) * 0.56 + 0.22;
            float2 dVec = float2(nOff) + cellPos - gFrac;
            float d2 = dot(dVec, dVec);
            if (d2 < minDist2) {
                minDist2 = d2;
                bestCell = cell;
            }
        }
        float3 bestRand = sfHash23(bestCell);
        float dist = sqrt(minDist2);
        ucStrandH = clamp(lerp(0.34, ucHeightCap, pow(bestRand.x, 0.68)) * clumpLenMod * lenScale, 0.04, 1.0);
        ucVar = saturate(lerp(bestRand.y, clumpRand.z, 0.45));
        if (h < ucStrandH) {
            float relH = saturate(h / max(ucStrandH, 1e-4));
            float radius = ucBaseRadius * pow(saturate(1.0 - relH), taperPower);
            float aaWidth = clamp(uvFootprint * strandDensity * 0.55, 0.04, 0.32);
            ucCov = smoothstep(radius + aaWidth, max(radius - aaWidth, 0.0), dist) * coverageMask;
        }
    }
    if (ucFilterT > 0.005) {
        // Energy-conserving analytical area-averaged Voronoi coverage above Nyquist frequency (prevents distant sparkle/moire).
        // Accounts for grazing cylinder side-profile optical depth (1/N.V) so mid-far silhouettes fill seamlessly to fins.
        float ucMaxH = clamp(ucHeightCap * clumpLenMod * lenScale, 0.04, 1.0);
        float ucMinH = clamp(0.34 * clumpLenMod * lenScale, 0.03, ucMaxH);
        float normAboveMin = saturate((h - ucMinH) / max(ucMaxH - ucMinH, 1e-4));
        float survFrac = (h < ucMaxH) ? saturate(1.0 - pow(normAboveMin, 1.0 / 0.68)) : 0.0;
        float relHAvg = saturate(h / max(ucMaxH * 0.90, 1e-4));
        float avgRad = ucBaseRadius * pow(saturate(1.0 - relHAvg), taperPower);
        float effRad = avgRad + 0.095 * saturate(1.0 - relHAvg * 0.85);
        float grazingOpticalBoost = lerp(3.4, 1.0, smoothstep(0.08, 0.58, absNdv));
        float opticalDepth = 3.14159265 * effRad * effRad * survFrac * grazingOpticalBoost * 1.45;
        float avgAreaCov = saturate(1.0 - exp(-opticalDepth)) * coverageMask;
        ucCov = lerp(ucCov, avgAreaCov, ucFilterT);
        ucVar = lerp(ucVar, 0.5, ucFilterT * 0.85);
        ucStrandH = max(ucStrandH, ucMaxH * 0.85);
    }
    float2 ucCurlSlope = rawCurlSlope * (1.0 - ucFilterT * 0.85);

    // 3. Low-frequency sparse protruding Guard Hairs (longer, sleeker, tighter specular & sunlit rim halo).
    float gCov = 0.0;
    float gStrandH = 0.0;
    float gVar = 0.5;
    float gFilterWeight = 1.0;
    float2 gCurlSlope = float2(0.0, 0.0);
    if (guardStr > 0.001 && h > undercoatTop * 0.25) {
        float guardDensity = max(strandDensity * guardFreqRatio, 1.0);
        // Guard hairs are stiffer than undercoat: gentler clump pull & micro-curl, irrational phase offset to avoid alignment.
        float2 gClumpedUv = uv + clumpUvOffset * (clumpStrength * (h * h) * 0.16);
        float2 gStrandUv = gClumpedUv + float2(cCurl, sCurl) * (curlAmp * 0.95 * h);
        float gCellFootprint = uvFootprint * guardDensity * uvFilterStr;
        float gFilterT = (uvFilterStr > 1e-4) ? smoothstep(0.38, 1.85, gCellFootprint) : 0.0;
        float spawnProb = lerp(0.22, 0.52, guardStr);
        float gBaseRadius = clamp(baseRadius * 0.82, 0.04, 0.90);

        if (gFilterT < 0.995) {
            float2 gGrid = gStrandUv * guardDensity + float2(17.31, 43.87);
            int2 gb = int2(floor(gGrid));
            float2 gf = frac(gGrid);
            int2 gq = int2(gf.x < 0.5 ? -1 : 1, gf.y < 0.5 ? -1 : 1);
            int2 goff[4] = { int2(0, 0), int2(gq.x, 0), int2(0, gq.y), gq };

            float gMinD2 = 1e9;
            int2 gBest = gb;
            [unroll] for (uint k = 0u; k < 4u; ++k) {
                int2 nOff = goff[k];
                int2 cell = gb + nOff;
                float2 cellPos = sfHash22(cell + int2(71, 137)) * 0.56 + 0.22;
                float2 dVec = float2(nOff) + cellPos - gf;
                float d2 = dot(dVec, dVec);
                if (d2 < gMinD2) {
                    gMinD2 = d2;
                    gBest = cell;
                }
            }
            float3 gRand = sfHash23(gBest + int2(71, 137));
            if (gRand.z < spawnProb) {
                float gDist = sqrt(gMinD2);
                gStrandH = clamp(lerp(0.68, 1.0, pow(gRand.x, 0.52)) * clumpLenMod * lenScale, 0.10, 1.0);
                gVar = saturate(lerp(gRand.y, clumpRand.z, 0.35));
                if (h < gStrandH) {
                    float gRelH = saturate(h / max(gStrandH, 1e-4));
                    float gRad = gBaseRadius * pow(saturate(1.0 - gRelH), taperPower * 0.78);
                    float gAa = clamp(uvFootprint * guardDensity * 0.55, 0.035, 0.30);
                    gCov = smoothstep(gRad + gAa, max(gRad - gAa, 0.0), gDist) * coverageMask * guardStr;
                }
            }
        }
        if (gFilterT > 0.005) {
            float gMaxH = clamp(clumpLenMod * lenScale, 0.10, 1.0);
            float gMinH = clamp(0.68 * clumpLenMod * lenScale, 0.08, gMaxH);
            float gNorm = saturate((h - gMinH) / max(gMaxH - gMinH, 1e-4));
            float gSurv = (h < gMaxH) ? (spawnProb * saturate(1.0 - pow(gNorm, 1.0 / 0.52))) : 0.0;
            float gRelAvg = saturate(h / max(gMaxH * 0.92, 1e-4));
            float gAvgRad = gBaseRadius * pow(saturate(1.0 - gRelAvg), taperPower * 0.78);
            float gEffRad = gAvgRad + 0.075 * saturate(1.0 - gRelAvg * 0.85);
            float gGrazingBoost = lerp(2.8, 1.0, smoothstep(0.08, 0.58, absNdv));
            float gOptDepth = 3.14159265 * gEffRad * gEffRad * gSurv * gGrazingBoost * 1.25;
            float gAvgCov = saturate(1.0 - exp(-gOptDepth)) * coverageMask * guardStr;
            gCov = lerp(gCov, gAvgCov, gFilterT);
            gVar = lerp(gVar, 0.55, gFilterT * 0.85);
            gStrandH = max(gStrandH, gMaxH);
        }
        gFilterWeight = lerp(1.0, spawnProb, gFilterT);
        gCurlSlope = rawCurlSlope * (0.70 * (1.0 - gFilterT * 0.85));
    }

    float totalStrandCov = max(ucCov, gCov);
    s.coverage = max(totalStrandCov, undercoatFill);
    s.strandHeight = max(ucStrandH, gStrandH);
    s.guardWeight = (totalStrandCov > 1e-4)
        ? saturate((gCov * gFilterWeight) / max(gCov + ucCov * 0.70, 1e-4))
        : 0.0;
    s.variation = lerp(ucVar, gVar, s.guardWeight);
    s.curlSlope = lerp(ucCurlSlope, gCurlSlope, s.guardWeight);
    return s;
}

void sfEvaluateMacroClump(
    ShellFurInstanceGPU inst,
    float2 uv,
    out float2 outClumpUvOffset,
    out float3 outClumpRand,
    out float outClumpDensity)
{
    float clumpScale = max(inst.shellParams1.y, 1.0);
    float2 clumpGrid = uv * clumpScale;
    int2 cBase = int2(floor(clumpGrid));
    float2 cFrac = frac(clumpGrid);
    int2 qDir = int2(cFrac.x < 0.5 ? -1 : 1, cFrac.y < 0.5 ? -1 : 1);
    int2 offsets[4] = { int2(0, 0), int2(qDir.x, 0), int2(0, qDir.y), qDir };

    float bestClumpDist2 = 1e9;
    float2 bestClumpDelta = float2(0.0, 0.0);
    int2 bestClumpCell = cBase;
    [unroll] for (uint k = 0u; k < 4u; ++k) {
        int2 neighbor = offsets[k];
        int2 cell = cBase + neighbor;
        float2 jitter = sfHash22(cell) * 0.56 + 0.22;
        float2 delta = float2(neighbor) + jitter - cFrac;
        float d2 = dot(delta, delta);
        if (d2 < bestClumpDist2) {
            bestClumpDist2 = d2;
            bestClumpDelta = delta;
            bestClumpCell = cell;
        }
    }
    outClumpUvOffset = bestClumpDelta / clumpScale;
    outClumpRand = sfHash23(bestClumpCell);
    outClumpDensity = saturate(1.0 - sqrt(bestClumpDist2) * 0.45);
}

// Evaluates dual-scale 2x2 exact Voronoi Clump + Strand cross-section at (uv, h), modulated by Bindless lengthDensityMap.
ShellFurDensitySample sfSampleFurDensity(ShellFurPassParams p, ShellFurInstanceGPU inst, float2 uv, float h, float uvFootprint)
{
    ShellFurDensitySample s;
    s.coverage = 0.0;
    s.strandHeight = 0.0;
    s.variation = 0.5;
    s.clumpDensity = 1.0;
    s.curlSlope = float2(0.0, 0.0);
    s.guardWeight = 0.0;

    float4 ldMask = sfSampleLengthDensityMap(p, inst, uv);
    float lenScale = saturate(ldMask.r);
    float coverageMask = saturate(ldMask.a);
    if (coverageMask <= 0.04 || lenScale <= 0.02 || h > lenScale + 0.02) {
        return s;
    }
    if (lenScale > 0.08 && h <= lenScale * 0.043 && coverageMask >= 0.95) {
        s.coverage = coverageMask;
        s.strandHeight = lenScale;
        s.variation = 0.5;
        s.clumpDensity = 1.0;
        return s;
    }

    float densScale = saturate(ldMask.g);
    float curlScale = lerp(0.25, 1.75, saturate(ldMask.b));
    float baseRadius = clamp(inst.shellParams0.w * lerp(0.42, 1.28, densScale), 0.05, 0.96);
    float curlAmp = inst.shellParams1.w * curlScale;

    float2 clumpUvOffset;
    float3 clumpRand;
    float clumpDensity;
    sfEvaluateMacroClump(inst, uv, clumpUvOffset, clumpRand, clumpDensity);
    return sfSampleStrandCrossSection(
        inst, uv, h, uvFootprint, lenScale, baseRadius, curlAmp, coverageMask,
        clumpUvOffset, clumpRand, clumpDensity);
}

// Grazing-Adaptive Inter-Shell Micro-Parallax: evaluates lengthDensityMap & macro-clump ONCE,
// and scales parallax sub-steps by grazing angle (0 steps at front-facing N.V >= 0.72, full steps at silhouette).
ShellFurDensitySample sfSampleFurWithMicroParallax(
    ShellFurPassParams p,
    ShellFurInstanceGPU inst,
    float2 baseUv,
    float h,
    float dh,
    float3 viewDirW,
    float3 normalW,
    float3 tangentW,
    float3 bitangentW,
    float uvFootprint,
    out float outHitHeight)
{
    outHitHeight = h;
    ShellFurDensitySample emptySample;
    emptySample.coverage = 0.0;
    emptySample.strandHeight = 0.0;
    emptySample.variation = 0.5;
    emptySample.clumpDensity = 1.0;
    emptySample.curlSlope = float2(0.0, 0.0);
    emptySample.guardWeight = 0.0;

    float4 ldMask = sfSampleLengthDensityMap(p, inst, baseUv);
    float lenScale = saturate(ldMask.r);
    float coverageMask = saturate(ldMask.a);
    if (coverageMask <= 0.04 || lenScale <= 0.02 || h > lenScale + dh * 0.5 + 0.02) {
        return emptySample;
    }

    // Fast-path: deep inside solid undercoat (smoothstep == 1.0), skip dual-scale Voronoi & micro-parallax ALU cleanly.
    if (lenScale > 0.08 && h <= lenScale * 0.043 && coverageMask >= 0.95) {
        emptySample.coverage = coverageMask;
        emptySample.strandHeight = lenScale;
        emptySample.variation = 0.5;
        emptySample.clumpDensity = 1.0;
        return emptySample;
    }

    float densScale = saturate(ldMask.g);
    float curlScale = lerp(0.25, 1.75, saturate(ldMask.b));
    float baseRadius = clamp(inst.shellParams0.w * lerp(0.42, 1.28, densScale), 0.05, 0.96);
    float curlAmp = inst.shellParams1.w * curlScale;

    float2 clumpUvOffset;
    float3 clumpRand;
    float clumpDensity;
    sfEvaluateMacroClump(inst, baseUv, clumpUvOffset, clumpRand, clumpDensity);

    float absNdv = abs(dot(normalW, viewDirW));
    ShellFurDensitySample best = sfSampleStrandCrossSection(
        inst, baseUv, h, uvFootprint, lenScale, baseRadius, curlAmp, coverageMask,
        clumpUvOffset, clumpRand, clumpDensity, absNdv);

    int maxSteps = clamp(int(round(inst.shellParams2.z)), 0, 4);
    int steps = (absNdv >= 0.72) ? 0 : ((absNdv >= 0.45) ? min(maxSteps, 1) : maxSteps);
    if (steps <= 0 || best.coverage > 0.92) {
        return best;
    }

    float ndv = max(absNdv, 0.18);
    float furLen = max(inst.shellParams0.x, 1e-4);
    float2 viewTS = float2(dot(tangentW, viewDirW), dot(bitangentW, viewDirW));
    float2 uvPerUnitH = clamp((viewTS / ndv) * (furLen * 0.65), float2(-0.08, -0.08), float2(0.08, 0.08));

    [unroll] for (int i = 1; i <= 4; ++i) {
        if (i > steps) { break; }
        float fracStep = (float(i) / float(steps + 1)) - 0.5;
        float subH = clamp(h + fracStep * dh, 0.002, 1.0);
        float2 subUv = baseUv - uvPerUnitH * (fracStep * dh);
        ShellFurDensitySample cand = sfSampleStrandCrossSection(
            inst, subUv, subH, uvFootprint, lenScale, baseRadius, curlAmp, coverageMask,
            clumpUvOffset, clumpRand, clumpDensity, absNdv);
        if (cand.coverage > best.coverage) {
            best = cand;
            outHitHeight = subH;
        }
    }
    return best;
}

// Environment IBL helpers matching Metallic's EnvironmentLightingSubsystem equirectangular convention.
float3 sfRotateEnvDir(float3 dir, float radians)
{
    float s = sin(radians);
    float c = cos(radians);
    return float3(c * dir.x - s * dir.z, dir.y, s * dir.x + c * dir.z);
}

float2 sfEnvDirToUv(float3 dir)
{
    float3 d = sfSafeNormalize(dir, float3(0.0, 1.0, 0.0));
    float u = atan2(d.z, d.x) / (2.0 * kShellFurPi) + 0.5;
    float v = acos(clamp(d.y, -1.0, 1.0)) * kShellFurInvPi;
    return float2(u, v);
}

float3 sfEvaluateEnvDiffuseIBL(ShellFurPassParams p, float3 worldNormal)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) {
        return float3(0.0);
    }
    float3 localN = sfRotateEnvDir(sfSafeNormalize(worldNormal, float3(0.0, 1.0, 0.0)), p.envParams.y);
    SH::L2RGB sh;
    [unroll] for (uint i = 0u; i < 9u; ++i) {
        sh.c[i] = p.envIrradianceSH.load(i).rgb;
    }
    return max(SH::evaluate(sh, localN), float3(0.0)) * p.envParams.x;
}

float3 sfEvaluateEnvSpecularIBL(ShellFurPassParams p, float3 worldDir, float roughness)
{
    if (p.hasEnvIBL == 0u || p.hasEnvPrefilteredTex == 0u || p.envParams.x <= 0.0) {
        return float3(0.0);
    }
    float3 localD = sfRotateEnvDir(sfSafeNormalize(worldDir, float3(0.0, 1.0, 0.0)), p.envParams.y);
    float2 uv = sfEnvDirToUv(localD);
    float mipF = clamp(roughness * float(kShellFurEnvFilterLayers - 1u), 0.0, float(kShellFurEnvFilterLayers - 1u));
    uint mip0 = uint(floor(mipF));
    uint mip1 = min(mip0 + 1u, kShellFurEnvFilterLayers - 1u);
    float fracMip = mipF - float(mip0);
    Texture2DArray<float4> tex = resolveUniform(p.envPrefilteredTex);
    SamplerState samp = resolveUniform(p.envPrefilteredSampler);
    float3 c0 = max(tex.SampleLevel(samp, float3(uv, float(mip0)), 0.0).rgb, float3(0.0));
    float3 c1 = max(tex.SampleLevel(samp, float3(uv, float(mip1)), 0.0).rgb, float3(0.0));
    return lerp(c0, c1, fracMip) * p.envParams.x * p.envParams.z;
}

float4 sfLumenSh1Basis(float3 dirMetallic)
{
    // LumenTranslucencyVolume stores SH1 on UE axes: Metallic (-Z, X, Y) -> UE (X, Y, Z).
    float3 dUE = float3(-dirMetallic.z, dirMetallic.x, dirMetallic.y);
    return float4(0.282095, -0.488603 * dUE.y, 0.488603 * dUE.z, -0.488603 * dUE.x);
}

float3 sfSampleLumenTranslucencyGI(ShellFurPassParams p, float2 screenUv, float viewDepthM, float3 normalW)
{
    float giIntensity = p.lumenGiParams.y;
    if (p.hasLumenGi == 0u || giIntensity <= 0.0) {
        return float3(0.0);
    }
    float viewDepthCm = max(viewDepthM * 100.0, 0.0);
    float slice = log2(max(viewDepthCm * p.lumenGiGridZ.x + p.lumenGiGridZ.y, 1.0)) * p.lumenGiGridZ.z;
    float maxSlice = max(p.lumenGiGridZ.w - 0.5, 0.0);
    float z = clamp(slice, 0.0, maxSlice) / max(p.lumenGiParams.x, 1.0);
    float3 volumeUv = float3(saturate(screenUv), z);

    SamplerState giSampler = resolveUniform(p.lumenGiSampler);
    float3 ambient = max(resolveUniform(p.lumenGiAmbient).SampleLevel(giSampler, volumeUv, 0.0).rgb, float3(0.0));
    float3 directional = resolveUniform(p.lumenGiDirectional).SampleLevel(giSampler, volumeUv, 0.0).rgb;

    Metallic.Lumen.LumenTranslucencyVolumeSH sh = Metallic.Lumen::decodeLumenTranslucencyVolumeSH(ambient, directional);

    // Cosine-convolved L1 diffuse transfer (l0 = pi, l1 = 2*pi/3); 4.0 restores physical irradiance.
    float3 n = sfSafeNormalize(normalW, float3(0.0, 1.0, 0.0));
    float4 transfer = sfLumenSh1Basis(n) *
        float4(kShellFurPi, 2.0 * kShellFurPi / 3.0, 2.0 * kShellFurPi / 3.0, 2.0 * kShellFurPi / 3.0);
    float3 irradiance = max(float3(dot(sh.red, transfer), dot(sh.green, transfer), dot(sh.blue, transfer)) * 4.0, float3(0.0));
    return irradiance * giIntensity;
}

// Converts Reversed-Z hardware depth [0..1] to linear camera view depth in meters (0 = sky/far).
float sfLinearizeReversedZ(ShellFurCamera cam, float z)
{
    if (z <= 1e-6 || !isfinite(z)) {
        return 0.0;
    }
    float zNear = max(cam.eyeNear.w, 1e-4);
    float zFar = max(cam.forwardFar.w, zNear + 1e-3);
    if (cam.rightTan.w < 0.0) {
        return max(zFar - z * (zFar - zNear), zNear);
    }
    return (zNear * zFar) / max(z * (zFar - zNear) + zNear, 1e-6);
}

// Lightweight Screen-Space Indirect Color Bounce + Contact AO (SS-FurBounce) from the half-res RGBA16F
// opaqueColor + linearDepth mip pyramid. Uses 8 taps in O(1) Hybrid Core / Deferred lighting and 2 height-rotated
// taps in multi-layer Alpha-Tip / Fins so translucent stacks integrate the full hemisphere cleanly.
void sfEvaluateScreenSpaceBounce(
    ShellFurPassParams p,
    ShellFurCamera cam,
    float3 worldPos,
    float3 N,
    float2 screenUv,
    float viewDepthM,
    float h,
    bool fullQuality,
    out float3 outBounceFrontIrradiance,
    out float3 outBounceBackIrradiance,
    out float outAmbientVisibility)
{
    outBounceFrontIrradiance = float3(0.0);
    outBounceBackIrradiance = float3(0.0);
    outAmbientVisibility = 1.0;

    float bounceStrength = max(p.ssBounceParams.x, 0.0);
    float contactAoStrength = saturate(p.ssBounceParams.y);
    if (p.hasSsBounce == 0u || p.ssBounceMipCount == 0u || (bounceStrength <= 0.0 && contactAoStrength <= 0.0)) {
        return;
    }

    bool isOrtho = (cam.rightTan.w < 0.0);
    float halfH = isOrtho ? (-cam.rightTan.w) : (max(viewDepthM, cam.eyeNear.w) * cam.rightTan.w);
    float aspect = max(cam.upAspect.w, 1e-3);
    float radiusM = max(p.ssBounceParams.z, 0.05);
    float maxRadiance = max(p.ssBounceParams.w, 0.5);

    float uvRadY = clamp(radiusM / max(2.0 * halfH, 1e-3), 0.018, 0.28);
    float2 uvRad = float2(uvRadY / aspect, uvRadY);

    // Project world macro normal into Vulkan screen UV (+right -> +u, +up -> -v).
    float2 nScreen = float2(dot(N, cam.rightTan.xyz), -dot(N, cam.upAspect.xyz));
    float nScreenLen = length(nScreen);
    float2 nScreenDir = (nScreenLen > 1e-4) ? (nScreen / nScreenLen) : float2(0.0, 0.0);

    // 4 inner-ring + 4 outer-ring golden-angle taps (paired 0+4, 1+5, 2+6, 3+7 for 2-tap Alpha-Tip rotation).
    static const float2 kDirs[8] = {
        float2( 0.9238795,  0.3826834),
        float2(-0.3826834,  0.9238795),
        float2(-0.9238795, -0.3826834),
        float2( 0.3826834, -0.9238795),
        float2( 0.7071068, -0.7071068),
        float2( 0.7071068,  0.7071068),
        float2(-0.7071068,  0.7071068),
        float2(-0.7071068, -0.7071068),
    };

    float maxMip = float(max(int(p.ssBounceMipCount) - 1, 0));
    float innerMip = clamp(maxMip * 0.42, 0.5, maxMip);
    float outerMip = clamp(maxMip * 0.80, innerMip, maxMip);

    Texture2D<float4> bounceTex = resolveUniform(p.ssBouncePyramid);
    SamplerState bounceSamp = resolveUniform(p.ssBounceSampler);

    // O(1) Hybrid Core evaluates all 8 hemisphere taps; multi-layer Alpha-Tip / Fins evaluate 1 height-rotated tap
    // so 8-10 translucent layers naturally integrate the full 8-tap hemisphere at ~0.35 ms total GPU cost.
    uint startIdx = fullQuality ? 0u : (uint(h * 19.0) & 7u);
    uint tapCount = fullQuality ? 8u : 1u;

    float3 bounceFrontSum = float3(0.0);
    float3 bounceBackSum = float3(0.0);
    float occSum = 0.0;

    for (uint ti = 0u; ti < tapCount; ++ti) {
        uint idx = (startIdx + ti) & 7u;
        bool isOuter = (idx >= 4u);
        float ringR = isOuter ? 0.86 : 0.34;
        float mip = isOuter ? outerMip : innerMip;

        float2 sampleDir = kDirs[idx] * ringR + nScreenDir * (0.28 * ringR * nScreenLen);
        float2 sampleUv = screenUv + sampleDir * uvRad;

        if (sampleUv.x < 0.004 || sampleUv.x > 0.996 || sampleUv.y < 0.004 || sampleUv.y > 0.996) {
            continue;
        }

        float4 cd = bounceTex.SampleLevel(bounceSamp, sampleUv, mip);
        float sampleDepthM = cd.a;
        if (sampleDepthM <= 1e-4 || !isfinite(sampleDepthM)) {
            continue;
        }

        float2 ndc = sampleUv * 2.0 - 1.0;
        float sHalfH = isOrtho ? (-cam.rightTan.w) : (sampleDepthM * cam.rightTan.w);
        float sHalfW = sHalfH * aspect;
        float3 samplePosW =
            cam.eyeNear.xyz +
            cam.forwardFar.xyz * sampleDepthM +
            cam.rightTan.xyz * (ndc.x * sHalfW) -
            cam.upAspect.xyz * (ndc.y * sHalfH);

        float3 delta = samplePosW - worldPos;
        float dist = length(delta);
        if (dist <= 0.008 || dist >= radiusM * 1.65) {
            continue;
        }

        float3 dir = delta / dist;
        float ndd = dot(N, dir);

        // 1. Front-hemisphere contact occlusion (nearby wooden shelves & tight crevices strictly in front of tangent plane).
        float occDist = saturate(1.0 - dist / (radiusM * 0.80)) * smoothstep(0.008, 0.024, dist);
        float occ = saturate((ndd - 0.10) / 0.90) * occDist;
        occSum += occ;

        // 2. Energy-conserving bounce from neighboring surfaces (attenuates ultra-tight <4cm self-folds so chin creases stay grounded).
        float nearMask = smoothstep(0.028, 0.085, dist);
        float farFalloff = pow(saturate(1.0 - dist / (radiusM * 1.65)), 1.35);
        float distW = nearMask * farFalloff;
        float3 sampleRad = min(max(cd.rgb, float3(0.0)), float3(maxRadiance));

        float frontCos = saturate((ndd + 0.22) / 1.22);
        float backCos = saturate((-ndd + 0.25) / 1.25);
        bounceFrontSum += sampleRad * (distW * frontCos);
        bounceBackSum += sampleRad * (distW * backCos);
    }

    float invN = 1.0 / float(tapCount);
    float avgOcc = saturate(occSum * invN * 2.6);
    outAmbientVisibility = saturate(1.0 - contactAoStrength * avgOcc);
    // Diffuse bounce energy conservation (~0.58 average hemisphere reflectance) prevents crevice over-brightening.
    outBounceFrontIrradiance = (bounceFrontSum * invN) * (kShellFurPi * 0.58 * bounceStrength);
    outBounceBackIrradiance = (bounceBackSum * invN) * (kShellFurPi * 0.45 * bounceStrength);
}

// 4-tap rotated world-space PCF (used in O(1) Deferred/Hybrid Core) or 1-tap shell-height-rotated PCF
// (used in multi-layer Alpha-Tip where 8-10 stacked translucent shells integrate a soft penumbra automatically).
float sfSampleDirectionalWorldShadowPCF(VirtualShadowMapWorldFace face, float3 shadowPos, float3 wi, float radiusMeters, float h, bool full4Tap)
{
    float3 refAxis = (abs(wi.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 uAxis = sfSafeNormalize(cross(refAxis, wi), float3(1.0, 0.0, 0.0));
    float3 vAxis = cross(wi, uAxis);
    static const float2 kOffsets[4] = {
        float2( 0.9238795,  0.3826834),
        float2(-0.3826834,  0.9238795),
        float2(-0.9238795, -0.3826834),
        float2( 0.3826834, -0.9238795),
    };
    if (!full4Tap) {
        uint tap = uint(h * 19.0) & 3u;
        float3 p = shadowPos + (uAxis * kOffsets[tap].x + vAxis * kOffsets[tap].y) * radiusMeters;
        return sampleDirectionalVirtualShadowMap(face, p);
    }
    float sum = 0.0;
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        float3 p = shadowPos + (uAxis * kOffsets[i].x + vAxis * kOffsets[i].y) * radiusMeters;
        sum += sampleDirectionalVirtualShadowMap(face, p);
    }
    return sum * 0.25;
}

float sfSampleLocalWorldShadowPCF(VirtualShadowMapWorldFace face, float3 shadowPos, float3 wi, float radiusMeters, float h, bool full4Tap)
{
    float3 refAxis = (abs(wi.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 uAxis = sfSafeNormalize(cross(refAxis, wi), float3(1.0, 0.0, 0.0));
    float3 vAxis = cross(wi, uAxis);
    static const float2 kOffsets[4] = {
        float2( 0.9238795,  0.3826834),
        float2(-0.3826834,  0.9238795),
        float2(-0.9238795, -0.3826834),
        float2( 0.3826834, -0.9238795),
    };
    if (!full4Tap) {
        uint tap = uint(h * 19.0) & 3u;
        float3 p = shadowPos + (uAxis * kOffsets[tap].x + vAxis * kOffsets[tap].y) * radiusMeters;
        return sampleLocalVirtualShadowMap(face, p);
    }
    float sum = 0.0;
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        float3 p = shadowPos + (uAxis * kOffsets[i].x + vAxis * kOffsets[i].y) * radiusMeters;
        sum += sampleLocalVirtualShadowMap(face, p);
    }
    return sum * 0.25;
}

// Analytical directional self-shadowing through remaining upper fur thickness (1 - h).
float sfComputeDirectionalSelfShadow(
    ShellFurInstanceGPU inst,
    float h,
    float3 macroNormalW,
    float3 lightDirW)
{
    float density = inst.shadingParams1.x;
    float ndl = dot(macroNormalW, lightDirW);
    float cosPath = max(ndl, 0.16);
    float opticalDepth = density * saturate(1.0 - h) / cosPath;
    float transmittance = exp(-opticalDepth);
    // Soft wrap terminator so fur catches grazing light naturally.
    float wrapNdl = saturate((ndl + 0.35) / 1.35);
    return transmittance * lerp(0.28, 1.0, wrapNdl);
}

// Dual-lobe Kajiya-Kay + Estevez-Kulla Charlie sheen approximation for short velvet/animal fur.
float3 sfEvalKajiyaKayFuzz(
    float3 albedo,
    float3 tangentW,
    float3 normalW,
    float3 wi,
    float3 wo,
    float roughness,
    float backscatterStrength,
    float h)
{
    float tDotL = dot(tangentW, wi);
    float tDotV = dot(tangentW, wo);
    float sinTL = sqrt(max(1.0 - tDotL * tDotL, 0.0));
    float sinTV = sqrt(max(1.0 - tDotV * tDotV, 0.0));

    // Hair diffuse (Kajiya-Kay cylindrical sine term blended with soft macro wrap).
    float ndlWrap = saturate((dot(normalW, wi) + 0.45) / 1.45);
    float3 diffuse = albedo * kShellFurInvPi * lerp(ndlWrap, sinTL, 0.55);

    // Primary specular (cuticle shifted toward root) + secondary tinted specular.
    float3 t1 = sfSafeNormalize(tangentW + normalW * (-0.06), tangentW);
    float3 t2 = sfSafeNormalize(tangentW + normalW * (0.09), tangentW);
    float3 hVec = sfSafeNormalize(wi + wo, normalW);
    float sinTH1 = sqrt(max(1.0 - dot(t1, hVec) * dot(t1, hVec), 0.0));
    float sinTH2 = sqrt(max(1.0 - dot(t2, hVec) * dot(t2, hVec), 0.0));

    float exp1 = lerp(96.0, 12.0, roughness);
    float exp2 = lerp(42.0, 6.0, roughness);
    float spec1 = pow(sinTH1, exp1) * (0.14 * (1.0 - 0.5 * roughness));
    float spec2 = pow(sinTH2, exp2) * (0.24 * (1.0 - 0.35 * roughness));

    // Grazing microfiber Charlie-like sheen for velvet rim glow.
    float ndv = saturate(dot(normalW, wo));
    float sheen = pow(1.0 - ndv, 3.0) * (0.18 + 0.32 * h) * (0.35 + 0.65 * saturate(dot(normalW, wi) + 0.3));

    // Forward rim / TT backlighting when light comes behind the fur silhouette.
    float rimBack = pow(saturate(dot(-wo, wi)), 3.0) * (0.25 + 0.75 * h) * backscatterStrength;

    return diffuse + float3(spec1) + albedo * (spec2 + sheen + rimBack * 0.45);
}

// Physically-based RTXCR Far-Field Marschner BCSDF (Eugene d'Eon 2022 R/TT/TRT + diffuse extension).
float3 sfEvalRTXCRFarField(
    float3 albedo,
    float3 tangentW,
    float3 normalW,
    float3 wi,
    float3 wo,
    float roughness,
    float azimuthalRoughness,
    float backscatterStrength,
    float h)
{
    Metallic.RTXCR.HairInteractionSurface surf;
    surf.incidentRayDirection = -wo;
    surf.shadingNormal = normalW;
    surf.tangent = tangentW;

    Metallic.RTXCR.HairMaterialInteractionBCSDF bcsdf;
    bcsdf.diffuseReflectionTint = albedo;
    bcsdf.diffuseReflectionWeight = lerp(0.58, 0.28, h); // Richer undercoat diffuse near root, crisper fiber sheen at tip
    bcsdf.roughness = clamp(roughness, 0.08, 0.95);
    bcsdf.absorptionCoefficient = Metallic.RTXCR.absorptionCoefficientFromColor(
        clamp(albedo, float3(0.015), float3(0.98)),
        clamp(azimuthalRoughness, 0.1, 0.95));
    bcsdf.ior = 1.55;
    bcsdf.cuticleAngle = radians(2.5);

    float3 fiberBsdf = float3(0.0);
    float3 diffuseBsdf = float3(0.0);
    float pdf = 0.0;
    Metallic.RTXCR.hairFarFieldBCSDFEval(surf, bcsdf, wi, wo, fiberBsdf, diffuseBsdf, pdf);

    // Clamp extreme grazing spikes and add smooth fur rim transmission.
    float3 clampedFiber = min(max(fiberBsdf, float3(0.0)), float3(12.0));
    float3 clampedDiff = min(max(diffuseBsdf, float3(0.0)), float3(4.0));
    float rimBack = pow(saturate(dot(-wo, wi)), 3.0) * (0.2 + 0.8 * h) * backscatterStrength;
    return clampedFiber + clampedDiff + albedo * (rimBack * 0.25);
}

// Full physically-based Shell-Fur shading shared by Deferred Lighting Compute & Forward Alpha-Blend Fragment.
float3 sfEvaluateShading(
    ShellFurPassParams p,
    ShellFurInstanceGPU inst,
    float3 worldPos,
    float3 macroNormalW,
    float3 hairTangentW,
    float2 uv,
    float h,
    float strandVariation,
    float2 screenUv,
    float viewDepthM,
    float guardWeight = 0.0,
    bool fullShadowPcf = true)
{
    ShellFurCamera cam = p.camera.load(0);
    float3 wo = sfSafeNormalize(cam.eyeNear.xyz - worldPos, float3(0.0, 0.0, 1.0));
    float3 N = sfSafeNormalize(macroNormalW, float3(0.0, 1.0, 0.0));
    float3 T = sfSafeNormalize(hairTangentW, N);

    // Root-to-tip color gradient modulated by optional Bindless colorTintMap (fur markings/stripes) + strand variation.
    float colorT = pow(saturate(h), max(inst.rootColorCurve.w, 0.1));
    float3 proceduralAlbedo = lerp(inst.rootColorCurve.rgb, inst.tipColorVariation.rgb, colorT);
    float4 tintSample = sfSampleColorTintMap(p, inst, uv);
    float tintWeight = saturate(tintSample.a * inst.shadingParams1.z);
    float3 mappedRoot = tintSample.rgb * 0.38;
    float3 mappedTip = min(tintSample.rgb * 1.18, float3(0.98));
    float3 mappedAlbedo = lerp(mappedRoot, mappedTip, colorT);
    float3 baseAlbedo = lerp(proceduralAlbedo, mappedAlbedo, tintWeight);
    float varScale = 1.0 + (strandVariation * 2.0 - 1.0) * inst.tipColorVariation.w;
    float3 albedo = max(baseAlbedo * varScale, float3(0.005));

    // Dual-frequency Undercoat vs Guard Hair optical differentiation:
    // protruding guard hairs catch brighter warm tip sheen, tighter glossy cuticle specular, and stronger backlit halo.
    float gW = saturate(guardWeight);
    float guardStr = saturate(inst.guardFilterParams.x);
    float guardTipSheen = gW * saturate(inst.guardFilterParams.z) * smoothstep(0.22, 0.95, h);
    albedo = lerp(albedo, min(albedo * 1.18 + float3(0.024, 0.019, 0.012), float3(0.98)), guardTipSheen);

    float baseRough = clamp(inst.shadingParams0.x * lerp(1.0, 1.06, guardStr), 0.06, 0.95);
    float roughness = clamp(lerp(baseRough, max(inst.shadingParams0.x * 0.65, 0.08), gW), 0.06, 0.95);
    float azRoughness = clamp(lerp(inst.shadingParams0.y, max(inst.shadingParams0.y * 0.78, 0.08), gW), 0.08, 0.95);
    float aoHeight = lerp(inst.shadingParams0.z, 1.0, pow(saturate(h), max(inst.shadingParams0.w, 0.1)));
    float backscatter = inst.shadingParams1.y * lerp(0.94, 1.48, gW);
    uint shadingModel = inst.modeFlags.z;

    if (p.debugView == 1u) {
        return float3(h, h * h, 1.0 - h);
    }
    if (p.debugView == 2u) {
        return T * 0.5 + 0.5;
    }

    float3 directRadiance = float3(0.0);
    float avgSelfShadow = 0.0;
    float lightWeightSum = 0.0;

    // 1. Real-time scene lights (Sun/Moon/Point/Spot/Rect) with 3D World VSM + Directional Self-Shadow.
    uint lightCount = min(p.sceneLightCount, kShellFurMaxSceneLights);
    for (uint li = 0u; li < lightCount; ++li) {
        ShellFurSceneLight L = p.sceneLights.load(li);
        uint lightType = uint(L.directionType.w + 0.5);
        float3 wi = float3(0.0, 1.0, 0.0);
        float3 radiance = L.colorShadow.rgb;
        float shadow = 1.0;

        if (lightType == 0u) {
            // Directional light (directionType.xyz is emitted direction).
            wi = sfSafeNormalize(-L.directionType.xyz, float3(0.0, 1.0, 0.0));
            if (p.hasWorldShadows != 0u && L.colorShadow.w > 0.5) {
                uint celestialSlot = uint(L.colorShadow.w - 0.5);
                VirtualShadowMapWorldFace face = getDirectionalWorldShadowFace(p.worldShadowFaces, celestialSlot);
                // Guard unpublished faces (pageSize == 0) per VirtualShadowMapWorld.h contract.
                if (face.pageSize != 0u) {
                    // Bias along normal + toward light so root/inner shells on lit side avoid opaque base-mesh acne.
                    float3 shadowPos = worldPos + N * 0.006 + wi * 0.012;
                    float pcfRadiusM = clamp(inst.shellParams0.x * 0.11, 0.0025, 0.008);
                    shadow = sfSampleDirectionalWorldShadowPCF(face, shadowPos, wi, pcfRadiusM, h, fullShadowPcf);
                }
            }
        } else {
            // Point / Spot / Rect light.
            float3 toLight = L.positionRange.xyz - worldPos;
            float dist2 = max(dot(toLight, toLight), 1e-4);
            float dist = sqrt(dist2);
            wi = toLight / dist;
            float atten = 1.0 / dist2;
            if (L.positionRange.w > 0.0) {
                float ratio = saturate(dist / L.positionRange.w);
                float smoothFade = saturate(1.0 - ratio * ratio * ratio * ratio);
                atten *= smoothFade * smoothFade;
            }
            if (lightType == 2u) {
                float cosAngle = dot(-wi, sfSafeNormalize(L.directionType.xyz, float3(0.0, -1.0, 0.0)));
                atten *= smoothstep(L.spotOrHalfWidth.y, L.spotOrHalfWidth.x, cosAngle);
            }
            radiance *= atten;
            if (p.hasWorldShadows != 0u && L.colorShadow.w > 0.5) {
                uint localSlot = uint(L.colorShadow.w - 0.5);
                bool isSpot = (lightType == 2u);
                VirtualShadowMapWorldFace face = getLocalWorldShadowFace(
                    p.worldShadowFaces, localSlot, isSpot, worldPos - L.positionRange.xyz);
                if (face.pageSize != 0u) {
                    float3 shadowPos = worldPos + N * 0.006 + wi * 0.012;
                    float pcfRadiusM = clamp(inst.shellParams0.x * 0.11, 0.0025, 0.008);
                    shadow = sfSampleLocalWorldShadowPCF(face, shadowPos, wi, pcfRadiusM, h, fullShadowPcf);
                }
            }
        }

        if (max(radiance.r, max(radiance.g, radiance.b)) <= 1e-5) {
            continue;
        }
        float selfShadow = sfComputeDirectionalSelfShadow(inst, h, N, wi);
        float totalVis = shadow * selfShadow;
        avgSelfShadow += totalVis;
        lightWeightSum += 1.0;

        float3 bsdf = (shadingModel == 1u)
            ? sfEvalRTXCRFarField(albedo, T, N, wi, wo, roughness, azRoughness, backscatter, h)
            : sfEvalKajiyaKayFuzz(albedo, T, N, wi, wo, roughness, backscatter, h);
        directRadiance += bsdf * radiance * totalVis;
    }

    // Fallback studio key light when the scene has no authored lights and no HDRI.
    if (lightCount == 0u && p.keyLightDir.w > 0.0) {
        float3 wi = sfSafeNormalize(p.keyLightDir.xyz, normalize(float3(0.55, 0.72, 0.42)));
        float selfShadow = sfComputeDirectionalSelfShadow(inst, h, N, wi);
        avgSelfShadow = selfShadow;
        lightWeightSum = 1.0;
        float3 bsdf = (shadingModel == 1u)
            ? sfEvalRTXCRFarField(albedo, T, N, wi, wo, roughness, azRoughness, backscatter, h)
            : sfEvalKajiyaKayFuzz(albedo, T, N, wi, wo, roughness, backscatter, h);
        directRadiance += bsdf * float3(p.keyLightDir.w) * selfShadow;
    }

    if (p.debugView == 3u) {
        float ss = lightWeightSum > 0.0 ? (avgSelfShadow / lightWeightSum) : aoHeight;
        return float3(ss, ss * aoHeight, aoHeight);
    }

    // 2. Indirect Diffuse + Dual-Scattering + Anisotropic Specular IBL / Lumen GI / SS-FurBounce.
    float3 indirectFront = float3(0.0);
    float3 indirectBack = float3(0.0);
    float ssVis = 1.0;
    float3 ssBounceFront = float3(0.0);
    float3 ssBounceBack = float3(0.0);
    if (p.hasLumenGi != 0u && p.lumenGiParams.y > 0.0) {
        indirectFront = sfSampleLumenTranslucencyGI(p, screenUv, viewDepthM, N);
        indirectBack = sfSampleLumenTranslucencyGI(p, screenUv, viewDepthM, -N);
    } else {
        if (p.hasEnvIBL != 0u && p.envParams.x > 0.0) {
            indirectFront = sfEvaluateEnvDiffuseIBL(p, N);
            indirectBack = sfEvaluateEnvDiffuseIBL(p, -wo);
        } else {
            indirectFront = p.ambientFill.rgb * (0.65 + 0.35 * N.y);
            indirectBack = p.ambientFill.rgb * 0.45;
        }
        if (p.hasSsBounce != 0u && (p.ssBounceParams.x > 0.0 || p.ssBounceParams.y > 0.0)) {
            sfEvaluateScreenSpaceBounce(
                p, cam, worldPos, N, screenUv, viewDepthM, h, fullShadowPcf,
                ssBounceFront, ssBounceBack, ssVis);
            indirectFront = indirectFront * ssVis + ssBounceFront;
            indirectBack = indirectBack * lerp(1.0, ssVis, 0.55) + ssBounceBack;
        }
    }

    // Anisotropically bias reflection vector orthogonal to hair tangent T.
    float3 anisoN = sfSafeNormalize(wo - T * dot(wo, T), N);
    float3 anisoRefl = reflect(-wo, sfSafeNormalize(lerp(N, anisoN, 0.45), N));
    float3 envSpec = sfEvaluateEnvSpecularIBL(p, anisoRefl, clamp(roughness * 0.95, 0.14, 0.92));
    envSpec = envSpec * lerp(1.0, ssVis, 0.60) + ssBounceFront * (kShellFurInvPi * 0.35);
    float ndv = saturate(dot(N, wo));
    float fresnelRim = 0.06 + 0.94 * pow(1.0 - ndv, 3.0);

    // Zinke-inspired multiple-scattering energy boost + grazing microfiber sheen + TT wrap transmission.
    float3 multiScatterAlbedo = saturate(albedo + albedo * albedo * 0.55);
    float3 sheenTint = lerp(albedo, float3(1.0), 0.32);
    float3 indirectRadiance =
        multiScatterAlbedo * kShellFurInvPi * indirectFront * (1.35 * aoHeight) +
        albedo * kShellFurInvPi * indirectBack * (0.45 * backscatter * (0.25 + 0.75 * h) * aoHeight) +
        envSpec * sheenTint * (0.22 + 0.55 * fresnelRim) * lerp(1.0, 1.32, gW) * lerp(0.5, 1.0, h) * aoHeight;

    return max(directRadiance + indirectRadiance, float3(0.0));
}

// Records 1 covered-pixel fragment invocation into the per-pixel overdraw buffer (before discard).
void sfRecordOverdraw(ShellFurPassParams p, float2 fragPos)
{
    if (p.hasOverdrawBuffer != 0u && !IsHelperLane()) {
        uint2 px = uint2(fragPos);
        if (px.x < p.width && px.y < p.height) {
            InterlockedAdd(resolveUniform(p.overdrawBuffer)[px.y * p.width + px.x], 1u);
        }
    }
}

// Reproduces hardware GreaterEqual Reversed-Z Early-Z rejection for Deferred Stochastic overdraw instrumentation
// (checking both opaqueDepth and the atomic winning depth of already-committed outer fur shells).
bool sfDeferredOverdrawEarlyZPass(ShellFurPassParams p, float4 fragPos)
{
    if (IsHelperLane()) {
        return false;
    }
    uint2 px = uint2(fragPos.xy);
    if (px.x >= p.width || px.y >= p.height) {
        return false;
    }
    if (p.hasOpaqueDepth != 0u) {
        float opaqueZ = resolveUniform(p.opaqueDepth).Load(int3(int2(px), 0)).r;
        if (fragPos.z < opaqueZ) {
            return false;
        }
    }
    if (p.hasOverdrawBuffer != 0u) {
        uint zBits = asuint(saturate(fragPos.z));
        uint committedZ = resolveUniform(p.overdrawDepthBuffer)[px.y * p.width + px.x];
        if (zBits < committedZ) {
            return false;
        }
    }
    return true;
}

void sfDeferredOverdrawCommitDepth(ShellFurPassParams p, float4 fragPos)
{
    if (p.hasOverdrawBuffer == 0u || IsHelperLane()) {
        return;
    }
    uint2 px = uint2(fragPos.xy);
    if (px.x < p.width && px.y < p.height) {
        uint zBits = asuint(saturate(fragPos.z));
        InterlockedMax(resolveUniform(p.overdrawDepthBuffer)[px.y * p.width + px.x], zBits);
    }
}

// Perceptually ordered thermal color ramp calibrated for Shell-Fur per-pixel overdraw counts:
// 0=none, 1..4=indigo->blue, 5..12=blue->cyan, 13..24=cyan->green->yellow, 25..40=yellow->orange->red, 41..64+=red->magenta->white.
float3 sfOverdrawHeatmapColor(uint count)
{
    if (count == 0u) {
        return float3(0.02, 0.022, 0.028);
    }
    float c = float(count);
    if (c <= 4.0) {
        return lerp(float3(0.06, 0.08, 0.36), float3(0.08, 0.32, 0.88), saturate((c - 1.0) / 3.0));
    }
    if (c <= 12.0) {
        return lerp(float3(0.08, 0.32, 0.88), float3(0.06, 0.80, 0.85), saturate((c - 4.0) / 8.0));
    }
    if (c <= 24.0) {
        float t = saturate((c - 12.0) / 12.0);
        return (t < 0.5)
            ? lerp(float3(0.06, 0.80, 0.85), float3(0.22, 0.88, 0.24), t * 2.0)
            : lerp(float3(0.22, 0.88, 0.24), float3(0.98, 0.90, 0.12), (t - 0.5) * 2.0);
    }
    if (c <= 40.0) {
        float t = saturate((c - 24.0) / 16.0);
        return (t < 0.5)
            ? lerp(float3(0.98, 0.90, 0.12), float3(1.00, 0.44, 0.06), t * 2.0)
            : lerp(float3(1.00, 0.44, 0.06), float3(0.92, 0.08, 0.14), (t - 0.5) * 2.0);
    }
    float t = saturate((c - 40.0) / 28.0);
    return (t < 0.5)
        ? lerp(float3(0.92, 0.08, 0.14), float3(0.96, 0.22, 0.88), t * 2.0)
        : lerp(float3(0.96, 0.22, 0.88), float3(1.00, 0.96, 1.00), (t - 0.5) * 2.0);
}
