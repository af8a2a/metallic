#language slang 2026
module VolumetricCloudFroxel;

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import Clouds;
import SimpleVolumetricCloud;
import VolumetricCloudLighting;
import LumenScreenTrace;
import VolumetricCloudComposite;

using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;
using Metallic.Lumen;

// Portable 3-stage Froxel EVNCS volume builder (zero CoopVec / wave-ops):
//   F0a: cloudFroxelRangeAndOccMain  [1, 1, 64]  — smooth cloud-shell range + 64-bit Z-dilated occupancy + reset
//   F0b: cloudFroxelCompactMain      [8, 8, 1]   — 3x3 XY bitmask dilation + prefix-sum compaction + indirect args
//   F2 : cloudFroxelTemporalMain     [4, 4, 4]   — wind-advected reprojection + active-only 7-tap clamp + EMA

groupshared uint sColOcc[2];
groupshared float2 sColRange;
groupshared float3 sColDir;
groupshared float3 sColOriginKm;

groupshared uint sCompactPrefix[64];
groupshared uint sCompactGroupBase;

bool isFroxelBitSet(uint2 mask, uint z)
{
    uint word = (z < 32u) ? mask.x : mask.y;
    return (word & (1u << (z & 31u))) != 0u;
}

float4 sanitizeFroxelValue(float4 v)
{
    return all(isfinite(v))
        ? float4(clamp(v.rgb, 0.0f, 65000.0f), saturate(v.a))
        : float4(0.0f, 0.0f, 0.0f, 1.0f);
}

[shader("compute")]
[numthreads(1, 1, 64)]
void cloudFroxelRangeAndOccMain(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID)
{
    let p = getParameters<CloudFroxelParams>();
    uint2 col = groupId.xy;
    uint fz = groupThreadId.z;
    if (any(col >= p.gridDimsAndSteps.xy)) { return; }

    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    if (fz == 0u) {
        sColOcc[0] = 0u;
        sColOcc[1] = 0u;
        if (col.x == 0u && col.y == 0u) {
            resolveUniform(p.activeFroxels)[0] = 0u;
            let args = resolveUniform(p.froxelIndirectArgs);
            args[0] = 0u;
            args[1] = 1u;
            args[2] = 1u;
            args[3] = 0u;
        }

        ScreenTraceProjection cam = makeScreenTraceProjection(p.camera, 0.0f);
        float2 uv = (float2(col) + 0.5f) / float2(p.gridDimsAndSteps.xy);
        float2 offset = screenTraceScreenPosition(uv) * cam.halfExtent;
        float3 dir = normalize(cam.forward + cam.right * offset.x + cam.up * offset.y);
        float3 originKm = worldToAtmosphereKm(a, cam.eye);

        float maxDistKm = 1e9f;
        float groundKm = groundDistance(a, originKm, dir);
        if (groundKm >= 0.0f) { maxDistKm = min(maxDistKm, groundKm); }
        float2 rawRange = Clouds::intervals(a, originKm, dir, maxDistKm).xy;
        bool validCol = (rawRange.x >= 0.0f) && (rawRange.y > rawRange.x) && (rawRange.x <= 350.0f);
        float tMinKm = validCol ? rawRange.x : 0.0f;
        float tMaxKm = validCol ? (rawRange.x + min(50.0f, rawRange.y - rawRange.x)) : 0.0f;

        sColRange = float2(tMinKm, tMaxKm);
        sColDir = dir;
        sColOriginKm = originKm;
        resolveUniform(p.writeFroxelRange)[col] = float2(tMinKm, tMaxKm);
        if (!validCol) {
            resolveUniform(p.writeFroxelRawOcc)[col] = uint2(0u, 0u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Workgroup-uniform early exit for ground / sky-miss columns.
    float2 colRange = sColRange;
    if (colRange.y <= colRange.x) { return; }

    float tKm = lerp(colRange.x, colRange.y, (float(fz) + 0.5f) / float(kCloudFroxelDepth));
    float sliceSpanKm = (colRange.y - colRange.x) * (1.0f / float(kCloudFroxelDepth));
    float3 posKm = sColOriginKm + sColDir * tKm;
    float h = cloudNormalizedHeight(a, posKm);

    bool occupied = false;
    if (cloudMaterialContainsHeight(h)) {
        float3 cameraRelativeKm = posKm - a.observerPlanetBottom.xyz;
        float3 worldKm = cameraRelativeKm + a.observerWorldTop.xyz * 0.001f;
        uint seed = Metallic::hash(asuint(a.cloudAdvection.w));
        float2 seedOffset = float2(seed & 0xffffu, seed >> 16u) * (1.0f / 65536.0f);
        float2 skyUV = (worldKm.xz - a.cloudShapeTransform.xy) / a.cloudAdvection.y + 0.5f + seedOffset;
        let wrapSampler = resolveUniform(SamplerHandle(a.cloudShapeResources.w));
        let patternTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(a.cloudShapeResources.x));
        float3 pattern = patternTexture.SampleLevel(wrapSampler, skyUV - 0.5f, 0.0f).rgb;
        float maxPattern = max(max(pattern.r, pattern.g), pattern.b);
        if (maxPattern > 0.0f) {
            // Fast conservative Profile upper-bound early-out rejects empty slices before 3D noise.
            let profileTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(a.cloudShapeResources.y));
            float3 profiles;
            profiles.r = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.r), 0.0f).r;
            profiles.g = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.g), 0.0f).g;
            profiles.b = profileTexture.SampleLevel(wrapSampler, float2(h, pattern.b), 0.0f).b;
            float profileShape = max(max(profiles.r, profiles.g), profiles.b) - 0.5f;
            float maxPossibleNoise1 = (a.cloudLayer.z - 0.2f) * 0.8f;
            if (profileShape + maxPossibleNoise1 > 0.0f) {
                // Disable Nubis detail erosion (can only reduce density) for conservative occupancy.
                GPUAtmosphereParameters aNoErosion = a;
                if (aNoErosion.cloudDetailSampling.x > 0.0f) {
                    aNoErosion.cloudDetailSampling.y = 0.0f;
                }
                float4 conservative = cloudConservativeDensity(aNoErosion, cameraRelativeKm, h, sliceSpanKm);
                if (conservative.x > 0.0f) {
                    float ext = cloudMaterialExtinction(aNoErosion, conservative, kCloudCameraFadeKm);
                    occupied = ext > 0.0f;
                }
            }
        }
    }

    if (occupied) {
        InterlockedOr(sColOcc[fz >> 5u], 1u << (fz & 31u));
    }
    GroupMemoryBarrierWithGroupSync();

    if (fz == 0u) {
        uint2 m = uint2(sColOcc[0], sColOcc[1]);
        uint2 shUp = uint2(m.x << 1u, (m.y << 1u) | (m.x >> 31u));
        uint2 shDown = uint2((m.x >> 1u) | (m.y << 31u), m.y >> 1u);
        resolveUniform(p.writeFroxelRawOcc)[col] = m | shUp | shDown;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudFroxelCompactMain(uint3 id : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    let p = getParameters<CloudFroxelParams>();
    uint2 gridXY = p.gridDimsAndSteps.xy;
    uint2 col = id.xy;
    bool inBounds = all(col < gridXY);

    // Barrier-safe for 90 % 8 != 0: all 64 lanes reach every GroupMemoryBarrierWithGroupSync().
    uint2 dilated = uint2(0u, 0u);
    if (inBounds) {
        let rangeTex = resolveUniform(p.froxelRange);
        float2 range = rangeTex.Load(int3(int2(col), 0));
        if (range.y > range.x) {
            let rawOccTex = resolveUniform(p.froxelRawOcc);
            int2 maxCol = int2(gridXY) - 1;
            [unroll]
            for (int dy = -1; dy <= 1; ++dy) {
                [unroll]
                for (int dx = -1; dx <= 1; ++dx) {
                    int2 nCol = clamp(int2(col) + int2(dx, dy), int2(0), maxCol);
                    float2 nRange = rangeTex.Load(int3(nCol, 0));
                    if (nRange.y > nRange.x) {
                        dilated |= rawOccTex.Load(int3(nCol, 0));
                    }
                }
            }
        }
        resolveUniform(p.writeFroxelDilatedOcc)[col] = dilated;
    }

    uint count = inBounds ? (countbits(dilated.x) + countbits(dilated.y)) : 0u;
    sCompactPrefix[groupIndex] = count;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 1u; stride < 64u; stride <<= 1u) {
        uint addend = (groupIndex >= stride) ? sCompactPrefix[groupIndex - stride] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sCompactPrefix[groupIndex] += addend;
        GroupMemoryBarrierWithGroupSync();
    }

    uint localOffset = sCompactPrefix[groupIndex] - count;
    if (groupIndex == 63u) {
        uint groupTotal = sCompactPrefix[63];
        uint base = 0u;
        if (groupTotal > 0u) {
            InterlockedAdd(resolveUniform(p.activeFroxels)[0], groupTotal, base);
            uint endClamped = min(base + groupTotal, kCloudFroxelMaxCount);
            InterlockedMax(resolveUniform(p.froxelIndirectArgs)[0], (endClamped + 63u) >> 6u);
        }
        sCompactGroupBase = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (inBounds && count > 0u) {
        let activeBuf = resolveUniform(p.activeFroxels);
        uint outBase = sCompactGroupBase + localOffset;
        uint colPacked = (col.x & 0xffu) | ((col.y & 0xffu) << 8u);
        uint emitted = 0u;

        uint lo = dilated.x;
        [loop]
        while (lo != 0u) {
            uint fz = firstbitlow(lo);
            lo &= (lo - 1u);
            uint dstIdx = outBase + emitted;
            if (dstIdx < kCloudFroxelMaxCount) {
                activeBuf[1u + dstIdx] = colPacked | (fz << 16u);
            }
            ++emitted;
        }
        uint hi = dilated.y;
        [loop]
        while (hi != 0u) {
            uint fz = firstbitlow(hi) + 32u;
            hi &= (hi - 1u);
            uint dstIdx = outBase + emitted;
            if (dstIdx < kCloudFroxelMaxCount) {
                activeBuf[1u + dstIdx] = colPacked | (fz << 16u);
            }
            ++emitted;
        }
    }
}

[shader("compute")]
[numthreads(4, 4, 4)]
void cloudFroxelTemporalMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<CloudFroxelParams>();
    uint3 gridDims = p.gridDimsAndSteps.xyz;
    if (any(id >= gridDims)) { return; }

    let dilatedOccTex = resolveUniform(p.froxelDilatedOcc);
    uint2 occMask = dilatedOccTex.Load(int3(int2(id.xy), 0));
    if (!isFroxelBitSet(occMask, id.z)) {
        resolveUniform(p.writeFroxelHistory)[id] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    let rawTex = resolveUniform(p.froxelRaw);
    float4 curr = sanitizeFroxelValue(rawTex.Load(int4(int3(id), 0)));
    if (p.froxelHistoryValid == 0u ||
        p.prevFroxelHistory.index == 0xffffffffu ||
        p.prevFroxelRange.index == 0xffffffffu ||
        p.prevFroxelDilatedOcc.index == 0xffffffffu) {
        resolveUniform(p.writeFroxelHistory)[id] = curr;
        return;
    }

    float2 currRange = resolveUniform(p.froxelRange).Load(int3(int2(id.xy), 0));
    float currSpanKm = currRange.y - currRange.x;
    if (currSpanKm <= 1e-4f) {
        resolveUniform(p.writeFroxelHistory)[id] = curr;
        return;
    }

    ScreenTraceProjection currCam = makeScreenTraceProjection(p.camera, 0.0f);
    float2 uv = (float2(id.xy) + 0.5f) / float2(gridDims.xy);
    float2 offset = screenTraceScreenPosition(uv) * currCam.halfExtent;
    float3 dir = normalize(currCam.forward + currCam.right * offset.x + currCam.up * offset.y);
    float tKm = lerp(currRange.x, currRange.y, (float(id.z) + 0.5f) / float(gridDims.z));
    float3 worldMeters = currCam.eye + dir * (tKm * 1000.0f);
    float3 prevWorldMeters = worldMeters - p.windDeltaMeters.xyz;

    ScreenTraceProjection prevCam = makeScreenTraceProjection(p.previousCamera, 0.0f);
    float4 prevClip = screenTraceWorldToClip(prevCam, prevWorldMeters);
    bool historyOk = prevClip.w > 0.0f;
    float2 prevUV = 0.0f;
    float prevZ = 0.0f;
    if (historyOk) {
        prevUV = screenTraceScreenUV(prevClip.xy / prevClip.w);
        historyOk = all(prevUV > 0.0f) && all(prevUV < 1.0f);
    }
    if (historyOk) {
        int2 prevCol = clamp(int2(prevUV * float2(gridDims.xy)), int2(0), int2(gridDims.xy) - 1);
        float2 prevRange = resolveUniform(p.prevFroxelRange).Load(int3(prevCol, 0));
        float prevSpanKm = prevRange.y - prevRange.x;
        bool spanOk = (prevSpanKm > 1e-3f) &&
            (abs(prevSpanKm - currSpanKm) <= max(0.5f * currSpanKm, 2.0f)) &&
            (abs(prevRange.x - currRange.x) <= max(0.5f * max(currRange.x, 1.0f), 2.0f));
        if (spanOk) {
            float prevDistKm = length(prevWorldMeters - prevCam.eye) * 0.001f;
            prevZ = (prevDistKm - prevRange.x) / prevSpanKm;
            if (prevZ >= 0.0f && prevZ <= 1.0f) {
                uint prevSlice = uint(clamp(int(prevZ * float(gridDims.z)), 0, int(gridDims.z) - 1));
                uint2 prevOcc = resolveUniform(p.prevFroxelDilatedOcc).Load(int3(prevCol, 0));
                historyOk = isFroxelBitSet(prevOcc, prevSlice);
            } else {
                historyOk = false;
            }
        } else {
            historyOk = false;
        }
    }

    float4 result = curr;
    if (historyOk) {
        float halfZ = 0.5f / float(gridDims.z);
        float4 prev = resolveUniform(p.prevFroxelHistory).SampleLevel(
            resolveUniform(p.linearClampSampler),
            float3(prevUV, clamp(prevZ, halfZ, 1.0f - halfZ)), 0.0f);
        prev.rgb *= p.radianceScales.z;
        if (all(isfinite(prev))) {
            float4 nMin = curr;
            float4 nMax = curr;
            static const int3 kCrossOffsets[6] = {
                int3(-1, 0, 0), int3(1, 0, 0),
                int3(0, -1, 0), int3(0, 1, 0),
                int3(0, 0, -1), int3(0, 0, 1)
            };
            int3 maxCoord = int3(gridDims) - 1;
            [unroll]
            for (uint n = 0u; n < 6u; ++n) {
                int3 nc = int3(id) + kCrossOffsets[n];
                if (all(nc >= 0) && all(nc <= maxCoord)) {
                    uint2 nOcc = (n >= 4u) ? occMask : dilatedOccTex.Load(int3(nc.xy, 0));
                    if (isFroxelBitSet(nOcc, uint(nc.z))) {
                        float4 nv = sanitizeFroxelValue(rawTex.Load(int4(nc, 0)));
                        nMin = min(nMin, nv);
                        nMax = max(nMax, nv);
                    }
                }
            }
            float4 margin = 0.15f * (nMax - nMin) + float4(1e-4f, 1e-4f, 1e-4f, 0.02f);
            float4 clampLo = max(nMin - margin, float4(0.0f));
            float4 clampHi = min(nMax + margin, float4(65000.0f, 65000.0f, 65000.0f, 1.0f));
            prev = clamp(prev, clampLo, clampHi);
            result = lerp(prev, curr, saturate(p.jitterAndAlpha.w));
        }
    }

    resolveUniform(p.writeFroxelHistory)[id] = sanitizeFroxelValue(result);
}
