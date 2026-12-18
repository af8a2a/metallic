#language slang 2026
module LumenReSTIRReservoir;

import ShaderCore;
import LumenProbeMath;
import LumenReflectionSampling;

using Metallic;

namespace Metallic.Lumen
{

public static const uint kRestirFlagHit   = 1u << 0u; // Finite geometry hit (use area-solid-angle Jacobian)
public static const uint kRestirFlagMoving = 1u << 1u; // Hit a moving dynamic instance (drives fastLightingUpdate)
public static const uint kRestirFlagWRC   = 1u << 2u; // Distant World Radiance Cache fallback (Jacobian = 1)
public static const uint kRestirFlagValid = 1u << 3u; // Non-empty sample slot

public static const float kRestirJacobianMin = 0.1f;
public static const float kRestirJacobianMax = 10.0f;

public struct LumenReSTIRSample
{
    public float3 rayDirection;
    public float  hitDistance;
    public float3 outgoingRadiance;
    public float3 hitNormal;
    public uint   flags;
};

public struct LumenReSTIRReservoir
{
    public LumenReSTIRSample sample;
    public float W;
    public float M;
};

public LumenReSTIRReservoir initEmptyRestirReservoir()
{
    LumenReSTIRReservoir r = {};
    return r;
}

float2 restirOctEncode(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 <= 1e-8f) {
        return float2(0.0f, 0.0f);
    }
    n /= l1;
    if (n.z < 0.0f) {
        float2 signNotZero = float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
        n.xy = (1.0f - abs(n.yx)) * signNotZero;
    }
    return clamp(n.xy, -1.0f, 1.0f);
}

float3 restirOctDecode(float2 oct)
{
    float3 n = float3(oct.x, oct.y, 1.0f - abs(oct.x) - abs(oct.y));
    float t = max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    float lenSq = dot(n, n);
    return lenSq > 1e-12f ? n * rsqrt(lenSq) : float3(0.0f, 1.0f, 0.0f);
}

public uint packRestirOct16(float3 dir)
{
    float2 oct = restirOctEncode(dir);
    int2 q = int2(round(oct * 32767.0f));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16u);
}

public float3 unpackRestirOct16(uint packed)
{
    int qx = int(packed << 16u) >> 16;
    int qy = int(packed) >> 16;
    return restirOctDecode(float2(float(qx), float(qy)) * (1.0f / 32767.0f));
}

// Branch-free IEEE shared-exponent RGB9E5 (range [2^-24, 65408], 9-bit mantissa/channel, zero negative values).
public uint packRestirRGB9E5(float3 rgb)
{
    const float3 c = select(isfinite(rgb), clamp(rgb, 0.0f, 65408.0f), 0.0f);
    const float maxC = max(c.r, max(c.g, c.b));
    if (maxC <= 0.0f) {
        return 0u;
    }
    // Half-ULP bias (+2^-9 in 23-bit mantissa) prevents 9-bit rounding from overflowing 511 -> 512.
    const int expShared = clamp(int((asuint(maxC) + 0x00004000u) >> 23u) - 111, 0, 31);
    const float invScale = asfloat(uint(151 - expShared) << 23u); // 2^(24 - expShared)
    const uint3 m = min(uint3(round(c * invScale)), uint3(511u));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(expShared) << 27u);
}

public float3 unpackRestirRGB9E5(uint packed)
{
    // expShared sits in bits [27..31]; >> 4 places it in FP32 exponent bits [23..27], + (103 << 23) = 2^(expShared - 24).
    const float scale = asfloat(((packed >> 4u) & 0x0f800000u) + 0x33800000u);
    return float3(
        float(packed & 0x1ffu),
        float((packed >> 9u) & 0x1ffu),
        float((packed >> 18u) & 0x1ffu)) * scale;
}

// Packs flags (4b) | M e5m5 (10b, exact integers 0..64) | oct9 hitNormal (18b) into 32 bits.
public uint packRestirMetaZ(float3 normal, uint flags, float M)
{
    const float safeM = (isfinite(M) && M > 0.0f) ? min(M, 2048.0f) : 0.0f;
    uint m10 = 0u;
    if (safeM > 0.0f) {
        const uint hM = min(f32tof16(safeM), 0x7be0u);
        m10 = clamp((hM + 16u) >> 5u, 1u, 0x3dfu);
    }
    const float2 oct = restirOctEncode(normal);
    const int2 q = clamp(int2(round(oct * 255.0f)), int2(-255), int2(255));
    const uint ux = uint(q.x) & 0x1ffu;
    const uint uy = uint(q.y) & 0x1ffu;
    return (flags & 0xfu) | (m10 << 4u) | (ux << 14u) | (uy << 23u);
}

public bool restirPackedHasM(uint packedZ)
{
    return (packedZ & 0x3ff0u) != 0u;
}

public float unpackRestirM(uint packedZ)
{
    return f16tof32((packedZ & 0x3ff0u) << 1u);
}

public float3 unpackRestirNormal9(uint packedZ)
{
    const int qx = int(packedZ << 9u) >> 23;
    const int qy = int(packedZ) >> 23;
    return restirOctDecode(float2(float(qx), float(qy)) * (1.0f / 255.0f));
}

public uint packRestirWAndHitDist(float W, float hitDistance)
{
    const float safeW = (isfinite(W) && W > 0.0f) ? min(W, 65504.0f) : 0.0f;
    const float safeDist = (isfinite(hitDistance) && hitDistance >= 0.0f) ? min(hitDistance, 65504.0f) : 0.0f;
    return (f32tof16(safeW) & 0xffffu) | ((f32tof16(safeDist) & 0xffffu) << 16u);
}

public float unpackRestirW(uint packedW)
{
    return f16tof32(packedW & 0xffffu);
}

public float unpackRestirHitDist(uint packedW)
{
    return f16tof32(packedW >> 16u);
}

// Single-texture 16-byte (RGBA32Uint) reservoir packing (Wave F2):
//   .x = oct16(rayDirection)
//   .y = RGB9E5(outgoingRadiance)
//   .z = flags[0..3] | M_e5m5[4..13] | oct9(hitNormal)[14..31]
//   .w = f16(W)[0..15] | f16(hitDistance)[16..31]
public uint4 packRestirReservoir(LumenReSTIRReservoir r)
{
    return uint4(
        packRestirOct16(r.sample.rayDirection),
        packRestirRGB9E5(r.sample.outgoingRadiance),
        packRestirMetaZ(r.sample.hitNormal, r.sample.flags, r.M),
        packRestirWAndHitDist(r.W, r.sample.hitDistance));
}

public LumenReSTIRReservoir unpackRestirReservoir(uint4 packed)
{
    LumenReSTIRReservoir r = {};
    r.sample.rayDirection = unpackRestirOct16(packed.x);
    r.sample.outgoingRadiance = unpackRestirRGB9E5(packed.y);
    r.sample.flags = packed.z & 0xfu;
    r.M = unpackRestirM(packed.z);
    r.sample.hitNormal = unpackRestirNormal9(packed.z);
    r.W = unpackRestirW(packed.w);
    r.sample.hitDistance = unpackRestirHitDist(packed.w);
    return r;
}

public LumenReSTIRReservoir loadRestirReservoir(Texture2D<uint4> resTex, uint2 coord)
{
    return unpackRestirReservoir(resTex.Load(int3(coord, 0)));
}

public void storeRestirReservoir(RWTexture2D<uint4> resTex, uint2 coord, LumenReSTIRReservoir r)
{
    resTex[coord] = packRestirReservoir(r);
}

// Target PDF shared across diffuse and rough specular domains:
//   p_hat(N, L, Lo) = Luminance(Lo) * max(dot(N, L), 0)
// Guarantees identical support for both lobes while rejecting below-horizon shifts.
public float restirTargetPdf(float3 receiverNormal, float3 rayDirection, float3 outgoingRadiance)
{
    float cosTheta = max(dot(receiverNormal, rayDirection), 0.0f);
    if (cosTheta <= 1e-5f) {
        return 0.0f;
    }
    float luma = Metallic.WorkingColor::luminance(max(outgoingRadiance, float3(0.0f)));
    return (isfinite(luma) && luma > 0.0f) ? (luma * cosTheta) : 0.0f;
}

// Cosine-weighted hemisphere sampling in world space (Malley's method).
// Returns float4(worldDirection, pdf = cosTheta / pi).
public float4 restirCosineSampleHemisphere(float2 e, float3 worldNormal)
{
    // Clamp e.y slightly below 1 so cosTheta >= 0.01 and PDF stays well-conditioned.
    float u = saturate(e.y) * 0.9999f;
    float phi = 2.0f * kLumenProbePi * e.x;
    float sinTheta = sqrt(u);
    float cosTheta = sqrt(max(1.0f - u, 1e-4f));
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);
    float3 localDir = float3(cosPhi * sinTheta, sinPhi * sinTheta, cosTheta);
    float3x3 tangentBasis = getReflectionTangentBasis(worldNormal);
    float3 worldDir = normalize(mul(localDir, tangentBasis));
    float pdf = cosTheta * (1.0f / kLumenProbePi);
    return float4(worldDir, pdf);
}

// Deterministic tile jitter within [0, downsampleFactor - 1]^2 (Hammersley 8-frame sequence).
public uint2 restirTileJitter(uint temporalIndex, uint downsampleFactor)
{
    if (downsampleFactor <= 1u) {
        return uint2(0u, 0u);
    }
    float2 h = lumenHammersley16(temporalIndex & 7u, 8u, uint2(0u, 0u));
    return min(uint2(h * float(downsampleFactor)), uint2(downsampleFactor - 1u));
}

public uint2 restirScreenCoordFromReservoir(uint2 reservoirCoord, uint temporalIndex, uint downsampleFactor, uint2 viewSize)
{
    uint2 jitter = restirTileJitter(temporalIndex, downsampleFactor);
    return min(reservoirCoord * downsampleFactor + jitter, viewSize - 1u);
}

public bool restirSampleIsFiniteHit(LumenReSTIRSample s)
{
    return (s.flags & kRestirFlagHit) != 0u && (s.flags & kRestirFlagWRC) == 0u;
}

// Shifts a sample from srcPos to dstPos, computing the solid-angle Jacobian |d(omega_dst) / d(omega_src)|
// and updating shiftedSample.rayDirection / hitDistance relative to dstPos so chained passes stay exact.
public float restirShiftSample(
    float3 dstPos,
    float3 dstNormal,
    float3 srcPos,
    LumenReSTIRSample srcSample,
    out LumenReSTIRSample shiftedSample)
{
    shiftedSample = srcSample;
    if ((srcSample.flags & kRestirFlagValid) == 0u) {
        return 0.0f;
    }

    if (!restirSampleIsFiniteHit(srcSample)) {
        // Sky or distant WRC sample: direction is invariant under translation, Jacobian = 1.
        if (dot(dstNormal, srcSample.rayDirection) <= 1e-4f) {
            return 0.0f;
        }
        return 1.0f;
    }

    const float srcDist = srcSample.hitDistance;
    if (srcDist <= 1e-4f) {
        return 0.0f;
    }
    const float cosSrc = -dot(srcSample.hitNormal, srcSample.rayDirection);
    if (cosSrc <= 1e-4f) {
        return 0.0f;
    }

    const float3 hitToDst = (dstPos - srcPos) - srcSample.rayDirection * srcDist;
    const float distDstSq = dot(hitToDst, hitToDst);
    if (distDstSq <= 1e-8f) {
        return 0.0f;
    }

    const float invDistDst = rsqrt(distDstSq);
    const float3 shiftedDir = -hitToDst * invDistDst;
    if (dot(dstNormal, shiftedDir) <= 1e-4f) {
        return 0.0f;
    }

    const float cosDst = -dot(srcSample.hitNormal, shiftedDir);
    if (cosDst <= 1e-4f) {
        return 0.0f;
    }

    const float jacobian = (cosDst * (srcDist * srcDist)) / (cosSrc * distDstSq);
    if (!isfinite(jacobian) || jacobian < kRestirJacobianMin || jacobian > kRestirJacobianMax) {
        return 0.0f;
    }

    shiftedSample.rayDirection = shiftedDir;
    shiftedSample.hitDistance = distDstSq * invDistDst;
    return jacobian;
}

// Plane-distance + normal-angle similarity check for Temporal & Spatial resampling.
public bool restirGeometryCompatible(
    float3 centerPos, float centerDepth, float3 centerNormal,
    float3 otherPos, float otherDepth, float3 otherNormal,
    float planeErrorThreshold, float normalDotThreshold)
{
    if (otherDepth <= 0.0f || centerDepth <= 0.0f) {
        return false;
    }
    if (dot(centerNormal, otherNormal) < normalDotThreshold) {
        return false;
    }
    float planeDist = abs(dot(otherPos - centerPos, centerNormal));
    float relPlaneError = planeDist / max(centerDepth, 0.05f);
    float relDepthError = abs(otherDepth - centerDepth) / max(centerDepth, 0.05f);
    return relPlaneError <= planeErrorThreshold && relDepthError <= planeErrorThreshold * 4.0f;
}

// GRIS Pairwise MIS streaming combiner (Lin et al. 2022, Alg. 7):
//   For K valid neighbors paired with canonical reservoir c (confidence M_c):
//     m_i   = (1/K) * (M_i * pHat_i) / (M_i * pHat_i + (M_c/K) * pHat_{c<-i})
//     m_c,i = (1/K) * ((M_c/K) * pHat_c) / ((M_c/K) * pHat_c + M_i * pHat_{i<-c})
//   Exact partition of unity: m_c + sum(m_i) = 1, unbiased for black/zero samples.
public struct RestirPairwiseCombiner
{
    public LumenReSTIRSample selectedSample;
    public float selectedPHat;
    public float wSum;
    public float mSum;
    public float canonicalMisWeight;
    public bool  selectedFromNeighbor;

    public static RestirPairwiseCombiner create()
    {
        RestirPairwiseCombiner c = {};
        return c;
    }

    [mutating]
    public bool streamNeighbor(
        float3 centerPos, float3 centerNormal, LumenReSTIRReservoir canonical, float canonicalPHat,
        float3 neighborPos, float3 neighborNormal, LumenReSTIRReservoir neighbor,
        float invValidCount, float uRand,
        out LumenReSTIRSample shiftedFromNeighbor, out float pHatAtCenterFromNeighbor)
    {
        shiftedFromNeighbor = neighbor.sample;
        pHatAtCenterFromNeighbor = 0.0f;

        const float mcScaled = canonical.M * invValidCount;
        const float mi = neighbor.M;
        mSum += mi;

        // 1) Canonical sample shifted to neighbor domain -> accumulates canonical MIS weight m_{c,i}.
        if (canonicalPHat > 0.0f && canonical.W > 0.0f) {
            LumenReSTIRSample shiftedCanonical;
            const float jCtoN = restirShiftSample(neighborPos, neighborNormal, centerPos, canonical.sample, shiftedCanonical);
            float pHatAtNeighborFromCanonical = 0.0f;
            if (jCtoN > 0.0f) {
                const float canonicalLuma = Metallic.WorkingColor::luminance(max(canonical.sample.outgoingRadiance, float3(0.0f)));
                pHatAtNeighborFromCanonical = canonicalLuma * max(dot(neighborNormal, shiftedCanonical.rayDirection), 0.0f) * jCtoN;
            }
            const float denomC = mcScaled * canonicalPHat + mi * pHatAtNeighborFromCanonical;
            const float misC = denomC > 0.0f ? (invValidCount * (mcScaled * canonicalPHat) / denomC) : invValidCount;
            canonicalMisWeight += misC;
        } else {
            canonicalMisWeight += invValidCount;
        }

        // 2) Neighbor sample shifted to center domain -> stream into RIS with weight m_i * pHat_{c<-i} * W_i.
        if (neighbor.W <= 0.0f) {
            return false;
        }
        const float neighborLuma = Metallic.WorkingColor::luminance(max(neighbor.sample.outgoingRadiance, float3(0.0f)));
        if (!(isfinite(neighborLuma) && neighborLuma > 0.0f)) {
            return false;
        }
        const float cosN = dot(neighborNormal, neighbor.sample.rayDirection);
        if (cosN <= 1e-5f) {
            return false;
        }
        const float pHatNeighbor = neighborLuma * cosN;
        const float jNtoC = restirShiftSample(centerPos, centerNormal, neighborPos, neighbor.sample, shiftedFromNeighbor);
        if (jNtoC <= 0.0f) {
            return false;
        }
        // restirShiftSample already guarantees dot(centerNormal, shiftedFromNeighbor.rayDirection) > 1e-4.
        const float pHatAtCenterUnjacobianed = neighborLuma * dot(centerNormal, shiftedFromNeighbor.rayDirection);
        pHatAtCenterFromNeighbor = pHatAtCenterUnjacobianed * jNtoC;
        if (pHatAtCenterFromNeighbor <= 0.0f) {
            return false;
        }

        const float denomN = mi * pHatNeighbor + mcScaled * pHatAtCenterFromNeighbor;
        const float misN = denomN > 0.0f ? (invValidCount * (mi * pHatNeighbor) / denomN) : 0.0f;
        const float wNew = misN * pHatAtCenterFromNeighbor * neighbor.W;
        if (!(isfinite(wNew) && wNew > 0.0f)) {
            return false;
        }

        wSum += wNew;
        if (uRand * wSum < wNew) {
            selectedSample = shiftedFromNeighbor;
            // Reuse un-Jacobian'd pHat in center domain for final W = wSum / pHat_c(y_sel).
            selectedPHat = pHatAtCenterUnjacobianed;
            selectedFromNeighbor = true;
            return true;
        }
        return false;
    }

    [mutating]
    public LumenReSTIRReservoir finalize(
        LumenReSTIRReservoir canonical, float canonicalPHat,
        uint validNeighborCount, float maxM, float uCanonical)
    {
        float misCanonical = validNeighborCount > 0u ? canonicalMisWeight : 1.0f;
        float wCanonical = (canonicalPHat > 0.0f && canonical.W > 0.0f)
            ? (misCanonical * canonicalPHat * canonical.W)
            : 0.0f;

        if (isfinite(wCanonical) && wCanonical > 0.0f) {
            wSum += wCanonical;
            if (uCanonical * wSum < wCanonical || selectedPHat <= 0.0f) {
                selectedSample = canonical.sample;
                selectedPHat = canonicalPHat;
                selectedFromNeighbor = false;
            }
        } else if (selectedPHat <= 0.0f) {
            // Preserve valid zero-contribution sample metadata if no lit candidate won.
            selectedSample = canonical.sample;
            selectedFromNeighbor = false;
        }

        LumenReSTIRReservoir outR = {};
        outR.sample = selectedSample;
        outR.M = min(canonical.M + mSum, maxM);
        outR.W = (selectedPHat > 1e-6f && isfinite(wSum) && wSum > 0.0f) ? (wSum / selectedPHat) : 0.0f;
        return outR;
    }
};

// Karis luminance tonemapping for high-variance rough specular / bilateral filtering.
public float3 restirTonemap(float3 rgb)
{
    float l = Metallic.WorkingColor::luminance(max(rgb, float3(0.0f)));
    return max(rgb, float3(0.0f)) / (1.0f + l);
}

public float3 restirInverseTonemap(float3 rgb)
{
    float l = Metallic.WorkingColor::luminance(max(rgb, float3(0.0f)));
    return max(rgb, float3(0.0f)) / max(1.0f - l, 1e-4f);
}

// Fast acos approximation matching UE6 FastMathThirdParty.ush (input in [0, 1]).
public float restirAcosFast(float x)
{
    x = saturate(x);
    return (-0.156583f * x + 0.5f * kLumenProbePi) * sqrt(max(1.0f - x, 0.0f));
}

} // namespace Metallic.Lumen
