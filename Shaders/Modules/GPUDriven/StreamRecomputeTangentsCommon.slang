#language slang 2026
implementing GPUDriven;

#include "../../Interop/StreamRecomputeTangents.h"

namespace Metallic.GPUDriven
{
// ============================================================================
// UE6 Nanite Recompute Tangents Common (mirrors NaniteRecomputeTangentsCommon.ush)
// ============================================================================

public static const uint kStreamRecomputeStateClusterCounter    = METALLIC_STREAM_RECOMPUTE_STATE_CLUSTER_COUNTER;
public static const uint kStreamRecomputeStateVertexEnd         = METALLIC_STREAM_RECOMPUTE_STATE_VERTEX_END;
public static const uint kStreamRecomputeStateOverflowCounter   = METALLIC_STREAM_RECOMPUTE_STATE_OVERFLOW_COUNTER;
public static const uint kStreamRecomputeStateWeldHashMask      = METALLIC_STREAM_RECOMPUTE_STATE_WELD_HASH_MASK;
public static const uint kStreamRecomputeStateFinalLocal        = METALLIC_STREAM_RECOMPUTE_STATE_FINAL_LOCAL;
public static const uint kStreamRecomputeStateWeldPending       = METALLIC_STREAM_RECOMPUTE_STATE_WELD_PENDING;
public static const uint kStreamRecomputeStateWeldResolved      = METALLIC_STREAM_RECOMPUTE_STATE_WELD_RESOLVED;
public static const uint kStreamRecomputeStateWeldFallback      = METALLIC_STREAM_RECOMPUTE_STATE_WELD_FALLBACK;
public static const uint kStreamRecomputeStateFailed            = METALLIC_STREAM_RECOMPUTE_STATE_FAILED;
public static const uint kStreamRecomputeStateTris              = METALLIC_STREAM_RECOMPUTE_STATE_TRIS;
public static const uint kStreamRecomputeStateDegenerateFaces   = METALLIC_STREAM_RECOMPUTE_STATE_DEGENERATE_FACES;
public static const uint kStreamRecomputeStateOpenFans          = METALLIC_STREAM_RECOMPUTE_STATE_OPEN_FANS;
public static const uint kStreamRecomputeStateWeldInsertFailed  = METALLIC_STREAM_RECOMPUTE_STATE_WELD_INSERT_FAILED;
public static const uint kStreamRecomputeStateArgsClusters      = METALLIC_STREAM_RECOMPUTE_STATE_ARGS_CLUSTERS;
public static const uint kStreamRecomputeStateArgsResolve       = METALLIC_STREAM_RECOMPUTE_STATE_ARGS_RESOLVE;
public static const uint kStreamRecomputeStateWords             = METALLIC_STREAM_RECOMPUTE_STATE_WORDS;

public static const uint kStreamRecomputeNormalStateMask    = METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_MASK;
public static const uint kStreamRecomputeNormalStateNone    = METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_NONE;
public static const uint kStreamRecomputeNormalStatePending = METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_PENDING;
public static const uint kStreamRecomputeNormalStateFinal   = METALLIC_STREAM_RECOMPUTE_NORMAL_STATE_FINAL;

public static const uint kStreamRecomputeNormalPathClosed   = METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_CLOSED;
public static const uint kStreamRecomputeNormalPathWelded   = METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_WELDED;
public static const uint kStreamRecomputeNormalPathFallback = METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_FALLBACK;
public static const uint kStreamRecomputeNormalPathFailed   = METALLIC_STREAM_RECOMPUTE_NORMAL_PATH_FAILED;

public static const uint kStreamRecomputeInvalidOffset  = METALLIC_STREAM_RECOMPUTE_INVALID_OFFSET;
public static const uint kStreamRecomputeWeldSlotU64s   = METALLIC_STREAM_RECOMPUTE_WELD_SLOT_U64S;
public static const uint kStreamRecomputeMinWeldSlots   = METALLIC_STREAM_RECOMPUTE_MIN_WELD_SLOTS;
public static const uint kStreamRecomputeMaxProbes      = METALLIC_STREAM_RECOMPUTE_MAX_PROBES;

public uint streamRecomputeHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

public uint makeRecomputedNormalStateBits(uint state, uint path)
{
    return (state & kStreamRecomputeNormalStateMask) | ((path & 3u) << 2u);
}

float2 streamRecomputeEncodeOct(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float2 oct = l1 > 1e-12 ? (n.xy / l1) : float2(0.0, 0.0);
    if (n.z < 0.0) {
        float2 signNotZero = float2(oct.x >= 0.0 ? 1.0 : -1.0, oct.y >= 0.0 ? 1.0 : -1.0);
        oct = (1.0 - abs(oct.yx)) * signNotZero;
    }
    return clamp(oct, -1.0, 1.0);
}

float3 streamRecomputeDecodeOct(float2 oct)
{
    float3 n = float3(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
    if (n.z < 0.0) {
        float2 oldXY = n.xy;
        n.x = (1.0 - abs(oldXY.y)) * (oldXY.x >= 0.0 ? 1.0 : -1.0);
        n.y = (1.0 - abs(oldXY.x)) * (oldXY.y >= 0.0 ? 1.0 : -1.0);
    }
    return safeNormalize(n, float3(0.0, 1.0, 0.0));
}

// 16x2 signed octahedral normal packing (32 bits total, matches UE6 PackRecomputedNormal16x2).
public uint packRecomputedNormal16x2(float3 n)
{
    float2 oct = streamRecomputeEncodeOct(n);
    int2 q = int2(round(clamp(oct, -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16u);
}

public float3 unpackRecomputedNormal16x2(uint packed)
{
    int sx = int(packed << 16u) >> 16;
    int sy = int(packed) >> 16;
    float2 oct = clamp(float2(float(sx), float(sy)) / 32767.0, -1.0, 1.0);
    return streamRecomputeDecodeOct(oct);
}

// 15x2 signed octahedral normal packing (30 bits total, stashed in entry.y >> 2 while pending weld).
public uint packRecomputedNormal15x2(float3 n)
{
    float2 oct = streamRecomputeEncodeOct(n);
    int2 q = int2(round(clamp(oct, -1.0, 1.0) * 16383.0));
    return (uint(q.x) & 0x7fffu) | ((uint(q.y) & 0x7fffu) << 15u);
}

public float3 unpackRecomputedNormal15x2(uint packed30)
{
    int sx = int(packed30 << 17u) >> 17;
    int sy = int((packed30 >> 15u) << 17u) >> 17;
    float2 oct = clamp(float2(float(sx), float(sy)) / 16383.0, -1.0, 1.0);
    return streamRecomputeDecodeOct(oct);
}

// Exact UE6 NaniteRecomputeTangents.usf::ResolveRecomputedNormal:
//   - Relative mode (!absoluteMode): Rodrigues rotation of ImportedNormal by Rotation(RestSum -> SkinnedSum).
//     Preserves authored hard edges/bevels and remains robust when neighboring clusters are culled.
//   - Absolute mode (absoluteMode): uses normalized SkinnedSum directly, oriented to agree with ImportedNormal.
public bool resolveRecomputedNormal(
    float3 restSum,
    float3 skinnedSum,
    float3 importedNormal,
    bool absoluteMode,
    out float3 outNormal)
{
    outNormal = float3(0.0, 0.0, 1.0);
    const float minSumLenSq = 1.0; // Fixed-point units
    float skinnedLenSq = dot(skinnedSum, skinnedSum);
    float importedLenSq = dot(importedNormal, importedNormal);
    if (skinnedLenSq < minSumLenSq || importedLenSq < 1e-12) {
        return false;
    }

    float3 B = skinnedSum * rsqrt(skinnedLenSq);
    float3 V = importedNormal * rsqrt(importedLenSq);
    if (absoluteMode) {
        outNormal = dot(B, V) < 0.0 ? -B : B;
        return true;
    }

    float restLenSq = dot(restSum, restSum);
    if (restLenSq < minSumLenSq) {
        return false;
    }
    float3 A = restSum * rsqrt(restLenSq);
    float C = dot(A, B);
    if (C < -0.9999) {
        outNormal = B;
        return true;
    }

    // Rodrigues rotation of V by the shortest-arc rotation taking A to B (K = A x B).
    float3 K = cross(A, B);
    float3 rotated = V * C + cross(K, V) + K * (dot(K, V) / (1.0 + C));
    outNormal = safeNormalize(rotated, B);
    return true;
}

} // namespace Metallic.GPUDriven
