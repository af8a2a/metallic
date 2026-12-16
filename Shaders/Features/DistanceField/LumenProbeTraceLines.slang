module LumenProbeTraceLines;

import ShaderCore;
import ParameterRoot;
import GlobalDistanceField;
import LumenAdaptiveProbes;
import LumenProbeMath;
import LumenScreenTrace;

using Metallic;
using Metallic.DistanceField;
using Metallic.Lumen;

static const uint kInvalidResourceIndex = 0xffffffffu;
static const uint kMaxProbeTraceRays = 256u;
static const uint kProbeOriginMarkerLines = 3u;
static const uint kMaxProbeTraceLines = kMaxProbeTraceRays + kProbeOriginMarkerLines;

// Matches LumenProbeTraceReadbackRecord (48B) in LumenProbeTraceReadback.h / LumenScreenProbeGather.slang.
struct LumenProbeTraceReadback
{
    float screenEnd;
    float detailEnd;
    float gdfMin;
    float gdfMax;
    float3 wrcRadiance;
    float gdfHitDistance;
    uint gdfClassification;
    uint gdfHitClipmap;
    uint gdfSteps;
    uint flags;
};

static const uint kReadbackReceiverValid = 1u << 0u;
static const uint kReadbackScreenAccepted = 1u << 2u;
static const uint kReadbackDetailAccepted = 1u << 4u;
static const uint kReadbackGDFInvoked = 1u << 5u;
static const uint kReadbackWRCSampled = 1u << 7u;

// GPU-resident 3D ray segment record preserved across frames while lockTraces (IsDrawLocked) is enabled.
struct LumenProbeTraceLineRecord
{
    float4 originAndLength;     // xyz = world origin, w = ray length (<= 0 means inactive)
    float4 directionAndSource;  // xyz = unit direction, w = 1 for probe origin cross, 0 for ray
    float4 colorAndAlpha;       // rgb = linear overlay color, a = alpha
};

struct LumenProbeTraceBuildParams
{
    ResourceHandle<StructuredBuffer<uint2>> probePositions;
    ResourceHandle<StructuredBuffer<float4>> probeRadiance;
    ResourceHandle<StructuredBuffer<float>> probeDistance;
    ResourceHandle<StructuredBuffer<uint>> probeOrigins;
    ResourceHandle<StructuredBuffer<uint>> probeTileAdaptiveCounts;
    ResourceHandle<StructuredBuffer<uint>> probeTileAdaptiveIndices;
    ResourceHandle<StructuredBuffer<LumenProbeTraceReadback>> probeTraceReadback;
    ResourceHandle<RWStructuredBuffer<LumenProbeTraceLineRecord>> outLines;
    ResourceHandle<Texture2D<float4>> position;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float>> sceneDepth;
    uint width;
    uint height;
    uint probeWidth;
    uint probeHeight;
    uint cursorTileX;
    uint cursorTileY;
    uint probeSlot;
    uint traceResolution;
    uint compactAtlas;
    uint4 readbackTiles;
    float distanceRange;
    uint hasCamera;
    uint padding0;
    uint padding1;
    ViewCameraConstants camera;
    float4 jitter;
};

struct LumenProbeTraceDrawParams
{
    ResourceHandle<Texture2D<float4>> sceneColor;
    ResourceHandle<Texture2D<float>> sceneDepth;
    ResourceHandle<StructuredBuffer<LumenProbeTraceLineRecord>> lines;
    uint width;
    uint height;
    uint lineCount;
    float lineWidthPx;
    uint hasCamera;
    ViewCameraConstants camera;
    float4 jitter;
};

uint resolveCursorProbeIndex(LumenProbeTraceBuildParams params)
{
    const uint2 tile = uint2(params.cursorTileX, params.cursorTileY);
    if (tile.x >= params.probeWidth || tile.y >= params.probeHeight) {
        return kLumenInvalidProbe;
    }
    if (params.compactAtlas != 0u) {
        const uint tileIndex = lumenPackedUniformProbeIndex(tile, params.probeWidth);
        if (params.probeSlot == 0u) {
            return tileIndex;
        }
        const uint uniformCount = params.probeWidth * params.probeHeight;
        const uint logicalIndex = lumenProbeIndex(tile, params.probeSlot, params.probeWidth);
        let origins = resolveUniform(params.probeOrigins);
        let tileCounts = resolveUniform(params.probeTileAdaptiveCounts);
        let tileIndices = resolveUniform(params.probeTileAdaptiveIndices);
        const uint listStart = tileIndex * kLumenAdaptiveProbesPerTile;
        const uint listCount = tileCounts[tileIndex];
        for (uint entry = 0u; entry < listCount; ++entry) {
            const uint probe = uniformCount + tileIndices[listStart + entry];
            if (origins[probe] == logicalIndex) {
                return probe;
            }
        }
        return kLumenInvalidProbe;
    }
    return lumenProbeIndex(tile, params.probeSlot, params.probeWidth);
}

void classifyFallbackSource(uint source, float rawDistance, float distanceRange,
    out float3 outColor, out float outLength, out float outAlpha)
{
    outAlpha = 0.92f;
    if (source == 5u) {
        // Screen trace hit
        outColor = float3(1.0f, 0.18f, 0.18f);
        outLength = max(rawDistance, 0.05f);
    } else if (source == 9u) {
        // Mesh SDF / detail trace hit
        outColor = float3(0.18f, 1.0f, 0.25f);
        outLength = max(rawDistance, 0.05f);
    } else if (source == kGlobalDistanceFieldHit) {
        // Global Distance Field hit
        outColor = float3(0.22f, 0.55f, 1.0f);
        outLength = max(rawDistance, 0.05f);
    } else if (source == 6u) {
        // World Radiance Cache sample
        outColor = float3(0.12f, 0.95f, 1.0f);
        outLength = rawDistance > 0.0f ? min(rawDistance, distanceRange) : distanceRange;
        outAlpha = 0.82f;
    } else if (source == kGlobalDistanceFieldUnavailable || source == kGlobalDistanceFieldStepLimit) {
        // GDF unavailable / step limit anomaly
        outColor = float3(0.98f, 0.36f, 0.08f);
        outLength = rawDistance > 0.0f ? min(rawDistance, distanceRange) : distanceRange;
        outAlpha = 0.70f;
    } else {
        // Miss / sky
        outColor = float3(0.85f, 0.72f, 0.22f);
        outLength = rawDistance > 0.0f ? min(rawDistance, distanceRange) : distanceRange;
        outAlpha = 0.42f;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void lumenBuildProbeTraceLinesMain(uint3 thread : SV_DispatchThreadID)
{
    const uint lineIdx = thread.x;
    if (lineIdx >= kMaxProbeTraceLines) {
        return;
    }

    LumenProbeTraceBuildParams params = getParameters<LumenProbeTraceBuildParams>();
    RWStructuredBuffer<LumenProbeTraceLineRecord> outLines = resolveUniform(params.outLines);
    LumenProbeTraceLineRecord record = (LumenProbeTraceLineRecord)0;

    const uint probe = resolveCursorProbeIndex(params);
    if (probe == kLumenInvalidProbe) {
        outLines[lineIdx] = record;
        return;
    }

    const uint2 probePixel = resolveUniform(params.probePositions)[probe];
    if (probePixel.x == kLumenInvalidProbe || probePixel.x >= params.width || probePixel.y >= params.height) {
        outLines[lineIdx] = record;
        return;
    }

    float3 origin = float3(0.0f);
    float linearDepth = 0.0f;
    bool hasOrigin = false;
    if (params.position.index != kInvalidResourceIndex) {
        float4 receiver = resolveUniform(params.position).Load(int3(probePixel, 0));
        if (receiver.w > 0.0f) {
            origin = receiver.xyz;
            linearDepth = receiver.w;
            hasOrigin = true;
        }
    } else if (params.sceneDepth.index != kInvalidResourceIndex && params.hasCamera != 0u) {
        float deviceZ = resolveUniform(params.sceneDepth).Load(int3(probePixel, 0));
        if (deviceZ > 0.0f) {
            ScreenTraceProjection proj = makeScreenTraceProjection(params.camera, params.jitter.xy);
            linearDepth = screenTraceConvertFromDeviceZ(proj, deviceZ);
            float2 screenUV = (float2(probePixel) + 0.5f) / float2(params.width, params.height);
            origin = screenTraceScreenToWorld(proj, screenTraceScreenPosition(screenUV), linearDepth);
            hasOrigin = linearDepth > 0.0f;
        }
    }
    if (!hasOrigin) {
        outLines[lineIdx] = record;
        return;
    }

    float3 receiverNormal = float3(0.0f);
    if (params.normal.index != kInvalidResourceIndex) {
        float3 n = resolveUniform(params.normal).Load(int3(probePixel, 0)).xyz;
        float nLen = length(n);
        if (nLen > 1e-4f) {
            receiverNormal = n / nLen;
        }
    }

    // Emit a 3-axis world-space origin marker at the selected probe position.
    if (lineIdx >= kMaxProbeTraceRays) {
        const uint axis = lineIdx - kMaxProbeTraceRays;
        const float3 dir = axis == 0u ? float3(1.0f, 0.0f, 0.0f) :
            (axis == 1u ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
        const float halfExtent = clamp(linearDepth * 0.018f, 0.025f, 0.25f);
        record.originAndLength = float4(origin + receiverNormal * 0.02f - dir * halfExtent, halfExtent * 2.0f);
        record.directionAndSource = float4(dir, 1.0f);
        record.colorAndAlpha = params.probeSlot == 0u
            ? float4(1.0f, 0.95f, 0.15f, 1.0f)
            : float4(1.0f, 0.20f, 1.0f, 1.0f);
        outLines[lineIdx] = record;
        return;
    }

    const uint rayCount = params.traceResolution * params.traceResolution;
    if (lineIdx >= rayCount) {
        outLines[lineIdx] = record;
        return;
    }

    const uint2 lane = uint2(lineIdx % params.traceResolution, lineIdx / params.traceResolution);
    const float2 probeUV = (float2(lane) + 0.5f) / float(params.traceResolution);
    const float3 rayDir = lumenEquiAreaSphericalMapping(probeUV);
    const float3 rayOrigin = origin + 0.05f * rayDir + 0.05f * receiverNormal;

    const uint traceAddress = (probe * params.traceResolution + lane.y) * params.traceResolution + lane.x;
    const float4 rawTrace = resolveUniform(params.probeRadiance)[traceAddress];
    const float rawDistance = resolveUniform(params.probeDistance)[traceAddress];

    float3 rayColor = float3(0.0f);
    float rayLen = 0.0f;
    float rayAlpha = 0.9f;
    bool usedReadback = false;

    if (params.probeTraceReadback.index != kInvalidResourceIndex &&
        params.readbackTiles.z > 0u && params.readbackTiles.w > 0u) {
        const int2 relTile = int2(params.cursorTileX, params.cursorTileY) - int2(params.readbackTiles.xy);
        if (all(relTile >= 0) && all(uint2(relTile) < params.readbackTiles.zw)) {
            const uint rbProbe = (uint(relTile.y) * params.readbackTiles.z + uint(relTile.x)) *
                kLumenProbeSlotsPerTile + params.probeSlot;
            const uint rbAddress = (rbProbe * params.traceResolution + lane.y) * params.traceResolution + lane.x;
            const LumenProbeTraceReadback rb = resolveUniform(params.probeTraceReadback)[rbAddress];
            usedReadback = true;
            if ((rb.flags & kReadbackReceiverValid) == 0u) {
                outLines[lineIdx] = record;
                return;
            }
            if ((rb.flags & kReadbackScreenAccepted) != 0u) {
                rayColor = float3(1.0f, 0.18f, 0.18f);
                rayLen = rawDistance > 0.0f ? rawDistance : max(rb.screenEnd, 0.05f);
                rayAlpha = 0.95f;
            } else if ((rb.flags & kReadbackDetailAccepted) != 0u) {
                rayColor = float3(0.18f, 1.0f, 0.25f);
                rayLen = rb.detailEnd > 0.0f ? rb.detailEnd : max(rawDistance, 0.05f);
                rayAlpha = 0.95f;
            } else if ((rb.flags & kReadbackGDFInvoked) != 0u && rb.gdfClassification == kGlobalDistanceFieldHit) {
                rayColor = float3(0.22f, 0.55f, 1.0f);
                rayLen = rb.gdfHitDistance > 0.0f ? rb.gdfHitDistance : max(rawDistance, 0.05f);
                rayAlpha = 0.95f;
            } else if ((rb.flags & kReadbackWRCSampled) != 0u) {
                rayColor = float3(0.12f, 0.95f, 1.0f);
                const float wrcLen = rb.gdfMax > 0.0f ? rb.gdfMax : (rawDistance > 0.0f ? rawDistance : params.distanceRange);
                rayLen = min(max(wrcLen, 0.15f), params.distanceRange);
                rayAlpha = 0.82f;
            } else if ((rb.flags & kReadbackGDFInvoked) != 0u &&
                (rb.gdfClassification == kGlobalDistanceFieldUnavailable ||
                 rb.gdfClassification == kGlobalDistanceFieldStepLimit)) {
                rayColor = float3(0.98f, 0.36f, 0.08f);
                rayLen = min(max(rawDistance > 0.0f ? rawDistance : params.distanceRange, 0.15f), params.distanceRange);
                rayAlpha = 0.70f;
            } else {
                rayColor = float3(0.85f, 0.72f, 0.22f);
                rayLen = min(max(rawDistance > 0.0f ? rawDistance : params.distanceRange, 0.15f), params.distanceRange);
                rayAlpha = 0.42f;
            }
        }
    }

    if (!usedReadback) {
        const uint source = uint(max(rawTrace.a, 0.0f) + 0.5f);
        classifyFallbackSource(source, rawDistance, params.distanceRange, rayColor, rayLen, rayAlpha);
    }

    record.originAndLength = float4(rayOrigin, max(rayLen, 0.0f));
    record.directionAndSource = float4(rayDir, 0.0f);
    record.colorAndAlpha = float4(rayColor, rayAlpha);
    outLines[lineIdx] = record;
}

struct BackdropVertOut
{
    float4 position : SV_Position;
};

struct BackdropFragOut
{
    float4 color : SV_Target0;
    float depth : SV_Depth;
};

[shader("vertex")]
BackdropVertOut lumenProbeTraceBackdropVS(uint vertexId : SV_VertexID)
{
    float2 pos = float2((vertexId == 1u) ? 3.0f : -1.0f, (vertexId == 2u) ? 3.0f : -1.0f);
    BackdropVertOut output;
    output.position = float4(pos, 0.0f, 1.0f);
    return output;
}

[shader("fragment")]
BackdropFragOut lumenProbeTraceBackdropFS(BackdropVertOut input)
{
    LumenProbeTraceDrawParams params = getParameters<LumenProbeTraceDrawParams>();
    int2 pixel = clamp(int2(input.position.xy), int2(0, 0), int2(int(params.width) - 1, int(params.height) - 1));
    BackdropFragOut output;
    float3 scene = resolveUniform(params.sceneColor).Load(int3(pixel, 0)).rgb;
    output.color = float4(scene, 1.0f);
    output.depth = params.sceneDepth.index != kInvalidResourceIndex
        ? resolveUniform(params.sceneDepth).Load(int3(pixel, 0))
        : 0.0f;
    return output;
}

struct TraceLineVertOut
{
    float4 position : SV_Position;
    float4 color : TEXCOORD0;
    float edgeCoord : TEXCOORD1;
    float alongCoord : TEXCOORD2;
};

[shader("vertex")]
TraceLineVertOut lumenProbeTraceLinesVS(uint vertexId : SV_VertexID)
{
    TraceLineVertOut output;
    output.position = float4(0.0f, 0.0f, 0.0f, 0.0f);
    output.color = float4(0.0f);
    output.edgeCoord = 0.0f;
    output.alongCoord = 0.0f;

    LumenProbeTraceDrawParams params = getParameters<LumenProbeTraceDrawParams>();
    if (params.hasCamera == 0u) {
        return output;
    }

    const uint lineIdx = vertexId / 6u;
    const uint corner = vertexId % 6u;
    if (lineIdx >= params.lineCount) {
        return output;
    }

    const LumenProbeTraceLineRecord line = resolveUniform(params.lines)[lineIdx];
    const float segLen = line.originAndLength.w;
    if (segLen <= 1e-5f) {
        return output;
    }

    float3 p0 = line.originAndLength.xyz;
    float3 p1 = p0 + line.directionAndSource.xyz * segLen;

    ScreenTraceProjection proj = makeScreenTraceProjection(params.camera, params.jitter.xy);
    const float zNear = max(params.camera.clipOrtho.x, 0.0001f);
    if (!proj.orthographic) {
        const float vz0 = dot(p0 - proj.eye, proj.forward);
        const float vz1 = dot(p1 - proj.eye, proj.forward);
        if (vz0 <= zNear && vz1 <= zNear) {
            return output;
        }
        if (vz0 < zNear) {
            const float t = (zNear - vz0) / max(vz1 - vz0, 1e-6f);
            p0 = lerp(p0, p1, saturate(t));
        } else if (vz1 < zNear) {
            const float t = (zNear - vz1) / max(vz0 - vz1, 1e-6f);
            p1 = lerp(p1, p0, saturate(t));
        }
    }

    float4 clip0 = screenTraceWorldToClip(proj, p0);
    float4 clip1 = screenTraceWorldToClip(proj, p1);
    // Metallic raster pipelines flip clip Y into Vulkan NDC (Y down).
    clip0.y = -clip0.y;
    clip1.y = -clip1.y;
    if (clip0.w <= 1e-6f || clip1.w <= 1e-6f) {
        return output;
    }

    const float2 viewportSize = float2(max(params.width, 1u), max(params.height, 1u));
    const float2 ndc0 = clip0.xy / clip0.w;
    const float2 ndc1 = clip1.xy / clip1.w;
    const float2 deltaPx = (ndc1 - ndc0) * 0.5f * viewportSize;
    const float lenPx = length(deltaPx);
    const float2 dirPx = lenPx > 1e-4f ? (deltaPx / lenPx) : float2(1.0f, 0.0f);
    const float2 perpPx = float2(-dirPx.y, dirPx.x);

    const bool isMarker = line.directionAndSource.w > 0.5f;
    const float halfWidthPx = max(params.lineWidthPx, 0.5f) * (isMarker ? 0.85f : 0.5f);
    const float2 offsetNdc = perpPx * halfWidthPx * (2.0f / viewportSize);

    // 2 triangles per line segment (6 vertices): (0,-1)-(1,-1)-(1,+1) and (0,-1)-(1,+1)-(0,+1).
    const bool atEnd = (corner == 1u || corner == 2u || corner == 4u);
    const float side = (corner == 2u || corner == 4u || corner == 5u) ? 1.0f : -1.0f;

    float4 clipPos = atEnd ? clip1 : clip0;
    clipPos.xy += offsetNdc * (side * clipPos.w);
    // Slight reversed-Z bias toward the camera so rays on receiver surfaces do not z-fight.
    clipPos.z = min(clipPos.z + 2e-5f * clipPos.w, clipPos.w);

    output.position = clipPos;
    output.color = line.colorAndAlpha;
    output.edgeCoord = side;
    output.alongCoord = atEnd ? 1.0f : 0.0f;
    return output;
}

[shader("fragment")]
float4 lumenProbeTraceLinesFS(TraceLineVertOut input) : SV_Target0
{
    const float edgeFade = 1.0f - smoothstep(0.65f, 1.0f, abs(input.edgeCoord));
    // Subtle intensity fade from bright probe origin toward ray endpoint so ray direction reads immediately.
    const float alongBoost = lerp(1.15f, 0.85f, input.alongCoord);
    return float4(input.color.rgb * alongBoost, input.color.a * edgeFade);
}
