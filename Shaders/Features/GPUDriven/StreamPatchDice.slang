#language slang 2026
module StreamPatchDice;

import ShaderCore;
import GPUDriven;
import VisibilityTessellation;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamPatchDicePush> gPush;

// ============================================================================
// UE6 Nanite Adaptive Micropoly Tessellation — Phase 2 SW Dice + HW Mesh Hybrid
// (mirrors UE6 NaniteDice.ush + NaniteRasterizer.usf)
// ============================================================================
// Pipeline stages consuming StreamVisibleLeafPatch produced by StreamPatchSplit:
//   0. Clear   : zeroes 64-bit SW pixel buffer, diceStats & diceIndirect.
//   1. Prepare : compacts visibleLeaves into SW Dice / HW Mesh index queues and
//                writes VkDispatchIndirectCommand (offset 0) &
//                VkDrawMeshTasksIndirectCommandEXT (offset 12).
//   2. SW Dice : 1 workgroup (64 threads) per SW leaf patch; cooperative LDS
//                vertex displacement/projection + 24.4 fixed-point subpixel
//                half-space rasterization via 64-bit atomic InterlockedMax.
//   3. HW Mesh : 1 Mesh Shader workgroup (64 threads) per HW leaf patch (zero
//                Task Shader overhead), writing visibility + domain + depth.
//   4. Resolve : fullscreen analytical pass decoding winning 64-bit SW entries
//                with exact perspective-correct barycentrics, displaced normal,
//                ray-cone LOD, and reverse-Z SV_Depth merge against HW depth.

struct DecodedLeafSource
{
    float3 worldPos[3];
    float3 worldNrm[3];
    float2 uv[3];
    uint recordIndex;
    uint sourceTriIndex;
    uint materialIndex;
    uint pageIndex;
    uint clusterIndex;
    bool doubleSided;
    bool reflected;
};

[ForceInline]
float3 transformDiceNormal(StreamActiveGroup group, float3 localN, out bool outReflected)
{
    float3 w0 = group.world0.xyz;
    float3 w1 = group.world1.xyz;
    float3 w2 = group.world2.xyz;
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    float det = dot(w0, c0);
    outReflected = det < 0.0;
    // Match VisibilityTessellationStream.slang: cofactor already includes det sign;
    // negate once more for reflected instances so displaced normal points outward.
    float3 wn = c0 * localN.x + c1 * localN.y + c2 * localN.z;
    if (outReflected) { wn = -wn; }
    return safeNormalize(wn, float3(0.0, 1.0, 0.0));
}

[ForceInline]
bool decodeLeafSourceTriangle(StreamVisibleLeafPatch leaf, out DecodedLeafSource outSrc)
{
    outSrc = (DecodedLeafSource)0;
    uint recordIndex = unpackStreamPatchRecord(leaf.packedRecordTri);
    uint triIndex = unpackStreamPatchTri(leaf.packedRecordTri);

    let visibleRecords = resolveUniform(ResourceHandle<StructuredBuffer<CompactStreamVisibleRecord>>(gPush.visibleRecordsBuffer));
    let activeGroups = resolveUniform(ResourceHandle<StructuredBuffer<StreamActiveGroup>>(gPush.activeGroupsBuffer));
    let pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.pageBuffer));
    let pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.pageTableBuffer));
    let streamParams = resolveUniform(ResourceHandle<ByteAddressBuffer>(gPush.streamParamsBuffer));

    VisibleClusterRecord record;
    float3 a, b, c;
    StreamTriangleDecodeContext ctx;
    if (!decodeStreamTriangle(recordIndex, triIndex, visibleRecords, activeGroups,
            pages, pageTable, streamPageWordCount(streamParams), record, a, b, c, ctx)) {
        return false;
    }

    StreamActiveGroup group = activeGroups[record.dataIndex];
    uint payloadBytes = pages[ctx.page + 12u];
    uint normalOffsetBytes = pages[ctx.page + 16u];
    uint uvOffsetBytes = pages[ctx.page + 17u];
    uint normalFormat = pages[ctx.page + 21u];
    uint normalStride = streamNormalStride(normalFormat);

    float3 faceN = safeNormalize(cross(b - a, c - a), float3(0.0, 1.0, 0.0));
    float3 localNormals[3] = {faceN, faceN, faceN};
    if ((ctx.flags & kStreamPayloadAttrNormal) != 0u && normalStride != 0u &&
        normalOffsetBytes <= payloadBytes) {
        localNormals[0] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.x, normalFormat);
        localNormals[1] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.y, normalFormat);
        localNormals[2] = streamLoadNormal(pages, ctx.page, normalOffsetBytes, ctx.vertices.z, normalFormat);
    }

    float2 localUvs[3] = {float2(0.0, 0.0), float2(0.0, 0.0), float2(0.0, 0.0)};
    if ((ctx.flags & kStreamPayloadAttrTexcoord0) != 0u && (uvOffsetBytes & 3u) == 0u &&
        uvOffsetBytes <= payloadBytes) {
        uint uvBase = ctx.page + uvOffsetBytes / 4u;
        localUvs[0] = asfloat(uint2(pages[uvBase + ctx.vertices.x * 2u], pages[uvBase + ctx.vertices.x * 2u + 1u]));
        localUvs[1] = asfloat(uint2(pages[uvBase + ctx.vertices.y * 2u], pages[uvBase + ctx.vertices.y * 2u + 1u]));
        localUvs[2] = asfloat(uint2(pages[uvBase + ctx.vertices.z * 2u], pages[uvBase + ctx.vertices.z * 2u + 1u]));
    }

    // Apply pipeline-native StreamSkinning when active on this instance.
    if (gPush.skinInstancesBuffer != 0xffffffffu && (group.flags & kStreamAssemblyGroupFlagPart) == 0u) {
        StreamSkinningInstanceHeader skinHeader =
            loadStreamSkinInstance(gPush.skinInstancesBuffer, group.gpuSceneInstanceIndex);
        if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
            StreamSkinningHandles skinHandles;
            skinHandles.instancesBuffer = gPush.skinInstancesBuffer;
            skinHandles.bonesBuffer = gPush.skinBonesBuffer;
            skinHandles.weightsBuffer = gPush.skinWeightsBuffer;
            skinHandles.pageTableBuffer = gPush.skinPageTableBuffer;
            float3 defP, defN, defT;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.x, false,
                a, localNormals[0], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            a = defP; localNormals[0] = defN;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.y, false,
                b, localNormals[1], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            b = defP; localNormals[1] = defN;
            deformStreamLocalVertex(skinHandles, skinHeader, group.pageIndex, ctx.vertices.z, false,
                c, localNormals[2], float3(1.0, 0.0, 0.0), true, defP, defN, defT);
            c = defP; localNormals[2] = defN;
        }
    }

    outSrc.worldPos[0] = group.world0.xyz * a.x + group.world1.xyz * a.y + group.world2.xyz * a.z + group.world3.xyz;
    outSrc.worldPos[1] = group.world0.xyz * b.x + group.world1.xyz * b.y + group.world2.xyz * b.z + group.world3.xyz;
    outSrc.worldPos[2] = group.world0.xyz * c.x + group.world1.xyz * c.y + group.world2.xyz * c.z + group.world3.xyz;

    bool reflected = false;
    outSrc.worldNrm[0] = transformDiceNormal(group, localNormals[0], reflected);
    outSrc.worldNrm[1] = transformDiceNormal(group, localNormals[1], reflected);
    outSrc.worldNrm[2] = transformDiceNormal(group, localNormals[2], reflected);
    outSrc.uv[0] = localUvs[0];
    outSrc.uv[1] = localUvs[1];
    outSrc.uv[2] = localUvs[2];
    outSrc.recordIndex = recordIndex;
    outSrc.sourceTriIndex = triIndex;
    outSrc.materialIndex = leaf.packedRatesAndFlags >> 17u;
    outSrc.pageIndex = group.pageIndex;
    outSrc.clusterIndex = record.clusterIndex;
    outSrc.doubleSided = (record.flags & kCompactStreamRecordDoubleSided) != 0u;
    outSrc.reflected = reflected;
    return true;
}

// ============================================================================
// Phase 0: Clear 64-bit SW pixel buffer, diceStats & indirect commands
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamPatchDiceClearMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint idx = dispatchID.x;
    if (idx == 0u) {
        if ((gPush.flags & kStreamPatchDiceFlagLatePass) == 0u) {
            let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchDiceStats>>(gPush.diceStatsBuffer));
            stats[0].swLeafCount = 0u;
            stats[0].hwLeafCount = 0u;
            stats[0].swDicedTriangles = 0u;
            stats[0].hwDicedTriangles = 0u;
            stats[0].swRasterizedTriangles = 0u;
            stats[0].swResolvedPixels = 0u;
            stats[0].lateSwLeafCount = 0u;
            stats[0].lateHwLeafCount = 0u;
        }

        let args = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.diceIndirectBuffer));
        // [0..2]: SW Compute Dice VkDispatchIndirectCommand
        args[0] = 0u; args[1] = 1u; args[2] = 1u;
        // [3..5]: HW Mesh Hybrid VkDrawMeshTasksIndirectCommandEXT
        args[3] = 0u; args[4] = 1u; args[5] = 1u;
    }

    uint pixelCount = gPush.width * gPush.height;
    if (idx < pixelCount) {
        let swPixels = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.swPixelBuffer));
        swPixels[idx] = 0ull;
    }
}

// ============================================================================
// Phase 1: Compact visibleLeaves into SW Dice & HW Mesh indirect queues
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void streamPatchDicePrepareMain(uint3 dispatchID : SV_DispatchThreadID)
{
    uint leafIdx = dispatchID.x;
    let splitStats = resolveUniform(ResourceHandle<StructuredBuffer<StreamPatchSplitStats>>(gPush.splitStatsBuffer));
    uint totalLeaves = min(splitStats[0].visibleLeafPatches, gPush.leafCapacity);
    if (leafIdx >= totalLeaves) { return; }

    let visibleLeaves = resolveUniform(ResourceHandle<StructuredBuffer<StreamVisibleLeafPatch>>(gPush.visibleLeavesBuffer));
    StreamVisibleLeafPatch leaf = visibleLeaves[leafIdx];
    uint dicedTris = leaf.packedMeta >> 16u;
    bool isSw = (leaf.packedRatesAndFlags & kStreamPatchLeafFlagSwDice) != 0u;

    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchDiceStats>>(gPush.diceStatsBuffer));
    let args = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.diceIndirectBuffer));
    bool isLate = (gPush.flags & kStreamPatchDiceFlagLatePass) != 0u;
    if (isSw) {
        uint slot = 0u;
        InterlockedAdd(args[0], 1u, slot);
        InterlockedAdd(stats[0].swLeafCount, 1u);
        InterlockedAdd(stats[0].swDicedTriangles, dicedTris);
        if (isLate) { InterlockedAdd(stats[0].lateSwLeafCount, 1u); }
        if (slot < gPush.leafCapacity) {
            let swList = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.swLeafIndicesBuffer));
            swList[slot] = leafIdx;
        }
    } else {
        uint slot = 0u;
        InterlockedAdd(args[3], 1u, slot);
        InterlockedAdd(stats[0].hwLeafCount, 1u);
        InterlockedAdd(stats[0].hwDicedTriangles, dicedTris);
        if (isLate) { InterlockedAdd(stats[0].lateHwLeafCount, 1u); }
        if (slot < gPush.leafCapacity) {
            let hwList = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.hwLeafIndicesBuffer));
            hwList[slot] = leafIdx;
        }
    }
}

// ============================================================================
// Phase 2: SW Micropoly Compute Dice (1 workgroup = 1 SW leaf patch)
// Cooperative LDS vertex evaluation + 24.4 subpixel 64-bit atomic Z-buffer
// ============================================================================
groupshared float3 g_DiceWorld[3];
groupshared float3 g_DiceNormal[3];
groupshared float2 g_DiceUv[3];
groupshared uint3  g_DicePatchBary;
groupshared uint3  g_DiceRates;
groupshared uint4  g_DicePattern;
groupshared uint   g_DiceValid;
groupshared uint   g_DiceFlags;      // bit 0: doubleSided, bit 1: reflected
groupshared uint   g_DiceMaterial;
groupshared uint   g_DiceLeafIndex;
groupshared uint   g_DiceRecordTri;
groupshared uint   g_DiceDebugSeed;
groupshared float4 g_DiceClip[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void streamPatchDiceSwMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    if (lane == 0u) {
        g_DiceValid = 0u;
        let args = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.diceIndirectBuffer));
        uint swCount = min(args[0], gPush.leafCapacity);
        if (groupID.x < swCount) {
            let swList = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.swLeafIndicesBuffer));
            uint leafIdx = swList[groupID.x];
            let visibleLeaves = resolveUniform(ResourceHandle<StructuredBuffer<StreamVisibleLeafPatch>>(gPush.visibleLeavesBuffer));
            StreamVisibleLeafPatch leaf = visibleLeaves[leafIdx];
            DecodedLeafSource src;
            if (decodeLeafSourceTriangle(leaf, src)) {
                g_DiceWorld[0] = src.worldPos[0];
                g_DiceWorld[1] = src.worldPos[1];
                g_DiceWorld[2] = src.worldPos[2];
                g_DiceNormal[0] = src.worldNrm[0];
                g_DiceNormal[1] = src.worldNrm[1];
                g_DiceNormal[2] = src.worldNrm[2];
                g_DiceUv[0] = src.uv[0];
                g_DiceUv[1] = src.uv[1];
                g_DiceUv[2] = src.uv[2];
                g_DicePatchBary = uint3(leaf.bary0, leaf.bary1, leaf.bary2);
                g_DiceRates = clamp(uint3(
                    (leaf.packedRatesAndFlags >> 0u) & 0xfu,
                    (leaf.packedRatesAndFlags >> 4u) & 0xfu,
                    (leaf.packedRatesAndFlags >> 8u) & 0xfu), 1u, 8u);
                g_DicePattern = tessPattern(tessData, g_DiceRates);
                g_DiceFlags = (src.doubleSided ? 1u : 0u) | (src.reflected ? 2u : 0u);
                g_DiceMaterial = src.materialIndex;
                g_DiceLeafIndex = leafIdx;
                g_DiceRecordTri = leaf.packedRecordTri;
                g_DiceValid = 1u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_DiceValid == 0u) { return; }

    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants vc = views[0];
    TessMaterial mat = tessMaterial(tessData, g_DiceMaterial);

    // Cooperative vertex evaluation in LDS (pattern.y <= 64).
    if (lane < g_DicePattern.y) {
        float3 localBary = tessBary(tessData, g_DicePattern, lane);
        float3 bary = streamPatchLeafDomain(localBary, g_DiceRates, g_DicePatchBary, g_DiceWorld);
        float3 p, n;
        float2 uv;
        tessSourceDomain(bary, g_DiceWorld, g_DiceNormal, g_DiceUv, p, n, uv);
        p += n * tessHeight(mat, uv);
        g_DiceClip[lane] = streamPatchWorldToClip(p, vc);
    }
    GroupMemoryBarrierWithGroupSync();

    bool doubleSided = (g_DiceFlags & 1u) != 0u;
    bool reflected = (g_DiceFlags & 2u) != 0u;
    uint leafIdx = g_DiceLeafIndex;
    uint triCount = g_DicePattern.w;
    uint rasterizedLocal = 0u;

    for (uint t = lane; t < triCount; t += 64u) {
        uint3 tri = tessTriangle(tessData, g_DicePattern, t);
        if (reflected) { tri = tri.xzy; }
        float4 c0 = g_DiceClip[tri.x];
        float4 c1 = g_DiceClip[tri.y];
        float4 c2 = g_DiceClip[tri.z];
        if (c0.w <= 1e-5 || c1.w <= 1e-5 || c2.w <= 1e-5) { continue; }
        uint swTag = ((leafIdx + 1u) << 7u) | (t & 0x7fu);
        hybridRasterTriangle(c0, c1, c2, swTag, doubleSided, gPush.width, gPush.height, 4u, gPush.swPixelBuffer);
        ++rasterizedLocal;
    }

    if (rasterizedLocal > 0u) {
        let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchDiceStats>>(gPush.diceStatsBuffer));
        InterlockedAdd(stats[0].swRasterizedTriangles, rasterizedLocal);
    }
}

// ============================================================================
// Phase 3: HW Mesh Hybrid Path (direct drawMeshTasksIndirect, zero Task Shader)
// ============================================================================
struct DiceHwVertex
{
    float4 position : SV_Position;
    [vk::location(0)] float2 uv : TEXCOORD0;
    [vk::location(1)] float2 bary : TEXCOORD1;
    [vk::location(2)] float3 world : TEXCOORD2;
    [vk::location(3)] nointerpolation uint visibilityId : TEXCOORD3;
    [vk::location(4)] nointerpolation uint doubleSided : TEXCOORD4;
    [vk::location(5)] nointerpolation uint debugPatchSeed : TEXCOORD5;
};

struct DiceHwPrimitive
{
    uint triIndex : SV_PrimitiveID;
};

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void streamPatchDiceHwMeshMain(
    uint3 groupID : SV_GroupID,
    uint lane : SV_GroupIndex,
    out vertices DiceHwVertex vertices[64],
    out indices uint3 triangles[128],
    out primitives DiceHwPrimitive primitives[128])
{
    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    if (lane == 0u) {
        g_DiceValid = 0u;
        let args = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.diceIndirectBuffer));
        uint hwCount = min(args[3], gPush.leafCapacity);
        if (groupID.x < hwCount) {
            let hwList = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.hwLeafIndicesBuffer));
            uint leafIdx = hwList[groupID.x];
            let visibleLeaves = resolveUniform(ResourceHandle<StructuredBuffer<StreamVisibleLeafPatch>>(gPush.visibleLeavesBuffer));
            StreamVisibleLeafPatch leaf = visibleLeaves[leafIdx];
            DecodedLeafSource src;
            if (decodeLeafSourceTriangle(leaf, src)) {
                g_DiceWorld[0] = src.worldPos[0];
                g_DiceWorld[1] = src.worldPos[1];
                g_DiceWorld[2] = src.worldPos[2];
                g_DiceNormal[0] = src.worldNrm[0];
                g_DiceNormal[1] = src.worldNrm[1];
                g_DiceNormal[2] = src.worldNrm[2];
                g_DiceUv[0] = src.uv[0];
                g_DiceUv[1] = src.uv[1];
                g_DiceUv[2] = src.uv[2];
                g_DicePatchBary = uint3(leaf.bary0, leaf.bary1, leaf.bary2);
                g_DiceRates = clamp(uint3(
                    (leaf.packedRatesAndFlags >> 0u) & 0xfu,
                    (leaf.packedRatesAndFlags >> 4u) & 0xfu,
                    (leaf.packedRatesAndFlags >> 8u) & 0xfu), 1u, 8u);
                g_DicePattern = tessPattern(tessData, g_DiceRates);
                g_DiceFlags = (src.doubleSided ? 1u : 0u) | (src.reflected ? 2u : 0u);
                g_DiceMaterial = src.materialIndex;
                g_DiceRecordTri = packVisibilityId(src.recordIndex, src.sourceTriIndex);
                g_DiceDebugSeed = tessDebugPatchSeed(
                    tessDebugHash(src.pageIndex ^ 0x9e3779b9u) ^ tessDebugHash(src.clusterIndex + 1u),
                    src.sourceTriIndex, g_DicePatchBary);
                g_DiceValid = 1u;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_DiceValid == 0u) {
        SetMeshOutputCounts(0, 0);
        return;
    }

    uint vertCount = min(g_DicePattern.y, 64u);
    uint triCount = min(g_DicePattern.w, 128u);
    SetMeshOutputCounts(vertCount, triCount);

    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants vc = views[0];
    TessMaterial mat = tessMaterial(tessData, g_DiceMaterial);
    uint doubleSided = g_DiceFlags & 1u;
    bool reflected = (g_DiceFlags & 2u) != 0u;

    if (lane < vertCount) {
        float3 localBary = tessBary(tessData, g_DicePattern, lane);
        float3 bary = streamPatchLeafDomain(localBary, g_DiceRates, g_DicePatchBary, g_DiceWorld);
        float3 p, n;
        float2 uv;
        tessSourceDomain(bary, g_DiceWorld, g_DiceNormal, g_DiceUv, p, n, uv);
        p += n * tessHeight(mat, uv);
        vertices[lane].position = streamPatchWorldToClip(p, vc);
        vertices[lane].uv = uv;
        vertices[lane].bary = bary.yz;
        vertices[lane].world = p;
        vertices[lane].visibilityId = g_DiceRecordTri;
        vertices[lane].doubleSided = doubleSided;
        vertices[lane].debugPatchSeed = g_DiceDebugSeed;
    }

    for (uint t = lane; t < triCount; t += 64u) {
        uint3 tri = tessTriangle(tessData, g_DicePattern, t);
        triangles[t] = reflected ? tri.xzy : tri;
        primitives[t].triIndex = t;
    }
}

[shader("fragment")]
TessFragment streamPatchDiceHwFragMain(
    DiceHwVertex input,
    uint triIndex : SV_PrimitiveID,
    bool front : SV_IsFrontFace)
{
    if (!front && input.doubleSided == 0u) { discard; }
    TessFragment output;
    output.visibility = input.visibilityId;
    output.domain = tessSurfaceDomain(input.bary, input.world, input.uv, front);
    uint c = tessDebugHash(input.debugPatchSeed ^ tessDebugHash(triIndex + 1u));
    output.debugColor = float4(0.3 + 0.5 * float3(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u) / 255.0, 1.0);
    return output;
}

// ============================================================================
// Phase 4: SW Analytical Resolve (Fullscreen Graphics Merge into VBuffer + Depth)
// ============================================================================
struct DiceResolveVertex
{
    float4 position : SV_Position;
};

struct DiceResolveFragment
{
    uint visibility : SV_Target0;
    float4 domain : SV_Target1;
    float4 debugColor : SV_Target2;
    float depth : SV_Depth;
};

[shader("vertex")]
DiceResolveVertex streamPatchDiceResolveVertMain(uint vertexId : SV_VertexID)
{
    DiceResolveVertex output;
    float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[shader("fragment")]
DiceResolveFragment streamPatchDiceResolveFragMain(DiceResolveVertex input)
{
    uint2 px = uint2(input.position.xy);
    if (px.x >= gPush.width || px.y >= gPush.height) { discard; }

    let swPixels = resolveUniform(ResourceHandle<StructuredBuffer<uint64_t>>(gPush.swPixelBuffer));
    uint64_t packed = swPixels[px.y * gPush.width + px.x];
    if (packed == 0ull) { discard; }

    uint low32 = uint(packed & 0xffffffffull);
    uint encodedLeaf = low32 >> 7u;
    if (encodedLeaf == 0u) { discard; }
    uint leafIdx = encodedLeaf - 1u;
    uint dicedTri = low32 & 0x7fu;
    float swDepth = asfloat(uint(packed >> 32u));

    if (leafIdx >= gPush.leafCapacity) { discard; }
    let visibleLeaves = resolveUniform(ResourceHandle<StructuredBuffer<StreamVisibleLeafPatch>>(gPush.visibleLeavesBuffer));
    StreamVisibleLeafPatch leaf = visibleLeaves[leafIdx];

    DecodedLeafSource src;
    if (!decodeLeafSourceTriangle(leaf, src)) { discard; }

    let tessData = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(gPush.tessellationBuffer));
    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants vc = views[0];
    TessMaterial mat = tessMaterial(tessData, src.materialIndex);

    uint3 patchBary = uint3(leaf.bary0, leaf.bary1, leaf.bary2);
    uint3 rates = clamp(uint3(
        (leaf.packedRatesAndFlags >> 0u) & 0xfu,
        (leaf.packedRatesAndFlags >> 4u) & 0xfu,
        (leaf.packedRatesAndFlags >> 8u) & 0xfu), 1u, 8u);
    uint4 pattern = tessPattern(tessData, rates);
    if (dicedTri >= pattern.w) { discard; }

    uint3 tri = tessTriangle(tessData, pattern, dicedTri);
    if (src.reflected) { tri = tri.xzy; }

    float3 srcBary[3];
    float3 worldP[3];
    float2 uvP[3];
    float4 clipP[3];
    float2 screenP[3];
    float2 viewport = float2(gPush.width, gPush.height);

    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        float3 localBary = tessBary(tessData, pattern, tri[i]);
        srcBary[i] = streamPatchLeafDomain(localBary, rates, patchBary, src.worldPos);
        float3 p, n;
        float2 uv;
        tessSourceDomain(srcBary[i], src.worldPos, src.worldNrm, src.uv, p, n, uv);
        p += n * tessHeight(mat, uv);
        worldP[i] = p;
        uvP[i] = uv;
        clipP[i] = streamPatchWorldToClip(p, vc);
        screenP[i] = (clipP[i].xy / max(clipP[i].w, 1e-6) * 0.5 + 0.5) * viewport;
    }

    // Exact screen-space barycentrics at pixel center + perspective correction.
    float2 e1 = screenP[1] - screenP[0];
    float2 e2 = screenP[2] - screenP[0];
    float area2 = e1.x * e2.y - e2.x * e1.y;
    bool front = area2 < 0.0;
    float2 q = float2(px) + 0.5 - screenP[0];
    float invArea = abs(area2) > 1e-12 ? (1.0 / area2) : 0.0;
    float l1 = (q.x * e2.y - q.y * e2.x) * invArea;
    float l2 = (e1.x * q.y - e1.y * q.x) * invArea;
    float l0 = 1.0 - l1 - l2;

    float3 invW = float3(
        1.0 / max(clipP[0].w, 1e-6),
        1.0 / max(clipP[1].w, 1e-6),
        1.0 / max(clipP[2].w, 1e-6));
    float3 pw = float3(l0 * invW.x, l1 * invW.y, l2 * invW.z);
    float pwSum = pw.x + pw.y + pw.z;
    float3 persp = abs(pwSum) > 1e-20 ? (pw / pwSum) : float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    float3 finalBary = srcBary[0] * persp.x + srcBary[1] * persp.y + srcBary[2] * persp.z;

    // Exact analytical displaced triangle normal & ray-cone LOD (no quad-helper ddx/ddy drift).
    float3 faceCross = cross(worldP[1] - worldP[0], worldP[2] - worldP[0]);
    float worldArea = length(faceCross);
    float3 n = worldArea > 1e-15 ? (faceCross / worldArea) * (front ? 1.0 : -1.0) : float3(0.0, 1.0, 0.0);
    uint2 oct = uint2(round(saturate(tessEncodeNormal(n) * 0.5 + 0.5) * 4095.0));
    float packedNormal = float(oct.x | (oct.y << 12u));

    float2 duv1 = uvP[1] - uvP[0];
    float2 duv2 = uvP[2] - uvP[0];
    float uvArea = abs(duv1.x * duv2.y - duv1.y * duv2.x);
    float lod = uvArea > 1e-20 ? 0.5 * log2(uvArea / max(worldArea, 1e-20)) : 0.0;

    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamPatchDiceStats>>(gPush.diceStatsBuffer));
    InterlockedAdd(stats[0].swResolvedPixels, 1u);

    uint seed = tessDebugPatchSeed(
        tessDebugHash(src.pageIndex ^ 0x9e3779b9u) ^ tessDebugHash(src.clusterIndex + 1u),
        src.sourceTriIndex, patchBary);
    uint c = tessDebugHash(seed ^ tessDebugHash(dicedTri + 1u));

    DiceResolveFragment output;
    output.visibility = packVisibilityId(src.recordIndex, src.sourceTriIndex);
    output.domain = float4(finalBary.yz, lod, packedNormal);
    output.debugColor = float4(0.3 + 0.5 * float3(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u) / 255.0, 1.0);
    output.depth = swDepth;
    return output;
}
