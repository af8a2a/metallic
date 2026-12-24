#language slang 2026
module StreamVoxelRaster;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamVoxelRasterPush> gPush;

groupshared uint gVoxelInstanceCulled;

// ============================================================================
// UE6 Nanite Voxels: Low-Register GPU 4x4x4 Brick Projection & DDA Rasterizer
// ============================================================================
// - Phase 0: Reset counters (preserving assemblyVoxelProxies) & publish Phase 2 DispatchIndirect args.
// - Phase 1: Rasterize static StreamVoxelInstance[].
// - Phase 2: Rasterize dynamic Assembly/Part Voxel Proxies via DispatchIndirect.
// Optimizations:
// 1. Instance-level Frustum + HZB occlusion cull on lane 0 (conservativeSphereScreenRect + mipLevel bump).
// 2. Streaming 8-corner clip AABB via precomputed LocalVoxelToClip (zero float4[8] spill).
// 3. 1x1 bricks: direct HZB mip-0 Early-Z reject; multi-pixel bricks: 2x2 HZB cull with mipLevel bump.
// 4. Perspective scalar reverse-Z depth (A / hitT + B) + hoisted local ray differentials.
// 5. Wave-coalesced stats telemetry (1 global atomic per warp per instance instead of per brick).

bool invertBasis3x3(float3 c0, float3 c1, float3 c2, out float3 r0, out float3 r1, out float3 r2)
{
    float3 x0 = cross(c1, c2);
    float det = dot(c0, x0);
    if (!isfinite(det) || abs(det) < 1e-10) {
        r0 = float3(1.0, 0.0, 0.0);
        r1 = float3(0.0, 1.0, 0.0);
        r2 = float3(0.0, 0.0, 1.0);
        return false;
    }
    float invDet = 1.0 / det;
    float3 x1 = cross(c2, c0);
    float3 x2 = cross(c0, c1);
    r0 = x0 * invDet;
    r1 = x1 * invDet;
    r2 = x2 * invDet;
    return true;
}

uint voxelHzbMipDim(uint baseDim, uint mip)
{
    uint d = max(baseDim, 1u);
    for (uint i = 0u; i < mip; ++i) {
        d = max(1u, (d + 1u) / 2u);
    }
    return d;
}

uint voxelHzbMipOffset(uint width, uint height, uint mip)
{
    uint offset = 0u;
    uint w = max(width, 1u);
    uint h = max(height, 1u);
    for (uint i = 0u; i < mip; ++i) {
        offset += w * h;
        w = max(1u, (w + 1u) / 2u);
        h = max(1u, (h + 1u) / 2u);
    }
    return offset;
}

bool voxelRectHzbOccluded(
    float2 minScreen,
    float2 maxScreen,
    float maxReverseZ,
    uint width,
    uint height,
    uint hzbBufferHandle,
    uint hzbMipCount)
{
    if (hzbBufferHandle == 0xffffffffu || hzbMipCount == 0u) {
        return false;
    }
    float2 viewport = float2(max(width, 1u), max(height, 1u));
    float2 rectMin = clamp(minScreen - 1.0, float2(0.0, 0.0), viewport - 1.0);
    float2 rectMax = clamp(maxScreen + 1.0, float2(0.0, 0.0), viewport - 1.0);
    float maxExtent = max(rectMax.x - rectMin.x, rectMax.y - rectMin.y);
    uint mipLevel = min(
        hzbMipCount - 1u,
        maxExtent > 1.0 ? uint(ceil(log2(maxExtent))) : 0u);
    uint mipWidth = voxelHzbMipDim(width, mipLevel);
    uint mipHeight = voxelHzbMipDim(height, mipLevel);
    float mipScale = exp2(-float(mipLevel));
    uint2 minTexel = min(uint2(rectMin * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    uint2 maxTexel = min(uint2(rectMax * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    if (any(maxTexel - minTexel > 1u) && (mipLevel + 1u) < hzbMipCount) {
        ++mipLevel;
        mipWidth = voxelHzbMipDim(width, mipLevel);
        mipHeight = voxelHzbMipDim(height, mipLevel);
        mipScale *= 0.5;
        minTexel = min(uint2(rectMin * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
        maxTexel = min(uint2(rectMax * mipScale), uint2(mipWidth - 1u, mipHeight - 1u));
    }
    if (any(maxTexel - minTexel > 1u)) {
        return false;
    }
    uint mipOffset = voxelHzbMipOffset(width, height, mipLevel);
    let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(hzbBufferHandle));
    float d00 = hzb[mipOffset + minTexel.y * mipWidth + minTexel.x];
    float d10 = hzb[mipOffset + minTexel.y * mipWidth + maxTexel.x];
    float d01 = hzb[mipOffset + maxTexel.y * mipWidth + minTexel.x];
    float d11 = hzb[mipOffset + maxTexel.y * mipWidth + maxTexel.x];
    return conservativeDepthOccluded(maxReverseZ, float4(d00, d10, d01, d11));
}

bool voxelInstanceSphereCulled(float3 worldCenter, float worldRadius, ViewConstants view)
{
    ViewCameraConstants cam = view.current;
    ViewCameraBasis basis = view.currentBasis;
    float3 d = worldCenter - cam.eye.xyz;
    float vz = dot(d, basis.forward.xyz);
    float zNear = max(cam.clipOrtho.x, 1e-4);
    float zFar = max(cam.clipOrtho.y, zNear + 1e-4);
    if (vz + worldRadius < zNear || vz - worldRadius > zFar) {
        return true;
    }

    bool isOrtho = basis.upHalfFov.w > 0.5;
    float3 rightUnit = safeNormalize(basis.rightHalfFov.xyz, float3(1.0, 0.0, 0.0));
    float3 upUnit = safeNormalize(basis.upHalfFov.xyz, float3(0.0, 1.0, 0.0));
    float3 viewCenter = float3(dot(d, rightUnit), dot(d, upUnit), vz);

    if (!isOrtho) {
        float tanHalfX = max(length(basis.rightHalfFov.xyz), 1e-4);
        float tanHalfY = max(length(basis.upHalfFov.xyz), 1e-4);
        float invCosX = rsqrt(1.0 + tanHalfX * tanHalfX);
        float invCosY = rsqrt(1.0 + tanHalfY * tanHalfY);
        if (abs(viewCenter.x) * invCosX - vz * (tanHalfX * invCosX) > worldRadius) { return true; }
        if (abs(viewCenter.y) * invCosY - vz * (tanHalfY * invCosY) > worldRadius) { return true; }
    }

    if (gPush.hzbBuffer == 0xffffffffu || gPush.hzbMipCount == 0u) {
        return false;
    }
    float4 rect;
    float aspect = max(cam.viewport.x, 1e-3);
    float fovY = clamp(cam.viewport.w, 0.017453292, 3.12413936);
    float orthoH = isOrtho ? max(cam.clipOrtho.z, 2e-4) : 0.0;
    if (!conservativeSphereScreenRect(
            viewCenter, worldRadius, float2(float(gPush.width), float(gPush.height)),
            aspect, fovY, orthoH, zNear, rect)) {
        return false;
    }
    float nearestZ = max(vz - worldRadius - max(0.002, worldRadius * 0.01), zNear);
    float maxRevZ = conservativeProjectDepth(nearestZ, zNear, zFar, isOrtho);
    return voxelRectHzbOccluded(
        rect.xy, rect.zw, maxRevZ, gPush.width, gPush.height, gPush.hzbBuffer, gPush.hzbMipCount);
}

void accumulateClipCorner(float4 clip, float2 viewport,
    inout float2 minScreen, inout float2 maxScreen, inout float maxCornerDepth,
    inout bool anyInFront, inout bool anyBehind)
{
    if (clip.w > 1e-4) {
        anyInFront = true;
        float invW = 1.0 / clip.w;
        float2 s = (clip.xy * invW * 0.5 + 0.5) * viewport;
        minScreen = min(minScreen, s);
        maxScreen = max(maxScreen, s);
        maxCornerDepth = max(maxCornerDepth, saturate(clip.z * invW));
    } else {
        anyBehind = true;
    }
}

void rasterizeVoxelInstance(
    uint instIdx,
    bool isDynamicProxy,
    StreamVoxelInstance inst,
    uint lane,
    StructuredBuffer<StreamVoxelCluster> clusters,
    StructuredBuffer<StreamVoxelBrick> bricks,
    StructuredBuffer<StreamVoxelAttribute> attributes,
    RWStructuredBuffer<StreamVoxelVisibleBrick> visibleBricks,
    RWStructuredBuffer<StreamVoxelRasterStats> stats,
    RWStructuredBuffer<uint64_t> pixelBuffer,
    ViewConstants view)
{
    if ((inst.flags & kStreamVoxelInstFlagVisible) == 0u || inst.clusterIndex >= gPush.clusterCount) {
        return;
    }
    StreamVoxelCluster cluster = clusters[inst.clusterIndex];
    if (cluster.brickCount == 0u || cluster.voxelSize <= 0.0) { return; }

    float3 w0 = float3(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2]);
    float3 w1 = float3(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2]);
    float3 w2 = float3(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2]);
    float3 w3 = float3(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2]);

    if (lane == 0u) {
        gVoxelInstanceCulled = 0u;
        float3 localC = float3(cluster.boundsCenterX, cluster.boundsCenterY, cluster.boundsCenterZ);
        float3 worldC = w0 * localC.x + w1 * localC.y + w2 * localC.z + w3;
        float instScale = max(length(w0), max(length(w1), length(w2)));
        float worldR = max(cluster.boundsRadius, cluster.voxelSize) * instScale;
        if (voxelInstanceSphereCulled(worldC, worldR, view)) {
            gVoxelInstanceCulled = 1u;
        } else {
            InterlockedAdd(stats[0].visibleInstances, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gVoxelInstanceCulled != 0u) { return; }

    float3 invR0, invR1, invR2;
    if (!invertBasis3x3(w0, w1, w2, invR0, invR1, invR2)) { return; }

    float voxelSize = cluster.voxelSize;
    float rcpVoxelSize = 1.0 / voxelSize;
    float2 viewport = float2(float(gPush.width), float(gPush.height));
    uint effectiveClusterMat = inst.materialOverrideIndex != kStreamVoxelInvalidIndex
        ? inst.materialOverrideIndex
        : cluster.materialIndex;

    float4 clipOrigin = streamProjectWorldToClip(w3, view);
    float4 clipAxisX  = streamProjectWorldToClip(w3 + w0 * voxelSize, view) - clipOrigin;
    float4 clipAxisY  = streamProjectWorldToClip(w3 + w1 * voxelSize, view) - clipOrigin;
    float4 clipAxisZ  = streamProjectWorldToClip(w3 + w2 * voxelSize, view) - clipOrigin;

    ViewCameraBasis basis = view.currentBasis;
    bool isOrtho = basis.upHalfFov.w > 0.5;
    float zNear = max(view.current.clipOrtho.x, 1e-4);
    float zFar = max(view.current.clipOrtho.y, zNear + 1e-4);
    float revZScale = (zNear * zFar) / (zFar - zNear);
    float revZBias = -zNear / (zFar - zNear);

    float3 relEye = view.current.eye.xyz - w3;
    float3 eyeLocal = float3(dot(invR0, relEye), dot(invR1, relEye), dot(invR2, relEye)) * rcpVoxelSize;
    float3 fwdLocal = float3(dot(invR0, basis.forward.xyz), dot(invR1, basis.forward.xyz), dot(invR2, basis.forward.xyz)) * rcpVoxelSize;
    float3 rightHalfLocal = float3(dot(invR0, basis.rightHalfFov.xyz), dot(invR1, basis.rightHalfFov.xyz), dot(invR2, basis.rightHalfFov.xyz)) * rcpVoxelSize;
    float3 upHalfLocal = float3(dot(invR0, basis.upHalfFov.xyz), dot(invR1, basis.upHalfFov.xyz), dot(invR2, basis.upHalfFov.xyz)) * rcpVoxelSize;
    float3 dRdLocalDx = rightHalfLocal * (basis.forward.w * 2.0);
    float3 dRdLocalDy = upHalfLocal * (-basis.rightHalfFov.w * 2.0);
    float3 rdLocalOrigin = fwdLocal - rightHalfLocal + upHalfLocal;

    bool hasHzb = gPush.hzbBuffer != 0xffffffffu && gPush.hzbMipCount > 0u;
    float2 jitter = view.frame.z != 0u ? view.jitter.xy : float2(0.0, 0.0);
    bool useSoftEdge = isDynamicProxy && view.frame.z != 0u;
    float ignFrameOffset = float(view.frame.x & 63u) * 5.588238;

    uint instTested = 0u;
    uint instHits = 0u;

    for (uint localBrick = lane; localBrick < cluster.brickCount; localBrick += 128u) {
        uint brickIdx = cluster.brickOffset + localBrick;
        if (brickIdx >= gPush.brickCount) { break; }

        StreamVoxelBrick rawBrick = bricks[brickIdx];
        if ((rawBrick.reverseBrickBitsLo | rawBrick.reverseBrickBitsHi) == 0u) { continue; }
        DecodedStreamVoxelBrick brick = decodeStreamVoxelBrick(rawBrick);

        float3 sp = float3(brick.startPos);
        float3 bm = float3(brick.brickMax);
        float4 c000 = clipOrigin + clipAxisX * sp.x + clipAxisY * sp.y + clipAxisZ * sp.z;
        float4 cDx = clipAxisX * bm.x;
        float4 cDy = clipAxisY * bm.y;
        float4 cDz = clipAxisZ * bm.z;

        float2 minScreen = float2(1e9, 1e9);
        float2 maxScreen = float2(-1e9, -1e9);
        float maxCornerDepth = 0.0;
        bool anyInFront = false;
        bool anyBehind = false;

        accumulateClipCorner(c000, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        float4 c100 = c000 + cDx;
        accumulateClipCorner(c100, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        float4 c010 = c000 + cDy;
        accumulateClipCorner(c010, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        float4 c110 = c100 + cDy;
        accumulateClipCorner(c110, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        accumulateClipCorner(c000 + cDz, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        accumulateClipCorner(c100 + cDz, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        accumulateClipCorner(c010 + cDz, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);
        accumulateClipCorner(c110 + cDz, viewport, minScreen, maxScreen, maxCornerDepth, anyInFront, anyBehind);

        if (!anyInFront) { continue; }
        if (anyBehind) { maxCornerDepth = 1.0; }
        float maxCornerDepthBiased = min(maxCornerDepth + 1e-4, 1.0);
        uint maxCornerKey = asuint(maxCornerDepthBiased);

        // Exact pixel-center fill rule: streamProjectWorldToClip already includes -jitter,
        // so ray (px + 0.5 + jitter) intersects [minScreen, maxScreen] iff px in [ceil(min - 0.5), floor(max - 0.5)].
        int2 minPx = !anyBehind
            ? max(int2(ceil(minScreen - 0.501)), int2(0, 0))
            : max(int2(floor(minScreen)), int2(0, 0));
        int2 maxPx = !anyBehind
            ? min(int2(floor(maxScreen - 0.499)), int2(int(gPush.width) - 1, int(gPush.height) - 1))
            : min(int2(ceil(maxScreen)), int2(int(gPush.width) - 1, int(gPush.height) - 1));
        if (minPx.x > maxPx.x || minPx.y > maxPx.y) { continue; }

        if (hasHzb && !anyBehind) {
            if (minPx.x == maxPx.x && minPx.y == maxPx.y) {
                let hzb = resolveUniform(ResourceHandle<StructuredBuffer<float>>(gPush.hzbBuffer));
                float hzbD = hzb[uint(minPx.y) * gPush.width + uint(minPx.x)];
                if (conservativeDepthOccluded(maxCornerDepthBiased, float4(hzbD, hzbD, hzbD, hzbD))) {
                    continue;
                }
            } else if (voxelRectHzbOccluded(minScreen, maxScreen, maxCornerDepthBiased,
                    gPush.width, gPush.height, gPush.hzbBuffer, gPush.hzbMipCount)) {
                continue;
            }
        }

        if ((maxPx.x - minPx.x) > 128) { maxPx.x = minPx.x + 128; }
        if ((maxPx.y - minPx.y) > 128) { maxPx.y = minPx.y + 128; }

        uint vbIdx = 0xffffffffu;
        bool brickOverflowed = false;

        float3 roLocalPersp = eyeLocal - sp;
        float startPxX = float(minPx.x) + 0.5 + jitter.x;
        float startPxY = float(minPx.y) + 0.5 + jitter.y;
        float3 rdLocalRow = rdLocalOrigin + startPxX * dRdLocalDx + startPxY * dRdLocalDy;

        for (int py = minPx.y; py <= maxPx.y && !brickOverflowed; ++py) {
            uint rowBase = uint(py) * gPush.width;
            float3 rdLocalCur = rdLocalRow;
            for (int px = minPx.x; px <= maxPx.x; ++px) {
                uint pixelAddr = rowBase + uint(px);
                uint existingKey = uint(pixelBuffer[pixelAddr] >> 32u);
                if (maxCornerKey <= existingKey) {
                    rdLocalCur += dRdLocalDx;
                    continue;
                }

                ++instTested;
                float3 roLocal;
                float3 rdLocal;
                float3 orthoRoWorld = float3(0.0);
                float3 orthoRdWorld = float3(0.0);
                if (!isOrtho) {
                    roLocal = roLocalPersp;
                    rdLocal = rdLocalCur;
                } else {
                    float2 pixelCenter = float2(float(px) + 0.5, float(py) + 0.5) + jitter;
                    orthoRoWorld = rayOriginFromPixel(pixelCenter, view);
                    orthoRdWorld = rayDirectionFromPixel(pixelCenter, view);
                    float3 relOrigin = orthoRoWorld - w3;
                    roLocal = float3(dot(invR0, relOrigin), dot(invR1, relOrigin), dot(invR2, relOrigin)) * rcpVoxelSize - sp;
                    rdLocal = float3(dot(invR0, orthoRdWorld), dot(invR1, orthoRdWorld), dot(invR2, orthoRdWorld)) * rcpVoxelSize;
                }

                float bias = 0.02 * rsqrt(max(dot(rdLocal, rdLocal), 1e-8));
                float softEdgeNoise = -1.0;
                if (useSoftEdge) {
                    float2 ignCoord = float2(float(px) + ignFrameOffset, float(py) + ignFrameOffset);
                    softEdgeNoise = frac(52.9829189 * frac(dot(ignCoord, float2(0.06711056, 0.00583715))));
                }
                uint hitVoxel = 0u;
                float hitT = 0.0;
                if (streamVoxelTraceBrickDDASoft(
                        roLocal, rdLocal, brick.reverseBrickBits, brick.brickMax, bias, softEdgeNoise, hitVoxel, hitT)) {
                    float depth = 0.0;
                    bool validHit = false;
                    if (!isOrtho) {
                        if (hitT > zNear) {
                            depth = saturate(revZScale / hitT + revZBias);
                            validHit = true;
                        }
                    } else {
                        float4 hitClip = streamProjectWorldToClip(orthoRoWorld + orthoRdWorld * hitT, view);
                        if (hitClip.w > 1e-5) {
                            depth = saturate(hitClip.z / hitClip.w);
                            validHit = true;
                        }
                    }
                    if (validHit) {
                        uint key = asuint(depth);
                        if (key > existingKey) {
                            if (vbIdx == 0xffffffffu) {
                                uint allocated = 0u;
                                InterlockedAdd(stats[0].visibleBricks, 1u, allocated);
                                if (allocated >= gPush.visibleBrickCapacity) {
                                    InterlockedAdd(stats[0].overflowBricks, 1u);
                                    brickOverflowed = true;
                                    break;
                                }
                                uint brickMat = effectiveClusterMat;
                                if (inst.materialOverrideIndex == kStreamVoxelInvalidIndex && gPush.attributeCount > 0u) {
                                    uint firstAttrIdx = cluster.attrBaseOffset + brick.vertOffset;
                                    if (firstAttrIdx < gPush.attributeCount) {
                                        uint attrMat = attributes[firstAttrIdx].materialIndex;
                                        if (attrMat != kStreamVoxelInvalidIndex) {
                                            brickMat = attrMat;
                                        }
                                    }
                                }
                                if (brickMat == kStreamVoxelInvalidIndex) { brickMat = 0u; }
                                StreamVoxelVisibleBrick vb;
                                vb.voxelInstanceIndex = isDynamicProxy ? (instIdx | kStreamVoxelDynamicInstBit) : instIdx;
                                vb.brickIndex = brickIdx;
                                vb.clusterIndex = inst.clusterIndex;
                                vb.materialIndex = brickMat;
                                visibleBricks[allocated] = vb;
                                vbIdx = allocated;
                            }

                            uint visId = packStreamVoxelVisibilityId(vbIdx, hitVoxel);
                            InterlockedMax(pixelBuffer[pixelAddr],
                                (uint64_t(key) << 32u) | uint64_t(visId));
                            ++instHits;
                        }
                    }
                }
                rdLocalCur += dRdLocalDx;
            }
            rdLocalRow += dRdLocalDy;
        }
    }

    // Wave-coalesced telemetry: 1 global atomic per warp per instance instead of per brick!
    uint waveTested = WaveActiveSum(instTested);
    uint waveHits = WaveActiveSum(instHits);
    if (WaveIsFirstLane()) {
        if (waveTested > 0u) { InterlockedAdd(stats[0].rasterizedPixels, waveTested); }
        if (waveHits > 0u) { InterlockedAdd(stats[0].ddaHits, waveHits); }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void streamVoxelRasterMain(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    let stats = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelRasterStats>>(gPush.statsBuffer));

    if (gPush.phase == 0u) {
        if (groupID.x == 0u && lane == 0u) {
            uint proxies = stats[0].assemblyVoxelProxies;
            StreamVoxelRasterStats cleared = {};
            cleared.assemblyVoxelProxies = proxies;
            stats[0] = cleared;
            if (gPush.indirectArgsBuffer != 0xffffffffu) {
                let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
                indirectArgs[0] = min(proxies, gPush.dynamicInstanceCapacity);
                indirectArgs[1] = 1u;
                indirectArgs[2] = 1u;
            }
        }
        return;
    }

    if (gPush.phase == 3u) {
        if (groupID.x == 0u && lane == 0u) {
            StreamVoxelRasterStats zeroed = {};
            stats[0] = zeroed;
            if (gPush.indirectArgsBuffer != 0xffffffffu) {
                let indirectArgs = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(gPush.indirectArgsBuffer));
                indirectArgs[0] = 0u;
                indirectArgs[1] = 1u;
                indirectArgs[2] = 1u;
            }
        }
        return;
    }

    uint instIdx = groupID.x + groupID.y * 65535u;
    bool isDynamicProxy = (gPush.phase == 2u);
    StreamVoxelInstance inst;
    if (!isDynamicProxy) {
        if (gPush.phase != 1u || instIdx >= gPush.staticInstanceCount || gPush.instancesBuffer == 0xffffffffu) {
            return;
        }
        let instances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.instancesBuffer));
        inst = instances[instIdx];
    } else {
        uint dynamicCount = min(stats[0].assemblyVoxelProxies, gPush.dynamicInstanceCapacity);
        if (instIdx >= dynamicCount || gPush.dynamicInstancesBuffer == 0xffffffffu) {
            return;
        }
        let dynamicInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelInstance>>(gPush.dynamicInstancesBuffer));
        inst = dynamicInstances[instIdx];
    }

    let clusters = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelCluster>>(gPush.clustersBuffer));
    let bricks = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelBrick>>(gPush.bricksBuffer));
    let attributes = resolveUniform(ResourceHandle<StructuredBuffer<StreamVoxelAttribute>>(gPush.attributesBuffer));
    let visibleBricks = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamVoxelVisibleBrick>>(gPush.visibleBricksBuffer));
    let pixelBuffer = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(gPush.pixelBuffer));
    let views = resolveUniform(ResourceHandle<StructuredBuffer<ViewConstants>>(gPush.viewConstantsBuffer));
    ViewConstants view = views[0];

    rasterizeVoxelInstance(instIdx, isDynamicProxy, inst, lane,
        clusters, bricks, attributes, visibleBricks, stats, pixelBuffer, view);
}
