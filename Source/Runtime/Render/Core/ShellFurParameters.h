#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define SHELLFUR_FLOAT4(name) \
    float name[4]             \
    {                         \
    }
#define SHELLFUR_UINT4(name) \
    uint32_t name[4]         \
    {                        \
    }
using ShellFurUInt = uint32_t;
#else
import ShaderCore;
import VirtualShadowMapCommon;
import VirtualShadowMapWorld;
using Metallic;
using Metallic.Shadow;
namespace Metallic {
#define SHELLFUR_FLOAT4(name) float4 name
#define SHELLFUR_UINT4(name) uint4 name
typealias ShellFurUInt = uint;
#endif

static const ShellFurUInt kShellFurClusterMaxVertices = 64u;
static const ShellFurUInt kShellFurClusterMaxTriangles = 64u;
static const ShellFurUInt kShellFurFinClusterMaxEdges = 16u;
static const ShellFurUInt kShellFurMaxShellCount = 64u;
static const ShellFurUInt kShellFurMaxSceneLights = 32u;
static const ShellFurUInt kShellFurInvalidTextureSlot = 0xFFFFFFFFu;
static const ShellFurUInt kShellFurTexFlagLengthDensity = 1u << 0u;
static const ShellFurUInt kShellFurTexFlagCombFlow = 1u << 1u;
static const ShellFurUInt kShellFurTexFlagColorTint = 1u << 2u;
static const ShellFurUInt kShellFurFinEdgeFlagBoundary = 1u << 0u;
static const ShellFurUInt kShellFurOverdrawHistogramBins = 256u;
static const ShellFurUInt kShellFurOverdrawStatsUints = 260u; // [0..255]: bins (255 = 255+), [256]: sum, [257]: coveredPx, [258]: max, [259]: totalPx
static const ShellFurUInt kShellFurPreCullMaxBuckets = 256u;
static const ShellFurUInt kShellFurIndirectRowStride = 1024u;
static const ShellFurUInt kShellFurPreCullStateUints = 788u; // [0..255] counts, [256..511] offsets, [512..767] cursors, [768..771] counters, [772..783] 3x indirect cmds, [784..787] meta
static const ShellFurUInt kShellFurStateVisibleClusterCount = 768u;
static const ShellFurUInt kShellFurStateMinViewZ = 769u;
static const ShellFurUInt kShellFurStateMaxViewZ = 770u;
static const ShellFurUInt kShellFurStateVisibleFinCount = 771u;
static const ShellFurUInt kShellFurStateScatterCmdOffset = 772u; // uint[3] VkDispatchIndirectCommand (16 B aligned)
static const ShellFurUInt kShellFurStateShellCmdOffset = 776u;   // uint[3] VkDrawMeshTasksIndirectCommandEXT (16 B aligned)
static const ShellFurUInt kShellFurStateFinCmdOffset = 780u;     // uint[3] VkDrawMeshTasksIndirectCommandEXT (16 B aligned)
static const ShellFurUInt kShellFurStateMetaOffset = 784u;       // [0] totalShellTasks, [1] shellStrideX, [2] finCount, [3] finStrideX

// 64 B per vertex; smoothNormal is welded across spatial position seams to prevent shell cracks.
struct ShellFurVertex
{
    SHELLFUR_FLOAT4(positionLength); // xyz: local position, w: per-vertex length multiplier [0..1]
    SHELLFUR_FLOAT4(shadingNormalU); // xyz: original shading normal, w: uv.x
    SHELLFUR_FLOAT4(smoothNormalV);  // xyz: welded smooth extrusion normal, w: uv.y
    SHELLFUR_FLOAT4(tangent);        // xyz: tangent, w: bitangent sign (+1/-1)
};

// 64 B indexed meshlet cluster (up to 64 unique vertices, 64 triangles) with conservative normal cone.
struct ShellFurCluster
{
    SHELLFUR_FLOAT4(localBoundingSphere); // xyz: local center, w: local radius (before fur length expansion)
    SHELLFUR_FLOAT4(normalCone);          // xyz: local unit cone axis, w: halfAngle radians (>= 1.5 disables backface cull)
    SHELLFUR_UINT4(ranges);               // x: firstMeshletVertex, y: vertexCount (<=64), z: firstMeshletTriangle, w: triangleCount (<=64)
    SHELLFUR_UINT4(meta);                 // x: instanceIndex, y: maxLenUnorm16 | (maxCovUnorm16 << 16), z: reserved, w: reserved
};

// 48 B position-welded unique mesh edge for grazing-angle Silhouette Fins.
struct ShellFurFinEdge
{
    SHELLFUR_UINT4(vertexInstanceFlags); // x: v0, y: v1, z: instanceIndex, w: flags (bit0 = boundary edge)
    SHELLFUR_FLOAT4(faceNormal0Length);  // xyz: local unit face normal 0, w: local edge length
    SHELLFUR_FLOAT4(faceNormal1Coord);   // xyz: local unit face normal 1, w: arc-coordinate seed
};

// 48 B spatial cluster of up to 16 fin edges with bounding sphere and conservative normal cone.
struct ShellFurFinCluster
{
    SHELLFUR_FLOAT4(localBoundingSphere); // xyz: local center, w: local radius
    SHELLFUR_FLOAT4(normalCone);          // xyz: local unit cone axis, w: halfAngle radians (>= 1.5 disables backface cull)
    SHELLFUR_UINT4(ranges);               // x: firstFinEdge, y: edgeCount (<=16), z: instanceIndex, w: maxLenUnorm16 | (maxCovUnorm16 << 16)
};

// 384 B per fur instance GPU record.
struct ShellFurInstanceGPU
{
    SHELLFUR_FLOAT4(worldRow0);
    SHELLFUR_FLOAT4(worldRow1);
    SHELLFUR_FLOAT4(worldRow2);
    SHELLFUR_FLOAT4(worldRow3);
    SHELLFUR_FLOAT4(prevWorldRow0);
    SHELLFUR_FLOAT4(prevWorldRow1);
    SHELLFUR_FLOAT4(prevWorldRow2);
    SHELLFUR_FLOAT4(prevWorldRow3);
    SHELLFUR_FLOAT4(shellParams0);      // x: furLength, y: shellDistPower, z: strandDensity, w: strandRadius
    SHELLFUR_FLOAT4(shellParams1);      // x: taperPower, y: clumpScale, z: clumpStrength, w: curlAmplitude
    SHELLFUR_FLOAT4(shellParams2);      // x: curlFrequency, y: combStrength, z: microParallaxSteps, w: windStrength
    SHELLFUR_FLOAT4(combDirWindFreq);   // xyz: comb direction (world), w: windFrequency
    SHELLFUR_FLOAT4(gravityTime);       // xyz: gravity + spring lag/wind offset (world), w: timeSeconds
    SHELLFUR_FLOAT4(prevForcePrevTime); // xyz: prev dynamic force (world), w: prevTimeSeconds
    SHELLFUR_FLOAT4(windDirTurbulence); // xyz: unit wind direction (world), w: windTurbulence
    SHELLFUR_FLOAT4(finLodParams);      // x: finOpacity (0=disabled), y: finGrazingThreshold, z: lodFullPixels, w: lodCullPixels
    SHELLFUR_FLOAT4(rootColorCurve);    // rgb: root color (working linear), w: colorCurve
    SHELLFUR_FLOAT4(tipColorVariation); // rgb: tip color (working linear), w: colorVariation
    SHELLFUR_FLOAT4(shadingParams0);    // x: roughness, y: azimuthalRoughness, z: aoRoot, w: aoPower
    SHELLFUR_FLOAT4(shadingParams1);    // x: selfShadowDensity, y: backscatterStrength, z: colorMapStrength, w: maxDisplacement
    SHELLFUR_FLOAT4(guardFilterParams); // x: guardHairStrength, y: guardHairDensityRatio, z: guardHairTipBoost, w: uvFilterStrength
    SHELLFUR_UINT4(modeFlags);          // x: shellCount, y: renderMode (0=Deferred,1=Blend), z: shadingModel (0=KKFuzz,1=RTXCR), w: visible
    SHELLFUR_UINT4(ranges);             // x: clusterOffset, y: clusterCount, z: instanceId, w: proxyNormalBiasBits (float, world meters)
    SHELLFUR_UINT4(textureSlots);       // x: lengthDensitySlot, y: combFlowSlot, z: colorTintSlot, w: textureFlags
};

// 80 B real-time light record (layout-compatible with StrandSceneLight).
struct ShellFurSceneLight
{
    SHELLFUR_FLOAT4(positionRange);   // xyz: world position, w: range (0 = unbounded)
    SHELLFUR_FLOAT4(directionType);   // xyz: emitted direction, w: 0=directional, 1=point, 2=spot, 3=rect
    SHELLFUR_FLOAT4(colorShadow);     // rgb: working-color illuminance/intensity/radiance, w: worldShadowSlot+1 (0=none)
    SHELLFUR_FLOAT4(spotOrHalfWidth); // spot: (cosInner, cosOuter, 0, isSpot); rect: (halfWidth.xyz, 0)
    SHELLFUR_FLOAT4(halfHeight);      // rect: (halfHeight.xyz, 0)
};

// 192 B camera record with both ray basis and clip matrices (Reversed-Z).
struct ShellFurCamera
{
    SHELLFUR_FLOAT4(eyeNear);
    SHELLFUR_FLOAT4(rightTan);   // xyz: right, w: tan(fovY/2) (negative for ortho)
    SHELLFUR_FLOAT4(upAspect);   // xyz: up, w: aspect
    SHELLFUR_FLOAT4(forwardFar); // xyz: forward, w: far
    SHELLFUR_FLOAT4(viewProjRow0);
    SHELLFUR_FLOAT4(viewProjRow1);
    SHELLFUR_FLOAT4(viewProjRow2);
    SHELLFUR_FLOAT4(viewProjRow3);
    SHELLFUR_FLOAT4(prevViewProjRow0);
    SHELLFUR_FLOAT4(prevViewProjRow1);
    SHELLFUR_FLOAT4(prevViewProjRow2);
    SHELLFUR_FLOAT4(prevViewProjRow3);
};

#ifdef __cplusplus
using ShellFurVertexBuffer = GPUBufferSpan;
using ShellFurIndexBuffer = GPUBufferSpan;
using ShellFurClusterBuffer = GPUBufferSpan;
using ShellFurFinEdgeBuffer = GPUBufferSpan;
using ShellFurFinClusterBuffer = GPUBufferSpan;
using ShellFurInstanceBuffer = GPUBufferSpan;
using ShellFurCameraBuffer = GPUBufferSpan;
using ShellFurLightBuffer = GPUBufferSpan;
using ShellFurFloat4Buffer = GPUBufferSpan;
using ShellFurWorldShadowBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using ShellFurVsmPagesBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using ShellFurVsmProjectionsBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using ShellFurStatsBuffer = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using ShellFurStorageRGBA = GPUResourceHandle<ResourceViewKind::StorageImage>;
using ShellFurStorageUInt4 = GPUResourceHandle<ResourceViewKind::StorageImage>;
using ShellFurStorageDepth = GPUResourceHandle<ResourceViewKind::StorageImage>;
using ShellFurStorageMotion = GPUResourceHandle<ResourceViewKind::StorageImage>;
using ShellFurSampledRGBA = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampledUInt4 = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampledDepth = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampledMotion = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampledArray = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampled3D = GPUResourceHandle<ResourceViewKind::SampledImage>;
using ShellFurSampler = GPUSamplerHandle;
#else
typealias ShellFurVertexBuffer = BufferSpan<ShellFurVertex>;
typealias ShellFurIndexBuffer = BufferSpan<uint>;
typealias ShellFurClusterBuffer = BufferSpan<ShellFurCluster>;
typealias ShellFurFinEdgeBuffer = BufferSpan<ShellFurFinEdge>;
typealias ShellFurFinClusterBuffer = BufferSpan<ShellFurFinCluster>;
typealias ShellFurInstanceBuffer = BufferSpan<ShellFurInstanceGPU>;
typealias ShellFurCameraBuffer = BufferSpan<ShellFurCamera>;
typealias ShellFurLightBuffer = BufferSpan<ShellFurSceneLight>;
typealias ShellFurFloat4Buffer = BufferSpan<float4>;
typealias ShellFurWorldShadowBuffer = ResourceHandle<StructuredBuffer<VirtualShadowMapWorldFace>>;
typealias ShellFurVsmPagesBuffer = ResourceHandle<StructuredBuffer<uint4>>;
typealias ShellFurVsmProjectionsBuffer = ResourceHandle<StructuredBuffer<VirtualShadowMapProjection>>;
typealias ShellFurStatsBuffer = ResourceHandle<RWStructuredBuffer<uint>>;
typealias ShellFurStorageRGBA = ResourceHandle<RWTexture2D<float4>>;
typealias ShellFurStorageUInt4 = ResourceHandle<RWTexture2D<uint4>>;
typealias ShellFurStorageDepth = ResourceHandle<RWTexture2D<float>>;
typealias ShellFurStorageMotion = ResourceHandle<RWTexture2D<float2>>;
typealias ShellFurSampledRGBA = ResourceHandle<Texture2D<float4>>;
typealias ShellFurSampledUInt4 = ResourceHandle<Texture2D<uint4>>;
typealias ShellFurSampledDepth = ResourceHandle<Texture2D<float>>;
typealias ShellFurSampledMotion = ResourceHandle<Texture2D<float2>>;
typealias ShellFurSampledArray = ResourceHandle<Texture2DArray<float4>>;
typealias ShellFurSampled3D = ResourceHandle<Texture3D<float4>>;
typealias ShellFurSampler = SamplerHandle;
#endif

// Shared parameter block for both ShellFurVisibilityPass (Deferred Stochastic)
// and ShellFurBlendPass (Hardware Alpha-Blended Shells), plus ShellFurLightingPass.
#ifdef __cplusplus
struct alignas(16) ShellFurPassParams
#else
struct ShellFurPassParams
#endif
{
    ShellFurVertexBuffer vertices;
    ShellFurIndexBuffer meshletVertices;  // Global vertex indices referenced by meshlets (<=64/cluster)
    ShellFurIndexBuffer meshletTriangles; // Packed local triangle indices: i0 | (i1<<8) | (i2<<16)
    ShellFurClusterBuffer clusters;
    ShellFurFinEdgeBuffer finEdges;
    ShellFurFinClusterBuffer finClusters;
    ShellFurInstanceBuffer instances;
    ShellFurCameraBuffer camera;
    ShellFurLightBuffer sceneLights;
    ShellFurIndexBuffer furTextureHandles; // Per-slot bindless Texture2D<float4> descriptor indices
    ShellFurIndexBuffer indirectShellTasks; // Compacted 2-uint (clusterIndex, packedLayerActiveMax) shell tasks
    ShellFurIndexBuffer visibleFinClusters; // Compacted visible fin cluster indices
    ShellFurIndexBuffer indirectMeta;       // 4-uint [totalShellTasks, shellStrideX, visibleFinCount, finStrideX]
    ShellFurSampler furTextureSampler;     // Linear repeat sampler for fur control maps
    ShellFurFloat4Buffer envIrradianceSH;  // 9x float4 L2 irradiance SH
    ShellFurWorldShadowBuffer worldShadowFaces;
    ShellFurStatsBuffer statsBuffer;       // Optional 8-uint GPU culling/LOD/Fins stats counters
    ShellFurStatsBuffer overdrawBuffer;    // Optional W*H per-pixel fragment overdraw counter buffer
    ShellFurStatsBuffer overdrawDepthBuffer; // Optional W*H reversed-Z atomic depth tracker for Deferred Early-Z overdraw
    ShellFurSampledDepth prevHzb;          // Previous-frame conservative min-depth Reversed-Z HZB pyramid
    ShellFurSampledArray envPrefilteredTex;
    ShellFurSampler envPrefilteredSampler;
    ShellFurSampled3D lumenGiAmbient;
    ShellFurSampled3D lumenGiDirectional;
    ShellFurSampler lumenGiSampler;
    ShellFurSampledRGBA ssBouncePyramid;   // Half-res RGBA16F mip chain: rgb=opaqueColor, a=linear viewDepthM (0=sky)
    ShellFurSampler ssBounceSampler;       // Linear clamp sampler for SS-FurBounce pyramid
    // Deferred lighting inputs / outputs:
    ShellFurSampledUInt4 furVis0;     // RGBA32Uint: [packedInstanceCluster, packedTriLayer, packedUvBary, packedVariation]
    ShellFurSampledRGBA furVis1;      // RGBA32Sfloat: [worldPos.xyz, shellHeight]
    ShellFurSampledDepth furDepth;    // D32Sfloat / R32Sfloat reversed-Z depth
    ShellFurSampledRGBA opaqueColor;  // Upstream Deferred.color
    ShellFurSampledDepth opaqueDepth; // Upstream Deferred.deviceDepth (or VBuffer.depth)
    ShellFurSampledMotion opaqueMotion;
    ShellFurStorageRGBA outColor;
    ShellFurStorageDepth outDeviceDepth;
    ShellFurStorageMotion outMotionVectors;
    // Scalar state:
    ShellFurUInt width;
    ShellFurUInt height;
    ShellFurUInt clusterCount;
    ShellFurUInt finClusterCount;
    ShellFurUInt instanceCount;
    ShellFurUInt frameIndex;
    ShellFurUInt renderMode;       // 0 = DeferredStochastic, 1 = ForwardAlphaBlend
    ShellFurUInt sceneLightCount;
    ShellFurUInt hasEnvIBL;
    ShellFurUInt hasEnvPrefilteredTex;
    ShellFurUInt hasWorldShadows;
    ShellFurUInt hasLumenGi;
    ShellFurUInt hasOpaqueColor;
    ShellFurUInt hasOpaqueDepth;
    ShellFurUInt hasOpaqueMotion;
    ShellFurUInt enableAdaptiveLod;
    ShellFurUInt enableFins;
    ShellFurUInt enableNormalConeCull;
    ShellFurUInt enableHzbCull;
    ShellFurUInt hasPrevHzb;
    ShellFurUInt hasStatsBuffer;
    ShellFurUInt hasOverdrawBuffer;
    ShellFurUInt debugView;        // 0=Shaded, 1=ShellHeight, 2=HairTangent, 3=SelfShadow, 4=Coverage, 5=LodHeatmap, 6=FinsOnly, 7=Overdraw
    ShellFurUInt furTextureCount;
    float hdrPreExposure;
    ShellFurUInt preExposedHdr;
    ShellFurUInt useIndirectPreCull;
    ShellFurUInt hybridCoreBlend;  // 0 = pure Alpha-Blend, 1 = Hybrid Deferred-Core + Alpha-Tip
    ShellFurUInt hasSsBounce;      // 1 when ssBouncePyramid is populated for screen-space color bounce & contact AO
    ShellFurUInt ssBounceMipCount; // Mip count of ssBouncePyramid
    ShellFurUInt ssBouncePad0;
    ShellFurUInt ssBouncePad1;
    SHELLFUR_UINT4(hzbSizeMipCount); // x: hzbMip0W, y: hzbMip0H, z: mipCount, w: reserved
    SHELLFUR_FLOAT4(jitter);       // xy: current pixel jitter, zw: previous pixel jitter
    SHELLFUR_FLOAT4(envParams);    // x: envIntensity, y: envRotationRadians, z: specularScale, w: keyLightIntensity
    SHELLFUR_FLOAT4(lumenGiGridZ); // (B, O, S, activeSlices)
    SHELLFUR_FLOAT4(lumenGiParams);// x: textureDepth, y: lumenGiIntensity, z: alphaScale, w: hybridCoreAlphaThreshold
    SHELLFUR_FLOAT4(keyLightDir);  // xyz: fallback key light dir, w: fallback intensity
    SHELLFUR_FLOAT4(ambientFill);  // rgb: fallback ambient fill, w: historyValid
    SHELLFUR_FLOAT4(ssBounceParams); // x: bounceStrength, y: contactAoStrength, z: worldRadiusM, w: maxRadianceClamp
};

// Compact parameter block for half-res RGBA16F opaqueColor + linearDepth mip pyramid (SS-FurBounce).
#ifdef __cplusplus
struct alignas(16) ShellFurBounceBuildParams
#else
struct ShellFurBounceBuildParams
#endif
{
    ShellFurCameraBuffer camera;
    ShellFurSampledRGBA srcColor;
    ShellFurSampledDepth srcDepth;
    ShellFurStorageRGBA dstMip;
    ShellFurUInt mipLevel;
    ShellFurUInt srcWidth;
    ShellFurUInt srcHeight;
    ShellFurUInt dstWidth;
    ShellFurUInt dstHeight;
    float maxRadiance;
    ShellFurUInt pad0;
    ShellFurUInt pad1;
    ShellFurUInt pad2;
};

// Compact parameter block for previous-frame Reversed-Z min-depth HZB pyramid generation.
#ifdef __cplusplus
struct alignas(16) ShellFurHZBBuildParams
#else
struct ShellFurHZBBuildParams
#endif
{
    ShellFurSampledDepth srcDepth;
    ShellFurStorageDepth dstMip;
    ShellFurUInt srcWidth;
    ShellFurUInt srcHeight;
    ShellFurUInt dstWidth;
    ShellFurUInt dstHeight;
};

// Compact parameter block for per-pixel Overdraw counter clear & 256-bin histogram reduction.
#ifdef __cplusplus
struct alignas(16) ShellFurOverdrawParams
#else
struct ShellFurOverdrawParams
#endif
{
    ShellFurStatsBuffer overdrawBuffer;
    ShellFurStatsBuffer overdrawDepthBuffer;
    ShellFurStatsBuffer histogramBuffer;
    ShellFurUInt width;
    ShellFurUInt height;
    ShellFurUInt pixelCount;
    ShellFurUInt statsUintCount;
};

// Parameter block for Compute Pre-Cull + Current-Frame Per-Layer HZB + Indirect Draw command generation.
#ifdef __cplusplus
struct alignas(16) ShellFurPreCullParams
#else
struct ShellFurPreCullParams
#endif
{
    ShellFurClusterBuffer clusters;
    ShellFurFinClusterBuffer finClusters;
    ShellFurInstanceBuffer instances;
    ShellFurCameraBuffer camera;
    ShellFurSampledDepth hzbTexture;
    ShellFurStatsBuffer visibleClustersBuffer;    // 4 uints/cluster: [clusterIdx, packedShells, viewZBits, reserved]
    ShellFurStatsBuffer shellTasksBuffer;         // 2 uints/task: [clusterIdx, packedLayerActiveMax]
    ShellFurStatsBuffer visibleFinClustersBuffer; // 1 uint/visible fin cluster
    ShellFurStatsBuffer stateBuffer;              // kShellFurPreCullStateUints
    ShellFurStatsBuffer statsBuffer;              // Optional 8-uint GPU stats counters
    ShellFurUInt width;
    ShellFurUInt height;
    ShellFurUInt clusterCount;
    ShellFurUInt finClusterCount;
    ShellFurUInt instanceCount;
    ShellFurUInt maxShellCount;
    ShellFurUInt renderMode;           // 0 = Deferred (outer->inner + front->back), 1 = Blend (inner->outer)
    ShellFurUInt enableAdaptiveLod;
    ShellFurUInt enableFins;
    ShellFurUInt enableNormalConeCull;
    ShellFurUInt enableHzbCull;
    ShellFurUInt hasHzb;
    ShellFurUInt hasStatsBuffer;
    ShellFurUInt debugView;
    ShellFurUInt maxShellTaskCapacity;
    ShellFurUInt hybridSplitMode;      // 0 = full range, 1 = Hybrid Core (0..splitSlot), 2 = Hybrid Tip (splitSlot+1..maxSlot)
    ShellFurUInt hybridSplitFracBits;  // Float bits of hybridCoreSplitFraction [0.2..0.85]
    ShellFurUInt pad2;
    SHELLFUR_UINT4(hzbSizeMipCount);   // x: hzbMip0W, y: hzbMip0H, z: mipCount, w: reserved
};

// Parameter block for casting fuzzy alpha-tested Shell-Fur silhouettes directly into World VSM physical page pool.
#ifdef __cplusplus
struct alignas(16) ShellFurVSMShadowParams
#else
struct ShellFurVSMShadowParams
#endif
{
    ShellFurVertexBuffer vertices;
    ShellFurIndexBuffer meshletVertices;
    ShellFurIndexBuffer meshletTriangles;
    ShellFurClusterBuffer clusters;
    ShellFurInstanceBuffer instances;
    ShellFurIndexBuffer furTextureHandles;
    ShellFurSampler furTextureSampler;
    ShellFurVsmPagesBuffer vsmPages;             // Structured uint4 virtual-to-physical page table for this VSM face
    ShellFurVsmProjectionsBuffer vsmProjections; // Structured VirtualShadowMapProjection[clipmapCount + 1]
    ShellFurUInt clusterCount;
    ShellFurUInt instanceCount;
    ShellFurUInt furTextureCount;
    ShellFurUInt physicalPagesX;
    ShellFurUInt physicalPagesY;
    ShellFurUInt clipmapCount;
    ShellFurUInt pageSize;
    ShellFurUInt isLocalLight;
    ShellFurUInt shadowShellCount;
    float shadowDensityScale;
    ShellFurUInt pad0;
    ShellFurUInt pad1;
};

#ifdef __cplusplus
inline constexpr uint64_t kShellFurABI = 0x5348454c4c46550full;
inline constexpr uint64_t kShellFurHzbABI = 0x5348454c4c485a01ull;
inline constexpr uint64_t kShellFurBounceABI = 0x5348454c4c424e01ull;
inline constexpr uint64_t kShellFurOverdrawABI = 0x5348454c4c4f5602ull;
inline constexpr uint64_t kShellFurPreCullABI = 0x5348454c4c504304ull;
inline constexpr uint64_t kShellFurVsmShadowABI = 0x5348454c4c565301ull;
static_assert(sizeof(ShellFurVertex) == 64);
static_assert(sizeof(ShellFurCluster) == 64);
static_assert(sizeof(ShellFurFinEdge) == 48);
static_assert(sizeof(ShellFurFinCluster) == 48);
static_assert(sizeof(ShellFurInstanceGPU) == 384);
static_assert(sizeof(ShellFurSceneLight) == 80);
static_assert(sizeof(ShellFurCamera) == 192);
static_assert(offsetof(ShellFurPassParams, hzbSizeMipCount) % 16 == 0);
static_assert(offsetof(ShellFurPreCullParams, hzbSizeMipCount) % 16 == 0);
} // namespace metallic::render
#else
} // namespace Metallic
#endif
