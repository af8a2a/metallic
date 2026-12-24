#pragma once

// Shared CPU/Slang wire declarations. Resource identities are direct descriptor
// handles; arrays and ordinary data are descriptor-relative spans.
#ifdef __cplusplus
#include "Runtime/Render/Core/ShaderResourceABI.h"
#include <cstddef>
namespace metallic::render {
#define DR_PUBLIC
#define DR_BUFFER GPUResourceHandle<ResourceViewKind::RawBuffer>
#define DR_SAMPLED(T) GPUResourceHandle<ResourceViewKind::SampledImage>
#define DR_STORAGE(T) GPUResourceHandle<ResourceViewKind::StorageImage>
#define DR_SAMPLER GPUSamplerHandle
#define DR_SPAN GPUBufferSpan
#else
#define DR_PUBLIC public
#define DR_BUFFER ResourceHandle<ByteAddressBuffer>
#define DR_SAMPLED(T) ResourceHandle<Texture##T>
#define DR_STORAGE(T) ResourceHandle<RWTexture##T>
#define DR_SAMPLER SamplerHandle
#define DR_SPAN BufferSpan<uint>
#endif

DR_PUBLIC struct GPUProbeResourceParameters
{
    DR_PUBLIC DR_BUFFER input;
    DR_PUBLIC DR_BUFFER output;
};
#ifdef __cplusplus
static_assert(sizeof(GPUProbeResourceParameters) == 8);
#endif

DR_PUBLIC struct EnvironmentResourceParameters
{
    // Fixed celestial domain: Sun at slot 0, Moon at slot 1; no count header.
    DR_PUBLIC DR_BUFFER celestialLights;
    DR_PUBLIC DR_BUFFER atmosphereParameters;
    DR_PUBLIC DR_SAMPLED(2D<float4>) transmittance;
    DR_PUBLIC DR_SAMPLED(2D<float4>) multiScattering;
    DR_PUBLIC DR_SAMPLED(2D<float4>) skyView;
    DR_PUBLIC DR_BUFFER aerialPerspective;
    DR_PUBLIC DR_SAMPLED(2D<float4>) cloudShadow;
};
#ifdef __cplusplus
static_assert(sizeof(EnvironmentResourceParameters) == 28);
#endif

// Reserved for explicit NTC/VT experiments; never embedded in ordinary scene packets.
DR_PUBLIC struct NeuralTextureResourceParameters
{
    DR_PUBLIC DR_BUFFER ntcConstants;
    DR_PUBLIC DR_BUFFER ntcInfo;
    DR_PUBLIC DR_SPAN ntcLatents;
    DR_PUBLIC DR_SAMPLER ntcSampler;
    DR_PUBLIC DR_BUFFER ntcWeights;
};
#ifdef __cplusplus
static_assert(sizeof(NeuralTextureResourceParameters) == 28);
#endif

DR_PUBLIC struct SceneResourceParameters
{
    DR_PUBLIC uint64_t scene;
    DR_PUBLIC DR_STORAGE(2D<float4>) accumulationCurrent;
    DR_PUBLIC DR_STORAGE(2D<float4>) accumulationPrevious;
    DR_PUBLIC DR_STORAGE(2D<float4>) baseColorMetalness;
    DR_PUBLIC DR_BUFFER cacheParams;
    DR_PUBLIC DR_STORAGE(2D<float4>) emissive;
    DR_PUBLIC DR_BUFFER environmentIrradianceSH;
    DR_PUBLIC DR_SAMPLED(2D<float4>) environmentMap;
    DR_PUBLIC DR_SAMPLED(2D<float>) environmentPdf;
    DR_PUBLIC DR_STORAGE(2D<float4>) guideAlbedo;
    DR_PUBLIC DR_STORAGE(2D<float>) guideDepth;
    DR_PUBLIC DR_STORAGE(2D<float>) guideLinearDepth;
    DR_PUBLIC DR_STORAGE(2D<float2>) guideMotion;
    DR_PUBLIC DR_STORAGE(2D<float4>) guideNormalRoughness;
    DR_PUBLIC DR_STORAGE(2D<float4>) guideSpecularAlbedo;
    DR_PUBLIC DR_STORAGE(2D<float>) guideSpecularHitDistance;
    DR_PUBLIC DR_BUFFER lightGridCandidates;
    DR_PUBLIC DR_BUFFER lightGridCells;
    DR_PUBLIC DR_BUFFER lightGridIndices;
    DR_PUBLIC DR_BUFFER lightGridLights;
    DR_PUBLIC DR_BUFFER lightGridParams;
    DR_PUBLIC DR_BUFFER lights;
    DR_PUBLIC DR_SAMPLED(2D<float>) lightsPdf;
    DR_PUBLIC DR_SPAN materialBins;
    DR_PUBLIC DR_SAMPLER materialSampler;
    DR_PUBLIC DR_SPAN materialTextures;
    DR_PUBLIC DR_SPAN materialTiles;
    DR_PUBLIC DR_BUFFER materialValues;
    DR_PUBLIC DR_BUFFER materials;
    DR_PUBLIC DR_STORAGE(2D<float4>) noisyDiffuse;
    DR_PUBLIC DR_STORAGE(2D<float4>) noisySpecular;
    DR_PUBLIC DR_STORAGE(2D<float4>) normalCurrent;
    DR_PUBLIC DR_STORAGE(2D<float4>) normalPrevious;
    DR_PUBLIC DR_STORAGE(2D<float4>) nrdMotion;
    DR_PUBLIC DR_STORAGE(2D<float4>) nrdNormalRoughness;
    DR_PUBLIC DR_STORAGE(2D<float>) nrdViewZ;
    DR_PUBLIC DR_SPAN openPBRLut2D;
    DR_PUBLIC DR_SPAN openPBRLut3D;
    DR_PUBLIC DR_SAMPLER openPBRLutSampler;
    DR_PUBLIC DR_STORAGE(2D<float4>) output;
    DR_PUBLIC DR_STORAGE(2D<float>) penumbra;
    DR_PUBLIC DR_STORAGE(2D<float4>) positionCurrent;
    DR_PUBLIC DR_STORAGE(2D<float4>) positionPrevious;
    DR_PUBLIC DR_BUFFER previousEnvironmentIrradianceSH;
    DR_PUBLIC DR_BUFFER rayStreamChanges;
    DR_PUBLIC DR_BUFFER probeOutput;
    DR_PUBLIC DR_SAMPLED(2D<float4>) rasterDomain;
    DR_PUBLIC DR_BUFFER rasterFrameInfo;
    DR_PUBLIC DR_BUFFER rasterInstances;
    DR_PUBLIC DR_BUFFER rasterMaterials;
    DR_PUBLIC DR_BUFFER rayStreamHeader;
    DR_PUBLIC DR_BUFFER rayStreamInstances;
    DR_PUBLIC DR_BUFFER rayStreamPageTable;
    DR_PUBLIC DR_BUFFER rayStreamPages;
    DR_PUBLIC DR_BUFFER regirGrid;
    DR_PUBLIC DR_STORAGE(2D<uint4>) reservoirCurrent;
    DR_PUBLIC DR_STORAGE(2D<uint4>) reservoirPrevious;
    DR_PUBLIC DR_SAMPLED(2D<float>) shadowDepth;
    DR_PUBLIC DR_STORAGE(2D<float4>) shadowMotion;
    DR_PUBLIC DR_STORAGE(2D<float4>) shadowNormal;
    DR_PUBLIC DR_STORAGE(2D<float>) shadowOutput;
    DR_PUBLIC DR_BUFFER shadowParameters;
    DR_PUBLIC DR_STORAGE(2D<float>) shadowViewZ;
    DR_PUBLIC DR_SAMPLED(2D<float>) shadowVisibility;
    DR_PUBLIC DR_BUFFER sharcAccumulation;
    DR_PUBLIC DR_BUFFER sharcHashEntries;
    DR_PUBLIC DR_BUFFER sharcResolved;
    DR_PUBLIC DR_BUFFER streamGroups;
    DR_PUBLIC DR_BUFFER streamPageCount;
    DR_PUBLIC DR_BUFFER streamPageTable;
    DR_PUBLIC DR_BUFFER streamPages;
    DR_PUBLIC DR_BUFFER streamRecords;
    DR_PUBLIC DR_BUFFER textureSamplingMetadata;
    DR_PUBLIC DR_STORAGE(2D<float>) upscalerDepth;
    DR_PUBLIC DR_STORAGE(2D<float2>) upscalerMotion;
    DR_PUBLIC DR_BUFFER view;
    DR_PUBLIC DR_SAMPLED(2D<uint>) visibility;
    DR_PUBLIC DR_SAMPLED(2D<float>) visibilityDepth;
    DR_PUBLIC EnvironmentResourceParameters environment;
    DR_PUBLIC DR_BUFFER textureDemandMip;
    DR_PUBLIC DR_BUFFER textureDemandHits;
    DR_PUBLIC DR_BUFFER moonShadowParameters;
    DR_PUBLIC DR_SAMPLED(2D<float>) moonShadowVisibility;
    DR_PUBLIC DR_SAMPLED(2DArray<float>) virtualShadows;
    DR_PUBLIC DR_BUFFER virtualShadowLights;
    DR_PUBLIC DR_SAMPLED(2DArray<float4>) environmentSpecularTexture;
    DR_PUBLIC DR_SAMPLER environmentSpecularSampler;
};
#ifdef __cplusplus
static_assert(sizeof(SceneResourceParameters) == 416);
static_assert(offsetof(SceneResourceParameters, environment) == 356);
static_assert(offsetof(SceneResourceParameters, environment) + sizeof(EnvironmentResourceParameters) ==
    offsetof(SceneResourceParameters, textureDemandMip));
#endif

// Read-only views of the existing scene packet; these do not change its wire layout.
DR_PUBLIC struct SceneMaterialTextureResourceParameters
{
    DR_PUBLIC DR_SAMPLER materialSampler;
    DR_PUBLIC DR_SPAN materialTextures;
};
#ifdef __cplusplus
static_assert(sizeof(SceneMaterialTextureResourceParameters) == 16);
static_assert(offsetof(SceneResourceParameters, materialSampler) == 108 + offsetof(SceneMaterialTextureResourceParameters, materialSampler));
static_assert(offsetof(SceneResourceParameters, materialTextures) == 108 + offsetof(SceneMaterialTextureResourceParameters, materialTextures));
#endif

DR_PUBLIC struct SceneOpenPBRLUTResourceParameters
{
    DR_PUBLIC DR_SPAN openPBRLut2D;
    DR_PUBLIC DR_SPAN openPBRLut3D;
    DR_PUBLIC DR_SAMPLER openPBRLutSampler;
};
#ifdef __cplusplus
static_assert(sizeof(SceneOpenPBRLUTResourceParameters) == 28);
static_assert(offsetof(SceneResourceParameters, openPBRLut2D) == 172 + offsetof(SceneOpenPBRLUTResourceParameters, openPBRLut2D));
static_assert(offsetof(SceneResourceParameters, openPBRLut3D) == 172 + offsetof(SceneOpenPBRLUTResourceParameters, openPBRLut3D));
static_assert(offsetof(SceneResourceParameters, openPBRLutSampler) == 172 + offsetof(SceneOpenPBRLUTResourceParameters, openPBRLutSampler));
#endif

DR_PUBLIC struct SceneRayStreamResourceParameters
{
    DR_PUBLIC DR_BUFFER rayStreamHeader;
    DR_PUBLIC DR_BUFFER rayStreamInstances;
    DR_PUBLIC DR_BUFFER rayStreamPageTable;
    DR_PUBLIC DR_BUFFER rayStreamPages;
};
#ifdef __cplusplus
static_assert(sizeof(SceneRayStreamResourceParameters) == 16);
static_assert(offsetof(SceneResourceParameters, rayStreamHeader) == 244 + offsetof(SceneRayStreamResourceParameters, rayStreamHeader));
static_assert(offsetof(SceneResourceParameters, rayStreamInstances) == 244 + offsetof(SceneRayStreamResourceParameters, rayStreamInstances));
static_assert(offsetof(SceneResourceParameters, rayStreamPageTable) == 244 + offsetof(SceneRayStreamResourceParameters, rayStreamPageTable));
static_assert(offsetof(SceneResourceParameters, rayStreamPages) == 244 + offsetof(SceneRayStreamResourceParameters, rayStreamPages));
#endif

DR_PUBLIC struct SceneLightResourceParameters
{
    DR_PUBLIC DR_BUFFER lights;
    DR_PUBLIC DR_SAMPLED(2D<float>) lightsPdf;
};
#ifdef __cplusplus
static_assert(sizeof(SceneLightResourceParameters) == 8);
static_assert(offsetof(SceneResourceParameters, lights) == 88 + offsetof(SceneLightResourceParameters, lights));
static_assert(offsetof(SceneResourceParameters, lightsPdf) == 88 + offsetof(SceneLightResourceParameters, lightsPdf));
#endif

DR_PUBLIC struct SceneGuideResourceParameters
{
    DR_PUBLIC DR_STORAGE(2D<float4>) guideAlbedo;
    DR_PUBLIC DR_STORAGE(2D<float>) guideDepth;
    DR_PUBLIC DR_STORAGE(2D<float>) guideLinearDepth;
    DR_PUBLIC DR_STORAGE(2D<float2>) guideMotion;
    DR_PUBLIC DR_STORAGE(2D<float4>) guideNormalRoughness;
    DR_PUBLIC DR_STORAGE(2D<float4>) guideSpecularAlbedo;
    DR_PUBLIC DR_STORAGE(2D<float>) guideSpecularHitDistance;
};
#ifdef __cplusplus
static_assert(sizeof(SceneGuideResourceParameters) == 28);
static_assert(offsetof(SceneResourceParameters, guideAlbedo) == 40 + offsetof(SceneGuideResourceParameters, guideAlbedo));
static_assert(offsetof(SceneResourceParameters, guideDepth) == 40 + offsetof(SceneGuideResourceParameters, guideDepth));
static_assert(offsetof(SceneResourceParameters, guideLinearDepth) == 40 + offsetof(SceneGuideResourceParameters, guideLinearDepth));
static_assert(offsetof(SceneResourceParameters, guideMotion) == 40 + offsetof(SceneGuideResourceParameters, guideMotion));
static_assert(offsetof(SceneResourceParameters, guideNormalRoughness) == 40 + offsetof(SceneGuideResourceParameters, guideNormalRoughness));
static_assert(offsetof(SceneResourceParameters, guideSpecularAlbedo) == 40 + offsetof(SceneGuideResourceParameters, guideSpecularAlbedo));
static_assert(offsetof(SceneResourceParameters, guideSpecularHitDistance) == 40 + offsetof(SceneGuideResourceParameters, guideSpecularHitDistance));
#endif

DR_PUBLIC struct SceneSharcResourceParameters
{
    DR_PUBLIC DR_BUFFER sharcAccumulation;
    DR_PUBLIC DR_BUFFER sharcHashEntries;
    DR_PUBLIC DR_BUFFER sharcResolved;
};
#ifdef __cplusplus
static_assert(sizeof(SceneSharcResourceParameters) == 12);
static_assert(offsetof(SceneResourceParameters, sharcAccumulation) == 300 + offsetof(SceneSharcResourceParameters, sharcAccumulation));
static_assert(offsetof(SceneResourceParameters, sharcHashEntries) == 300 + offsetof(SceneSharcResourceParameters, sharcHashEntries));
static_assert(offsetof(SceneResourceParameters, sharcResolved) == 300 + offsetof(SceneSharcResourceParameters, sharcResolved));
#endif

// Keep shader byte offsets checked against the CPU packet declaration.
#ifdef __cplusplus
#define DR_SCENE_OFFSET(Name, Field, Offset) inline constexpr uint32_t Name = Offset; static_assert(offsetof(SceneResourceParameters, Field) == Name)
#else
#define DR_SCENE_OFFSET(Name, Field, Offset) public static const uint Name = Offset
#endif
DR_SCENE_OFFSET(kSceneSceneOffset, scene, 0);
DR_SCENE_OFFSET(kSceneAccumulationCurrentOffset, accumulationCurrent, 8);
DR_SCENE_OFFSET(kSceneAccumulationPreviousOffset, accumulationPrevious, 12);
DR_SCENE_OFFSET(kSceneCacheParamsOffset, cacheParams, 20);
DR_SCENE_OFFSET(kSceneEnvironmentIrradianceSHOffset, environmentIrradianceSH, 28);
DR_SCENE_OFFSET(kSceneEnvironmentMapOffset, environmentMap, 32);
DR_SCENE_OFFSET(kSceneEnvironmentPdfOffset, environmentPdf, 36);
DR_SCENE_OFFSET(kSceneGuidesOffset, guideAlbedo, 40);
DR_SCENE_OFFSET(kSceneLightGridCandidatesOffset, lightGridCandidates, 68);
DR_SCENE_OFFSET(kSceneLightGridCellsOffset, lightGridCells, 72);
DR_SCENE_OFFSET(kSceneLightGridIndicesOffset, lightGridIndices, 76);
DR_SCENE_OFFSET(kSceneLightGridLightsOffset, lightGridLights, 80);
DR_SCENE_OFFSET(kSceneLightGridParamsOffset, lightGridParams, 84);
DR_SCENE_OFFSET(kSceneLightsOffset, lights, 88);
DR_SCENE_OFFSET(kSceneLightsPdfOffset, lightsPdf, 92);
DR_SCENE_OFFSET(kSceneMaterialBinsOffset, materialBins, 96);
DR_SCENE_OFFSET(kSceneMaterialSamplerOffset, materialSampler, 108);
DR_SCENE_OFFSET(kSceneMaterialTexturesOffset, materialTextures, 112);
DR_SCENE_OFFSET(kSceneMaterialTilesOffset, materialTiles, 124);
DR_SCENE_OFFSET(kSceneMaterialValuesOffset, materialValues, 136);
DR_SCENE_OFFSET(kSceneMaterialsOffset, materials, 140);
DR_SCENE_OFFSET(kSceneOpenPBRLUTsOffset, openPBRLut2D, 172);
DR_SCENE_OFFSET(kSceneOpenPBRLUTSamplerOffset, openPBRLutSampler, 196);
DR_SCENE_OFFSET(kScenePreviousEnvironmentIrradianceSHOffset, previousEnvironmentIrradianceSH, 216);
DR_SCENE_OFFSET(kSceneRayStreamChangesOffset, rayStreamChanges, 220);
DR_SCENE_OFFSET(kSceneRasterDomainOffset, rasterDomain, 228);
DR_SCENE_OFFSET(kSceneRasterFrameInfoOffset, rasterFrameInfo, 232);
DR_SCENE_OFFSET(kSceneRasterInstancesOffset, rasterInstances, 236);
DR_SCENE_OFFSET(kSceneRasterMaterialsOffset, rasterMaterials, 240);
DR_SCENE_OFFSET(kSceneRayStreamOffset, rayStreamHeader, 244);
DR_SCENE_OFFSET(kSceneRayStreamHeaderOffset, rayStreamHeader, 244);
DR_SCENE_OFFSET(kSceneRayStreamInstancesOffset, rayStreamInstances, 248);
DR_SCENE_OFFSET(kSceneRayStreamPageTableOffset, rayStreamPageTable, 252);
DR_SCENE_OFFSET(kSceneRayStreamPagesOffset, rayStreamPages, 256);
DR_SCENE_OFFSET(kSceneReGIRGridOffset, regirGrid, 260);
DR_SCENE_OFFSET(kSceneShadowParametersOffset, shadowParameters, 288);
DR_SCENE_OFFSET(kSceneShadowVisibilityOffset, shadowVisibility, 296);
DR_SCENE_OFFSET(kSceneMoonShadowParametersOffset, moonShadowParameters, 392);
DR_SCENE_OFFSET(kSceneMoonShadowVisibilityOffset, moonShadowVisibility, 396);
DR_SCENE_OFFSET(kSceneVirtualShadowsOffset, virtualShadows, 400);
DR_SCENE_OFFSET(kSceneVirtualShadowLightsOffset, virtualShadowLights, 404);
DR_SCENE_OFFSET(kSceneEnvironmentSpecularTextureOffset, environmentSpecularTexture, 408);
DR_SCENE_OFFSET(kSceneEnvironmentSpecularSamplerOffset, environmentSpecularSampler, 412);
DR_SCENE_OFFSET(kSceneSharcOffset, sharcAccumulation, 300);
DR_SCENE_OFFSET(kSceneStreamGroupsOffset, streamGroups, 312);
DR_SCENE_OFFSET(kSceneStreamPageCountOffset, streamPageCount, 316);
DR_SCENE_OFFSET(kSceneStreamPageTableOffset, streamPageTable, 320);
DR_SCENE_OFFSET(kSceneStreamPagesOffset, streamPages, 324);
DR_SCENE_OFFSET(kSceneStreamRecordsOffset, streamRecords, 328);
DR_SCENE_OFFSET(kSceneTextureSamplingMetadataOffset, textureSamplingMetadata, 332);
DR_SCENE_OFFSET(kSceneTextureDemandMipOffset, textureDemandMip, 384);
DR_SCENE_OFFSET(kSceneTextureDemandHitsOffset, textureDemandHits, 388);
DR_SCENE_OFFSET(kSceneUpscalerDepthOffset, upscalerDepth, 336);
DR_SCENE_OFFSET(kSceneUpscalerMotionOffset, upscalerMotion, 340);
DR_SCENE_OFFSET(kSceneViewOffset, view, 344);
DR_SCENE_OFFSET(kSceneVisibilityOffset, visibility, 348);
DR_SCENE_OFFSET(kSceneVisibilityDepthOffset, visibilityDepth, 352);
DR_SCENE_OFFSET(kSceneEnvironmentOffset, environment, 356);
DR_SCENE_OFFSET(kSceneOutputOffset, output, 200);
#undef DR_SCENE_OFFSET

DR_PUBLIC struct RectLightResourceParameters
{
    DR_PUBLIC DR_BUFFER lights;
    DR_PUBLIC DR_SAMPLED(2D<float4>) matrixLUT;
    DR_PUBLIC DR_SAMPLED(2D<float4>) amplitudeLUT;
};

DR_PUBLIC struct DecalResourceParameters
{
    DR_PUBLIC DR_BUFFER records;
    DR_PUBLIC DR_BUFFER materials;
    DR_PUBLIC DR_BUFFER tileRanges;
    DR_PUBLIC DR_BUFFER tileIndices;
    DR_PUBLIC DR_BUFFER receiverMasks;
    DR_PUBLIC DR_SAMPLER sampler;
};

DR_PUBLIC struct SceneRealtimeResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC RectLightResourceParameters rectLights;
    DR_PUBLIC DecalResourceParameters decals;
    DR_PUBLIC DR_BUFFER atmosphereWorldShadowFaces;
    DR_PUBLIC DR_BUFFER terrainVTTable;
    DR_PUBLIC DR_SPAN terrainVTHeightfield;
    DR_PUBLIC DR_SAMPLED(2D<float4>) terrainVTColor;
    DR_PUBLIC DR_SAMPLED(2D<float4>) terrainVTNormalRoughness;
    DR_PUBLIC DR_STORAGE(2D<float4>) terrainVTColorWrite;
    DR_PUBLIC DR_STORAGE(2D<float4>) terrainVTNormalRoughnessWrite;
    DR_PUBLIC DR_BUFFER terrainVTColorBlocks;
    DR_PUBLIC DR_BUFFER terrainVTNormalRoughnessBlocks;
    DR_PUBLIC DR_BUFFER terrainVTFeedback;
    DR_PUBLIC DR_BUFFER terrainVTFeedbackReadback;
    DR_PUBLIC DR_SAMPLED(3D<float4>) cameraAerialVolume;
    DR_PUBLIC DR_SAMPLER cameraAerialSampler;
    DR_PUBLIC DR_BUFFER streamPrevPositions;
    DR_PUBLIC DR_BUFFER streamPrevPageTable;
    DR_PUBLIC DR_STORAGE(2D<float>) upscalerAlphaBlendMask;
    DR_PUBLIC DR_BUFFER oitHead;
    DR_PUBLIC DR_BUFFER oitNodes;
    DR_PUBLIC DR_STORAGE(2D<float4>) oitTransparentLayer;
    DR_PUBLIC DR_STORAGE(2D<float>) oitTransparentDepth;
    DR_PUBLIC DR_BUFFER characterWrinkles;
    DR_PUBLIC DR_STORAGE(2D<uint>) toonSurfaceMask;
    DR_PUBLIC DR_SAMPLED(2D<uint>) toonOverlayVisibility;
    DR_PUBLIC DR_SAMPLED(2D<float>) toonOverlayDepth;
    DR_PUBLIC DR_STORAGE(2D<float4>) toonOverlayLayer;
    DR_PUBLIC DR_BUFFER streamSkinInstances;
    DR_PUBLIC DR_BUFFER streamSkinBones;
    DR_PUBLIC DR_BUFFER streamSkinWeights;
    DR_PUBLIC DR_BUFFER streamSkinPageTable;
    DR_PUBLIC DR_BUFFER streamAssemblyTransforms;
    DR_PUBLIC DR_BUFFER streamVoxelVisibleBricks;
    DR_PUBLIC DR_BUFFER streamVoxelClusters;
    DR_PUBLIC DR_BUFFER streamVoxelBricks;
    DR_PUBLIC DR_BUFFER streamVoxelAttributes;
    DR_PUBLIC DR_BUFFER streamVoxelInstances;
    DR_PUBLIC DR_BUFFER streamVoxelDynamicInstances;
    DR_PUBLIC DR_BUFFER streamRecomputeClusterOffsets;
    DR_PUBLIC DR_BUFFER streamRecomputeNormals;
#ifdef __cplusplus
    uint32_t reservedStreamRecompute[3] = {0, 0, 0};
#else
    public uint reservedStreamRecompute0;
    public uint reservedStreamRecompute1;
    public uint reservedStreamRecompute2;
#endif
};
#ifdef __cplusplus
inline constexpr uint32_t kSceneRectLightsOffset = 416;
inline constexpr uint32_t kSceneDecalsOffset = 428;
inline constexpr uint32_t kSceneAtmosphereWorldShadowFacesOffset = 452;
static_assert(offsetof(SceneRealtimeResourceParameters, atmosphereWorldShadowFaces) == kSceneAtmosphereWorldShadowFacesOffset);
static_assert(offsetof(SceneRealtimeResourceParameters, scene) == 0);
static_assert(offsetof(SceneRealtimeResourceParameters, rectLights) == kSceneRectLightsOffset);
static_assert(offsetof(SceneRealtimeResourceParameters, decals) == kSceneDecalsOffset);
static_assert(sizeof(RectLightResourceParameters) == 12);
static_assert(sizeof(DecalResourceParameters) == 24);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTTable) == 456);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTHeightfield) == 460);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColor) == 472);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughness) == 476);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColorWrite) == 480);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughnessWrite) == 484);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColorBlocks) == 488);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughnessBlocks) == 492);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTFeedback) == 496);
static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTFeedbackReadback) == 500);
static_assert(offsetof(SceneRealtimeResourceParameters, cameraAerialVolume) == 504);
static_assert(offsetof(SceneRealtimeResourceParameters, cameraAerialSampler) == 508);
static_assert(offsetof(SceneRealtimeResourceParameters, streamPrevPositions) == 512);
static_assert(offsetof(SceneRealtimeResourceParameters, streamPrevPageTable) == 516);
static_assert(offsetof(SceneRealtimeResourceParameters, upscalerAlphaBlendMask) == 520);
static_assert(offsetof(SceneRealtimeResourceParameters, oitHead) == 524);
static_assert(offsetof(SceneRealtimeResourceParameters, oitNodes) == 528);
static_assert(offsetof(SceneRealtimeResourceParameters, oitTransparentLayer) == 532);
static_assert(offsetof(SceneRealtimeResourceParameters, oitTransparentDepth) == 536);
static_assert(offsetof(SceneRealtimeResourceParameters, characterWrinkles) == 540);
static_assert(offsetof(SceneRealtimeResourceParameters, toonSurfaceMask) == 544);
static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayVisibility) == 548);
static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayDepth) == 552);
static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayLayer) == 556);
static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinInstances) == 560);
static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinBones) == 564);
static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinWeights) == 568);
static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinPageTable) == 572);
static_assert(offsetof(SceneRealtimeResourceParameters, streamAssemblyTransforms) == 576);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelVisibleBricks) == 580);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelClusters) == 584);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelBricks) == 588);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelAttributes) == 592);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelInstances) == 596);
static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelDynamicInstances) == 600);
static_assert(offsetof(SceneRealtimeResourceParameters, streamRecomputeClusterOffsets) == 604);
static_assert(offsetof(SceneRealtimeResourceParameters, streamRecomputeNormals) == 608);
static_assert(sizeof(SceneRealtimeResourceParameters) == 624);
#else
public static const uint kSceneRectLightsOffset = 416;
public static const uint kSceneDecalsOffset = 428;
public static const uint kSceneAtmosphereWorldShadowFacesOffset = 452;
public static const uint kSceneTerrainVTTableOffset = 456;
public static const uint kSceneTerrainVTHeightfieldOffset = 460;
public static const uint kSceneTerrainVTColorOffset = 472;
public static const uint kSceneTerrainVTNormalRoughnessOffset = 476;
public static const uint kSceneTerrainVTColorWriteOffset = 480;
public static const uint kSceneTerrainVTNormalRoughnessWriteOffset = 484;
public static const uint kSceneTerrainVTColorBlocksOffset = 488;
public static const uint kSceneTerrainVTNormalRoughnessBlocksOffset = 492;
public static const uint kSceneTerrainVTFeedbackOffset = 496;
public static const uint kSceneTerrainVTFeedbackReadbackOffset = 500;
public static const uint kSceneCameraAerialVolumeOffset = 504;
public static const uint kSceneCameraAerialSamplerOffset = 508;
public static const uint kSceneStreamPrevPositionsOffset = 512;
public static const uint kSceneStreamPrevPageTableOffset = 516;
public static const uint kSceneUpscalerAlphaBlendMaskOffset = 520;
public static const uint kSceneOitHeadOffset = 524;
public static const uint kSceneOitNodesOffset = 528;
public static const uint kSceneOitTransparentLayerOffset = 532;
public static const uint kSceneOitTransparentDepthOffset = 536;
public static const uint kSceneCharacterWrinklesOffset = 540;
public static const uint kSceneToonSurfaceMaskOffset = 544;
public static const uint kSceneToonOverlayVisibilityOffset = 548;
public static const uint kSceneToonOverlayDepthOffset = 552;
public static const uint kSceneToonOverlayLayerOffset = 556;
public static const uint kSceneStreamSkinInstancesOffset = 560;
public static const uint kSceneStreamSkinBonesOffset = 564;
public static const uint kSceneStreamSkinWeightsOffset = 568;
public static const uint kSceneStreamSkinPageTableOffset = 572;
public static const uint kSceneStreamAssemblyTransformsOffset = 576;
public static const uint kSceneStreamVoxelVisibleBricksOffset = 580;
public static const uint kSceneStreamVoxelClustersOffset = 584;
public static const uint kSceneStreamVoxelBricksOffset = 588;
public static const uint kSceneStreamVoxelAttributesOffset = 592;
public static const uint kSceneStreamVoxelInstancesOffset = 596;
public static const uint kSceneStreamVoxelDynamicInstancesOffset = 600;
public static const uint kSceneStreamRecomputeClusterOffsetsOffset = 604;
public static const uint kSceneStreamRecomputeNormalsOffset = 608;
#endif

// Primary-guide split extends the packet without changing the scene ABI used
// by existing pipelines. primaryHits holds a 16-byte indirect dispatch/counter
// header ({groupCountX, groupCountY, groupCountZ, activeCount}) followed by
// compacted 32-byte raw primary-hit records for surface-hit pixels only.
DR_PUBLIC struct ScenePrimarySplitResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC DR_BUFFER primaryHits;
#ifdef __cplusplus
    uint32_t reserved = 0;
#else
    public uint reserved;
#endif
};
#ifdef __cplusplus
inline constexpr uint32_t kOpenPBRPrimaryHitHeaderBytes = 16;
inline constexpr uint32_t kOpenPBRPrimaryHitStride = 32;
inline constexpr uint32_t kOpenPBRPrimaryContinuationGroupSize = 64;
inline constexpr uint32_t kScenePrimaryHitsOffset = 416;
static_assert(offsetof(ScenePrimarySplitResourceParameters, scene) == 0);
static_assert(offsetof(ScenePrimarySplitResourceParameters, primaryHits) == kScenePrimaryHitsOffset);
static_assert(offsetof(ScenePrimarySplitResourceParameters, reserved) == 420);
static_assert(sizeof(ScenePrimarySplitResourceParameters) == 424);
#else
public static const uint kOpenPBRPrimaryHitHeaderBytes = 16;
public static const uint kOpenPBRPrimaryHitStride = 32;
public static const uint kOpenPBRPrimaryContinuationGroupSize = 64;
public static const uint kScenePrimaryHitsOffset = 416;
#endif

// Wavefront material-sorted OpenPBR path tracing extends SceneResourceParameters
// without changing the base scene ABI. Each queue starts with a 16-byte indirect
// dispatch/counter header ({groupCountX, 1, 1, activeCount}) followed by compacted
// 32-byte hit or ray records. pathStates holds 64 bytes/pixel indexed by pixel,
// and interiorStacks is a sideband 64-byte/slot pool allocated on demand only
// when a transmissive path enters a dielectric medium.
DR_PUBLIC struct SceneWavefrontResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC DR_BUFFER rayQueueIn;
    DR_PUBLIC DR_BUFFER rayQueueOut;
    DR_PUBLIC DR_BUFFER opaqueHits;
    DR_PUBLIC DR_BUFFER complexHits;
    DR_PUBLIC DR_BUFFER pathStates;
    DR_PUBLIC DR_BUFFER interiorStacks;
    DR_PUBLIC DR_BUFFER groomSegments;
    DR_PUBLIC DR_BUFFER groomMaterials;
};
#ifdef __cplusplus
inline constexpr uint32_t kOpenPBRWavefrontQueueHeaderBytes = 16;
inline constexpr uint32_t kOpenPBRWavefrontRayStride = 32;
inline constexpr uint32_t kOpenPBRWavefrontHitStride = 32;
inline constexpr uint32_t kOpenPBRWavefrontPathStateStride = 64;
inline constexpr uint32_t kOpenPBRWavefrontInteriorStackHeaderBytes = 16;
inline constexpr uint32_t kOpenPBRWavefrontInteriorStackStride = 64;
inline constexpr uint32_t kOpenPBRWavefrontGroupSize = 64;
inline constexpr uint32_t kSceneWavefrontRayQueueInOffset = 416;
inline constexpr uint32_t kSceneWavefrontRayQueueOutOffset = 420;
inline constexpr uint32_t kSceneWavefrontOpaqueHitsOffset = 424;
inline constexpr uint32_t kSceneWavefrontComplexHitsOffset = 428;
inline constexpr uint32_t kSceneWavefrontPathStatesOffset = 432;
inline constexpr uint32_t kSceneWavefrontInteriorStacksOffset = 436;
inline constexpr uint32_t kSceneWavefrontGroomSegmentsOffset = 440;
inline constexpr uint32_t kSceneWavefrontGroomMaterialsOffset = 444;
static_assert(offsetof(SceneWavefrontResourceParameters, scene) == 0);
static_assert(offsetof(SceneWavefrontResourceParameters, rayQueueIn) == kSceneWavefrontRayQueueInOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, rayQueueOut) == kSceneWavefrontRayQueueOutOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, opaqueHits) == kSceneWavefrontOpaqueHitsOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, complexHits) == kSceneWavefrontComplexHitsOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, pathStates) == kSceneWavefrontPathStatesOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, interiorStacks) == kSceneWavefrontInteriorStacksOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, groomSegments) == kSceneWavefrontGroomSegmentsOffset);
static_assert(offsetof(SceneWavefrontResourceParameters, groomMaterials) == kSceneWavefrontGroomMaterialsOffset);
static_assert(sizeof(SceneWavefrontResourceParameters) == 448);
#else
public static const uint kOpenPBRWavefrontQueueHeaderBytes = 16;
public static const uint kOpenPBRWavefrontRayStride = 32;
public static const uint kOpenPBRWavefrontHitStride = 32;
public static const uint kOpenPBRWavefrontPathStateStride = 64;
public static const uint kOpenPBRWavefrontInteriorStackHeaderBytes = 16;
public static const uint kOpenPBRWavefrontInteriorStackStride = 64;
public static const uint kOpenPBRWavefrontGroupSize = 64;
public static const uint kSceneWavefrontRayQueueInOffset = 416;
public static const uint kSceneWavefrontRayQueueOutOffset = 420;
public static const uint kSceneWavefrontOpaqueHitsOffset = 424;
public static const uint kSceneWavefrontComplexHitsOffset = 428;
public static const uint kSceneWavefrontPathStatesOffset = 432;
public static const uint kSceneWavefrontInteriorStacksOffset = 436;
public static const uint kSceneWavefrontGroomSegmentsOffset = 440;
public static const uint kSceneWavefrontGroomMaterialsOffset = 444;
#endif

// Opt-in M8 ray-hit material classification consumer extends SceneResourceParameters
// without changing the base scene ABI. Secondary hits are classified by
// RayMaterialQueue into full-key program bins and shaded in bin-compacted order
// with frame-level overflow/stale/invalid diagnostics.
DR_PUBLIC struct SceneRayMaterialResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC DR_BUFFER rayMaterialHits;
    DR_PUBLIC DR_BUFFER rayMaterialRawHits;
    DR_PUBLIC DR_BUFFER rayMaterialRays;
    DR_PUBLIC DR_BUFFER rayMaterialPathStates;
    DR_PUBLIC DR_BUFFER rayMaterialInteriorStacks;
    DR_PUBLIC DR_BUFFER rayMaterialSampleAccum;
    DR_PUBLIC DR_BUFFER rayMaterialBins;
    DR_PUBLIC DR_BUFFER rayMaterialIndices;
    DR_PUBLIC DR_BUFFER rayMaterialStatus;
    DR_PUBLIC DR_BUFFER rayMaterialFrameStatus;
    DR_PUBLIC DR_BUFFER rayMaterialParams;
#ifdef __cplusplus
    uint32_t rayMaterialReserved = 0;
#else
    public uint rayMaterialReserved;
#endif
};
#ifdef __cplusplus
inline constexpr uint32_t kOpenPBRRayMaterialHitStride = 16;
inline constexpr uint32_t kOpenPBRRayMaterialRawHitStride = 32;
inline constexpr uint32_t kOpenPBRRayMaterialRayStride = 32;
inline constexpr uint32_t kOpenPBRRayMaterialPathStateStride = 80;
inline constexpr uint32_t kOpenPBRRayMaterialInteriorStackStride = 64;
inline constexpr uint32_t kOpenPBRRayMaterialSampleAccumStride = 16;
inline constexpr uint32_t kOpenPBRRayMaterialParamsBytes = 32;
inline constexpr uint32_t kOpenPBRRayMaterialFrameStatusBytes = 48;
inline constexpr uint32_t kOpenPBRRayMaterialGroupSize = 64;
inline constexpr uint32_t kSceneRayMaterialHitsOffset = 416;
inline constexpr uint32_t kSceneRayMaterialRawHitsOffset = 420;
inline constexpr uint32_t kSceneRayMaterialRaysOffset = 424;
inline constexpr uint32_t kSceneRayMaterialPathStatesOffset = 428;
inline constexpr uint32_t kSceneRayMaterialInteriorStacksOffset = 432;
inline constexpr uint32_t kSceneRayMaterialSampleAccumOffset = 436;
inline constexpr uint32_t kSceneRayMaterialBinsOffset = 440;
inline constexpr uint32_t kSceneRayMaterialIndicesOffset = 444;
inline constexpr uint32_t kSceneRayMaterialStatusOffset = 448;
inline constexpr uint32_t kSceneRayMaterialFrameStatusOffset = 452;
inline constexpr uint32_t kSceneRayMaterialParamsOffset = 456;
static_assert(offsetof(SceneRayMaterialResourceParameters, scene) == 0);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialHits) == kSceneRayMaterialHitsOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialRawHits) == kSceneRayMaterialRawHitsOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialRays) == kSceneRayMaterialRaysOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialPathStates) == kSceneRayMaterialPathStatesOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialInteriorStacks) == kSceneRayMaterialInteriorStacksOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialSampleAccum) == kSceneRayMaterialSampleAccumOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialBins) == kSceneRayMaterialBinsOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialIndices) == kSceneRayMaterialIndicesOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialStatus) == kSceneRayMaterialStatusOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialFrameStatus) == kSceneRayMaterialFrameStatusOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialParams) == kSceneRayMaterialParamsOffset);
static_assert(offsetof(SceneRayMaterialResourceParameters, rayMaterialReserved) == 460);
static_assert(sizeof(SceneRayMaterialResourceParameters) == 464);
#else
public static const uint kOpenPBRRayMaterialHitStride = 16;
public static const uint kOpenPBRRayMaterialRawHitStride = 32;
public static const uint kOpenPBRRayMaterialRayStride = 32;
public static const uint kOpenPBRRayMaterialPathStateStride = 80;
public static const uint kOpenPBRRayMaterialInteriorStackStride = 64;
public static const uint kOpenPBRRayMaterialSampleAccumStride = 16;
public static const uint kOpenPBRRayMaterialParamsBytes = 32;
public static const uint kOpenPBRRayMaterialFrameStatusBytes = 48;
public static const uint kOpenPBRRayMaterialGroupSize = 64;
public static const uint kSceneRayMaterialHitsOffset = 416;
public static const uint kSceneRayMaterialRawHitsOffset = 420;
public static const uint kSceneRayMaterialRaysOffset = 424;
public static const uint kSceneRayMaterialPathStatesOffset = 428;
public static const uint kSceneRayMaterialInteriorStacksOffset = 432;
public static const uint kSceneRayMaterialSampleAccumOffset = 436;
public static const uint kSceneRayMaterialBinsOffset = 440;
public static const uint kSceneRayMaterialIndicesOffset = 444;
public static const uint kSceneRayMaterialStatusOffset = 448;
public static const uint kSceneRayMaterialFrameStatusOffset = 452;
public static const uint kSceneRayMaterialParamsOffset = 456;
#endif

// Opt-in Groom curve ray tracing extends SceneResourceParameters without altering base offsets.
DR_PUBLIC struct SceneGroomResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC DR_BUFFER groomSegments;
    DR_PUBLIC DR_BUFFER groomMaterials;
};
#ifdef __cplusplus
inline constexpr uint32_t kSceneGroomSegmentsOffset = 416;
inline constexpr uint32_t kSceneGroomMaterialsOffset = 420;
static_assert(offsetof(SceneGroomResourceParameters, scene) == 0);
static_assert(offsetof(SceneGroomResourceParameters, groomSegments) == kSceneGroomSegmentsOffset);
static_assert(offsetof(SceneGroomResourceParameters, groomMaterials) == kSceneGroomMaterialsOffset);
static_assert(sizeof(SceneGroomResourceParameters) == 424);
#else
public static const uint kSceneGroomSegmentsOffset = 416;
public static const uint kSceneGroomMaterialsOffset = 420;
#endif

// Opt-in path diagnostics extend only their own packet; production offsets stay fixed.
DR_PUBLIC struct ScenePathDiagnosticResourceParameters
{
    DR_PUBLIC SceneResourceParameters scene;
    DR_PUBLIC DR_STORAGE(2D<float4>) pathDiagnostics;
};
#ifdef __cplusplus
static_assert(offsetof(ScenePathDiagnosticResourceParameters, pathDiagnostics) == 416);
static_assert(sizeof(ScenePathDiagnosticResourceParameters) == 424);
#endif

DR_PUBLIC struct OutputImageResourceParameters
{
    DR_PUBLIC DR_STORAGE(2D<float4>) output;
};
#ifdef __cplusplus
static_assert(sizeof(OutputImageResourceParameters) == 4);
#endif

DR_PUBLIC struct TextureFeedbackResourceParameters
{
    DR_PUBLIC DR_BUFFER samplingMetadata;
    DR_PUBLIC DR_BUFFER demandMip;
    DR_PUBLIC DR_BUFFER demandHits;
};
#ifdef __cplusplus
static_assert(sizeof(TextureFeedbackResourceParameters) == 12);
#endif

DR_PUBLIC struct TextureProbeResourceParameters
{
    DR_PUBLIC DR_BUFFER output;
    DR_PUBLIC DR_SPAN textures;
};
#ifdef __cplusplus
static_assert(sizeof(TextureProbeResourceParameters) == 16);
#endif

DR_PUBLIC struct UpscalerGuideResourceParameters
{
    DR_PUBLIC DR_SAMPLED(2D<float>) inputDepth;
    DR_PUBLIC DR_SAMPLED(2D<float2>) inputMotion;
    DR_PUBLIC DR_STORAGE(2D<float>) outputDepth;
    DR_PUBLIC DR_STORAGE(2D<float2>) outputMotion;
};
#ifdef __cplusplus
static_assert(sizeof(UpscalerGuideResourceParameters) == 16);
#endif

DR_PUBLIC struct VisibilityMaterialResourceParameters
{
    DR_PUBLIC DR_BUFFER groups;
    DR_PUBLIC DR_BUFFER instances;
    DR_PUBLIC DR_BUFFER materials;
    DR_PUBLIC DR_STORAGE(2D<float4>) output;
    DR_PUBLIC DR_BUFFER pageCount;
    DR_PUBLIC DR_BUFFER pageTable;
    DR_PUBLIC DR_BUFFER pages;
    DR_PUBLIC DR_BUFFER streamRecords;
    DR_PUBLIC DR_SAMPLED(2D<uint>) visibility;
};
#ifdef __cplusplus
static_assert(sizeof(VisibilityMaterialResourceParameters) == 36);
#endif

#undef DR_PUBLIC
#undef DR_BUFFER
#undef DR_SAMPLED
#undef DR_STORAGE
#undef DR_SAMPLER
#undef DR_SPAN
#ifdef __cplusplus
} // namespace metallic::render
#endif
