#language slang 2026
module VisibilityBufferDeferred;
import Core;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import TerrainVirtualTexture;
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
import OpenPBR;
import OpenPBRClosure;
import OpenPBRSurface;
import SceneSurfaceMaterial;
import SurfaceLighting;
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
import GPUDriven;
using Metallic.GPUDriven;
import VisibilityBufferViewCommon;
import VisibilityBufferSurfaceDecode;
using Metallic.VisibilityView;
using Metallic.VisibilitySurface;

#ifndef METALLIC_DEFERRED_CLASS_SPECIALIZATION
#define METALLIC_DEFERRED_CLASS_SPECIALIZATION 0
#endif
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION != 0 && METALLIC_DEFERRED_CLASS_SPECIALIZATION != 1
#error METALLIC_DEFERRED_CLASS_SPECIALIZATION must be 0 or 1
#endif
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION
// This family is reserved for the four built-in binned ACEScg class policies.
// Pipeline specialization must explicitly supply the matching policy tuple.
#if !defined(METALLIC_WORKING_SPACE_ACESCG) || METALLIC_WORKING_SPACE_ACESCG != 1
#error Deferred class specialization requires ACEScg
#endif
#if !defined(METALLIC_CUSTOM_MATERIALS) || METALLIC_CUSTOM_MATERIALS != 0 || !defined(METALLIC_HAS_RTXCR) || METALLIC_HAS_RTXCR != 0
#error Deferred class specialization requires the built-in OpenPBR family
#endif
#if !defined(METALLIC_DEFERRED_LIGHT_GRID) || METALLIC_DEFERRED_LIGHT_GRID != 1 || !defined(METALLIC_REALTIME_DEFERRED) || METALLIC_REALTIME_DEFERRED != 1 || !defined(METALLIC_DEFERRED_RUNTIME_PRECISION) || METALLIC_DEFERRED_RUNTIME_PRECISION != 1
#error Deferred class specialization requires the existing runtime-precision deferred family
#endif
#ifdef MATERIAL_CLASS
#error Deferred class specialization does not accept MATERIAL_CLASS
#endif
[SpecializationConstant]
const int kDeferredFixedMetalness = -1;
[SpecializationConstant]
const bool kDeferredOpaquePrimary = false;
#endif

#ifndef MATERIAL_CLASS
#define MATERIAL_CLASS -1
#endif

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

#ifndef METALLIC_DEFERRED_TERRAIN_ONLY
#define METALLIC_DEFERRED_TERRAIN_ONLY 0
#endif

#ifndef METALLIC_TERRAIN_VT
#define METALLIC_TERRAIN_VT 0
#endif

#ifndef METALLIC_DEFERRED_LUMEN_RECEIVERS
#define METALLIC_DEFERRED_LUMEN_RECEIVERS 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_POSITION
#define METALLIC_DEFERRED_LUMEN_POSITION METALLIC_DEFERRED_LUMEN_RECEIVERS
#endif
#ifndef METALLIC_DEFERRED_LUMEN_DIFFUSE
#define METALLIC_DEFERRED_LUMEN_DIFFUSE METALLIC_DEFERRED_LUMEN_RECEIVERS
#endif
#ifndef METALLIC_DEFERRED_LUMEN_AO_ALBEDO
#define METALLIC_DEFERRED_LUMEN_AO_ALBEDO 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_SPECULAR
#define METALLIC_DEFERRED_LUMEN_SPECULAR 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
#define METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION 0
#endif
#ifndef METALLIC_DEFERRED_SUBSURFACE_BUFFERS
#define METALLIC_DEFERRED_SUBSURFACE_BUFFERS 0
#endif

#define METALLIC_DEFERRED_FUSE_AERIAL \
    (METALLIC_DEFERRED_FAST_PATH && (!METALLIC_DEFERRED_LUMEN_RECEIVERS || (!METALLIC_DEFERRED_LUMEN_DIFFUSE && !METALLIC_DEFERRED_LUMEN_SPECULAR)))

import VisibilityBufferLighting;
using Metallic.VisibilityLighting;

#define gVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gMaterialBins typedBufferSpan<MaterialBin>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialBinsOffset))
#define gMaterialTileWords getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialTilesOffset)
#define gMaterialTiles typedBufferSpan<MaterialTile>(gMaterialTileWords)
#define gUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

// Direct byte offsets into SceneResourceParameters (verified by static_assert in ScenePathTracePassInternal.h)
// so writing Lumen / SSS receiver outputs never materializes the full 416 B SceneResourceParameters struct.
static const uint kDeferredBaseColorMetalnessOffset = 16u;
static const uint kDeferredEmissiveOffset = 24u;
static const uint kDeferredNoisyDiffuseOffset = 144u;
static const uint kDeferredNoisySpecularOffset = 148u;
static const uint kDeferredNormalCurrentOffset = 152u;
static const uint kDeferredNormalPreviousOffset = 156u;
static const uint kDeferredPositionCurrentOffset = 208u;
static const uint kDeferredPositionPreviousOffset = 212u;

[ForceInline]
void clearDeferredLumenReceiversDirect(uint2 pixel)
{
#if METALLIC_DEFERRED_LUMEN_RECEIVERS
#if METALLIC_DEFERRED_LUMEN_POSITION
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredPositionCurrentOffset))[pixel] = 0.0f;
#endif
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNormalCurrentOffset))[pixel] = 0.0f;
#if METALLIC_DEFERRED_LUMEN_DIFFUSE
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredBaseColorMetalnessOffset))[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNoisyDiffuseOffset))[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNoisySpecularOffset))[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredPositionPreviousOffset))[pixel] = 0.0f;
#endif
#endif
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
    resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNormalPreviousOffset))[pixel] = 0.0f;
#endif
}

void shadeVisibilityPixel(uint2 pixel, ScenePathTracePush push, ViewConstants view, CameraRayBasis basis)
{
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }
#if METALLIC_DEFERRED_FUSE_AERIAL
    if (resolveBuffer<StructuredBuffer<ShadowParameters>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneShadowParametersOffset))[0].control.w != 0u) {
        float encoded = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneShadowVisibilityOffset)).Load(int3(pixel, 0));
        sceneOutput()[pixel] = float4(float3(encoded * encoded), 1.0);
        clearDeferredLumenReceiversDirect(pixel);
        return;
    }
#endif
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);
    HitInfo hit;
    float3 previousPosition = 0.0f;
    float3 radiance;
    DeferredLumenReceiver receiver = {};
#if MATERIAL_CLASS == 0
    // Production binned sky pixels dispatch VisibilityBufferSky.slang; keep a
    // minimal fallback for standalone MATERIAL_CLASS=0 test compilations.
    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gVisibilityDepth.Load(int3(pixel, 0));
        gUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gUpscalerMotion[pixel] = skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }
#if METALLIC_REALTIME_DEFERRED
    {
        let alphaBlendMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerAlphaBlendMaskOffset);
        if (alphaBlendMaskHandle.index != 0xffffffffu) {
            resolveUniform(alphaBlendMaskHandle)[pixel] = 0.0f;
        }
        let toonMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<uint>>>(kSceneToonSurfaceMaskOffset);
        if (toonMaskHandle.index != 0xffffffffu) {
            resolveUniform(toonMaskHandle)[pixel] = 0u;
        }
    }
#endif
    radiance = environmentRadiance(ray.direction, push, true, ray.origin);
#else
    bool isAlphaBlend = false;
    float decodedDepth = -1.0f;
    bool hasSurface = reconstructVisibilitySurface(pixel, ray, push, view, hit, previousPosition, isAlphaBlend, decodedDepth);
    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = decodedDepth >= 0.0f ? decodedDepth : gVisibilityDepth.Load(int3(pixel, 0));
        // Upscaler guides retain the standard-depth contract and use previousPosition
        // so both rigid-moving and GPU-skinned meshes emit accurate temporal motion vectors.
        gUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gUpscalerMotion[pixel] = hasSurface ? motionVectorToPrevious(previousPosition, samplePixel, view)
            : skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }
#if METALLIC_REALTIME_DEFERRED && !METALLIC_DEFERRED_FAST_PATH
    {
        let alphaBlendMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerAlphaBlendMaskOffset);
        if (alphaBlendMaskHandle.index != 0xffffffffu) {
            resolveUniform(alphaBlendMaskHandle)[pixel] = (hasSurface && isAlphaBlend) ? 1.0f : 0.0f;
        }
        let toonMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<uint>>>(kSceneToonSurfaceMaskOffset);
        if (toonMaskHandle.index != 0xffffffffu) {
            uint packedToonMask = hasSurface ? (sceneMaterials()[hit.materialIndex].terrainLayerBinding.z & 0xffu) : 0u;
            resolveUniform(toonMaskHandle)[pixel] = packedToonMask;
        }
    }
#endif
    if (!hasSurface) {
        radiance = environmentIndirectRadiance(ray.direction, push);
    }
    else {
#if !(METALLIC_DEFERRED_TERRAIN_ONLY && METALLIC_TERRAIN_VT)
        push = withTextureFeedbackSampling(push, pixel);
#endif
        uint seed = hash(pixel.x + pixel.y * push.width);
        Metallic.TerrainVT::TerrainVTProjection terrainVTProjection = {};
#if METALLIC_TERRAIN_VT
        // Perspective steps are measured at the hit's view depth. In
        // orthographic projection the same steps offset the ray origin.
#if METALLIC_DEFERRED_FAST_PATH
        float projectionDepth = hit.t * dot(ray.direction, basis.forward);
#else
        float projectionDepth = basis.isOrthographic ? 1.0f : hit.t * dot(ray.direction, basis.forward);
#endif
        float2 pixelScale = float2(2.0f, -2.0f) * basis.invResolution * projectionDepth;
        terrainVTProjection.stepX = basis.rightHalfFov * pixelScale.x;
        terrainVTProjection.stepY = basis.upHalfFov * pixelScale.y;
#endif
        radiance = shadeVisibilitySurface(ray, hit, pixel, rayPixel, push, view, seed, receiver, terrainVTProjection,
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION
            kDeferredFixedMetalness, kDeferredOpaquePrimary);
#else
            MATERIAL_CLASS == 1 ? 0 : (MATERIAL_CLASS == 2 ? 1 : -1),
            MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3);
#endif
#if METALLIC_DEFERRED_FUSE_AERIAL
        {
            let envRes = getSceneResourceParameterField<EnvironmentResourceParameters>(kSceneEnvironmentOffset);
            let aerialVol = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture3D<float4>>>(
                kSceneCameraAerialVolumeOffset);
            let aerialSamp = getResourceParameterField<SceneRealtimeResourceParameters, SamplerHandle>(
                kSceneCameraAerialSamplerOffset);
            let segment = physicalAerialSegment(envRes, aerialVol, aerialSamp, hit.position, view.current.eye.xyz);
            radiance = max(segment.transmittance * radiance + segment.radiance, float3(0.0));
        }
#endif
    }
#endif
#if METALLIC_DEFERRED_LUMEN_RECEIVERS
    {
#if METALLIC_DEFERRED_LUMEN_POSITION
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredPositionCurrentOffset))[pixel] = receiver.positionAndDepth;
#endif
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNormalCurrentOffset))[pixel] = float4(receiver.normal, 0.0f);
#if METALLIC_DEFERRED_LUMEN_DIFFUSE
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredBaseColorMetalnessOffset))[pixel] = float4(receiver.diffuse, 0.0f);
#endif
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNoisyDiffuseOffset))[pixel] = float4(receiver.diffuseAlbedo, receiver.positionAndDepth.w > 0.0f ? 1.0f : 0.0f);
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNoisySpecularOffset))[pixel] = receiver.specularAndRoughness;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredPositionPreviousOffset))[pixel] = receiver.positionAndDepth.w > 0.0f && view.frame.y != 0u
            ? float4(previousPosition, 1.0f) : 0.0f;
#endif
    }
#endif
#if METALLIC_DEFERRED_SUBSURFACE_BUFFERS
    {
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredEmissiveOffset))[pixel] = receiver.subsurfaceDiffuseAndRadius;
        resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float4>>>(kDeferredNormalPreviousOffset))[pixel] = receiver.subsurfaceNormalAndDepth;
    }
#endif
    sceneOutput()[pixel] = float4(encodeDeferredHdrColor(radiance, push), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferDeferredMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    shadeVisibilityPixel(dispatchId.xy, push, view, basis);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void visibilityBufferDeferredBinnedMain(uint3 group : SV_GroupID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint binIndex = push.deferredSettings & 0xffffu;
    if (!gMaterialBins.contains(binIndex)) { return; }
    MaterialBin bin = gMaterialBins[binIndex];
    uint index = group.y * kMaterialBinMaxGroupsX + group.x;
    uint lane = WaveGetLaneIndex();
    uint2 pixel;
    if ((push.deferredSettings & kSceneDeferredPixelBinning) != 0u) {
        uint elemIndex = index * kMaterialBinGroupSize + lane;
        uint wordCount = gMaterialTileWords.length();
        if (elemIndex >= bin.count || bin.offset >= wordCount || elemIndex >= wordCount - bin.offset) { return; }
        uint packedPixel = gMaterialTileWords[bin.offset + elemIndex];
        pixel = uint2(packedPixel & 0xffffu, packedPixel >> 16u);
    } else {
        uint tileCount = gMaterialTiles.length();
        if (index >= bin.count || bin.offset >= tileCount || index >= tileCount - bin.offset) { return; }
        MaterialTile tile = gMaterialTiles[bin.offset + index];
        if ((tile.laneMask & (1u << lane)) == 0u) { return; }
        pixel = materialTilePixel(tile, lane, push.width);
    }
    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    shadeVisibilityPixel(pixel, push, view, basis);
}
