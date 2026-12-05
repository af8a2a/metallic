#language slang 2026
module VisibilityBufferSky;

import Core;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import Atmosphere;
import VirtualShadowMapWorld;
import AtmosphereVirtualShadowMap;
import GPUDriven;
import VisibilityBufferViewCommon;
using Metallic;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.GPUDriven;
using Metallic.VisibilityView;

#ifndef METALLIC_DEFERRED_LUMEN_RECEIVERS
#define METALLIC_DEFERRED_LUMEN_RECEIVERS 0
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

#define gSkyVisibility resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<uint>>>(kSceneVisibilityOffset))
#define gSkyVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gSkyMaterialBins typedBufferSpan<MaterialBin>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialBinsOffset))
#define gSkyMaterialTiles typedBufferSpan<MaterialTile>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialTilesOffset))
#define gSkyUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gSkyUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

Metallic.Atmosphere::DirectionalAtmosphereShadow skyAtmosphereShadow(float3 rayOriginMeters)
{
    let faces = getSceneResourceParameterField<Metallic.Shadow::WorldShadowFaces>(kSceneAtmosphereWorldShadowFacesOffset);
    return Metallic.Atmosphere::DirectionalAtmosphereShadow::forRay(faces.index, 3u, rayOriginMeters);
}

void shadeSkyPixel(uint2 pixel, ScenePathTracePush push, ViewConstants view, CameraRayBasis basis)
{
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);

    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gSkyVisibilityDepth.Load(int3(pixel, 0));
        gSkyUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gSkyUpscalerMotion[pixel] = skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }

    float3 radiance = environmentRadiance(ray.direction, push, true, ray.origin, skyAtmosphereShadow(ray.origin));

#if METALLIC_DEFERRED_LUMEN_RECEIVERS
    let resources = getSceneResourceParameters();
    resolveUniform(resources.positionCurrent)[pixel] = 0.0f;
    resolveUniform(resources.normalCurrent)[pixel] = 0.0f;
    resolveUniform(resources.baseColorMetalness)[pixel] = 0.0f;
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
    resolveUniform(resources.noisyDiffuse)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    resolveUniform(resources.noisySpecular)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
    resolveUniform(resources.positionPrevious)[pixel] = 0.0f;
#endif
#endif

    sceneOutput()[pixel] = float4(max(radiance, float3(0.0)), 1.0);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void visibilityBufferSkyBinnedMain(uint3 group : SV_GroupID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view.current);
    uint binIndex = push.deferredSettings & 0xffffu;
    if (!gSkyMaterialBins.contains(binIndex)) { return; }
    MaterialBin bin = gSkyMaterialBins[binIndex];
    uint index = group.y * kMaterialBinMaxGroupsX + group.x;
    uint tileCount = gSkyMaterialTiles.length();
    if (index >= bin.count || bin.offset >= tileCount || index >= tileCount - bin.offset) { return; }
    MaterialTile tile = gSkyMaterialTiles[bin.offset + index];
    uint lane = WaveGetLaneIndex();
    if ((tile.laneMask & (1u << lane)) == 0u) { return; }
    shadeSkyPixel(materialTilePixel(tile, lane, push.width), push, view, basis);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferSkyMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }
    if (gSkyVisibility.Load(int3(pixel, 0)) != 0u) { return; }
    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view.current);
    shadeSkyPixel(pixel, push, view, basis);
}
