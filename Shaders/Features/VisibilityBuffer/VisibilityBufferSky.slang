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

#define gSkyVisibility resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<uint>>>(kSceneVisibilityOffset))
#define gSkyVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gSkyMaterialBins typedBufferSpan<MaterialBin>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialBinsOffset))
#define gSkyMaterialTileWords getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialTilesOffset)
#define gSkyMaterialTiles typedBufferSpan<MaterialTile>(gSkyMaterialTileWords)
#define gSkyUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gSkyUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

Metallic.Atmosphere::DirectionalAtmosphereShadow skyAtmosphereShadow(float3 rayOriginMeters)
{
    let faces = getResourceParameterField<SceneRealtimeResourceParameters, Metallic.Shadow::WorldShadowFaces>(
        kSceneAtmosphereWorldShadowFacesOffset);
    return Metallic.Atmosphere::DirectionalAtmosphereShadow::forRay(faces.index, 3u, rayOriginMeters);
}

void shadeSkyPixel(uint2 pixel, ScenePathTracePush push, ViewConstants view, CameraRayBasis basis)
{
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }
    if (resolveBuffer<StructuredBuffer<ShadowParameters>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneShadowParametersOffset))[0].control.w != 0u) {
        float encoded = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneShadowVisibilityOffset)).Load(int3(pixel, 0));
        sceneOutput()[pixel] = float4(float3(encoded * encoded), 1.0);
        clearDeferredLumenReceivers(pixel);
        return;
    }
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);

    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        // Sky pixels (visibility == 0) always have reversed-Z clear depth 0.0 -> standard depth 1.0.
        gSkyUpscalerDepth[pixel] = 1.0;
        gSkyUpscalerMotion[pixel] = skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }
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

#if defined(METALLIC_PHYSICAL_ATMOSPHERE) && METALLIC_PHYSICAL_ATMOSPHERE == 0
    float3 radiance = (push.environmentVisible != 0u)
        ? environmentIndirectRadiance(ray.direction, push)
        : float3(0.0, 0.0, 0.0);
#else
    float3 radiance = environmentRadiance(ray.direction, push, true, ray.origin, skyAtmosphereShadow(ray.origin));
#endif
    clearDeferredLumenReceivers(pixel);
    sceneOutput()[pixel] = float4(encodeDeferredHdrColor(radiance, push), 1.0);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void visibilityBufferSkyBinnedMain(uint3 group : SV_GroupID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    uint binIndex = push.deferredSettings & 0xffffu;
    if (!gSkyMaterialBins.contains(binIndex)) { return; }
    MaterialBin bin = gSkyMaterialBins[binIndex];
    uint index = group.y * kMaterialBinMaxGroupsX + group.x;
    uint lane = WaveGetLaneIndex();
    uint2 pixel;
    if ((push.deferredSettings & kSceneDeferredPixelBinning) != 0u) {
        uint elemIndex = index * kMaterialBinGroupSize + lane;
        uint wordCount = gSkyMaterialTileWords.length();
        if (elemIndex >= bin.count || bin.offset >= wordCount || elemIndex >= wordCount - bin.offset) { return; }
        uint packedPixel = gSkyMaterialTileWords[bin.offset + elemIndex];
        pixel = uint2(packedPixel & 0xffffu, packedPixel >> 16u);
    } else {
        uint tileCount = gSkyMaterialTiles.length();
        if (index >= bin.count || bin.offset >= tileCount || index >= tileCount - bin.offset) { return; }
        MaterialTile tile = gSkyMaterialTiles[bin.offset + index];
        if ((tile.laneMask & (1u << lane)) == 0u) { return; }
        pixel = materialTilePixel(tile, lane, push.width);
    }
    shadeSkyPixel(pixel, push, view, basis);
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
    CameraRayBasis basis = makeCameraRayBasis(view);
    shadeSkyPixel(pixel, push, view, basis);
}
