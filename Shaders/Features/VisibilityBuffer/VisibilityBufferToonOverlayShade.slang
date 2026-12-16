#language slang 2026
module VisibilityBufferToonOverlayShade;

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

#ifndef MATERIAL_CLASS
#define MATERIAL_CLASS -1
#endif
#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

import VisibilityBufferLighting;
using Metallic.VisibilityLighting;

#define gToonOverlayOpaqueDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))

static const uint kToonClassEyeLiner = 3u;
static const uint kToonClassEyebrow  = 4u;
static const uint kToonClassEyelash  = 5u;
static const uint kToonClassHairBangs = 6u;

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferToonOverlayShadeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }

    let outLayerHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(kSceneToonOverlayLayerOffset);
    if (outLayerHandle.index == 0xffffffffu) { return; }
    let outLayer = resolveUniform(outLayerHandle);

    let overlayVisHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<uint>>>(kSceneToonOverlayVisibilityOffset);
    let overlayDepthHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<Texture2D<float>>>(kSceneToonOverlayDepthOffset);
    let toonMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<uint>>>(kSceneToonSurfaceMaskOffset);
    if (overlayVisHandle.index == 0xffffffffu || overlayDepthHandle.index == 0xffffffffu || toonMaskHandle.index == 0xffffffffu) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    // Only shade pixels currently occluded by opaque HairBangs in the main visibility buffer.
    uint frontMask = resolveUniform(toonMaskHandle)[pixel];
    if ((frontMask & 0x7u) != kToonClassHairBangs) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    uint overlayVisId = resolveUniform(overlayVisHandle).Load(int3(pixel, 0));
    if (overlayVisId == 0u) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    float opaqueRevZ = gToonOverlayOpaqueDepth.Load(int3(pixel, 0));
    float overlayRevZ = resolveUniform(overlayDepthHandle).Load(int3(pixel, 0));
    // Reversed-Z: strictly behind foreground bangs (overlayRevZ < opaqueRevZ) and non-sky (overlayRevZ > 0).
    if (overlayRevZ <= 0.0 || overlayRevZ >= opaqueRevZ) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    uint recordIndex, triangleIndex;
    if (!unpackVisibilityId(overlayVisId, recordIndex, triangleIndex)) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);

    ScenePathTracePush feedbackPush = withTextureFeedbackSampling(push, pixel);
    HitInfo hit;
    float3 previousPosition;
    bool isAlphaBlend;
    if (!reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, feedbackPush, hit, previousPosition, isAlphaBlend, false, true)) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    uint overlayMask = sceneMaterials()[hit.materialIndex].terrainLayerBinding.z & 0xffu;
    uint overlayClass = overlayMask & 0x7u;
    float classCode = 0.0;
    float minFacingCos = 0.18;
    float maxDepthGapM = 0.048;
    if (overlayClass == kToonClassEyeLiner) {
        classCode = 1.0;
        // Require front-facing iris/cornea/liner so the hidden spherical side-wall
        // of the eyeball inside the skull never bleeds through at 90-deg side profiles.
        minFacingCos = 0.50;
        maxDepthGapM = 0.040;
    } else if (overlayClass == kToonClassEyebrow) {
        classCode = 2.0;
        minFacingCos = 0.20;
        maxDepthGapM = 0.048;
    } else if (overlayClass == kToonClassEyelash) {
        classCode = 3.0;
        minFacingCos = 0.18;
        maxDepthGapM = 0.048;
    } else {
        outLayer[pixel] = float4(0.0);
        return;
    }

    // View-facing & tight frontal depth-gap guard: prevents side-profile eyeball-sphere
    // and back-of-head bleed while keeping full frontal/3/4 brow, lash, and eye clarity.
    float facingCos = dot(hit.geometryNormal, -ray.direction);
    if (facingCos < minFacingCos) {
        outLayer[pixel] = float4(0.0);
        return;
    }
    float opaqueLinearT = rasterRayDistance(pixel, ray, view);
    float depthGapM = hit.t - opaqueLinearT;
    if (depthGapM <= 0.0002 || depthGapM > maxDepthGapM) {
        outLayer[pixel] = float4(0.0);
        return;
    }

    // Shade occluded eye/eyebrow/eyelash with clean unshadowed lighting so bangs
    // never cast grey VSM darkness onto see-through anime facial features.
    ScenePathTracePush overlayPush = feedbackPush;
    overlayPush.debugFlags |= kOpenPBRDebugDisableShadows;
    uint seed = hash(pixel.x + pixel.y * push.width + 0x517cc1b7u);
    DeferredLumenReceiver dummyReceiver = {};
    Metallic.TerrainVT::TerrainVTProjection dummyTerrain = {};
    float3 radiance = shadeVisibilitySurface(
        ray, hit, pixel, rayPixel, overlayPush, seed, dummyReceiver, dummyTerrain, -1, false);
    if (any(isnan(radiance)) || any(isinf(radiance))) {
        radiance = float3(0.0);
    }

    outLayer[pixel] = float4(max(radiance, float3(0.0)), classCode);
}
