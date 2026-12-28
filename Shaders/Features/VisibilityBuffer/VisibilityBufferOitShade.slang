#language slang 2026
module VisibilityBufferOitShade;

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

#define gOitVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))

static const uint kMaxOitResolvedLayers = 12u;
static const uint kMaxOitLinkedListWalk = 64u;

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferOitShadeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }

    let outLayerHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float4>>>(kSceneOitTransparentLayerOffset);
    let outDepthHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float>>>(kSceneOitTransparentDepthOffset);
    if (outLayerHandle.index == 0xffffffffu || outDepthHandle.index == 0xffffffffu) { return; }
    let outLayer = resolveUniform(outLayerHandle);
    let outDepth = resolveUniform(outDepthHandle);

    let headHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneOitHeadOffset);
    let nodesHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneOitNodesOffset);
    if (headHandle.index == 0xffffffffu || nodesHandle.index == 0xffffffffu) {
        outLayer[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDepth[pixel] = 0.0;
        return;
    }

    StructuredBuffer<uint> oitHead = resolveBuffer<StructuredBuffer<uint>>(headHandle);
    uint headCount, headStride;
    oitHead.GetDimensions(headCount, headStride);
    uint headSlot = 1u + pixel.y * push.width + pixel.x;
    if (headSlot >= headCount) {
        outLayer[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDepth[pixel] = 0.0;
        return;
    }

    uint nodeIdx = oitHead[headSlot];
    if (nodeIdx == 0xffffffffu) {
        outLayer[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDepth[pixel] = 0.0;
        return;
    }

    StructuredBuffer<uint4> oitNodes = resolveBuffer<StructuredBuffer<uint4>>(nodesHandle);
    uint nodeCap, nodeStride;
    oitNodes.GetDimensions(nodeCap, nodeStride);

    float opaqueRevZ = gOitVisibilityDepth.Load(int3(pixel, 0));
    // Exact reversed-Z comparison matching hardware CompareOp::GreaterOrEqual so
    // back-faces and behind-armor layers never bleed through opaque geometry at small znear (e.g. 0.001).
    float minDepthAccept = opaqueRevZ;

    uint layerVisId[kMaxOitResolvedLayers];
    float layerDepth[kMaxOitResolvedLayers];
    float layerOpacity[kMaxOitResolvedLayers];
    uint layerFront[kMaxOitResolvedLayers];
    uint count = 0u;
    float tailTransmittance = 1.0;

    [loop]
    for (uint step = 0u; step < kMaxOitLinkedListWalk && nodeIdx != 0xffffffffu && nodeIdx < nodeCap; ++step) {
        uint4 node = oitNodes[nodeIdx];
        nodeIdx = node.w;

        float depth = asfloat(node.y);
        if (depth <= 0.0 || depth < minDepthAccept) { continue; }

        uint visId = node.x;
        float opacity = saturate(unpackHalf2x16ToFloat(node.z & 0xffffu).x);
        uint frontFlag = (node.z >> 16u) & 1u;
        if (opacity <= 0.004) { continue; }

        // Deduplicate identical (visibilityId, frontFlag) entries if ever captured twice.
        bool duplicate = false;
        for (uint k = 0u; k < count; ++k) {
            if (layerVisId[k] == visId && layerFront[k] == frontFlag) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) { continue; }

        // Insertion-sort descending by reversed-Z depth (index 0 = nearest to camera).
        // Any deeper fragments beyond kMaxOitResolvedLayers fold smoothly into tailTransmittance.
        uint insertPos = count;
        if (count < kMaxOitResolvedLayers) {
            ++count;
        } else if (depth <= layerDepth[kMaxOitResolvedLayers - 1u]) {
            tailTransmittance *= (1.0 - opacity);
            continue;
        } else {
            tailTransmittance *= (1.0 - layerOpacity[kMaxOitResolvedLayers - 1u]);
            insertPos = kMaxOitResolvedLayers - 1u;
        }
        while (insertPos > 0u && depth > layerDepth[insertPos - 1u]) {
            layerVisId[insertPos] = layerVisId[insertPos - 1u];
            layerDepth[insertPos] = layerDepth[insertPos - 1u];
            layerOpacity[insertPos] = layerOpacity[insertPos - 1u];
            layerFront[insertPos] = layerFront[insertPos - 1u];
            --insertPos;
        }
        layerVisId[insertPos] = visId;
        layerDepth[insertPos] = depth;
        layerOpacity[insertPos] = opacity;
        layerFront[insertPos] = frontFlag;
    }

    if (count == 0u) {
        outLayer[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDepth[pixel] = 0.0;
        return;
    }

    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);
    float opaqueLinearT = (opaqueRevZ > 0.0) ? rasterRayDistance(pixel, ray, view) : 1e9;

    ScenePathTracePush feedbackPush = withTextureFeedbackSampling(push, pixel);

    float3 accumRgb = float3(0.0);
    float transmittance = 1.0;
    float frontDepth = 0.0;

    [loop]
    for (uint i = 0u; i < count; ++i) {
        if (transmittance < 0.004) { break; }
        uint recordIndex, triangleIndex;
        if (!unpackVisibilityId(layerVisId[i], recordIndex, triangleIndex)) { continue; }

        HitInfo hit;
        float3 previousPosition;
        bool isAlphaBlend;
        if (!reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, feedbackPush, hit, previousPosition, isAlphaBlend, false, true)) {
            continue;
        }
        hit.frontFace = (layerFront[i] != 0u);

        ScenePathTracePush layerPush = feedbackPush;
        if (opaqueRevZ <= 0.0 || abs(hit.t - opaqueLinearT) > 0.015) {
            // Avoid projecting distant background screen-space VSM shadows onto
            // foreground suspended sheer fabrics/veils while preserving leg shadows
            // on tight-fitting stockings (<= 1.5 cm from opaque skin).
            layerPush.debugFlags |= kOpenPBRDebugDisableShadows;
        }

        uint seed = hash(pixel.x + pixel.y * push.width + i * 747796405u);
        DeferredLumenReceiver layerReceiver = {};
        Metallic.TerrainVT::TerrainVTProjection dummyTerrain = {};
        float3 layerRadiance = shadeVisibilitySurface(
            ray, hit, pixel, rayPixel, layerPush, seed, layerReceiver, dummyTerrain, -1, false);
        if (any(isnan(layerRadiance)) || any(isinf(layerRadiance))) {
            layerRadiance = float3(0.0);
        }
        layerRadiance = max(layerRadiance, float3(0.0));

        // The list stores texture coverage. A thin fabric can also transmit
        // light through its covered area, depending on the viewing angle.
        float alpha = layerOpacity[i] * (1.0 - layerReceiver.layerTransmittance);
        if (alpha <= 0.004) { continue; }
        accumRgb += transmittance * (alpha * layerRadiance);
        transmittance *= (1.0 - alpha);
        if (frontDepth <= 0.0) {
            frontDepth = layerDepth[i];
        }
    }

    transmittance *= tailTransmittance;
    outLayer[pixel] = float4(max(accumRgb, float3(0.0)), saturate(transmittance));
    outDepth[pixel] = frontDepth;
}
