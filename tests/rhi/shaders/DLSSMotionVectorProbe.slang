#language slang 2026
module DLSSMotionVectorProbe;
import Core;
using Metallic;
#include "../TestResourceParameters.h"

import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import Atmosphere;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
import SceneRayTraversal;
using Metallic.ScenePathTracing;

#define gMotionResults resolveBuffer<RWStructuredBuffer<float4>>(getResourceParameters<DLSSMotionVectorProbeResources>().motionResults)

[shader("compute")]
[numthreads(32, 1, 1)]
void dlssMotionVectorProbeMain(uint3 dispatchId : SV_DispatchThreadID)
{
    uint index = dispatchId.x;
    ViewConstants view = {};
    view.current.eye = float4(0, 0, 0, 1);
    view.current.center = float4(0, 0, -1, 1);
    view.current.upProjection = float4(0, 1, 0, index / 16);
    view.current.viewport = float4(640.0 / 360.0, 640.0, 360.0, kPi * 0.5);
    view.current.clipOrtho = float4(0.01, 100, 4, 0);
    view.previous = view.current;
    view.currentBasis = computeViewCameraBasis(view.current);
    view.previousBasis = view.currentBasis;
    view.frame = uint4(0u, 1u, 1u, 0u);
    view.jitter = float4(float(index % 4) * 0.25 - 0.375, float((index / 4) % 4) * 0.25 - 0.375, 0.0, 0.0);
    float2 pixelCenter = float2(219.5, 173.5);
    float2 samplePixel = pixelCenter + view.jitter.xy;
    float3 direction = rayDirectionFromPixel(samplePixel, view);
    float3 hit = rayOriginFromPixel(samplePixel, view) + direction * (4.0 / -direction.z);
    gMotionResults[index * 4] = float4(
        motionVectorToPrevious(hit, pixelCenter, view),
        skyMotionVectorToPrevious(direction, pixelCenter, view));

    // Translate the camera without rotating it. Geometry moves in screen space;
    // an infinitely distant environment must not move with camera translation.
    view.current.eye.xy += float2(0.5, 0.25);
    view.current.center.xy += float2(0.5, 0.25);
    view.currentBasis = computeViewCameraBasis(view.current);
    hit = rayOriginFromPixel(samplePixel, view) + direction * (4.0 / -direction.z);
    gMotionResults[index * 4 + 1] = float4(
        motionVectorToPrevious(hit, pixelCenter, view),
        skyMotionVectorToPrevious(direction, pixelCenter, view));

    view.frame.y = 0u;
    gMotionResults[index * 4 + 2] = float4(
        motionVectorToPrevious(hit, pixelCenter, view),
        skyMotionVectorToPrevious(direction, pixelCenter, view));

    // Rotation must move both the geometry and the sky, with matching motion
    // for points on the same perspective ray.
    view.frame.y = index < 16 ? 1u : 0u;
    view.current.eye = float4(0, 0, 0, 1);
    view.current.center = float4(sin(0.1), 0, -cos(0.1), 1);
    view.currentBasis = computeViewCameraBasis(view.current);
    direction = rayDirectionFromPixel(samplePixel, view);
    hit = direction * 4.0;
    gMotionResults[index * 4 + 3] = float4(
        motionVectorToPrevious(hit, pixelCenter, view),
        skyMotionVectorToPrevious(direction, pixelCenter, view));
}
