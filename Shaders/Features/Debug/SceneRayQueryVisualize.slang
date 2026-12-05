module SceneRayQueryVisualize;

import Core;
using Metallic;

#define gScene resolveAccelerationStructure(getResourceParameters<SceneResourceParameters>().scene)

#define gOutput resolveUniform(getResourceParameters<SceneResourceParameters>().output)


static const uint kRayQueryVisualizationModeInstance = 0u;
static const uint kRayQueryVisualizationModePrimitive = 1u;
static const uint kRayQueryVisualizationModeClusterId = 2u;

struct SceneRayQueryVisualizationPush
{
    uint mode;
    uint width;
    uint height;
    uint padding;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void sceneRayQueryVisualizeMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    SceneRayQueryVisualizationPush push = getConstants<SceneRayQueryVisualizationPush>();
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }

    ViewConstants view = sceneView();
    float2 pixelCenter = float2(pixel) + 0.5;
    RayDesc ray;
    ray.Origin = rayOriginFromPixel(pixelCenter, view);
    ray.Direction = rayDirectionFromPixel(pixelCenter, view);
    ray.TMin = max(view.current.clipOrtho.x, 0.0001);
    ray.TMax = max(view.current.clipOrtho.y, ray.TMin + 0.0001);

    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, 0xff, ray);
    while (query.Proceed()) {
    }

    float3 color = float3(0.010, 0.012, 0.016);
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint instanceIndex = query.CommittedInstanceIndex();
        uint primitiveIndex = query.CommittedPrimitiveIndex();
        uint colorId = 0u;
        if (push.mode == kRayQueryVisualizationModeInstance) {
            colorId = instanceIndex + 1u;
        } else if (push.mode == kRayQueryVisualizationModeClusterId) {
            int clusterId = query.CommittedClusterID();
            colorId = clusterId >= 0 ? uint(clusterId) + 1u : 0x7fffffffu;
        } else {
            colorId = ((instanceIndex + 1u) * 16777619u) ^ (primitiveIndex + 1u);
        }
        float distanceFade = saturate(1.0 - query.CommittedRayT() / max(view.current.clipOrtho.y, 0.0001));
        color = debugHashColor(colorId) * (0.55 + distanceFade * 0.45);
    }

    gOutput[pixel] = float4(color, 1.0);
}
