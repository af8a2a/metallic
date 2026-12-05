#language slang 2026
implementing SceneRTXDI;

bool projectWorldToPreviousUv(float3 worldPosition, ViewConstants view, out float2 uv)
{
    return projectWorldToUv(worldPosition, view.previous, view.previousBasis, uv) &&
        all(uv >= 0.0) && all(uv < 1.0);
}

float2 motionVectorToPrevious(float3 worldPosition, float2 currentSamplePixel, ViewConstants view, SceneRTXDIPush push)
{
    if (push.hasHistory == 0u) {
        return float2(0.0, 0.0);
    }
    float2 previousUv;
    if (!projectWorldToPreviousUv(worldPosition, view, previousUv)) {
        return float2(0.0, 0.0);
    }
    float2 currentUv = currentSamplePixel / float2(max(push.width, 1u), max(push.height, 1u));
    return previousUv - currentUv;
}
