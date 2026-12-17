#language slang 2026
module ClusteredSurfaceLighting;

import Core;
import Lighting;
import OpenPBRSurface;
import RectLightLTC;
import ScenePathMath;
import ScenePathTypes;
import SceneSurfaceMaterial;
import SurfaceLighting;

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

namespace Metallic.Lighting
{
using Metallic.SceneOpenPBR;
using Metallic.ScenePath;

public interface IClusteredLightVisibility
{
    public float3 evaluate(SurfaceLightSample light);
};

public struct ClusteredSurfaceLights<TVisibility : IClusteredLightVisibility> : ISurfaceLightProvider
{
    public TVisibility shadow;
    public float3 position;
#if !METALLIC_DEFERRED_FAST_PATH
    public uint debugFlags;
    public float3 normal;
    public float3 view;
    public float3 diffuseColor;
    public float3 specularColor;
    public float roughness;
    public float coatWeight;
    public float coatRoughness;
    public float coatIOR;
    public float3 coatNormal;
    public float fuzzWeight;
    public float3 fuzzColor;
    public float fuzzRoughness;
    public float subsurfaceWeight;
    public float3 subsurfaceColor;
    public float subsurfaceRadius;
    public bool useRectLights;
    public bool evalRectLightsViaClosure;
    public uint4 gridCounts;
    public ClusterLightGridLookup lookup;
    public bool rectLTCPrepared;
    public RectLightLTCReceiver rectReceiver;
#endif

    public uint count()
    {
#if METALLIC_DEFERRED_FAST_PATH
        return kCelestialLightCount;
#else
        return (debugFlags & kOpenPBRDebugDisableDirectLighting) != 0u
            ? 0u : kCelestialLightCount + lookup.count + gridCounts.z;
#endif
    }

    [mutating]
    public SurfaceLightSample sample(uint index)
    {
        SurfaceLightSample result = {};
        PunctualLightSample light;
#if METALLIC_DEFERRED_FAST_PATH
        result.source = celestialSourceIdentity(index);
        let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentOffset));
        let linearClamp = resolveUniform(
            getSceneResourceParameterField<SamplerHandle>(kSceneOpenPBRLUTSamplerOffset));
        light = sampleCelestialLightAtPosition(celestial, index, position, linearClamp);
#else
        if (index < kCelestialLightCount) {
            result.source = celestialSourceIdentity(index);
            let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentOffset));
            let linearClamp = resolveUniform(
                getSceneResourceParameterField<SamplerHandle>(kSceneOpenPBRLUTSamplerOffset));
            light = sampleCelestialLightAtPosition(celestial, index, position, linearClamp);
        } else {
            index -= kCelestialLightCount;
            let candidates = resolveBuffer<StructuredBuffer<uint>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridCandidatesOffset));
            let indices = resolveBuffer<StructuredBuffer<uint>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridIndicesOffset));
            result.source = index < lookup.count
                ? clusterLightGridLocalLightIndex(lookup, indices, candidates, index)
                : candidates[gridCounts.x + (index - lookup.count)];
            // Rectangle payloads follow the stable punctual slots in the source ID domain.
            if (result.source >= gridCounts.y) {
                if (!useRectLights && !evalRectLightsViaClosure) { return result; }
                let rect = getResourceParameterField<SceneRealtimeResourceParameters, RectLightResourceParameters>(
                    kSceneRectLightsOffset);
                let rectangle = resolveBuffer<StructuredBuffer<GPURectLight>>(rect.lights)[result.source - gridCounts.y];
                float3 center = rectangle.positionRange.xyz - position;
                float attenuation = rectLightAttenuation(rectangle, center);
                if (attenuation == 0.0) { return result; }
                if (!useRectLights) {
                    float distSq = max(dot(center, center), 1e-4);
                    float dist = sqrt(distSq);
                    float3 toLight = center / dist;
                    float facing = max(dot(-toLight, rectangle.direction.xyz), 0.0);
                    if (facing <= 1e-5) { return result; }
                    float area = rectLightArea(rectangle);
                    float solidAngle = area * facing / (distSq + area / kPi);
                    result.direction = toLight;
                    result.illuminance = rectangle.radiance.rgb * (solidAngle * attenuation);
                    result.distance = dist;
                    result.inverseSourcePdf = any(result.illuminance > 0.0) ? 1.0 : 0.0;
                    result.integrated = false;
                    return result;
                }
                if (!rectLTCPrepared) {
                    let samplerState = resolveUniform(
                        getSceneResourceParameterField<SamplerHandle>(kSceneOpenPBRLUTSamplerOffset));
                    rectReceiver = prepareRectLightLTCLayered(normal, view, diffuseColor, specularColor, roughness,
                        coatWeight, coatRoughness, coatIOR,
                        fuzzWeight, fuzzColor, fuzzRoughness,
                        subsurfaceWeight, subsurfaceColor, subsurfaceRadius,
                        resolveUniform(rect.matrixLUT), resolveUniform(rect.amplitudeLUT), samplerState,
                        coatNormal);
                    rectLTCPrepared = true;
                }
                float3 rectDiffuse;
                float3 rectSpecular;
                evaluateRectLightLTCSplit(rectReceiver, rectangle, center, attenuation, rectDiffuse, rectSpecular);
                result.integrated = true;
                result.integratedDiffuse = rectDiffuse;
                result.integratedRadiance = rectDiffuse + rectSpecular;
                return result;
            }
            let punctual = resolveBuffer<StructuredBuffer<GPUPunctualLight>>(
                getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridLightsOffset));
            light = samplePunctualLightData(punctual[result.source], position);
        }
#endif
        result.direction = light.direction;
        result.illuminance = light.illuminance;
        result.distance = light.distance;
        result.inverseSourcePdf = any(light.illuminance > 0.0) ? 1.0 : 0.0;
        return result;
    }

    public float3 visibility(SurfaceLightSample light)
    {
        return shadow.evaluate(light);
    }
};

public ClusteredSurfaceLights<TVisibility> makeClusteredSurfaceLights<TVisibility : IClusteredLightVisibility>(
    TVisibility shadow, HitInfo hit, float3 viewDirection, float2 pixel, ScenePathTracePush push,
    SceneSurfaceSummary summary, bool useRectLights)
{
    ClusteredSurfaceLights<TVisibility> lights = {};
    lights.shadow = shadow;
    lights.position = hit.position;
#if !METALLIC_DEFERRED_FAST_PATH
    lights.debugFlags = push.debugFlags;
    lights.normal = hit.normal;
    lights.view = viewDirection;
    lights.diffuseColor = summary.diffuseColor;
    lights.specularColor = summary.specularReflectance;
    lights.roughness = summary.roughness;
    lights.coatWeight = summary.coatWeight;
    lights.coatRoughness = summary.coatRoughness;
    lights.coatIOR = summary.coatIOR;
    lights.coatNormal = dot(summary.coatNormal, summary.coatNormal) > 0.5 ? summary.coatNormal : hit.normal;
    lights.fuzzWeight = summary.fuzzWeight;
    lights.fuzzColor = summary.fuzzColor;
    lights.fuzzRoughness = summary.fuzzRoughness;
    lights.subsurfaceWeight = summary.subsurfaceWeight;
    lights.subsurfaceColor = summary.subsurfaceColor;
    lights.subsurfaceRadius = summary.subsurfaceRadius;
    lights.useRectLights = useRectLights;
    lights.evalRectLightsViaClosure = (!useRectLights) && (!summary.numericalEnvironment);
    if ((push.debugFlags & kOpenPBRDebugDisableDirectLighting) != 0u) { return lights; }
    let grid = resolveBuffer<StructuredBuffer<ClusterLightGridParams>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridParamsOffset))[0];
    lights.gridCounts = grid.counts;
    if (grid.counts.x > 0u) {
        let cells = resolveBuffer<StructuredBuffer<ClusterLightGridCell>>(
            getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneLightGridCellsOffset));
        lights.lookup = clusterLightGridLookup(grid, cells, uint2(pixel), cameraLinearDepth(hit.position, sceneView()));
    }
#endif
    return lights;
}

} // namespace Metallic.Lighting
