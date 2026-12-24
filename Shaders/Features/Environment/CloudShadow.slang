module CloudShadow;

import Atmosphere;
import CloudShadowMap;
import Clouds;
using Metallic;
using Metallic.Atmosphere;
using Metallic.Clouds;

[[vk::push_constant]] ConstantBuffer<AtmospherePrecomputeParams> gParams;

// UE VolumetricCloud.usf SHADER_SHADOW_PS, with the default zero depth bias
// and unit shadow strength. Material extinction is already in inverse metres.
float4 traceColumn(GPUAtmosphereParameters p, CloudShadowProjection projection, float2 uv, uint steps, bool isVoxel)
{
    float farKm = projection.farDepthKm();
    float3 origin = projection.nearPlanePosition(uv);
    float2 range;
    if (isVoxel) {
        if (!voxelCloudIntersection(p, origin, projection.forward, range)) {
            return float4(farKm, 0, 0, 0);
        }
        // Preserve the atlas fallback for a cloud intersected by the near plane.
        if (range.x < 0.0f) { return float4(0, 0, 0, 1); }
    } else {
        float2 top = sphereRoots(origin, projection.forward, p.observerPlanetBottom.w + p.cloudLayer.y);
        if (all(top == -1.0f)) { return float4(farKm, 0, 0, 0); }
        // A positive-length cloud interval on the light side of this plane cannot be represented.
        // Returning a clipped integral would transmit sunlight through tall or grazing clouds.
        if (top.x < 0.0f) { return float4(0, 0, 0, 1); }
        float2 bottom = sphereRoots(origin, projection.forward, p.observerPlanetBottom.w + p.cloudLayer.x);
        range = top;
        if (!all(bottom == -1.0f)) {
            if (!all(bottom > 0.0f)) { return 0.0f; }
            float firstTop = max(0.0f, min(top.x, top.y));
            float firstBottom = min(bottom.x, bottom.y);
            range = float2(min(firstBottom, firstTop), max(firstBottom, firstTop));
        }
    }
    range = max(0.0f, range);
    float3 layerOrigin = origin + projection.forward * range.x;
    float lengthKm = range.y - range.x;
    float invSteps = 1.0f / float(steps);
    float stepKm = lengthKm * invSteps;
    float stepMeters = lengthKm * 1000.0f / float(steps);
    float extinctionSum = 0.0f, count = 0.0f, maxOpticalDepth = 0.0f;
    float nearDepth = farKm;

    if (isVoxel) {
        float3 localOrigin = voxelCloudLocalPositionKm(p, layerOrigin);
        for (float s = 0.5f; s < float(steps); s += 1.0f) {
            float distanceKm = lengthKm * (s * invSteps);
            float extinction = voxelCloudExtinctionLocal(p, localOrigin + projection.forward * distanceKm, stepKm);
            if (extinction > 0.0f) {
                nearDepth = min(nearDepth, distanceKm);
                extinctionSum += extinction;
                maxOpticalDepth += extinction * stepMeters;
                count += 1.0f;
            }
        }
    } else {
        float3 cameraOrigin = layerOrigin - p.observerPlanetBottom.xyz;
        for (float s = 0.5f; s < float(steps); s += 1.0f) {
            float distanceKm = lengthKm * (s * invSteps);
            float3 samplePos = layerOrigin + projection.forward * distanceKm;
            float h = cloudNormalizedHeight(p, samplePos);
            // Skip steps outside the active height band (|h - 0.5| > 0.48) before Pattern/Profile/Noise.
            if (!cloudMaterialContainsHeight(h)) { continue; }
            float3 cameraRelativeKm = cameraOrigin + projection.forward * distanceKm;
            float4 conservative = cloudConservativeDensity(p, cameraRelativeKm, h, stepKm);
            if (conservative.x <= 0.0f || conservative.y * (conservative.z + conservative.w) <= 0.0f) { continue; }
            float extinction = cloudMaterialExtinction(p, conservative, length(cameraRelativeKm));
            if (extinction > 0.0f) {
                nearDepth = min(nearDepth, distanceKm);
                extinctionSum += extinction;
                maxOpticalDepth += extinction * stepMeters;
                count += 1.0f;
            }
        }
    }
    float frontKm = nearDepth == farKm ? range.y : range.x + nearDepth;
    return float4(max(0.0f, frontKm), extinctionSum / max(1.0f, count), maxOpticalDepth, 0.0f);
}

[numthreads(8, 8, 1)]
void cloudShadowMain(uint3 id : SV_DispatchThreadID)
{
    uint packed = gParams.aerialVolumePadding2;
    uint rowOffset = packed & 0xFFFFu;
    uint rowCount = packed >> 16u;
    uint outY = rowCount > 0u ? (rowOffset + id.y) : id.y;
    if (id.x >= gParams.dimensions.x || outY >= gParams.dimensions.y || (rowCount > 0u && id.y >= rowCount)) {
        return;
    }

    GPUAtmosphereParameters p = loadParameters(gParams.parameters);
    uint tileSize = gParams.dimensions.y;
    uint slot = id.x / tileSize;
    uint activeMask = uint(p.cloudShadowBudget.z);
    uint steps = slot < 2u ? uint(p.cloudShadowBudget[slot]) : 0u;
    if (!Metallic.Clouds::enabled(p) || slot >= 2u || (activeMask & (1u << slot)) == 0u || steps == 0u) {
        resolveUniform(gParams.output)[uint2(id.x, outY)] = 0.0f;
        return;
    }

    CloudShadowProjection projection = CloudShadowProjection::forLight(p, slot);
    bool isVoxel = voxelCloudEnabled(p);
    uint2 pixel = uint2(id.x - slot * tileSize, outY);
    float2 origin = float2(2u * pixel) + 0.5f;
    float invSize = 1.0f / float(2u * tileSize);
    // Fuse the four source texels of UE's spatial downsample into the publishing dispatch.
    float4 a = traceColumn(p, projection, origin * invSize, steps, isVoxel);
    float4 b = traceColumn(p, projection, (origin + float2(1, 0)) * invSize, steps, isVoxel);
    float4 c = traceColumn(p, projection, (origin + float2(1, 1)) * invSize, steps, isVoxel);
    float4 d = traceColumn(p, projection, (origin + float2(0, 1)) * invSize, steps, isVoxel);
    float mean = a.x + b.x + c.x + d.x;
    float deviation = (abs(a.x - mean) + abs(b.x - mean) + abs(c.x - mean) + abs(d.x - mean)) * 0.25f;
    resolveUniform(gParams.output)[uint2(id.x, outY)] = float4(
        mean - deviation,
        (a.yz + (b.yz + c.yz + d.yz)) * 0.25f,
        max(max(a.w, b.w), max(c.w, d.w)));
}
