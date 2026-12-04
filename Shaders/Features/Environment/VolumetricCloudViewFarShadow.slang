implementing VolumetricCloudView;

static const uint3 kFarShadowDimensions = uint3(kCloudFarShadowWidth, kCloudFarShadowHeight, kCloudFarShadowWidth);

[shader("compute")]
[numthreads(8, 4, 8)]
void cloudFarShadowCacheMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudFarShadowParams>();
    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    if (p.phaseCount > 1u) {
        // Use the published texture handles and the first slice's transform and wind.
        a.observerPlanetBottom = p.observerPlanetBottom;
        a.observerWorldTop = p.observerWorldTop;
        a.cloudAdvection = p.cloudAdvection;
        a.cloudDetailSampling = p.cloudDetailSampling;
    }
    // Distribute each phase across the grid while keeping adjacent texels in one group.
    id.z = ((id.z / 8u) * p.phaseCount + p.phase) * 8u + id.z % 8u;
    float3 uv = (float3(id) + 0.5f) / float3(kFarShadowDimensions);
    float3 worldKm = p.farShadowGridMinKm.xyz + uv / p.farShadowGridInvExtentKm.xyz;
    float3 positionKm = a.observerPlanetBottom.xyz + (worldKm - a.observerWorldTop.xyz * 0.001f);

    // Each voxel is keyed by the origin of the whole light ray. Its value
    // already excludes the two near taps, including their share of the length.
    float2 tau = 0.0f;
    if (a.sunIrradianceEnabled.w > 0.0f && any(a.sunIrradianceEnabled.xyz > 0.0f)) {
        tau.x = cloudShadowFarOpticalDepth(a, positionKm, a.sunDirectionRadius.xyz, p.shadowViewRaySampleMaxCount);
    }
    if (a.moonIrradianceEnabled.w > 0.0f && any(a.moonIrradianceEnabled.xyz > 0.0f)) {
        tau.y = cloudShadowFarOpticalDepth(a, positionKm, a.moonDirectionRadius.xyz, p.shadowViewRaySampleMaxCount);
    }
    resolveUniform(p.writeFarShadowCache)[id] = tau;
}

float3 cloudViewShadowTransmittance(VolumetricCloudViewParams p, GPUAtmosphereParameters a, float3 positionKm,
    float3 lightDir, uint lightIndex)
{
    uint sampleCount = p.shadowViewRaySampleMaxCount;
    if (p.farShadowCache.index == 0xffffffffu) {
        return cloudShadowTransmittanceOrders(a, positionKm, lightDir, sampleCount);
    }

    float3 relativeKm = positionKm - a.observerPlanetBottom.xyz;
    float3 worldKm = relativeKm + a.observerWorldTop.xyz * 0.001f;
    float3 uv = (worldKm - p.farShadowGridMinKm.xyz) * p.farShadowGridInvExtentKm.xyz;
    float3 edge = min(uv, 1.0f - uv) * float3(kFarShadowDimensions) - 0.5f;
    float weight = saturate(min(min(edge.x, edge.y), edge.z));

    // The baked field is independent of the observer. March the original
    // material if the tail intersects its 500 m camera fade.
    float split = float(kCloudNearShadowTaps) / float(sampleCount);
    float nearestT = clamp(-dot(relativeKm, lightDir), kCloudShadowLengthKm * split * split, kCloudShadowLengthKm);
    float3 nearest = relativeKm + nearestT * lightDir;
    if (weight == 0.0f || dot(nearest, nearest) < kCloudCameraFadeKm * kCloudCameraFadeKm) {
        return cloudShadowTransmittanceOrders(a, positionKm, lightDir, sampleCount);
    }

    float2 cached = resolveUniform(p.farShadowCache).SampleLevel(resolveUniform(p.farShadowSampler), uv, 0.0f);
    float tau = cached[lightIndex];
    if (weight < 1.0f) {
        float exact = cloudShadowFarOpticalDepth(a, positionKm, lightDir, sampleCount);
        tau = lerp(exact, tau, weight);
    }
    return cloudShadowNearTransmittanceOrders(a, positionKm, lightDir, sampleCount, tau);
}
