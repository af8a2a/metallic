implementing VolumetricCloudView;

static const uint3 kFarShadowDimensions = uint3(kCloudFarShadowWidth, kCloudFarShadowHeight, kCloudFarShadowWidth);
static const float kCloudFarShadowMaxFp16 = 65000.0f;

groupshared float3 sFarShadowColumnPattern[8];
groupshared float sFarShadowSliceTau[kCloudFarShadowHeight][8];

struct CloudFarShadowSample
{
    float blend;
    float3 relativeKm;
    float sunFarTau;
    float moonFarTau;
    float tauUp;
    float tauDown;
};

[shader("compute")]
[numthreads(8, 32, 1)]
void cloudFarShadowCacheMain(uint3 id : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID)
{
    let p = getParameters<VolumetricCloudFarShadowParams>();
    // Each threadgroup covers 8 X columns across all 32 Y layers of one Z slice.
    id.z = id.z * p.phaseCount + p.phase;
    if (id.z >= kCloudFarShadowWidth) { return; }

    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    if (p.phaseCount > 1u) {
        // Use the published texture handles and the first slice's transform and wind.
        a.observerPlanetBottom = p.observerPlanetBottom;
        a.observerWorldTop = p.observerWorldTop;
        a.cloudAdvection = p.cloudAdvection;
        a.cloudDetailSampling = p.cloudDetailSampling;
    }

    uint lx = groupThreadId.x;
    uint y = groupThreadId.y;
    float3 uv = (float3(id) + 0.5f) / float3(kFarShadowDimensions);
    float3 worldKm = p.farShadowGridMinKm.xyz + uv / p.farShadowGridInvExtentKm.xyz;
    float3 positionKm = a.observerPlanetBottom.xyz + (worldKm - a.observerWorldTop.xyz * 0.001f);

    // Share the 2D Pattern lookup across all 32 Y layers of each (x, z) column.
    let wrapSampler = resolveUniform(SamplerHandle(a.cloudShapeResources.w));
    if (y == 0u) {
        uint seed = Metallic::hash(asuint(a.cloudAdvection.w));
        float2 seedOffset = float2(seed & 0xffffu, seed >> 16u) * (1.0f / 65536.0f);
        float2 skyUV = (worldKm.xz - a.cloudShapeTransform.xy) / a.cloudAdvection.y + 0.5f + seedOffset;
        let patternTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(a.cloudShapeResources.x));
        sFarShadowColumnPattern[lx] = patternTexture.SampleLevel(wrapSampler, skyUV - 0.5f, 0.0f).rgb;
    }
    GroupMemoryBarrierWithGroupSync();

    // Evaluate unfaded local vertical slice optical depth first for exact 32-layer column prefix sums.
    float cellHeightKm = 1.0f / (p.farShadowGridInvExtentKm.y * float(kCloudFarShadowHeight));
    float h = cloudNormalizedHeight(a, positionKm);
    float localSliceTau = 0.0f;
    float3 columnPattern = sFarShadowColumnPattern[lx];
    float maxPattern = max(max(columnPattern.r, columnPattern.g), columnPattern.b);
    if (maxPattern > 0.0f && cloudMaterialContainsHeight(h)) {
        // Conservative Profile upper-bound rejects profile-empty slices without sampling 3D noise.
        let profileTexture = resolveUniform(ResourceHandle<Texture2D<float4>>(a.cloudShapeResources.y));
        float3 profiles;
        profiles.r = profileTexture.SampleLevel(wrapSampler, float2(h, columnPattern.r), 0.0f).r;
        profiles.g = profileTexture.SampleLevel(wrapSampler, float2(h, columnPattern.g), 0.0f).g;
        profiles.b = profileTexture.SampleLevel(wrapSampler, float2(h, columnPattern.b), 0.0f).b;
        float profileShape = max(max(profiles.r, profiles.g), profiles.b) - 0.5f;
        float maxPossibleNoise1 = (a.cloudLayer.z - 0.2f) * 0.8f;
        if (profileShape + maxPossibleNoise1 > 0.0f) {
            float3 cameraRelativeKm = positionKm - a.observerPlanetBottom.xyz;
            float4 conservative = cloudConservativeDensity(a, cameraRelativeKm, h, cellHeightKm);
            if (conservative.x > 0.0f) {
                float extinction = cloudMaterialExtinction(a, conservative, kCloudCameraFadeKm);
                localSliceTau = extinction * (cellHeightKm * 1000.0f);
            }
        }
    }

    sFarShadowSliceTau[y][lx] = localSliceTau;
    GroupMemoryBarrierWithGroupSync();

    float selfHalf = 0.5f * localSliceTau;
    float tauUp = selfHalf;
    float tauDown = selfHalf;
    [unroll]
    for (uint k = 0u; k < kCloudFarShadowHeight; ++k) {
        float sliceTau = sFarShadowSliceTau[k][lx];
        tauDown += select(k < y, sliceTau, 0.0f);
        tauUp += select(k > y, sliceTau, 0.0f);
    }

    // Trilinear-safe height-band cull: skip far-shadow raymarching on curvature-padding slices
    // strictly beyond one voxel of the active cloud height band |h - 0.5| <= 0.48 (zero edge seam).
    float maxLayerDeltaH = cellHeightKm / max(a.cloudLayer.y - a.cloudLayer.x, 0.001f);
    bool inTrilinearHeightSupport = abs(h - 0.5f) <= (0.48f + maxLayerDeltaH + 0.01f);
    float2 tau = 0.0f;
    if (inTrilinearHeightSupport) {
        // Each voxel is keyed by the origin of the whole light ray. Its value
        // already excludes the two near taps, including their share of the length.
        [loop]
        for (uint lightIndex = 0u; lightIndex < 2u; ++lightIndex) {
            float4 lightIrradiance = lightIndex == 0u ? a.sunIrradianceEnabled : a.moonIrradianceEnabled;
            if (lightIrradiance.w > 0.0f && any(lightIrradiance.xyz > 0.0f)) {
                float3 lightDir = lightIndex == 0u ? a.sunDirectionRadius.xyz : a.moonDirectionRadius.xyz;
                float farTau = cloudShadowFarOpticalDepth(a, positionKm, lightDir, p.shadowViewRaySampleMaxCount);
                if (lightIndex == 0u) { tau.x = farTau; } else { tau.y = farTau; }
            }
        }
    }

    float4 packed = clamp(float4(tau.x, tau.y, tauUp, tauDown), 0.0f, kCloudFarShadowMaxFp16);
    resolveUniform(p.writeFarShadowCache)[id] = packed;
}

CloudFarShadowSample sampleCloudFarShadowAndVerticalOpticalDepths(
    VolumetricCloudViewParams p, GPUAtmosphereParameters a, float3 positionKm)
{
    CloudFarShadowSample result = {};
    result.relativeKm = positionKm - a.observerPlanetBottom.xyz;
    if (p.farShadowCache.index == 0xffffffffu) {
        return result;
    }

    float3 worldKm = result.relativeKm + a.observerWorldTop.xyz * 0.001f;
    float3 uv = (worldKm - p.farShadowGridMinKm.xyz) * p.farShadowGridInvExtentKm.xyz;
    float3 edge = min(uv, 1.0f - uv) * float3(kFarShadowDimensions) - 0.5f;
    float weight = saturate(min(min(edge.x, edge.y), edge.z));
    result.blend = weight;
    if (weight > 0.0f) {
        float4 cached = resolveUniform(p.farShadowCache).SampleLevel(resolveUniform(p.farShadowSampler), uv, 0.0f);
        result.sunFarTau = cached.x;
        result.moonFarTau = cached.y;
        result.tauUp = cached.z;
        result.tauDown = cached.w;
    }
    return result;
}

float3 cloudViewShadowTransmittance<let allowVoxelCloud : bool>(VolumetricCloudViewParams p,
    GPUAtmosphereParameters a, float3 positionKm, float3 lightDir, uint lightIndex)
{
    uint sampleCount = p.shadowViewRaySampleMaxCount;
    if (allowVoxelCloud && voxelCloudEnabled(a)) {
        return cloudShadowTransmittanceOrders<true>(a, positionKm, lightDir, sampleCount);
    }

    bool canUseFsc = false;
    float weight = 0.0f;
    float fscFarTau = 0.0f;
    if (p.farShadowCache.index != 0xffffffffu) {
        float3 relativeKm = positionKm - a.observerPlanetBottom.xyz;
        float3 worldKm = relativeKm + a.observerWorldTop.xyz * 0.001f;
        float3 uv = (worldKm - p.farShadowGridMinKm.xyz) * p.farShadowGridInvExtentKm.xyz;
        float3 edge = min(uv, 1.0f - uv) * float3(kFarShadowDimensions) - 0.5f;
        weight = saturate(min(min(edge.x, edge.y), edge.z));

        // The baked field is independent of the observer. March the original
        // material if the tail intersects its 500 m camera fade.
        float split = float(kCloudNearShadowTaps) / float(max(sampleCount, 1u));
        float nearestT = clamp(-dot(relativeKm, lightDir), kCloudShadowLengthKm * split * split, kCloudShadowLengthKm);
        float3 nearest = relativeKm + nearestT * lightDir;
        if (weight > 0.0f && dot(nearest, nearest) >= kCloudCameraFadeKm * kCloudCameraFadeKm) {
            float2 cached = resolveUniform(p.farShadowCache).SampleLevel(resolveUniform(p.farShadowSampler), uv, 0.0f).xy;
            fscFarTau = lightIndex == 0u ? cached.x : cached.y;
            canUseFsc = true;
        }
    }

    uint clampedSamples = max(sampleCount, 1u);
    uint nearTaps = min(kCloudNearShadowTaps, clampedSamples);
    bool fullFsc = canUseFsc && (weight >= 0.999f);
    uint endTap = fullFsc ? nearTaps : clampedSamples;
    bool leftNearLayer = false;
    float2 nearAndTotal = cloudShadowOpticalDepthRangeSplit(
        a, positionKm, lightDir, clampedSamples, 0u, endTap, false, leftNearLayer);

    float tau;
    if (fullFsc) {
        tau = nearAndTotal.x + (leftNearLayer ? 0.0f : fscFarTau);
    } else if (canUseFsc) {
        float exactFarTau = max(nearAndTotal.y - nearAndTotal.x, 0.0f);
        tau = nearAndTotal.x + (leftNearLayer ? 0.0f : lerp(exactFarTau, fscFarTau, weight));
    } else {
        tau = nearAndTotal.y;
    }
    return exp(-cloudExtinctionOrders(tau));
}
