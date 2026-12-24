implementing VolumetricCloudView;

// UE 5.7.4 VolumetricRenderTarget.usf: mode 0 min/max tracing and split near/far
// foreground composition. Clear, checkerboard reconstruction, and full-frame
// bilateral composition live in VolumetricCloudComposite without raymarching imports.

float4 cloudViewRGBT(VolumetricCloudViewParams p, GPUAtmosphereParameters a, CloudViewIntegral cloud,
    float3 originMeters, float3 originKm, float3 direction, DirectionalAtmosphereShadow shadow)
{
    if (cloud.depthWeightsSum == 0.0f) { return float4(0, 0, 0, 1); }
    AtmosphereSegment aerial = cloudAerialPerspective(p, a, originMeters, originKm, direction,
        cloud.representativeDepthMeters(), shadow);
    float stopTransmittance = cloudStopTracingTransmittance(p);
    return float4(aerial.radiance * (1.0f - cloud.transmittance) +
        aerial.transmittance * spectralToWorking(cloud.luminance),
        cloud.transmittance < stopTransmittance ? 0.0f : cloud.transmittance);
}

void gatherCloudDepth2x2(Texture2D<float> depth, uint2 start, uint2 last, inout float nearZ, inout float farZ)
{
    [unroll] for (uint y = 0; y < 2; ++y) {
        [unroll] for (uint x = 0; x < 2; ++x) {
            float z = depth.Load(int3(min(start + uint2(x, y), last), 0));
            nearZ = max(nearZ, z);
            farZ = min(farZ, z);
        }
    }
}

void cloudTraceTemporal<let traceFarSegment : bool>(uint3 id)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 fullSize = uint2(p.camera.viewport.yz);
    uint2 historySize = cloudHistorySize(p);
    uint2 traceSize = (historySize + 1u) / 2u;
    if (any(id.xy >= traceSize)) { return; }
    ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, 0.0f);
    // Horizon-first dispatch ordering (bit-exact): when looking upward/level, invert
    // dispatch Y so expensive horizon warps launch first on SMs and overlap behind bulk sky.
    uint2 traceCoord = uint2(id.x, (camera.forward.y >= -0.25f) ? (traceSize.y - 1u - id.y) : id.y);
    // UE removes the scene TAA jitter from the tracing camera, then jitters it
    // to the scheduled half-resolution pixel. Use the actual rounded extents.
    uint2 scheduledPixel = min(traceCoord * 2u + p.tracingPixelOffset, historySize - 1u);
    float2 uv = p.historyDivisor == 1u ? (float2(scheduledPixel) + 0.5f) / float2(fullSize) :
        (float2(traceCoord) + 0.5f) / float2(traceSize) + (float2(p.tracingPixelOffset) - 0.5f) / float2(historySize);
    float2 offset = screenTraceScreenPosition(uv) * camera.halfExtent;
    float3 rayOffset = camera.right * offset.x + camera.up * offset.y;
    float3 direction = camera.orthographic ? camera.forward : normalize(camera.forward + rayOffset);
    float3 originMeters = camera.orthographic ? camera.eye + rayOffset : camera.eye;
    float cosView = dot(direction, camera.forward);

    // Each ray carries the reversed-Z range of its actual screen footprint.
    float nearZ = 0.0f, farZ = 1.0f;
    uint tileSize = 2u * p.historyDivisor;
    uint2 firstPixel = traceCoord * tileSize, lastPixel = fullSize - 1u;
    let depth = resolveUniform(p.depth);
    gatherCloudDepth2x2(depth, firstPixel, lastPixel, nearZ, farZ);
    if (tileSize == 4u) {
        gatherCloudDepth2x2(depth, firstPixel + uint2(2, 0), lastPixel, nearZ, farZ);
        gatherCloudDepth2x2(depth, firstPixel + uint2(0, 2), lastPixel, nearZ, farZ);
        gatherCloudDepth2x2(depth, firstPixel + 2u, lastPixel, nearZ, farZ);
    }
    float nearKm = cloudSceneDepthKm(camera, nearZ, cosView);
    float farKm = cloudSceneDepthKm(camera, farZ, cosView);
    GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
    float3 originKm = worldToAtmosphereKm(a, originMeters);
    let shadow = DirectionalAtmosphereShadow::forRay(p.worldShadowFaces.index, p.shadowMask, originMeters);
    // A checkerboard refresh replaces the previous sample. Repeat the ray
    // jitter every four frames so a subpixel keeps the same offset on refresh.
    float noise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), traceCoord * tileSize + p.historyDivisor, p.noiseFrameIndex % 4u);
    if (p.staticSamplePhase != 0xffffffffu && nearZ == 0.0f) {
        // Interleave the low and high strata over successive checkerboard cycles.
        uint phase = p.staticSamplePhase % kCloudStaticBaseStrata;
        uint stratum = ((phase & 1u) << 1u) | (phase >> 1u);
        float pixelNoise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), traceCoord * 2u + p.tracingPixelOffset, 0u);
        noise = (float(stratum) + pixelNoise) / float(kCloudStaticBaseStrata);
        // The warped material fills the gaps between the original four depth samples.
        if (p.staticSamplePhase >= kCloudStaticBaseStrata) {
            noise = frac(noise + 0.5f / float(kCloudStaticBaseStrata));
        }
    }
    CloudViewIntegral nearCloud;
    float noCloudDepthKm;
    // These targets bracket opaque scene depth; both integrate the far suffix in split mode.
    // Temporal and split tracing are spherical-shell only (voxel clouds use full-res tracing).
    CloudViewIntegral farCloud = traceViewCloud<false, traceFarSegment, false, false>(
        p, a, camera, originKm, direction, farKm, noise, shadow, nearKm * 1000.0f, uv, nearCloud, noCloudDepthKm);

    // Deduplicate cloudViewRGBT when near and far scene depths match (~99% of sky pixels).
    CloudTargetSample s;
    bool sameNearFar = (nearZ == farZ) && (nearCloud.transmittance == farCloud.transmittance);
    s.farRGBT = cloudViewRGBT(p, a, farCloud, originMeters, originKm, direction, shadow);
    s.nearRGBT = sameNearFar ? s.farRGBT : cloudViewRGBT(p, a, nearCloud, originMeters, originKm, direction, shadow);
    float farCloudDepth = farCloud.representativeDepthMeters();
    float nearCloudDepth = sameNearFar ? farCloudDepth : nearCloud.representativeDepthMeters();
    s.depthKm = float4(s.farRGBT.a > kCloudTraceEndTransmittance ? noCloudDepthKm : farCloudDepth * 0.001f, farKm, nearKm, farKm);
    s.weightedDepthMeters = float2(farCloudDepth, nearCloudDepth) * (1.0f - float2(s.farRGBT.a, s.nearRGBT.a));
    uint2 outputPixel = traceCoord * p.traceStorageStride;
    writeCloudTargets(p, outputPixel, s);
    if (p.traceStorageStride == 2u) {
        // Fill the public half-resolution trace with the coarse ray that covers each texel.
        if (outputPixel.x + 1u < historySize.x) { writeCloudTargets(p, outputPixel + uint2(1, 0), s); }
        if (outputPixel.y + 1u < historySize.y) { writeCloudTargets(p, outputPixel + uint2(0, 1), s); }
        if (all(outputPixel + 1u < historySize)) { writeCloudTargets(p, outputPixel + 1u, s); }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudTraceTemporalMain(uint3 id : SV_DispatchThreadID)
{
    cloudTraceTemporal<false>(id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudTraceSplitMain(uint3 id : SV_DispatchThreadID)
{
    cloudTraceTemporal<true>(id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudComposeSplitMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 fullSize = uint2(p.camera.viewport.yz);
    if (any(id.xy >= fullSize)) { return; }
    uint2 pixel = id.xy;
    float4 rgbt = float4(0, 0, 0, 1);
    float depthMeters = 0.0f;
    float z = resolveUniform(p.depth).Load(int3(pixel, 0));
    if (z > 0.0f || p.skyVisible != 0u) {
        ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, p.jitter);
        float2 screenUV = (float2(pixel) + 0.5f + p.jitter) / float2(fullSize);
        float2 screen = screenTraceScreenPosition(screenUV);
        float cosView = camera.orthographic ? 1.0f : rsqrt(1.0f + dot(screen * camera.halfExtent, screen * camera.halfExtent));
        float sceneKm = cloudSceneDepthKm(camera, z, cosView);
        if (sceneKm > kCloudSplitDistanceMeters * 0.001f) {
            rgbt = composeCloudSample(p, pixel, cloudHistorySize(p), sceneKm, depthMeters);
        }
        GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
        float2 offset = screen * camera.halfExtent;
        float3 direction = (camera.forward + camera.right * offset.x + camera.up * offset.y) * cosView;
        float3 originKm = worldToAtmosphereKm(a, camera.eye);
        let shadow = DirectionalAtmosphereShadow::forRay(p.worldShadowFaces.index, p.shadowMask, camera.eye);
        float noise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), pixel, 0u);
        CloudViewIntegral closest;
        float noCloudDepthKm;
        CloudViewIntegral foreground = traceViewCloud<true, false, false, false>(
            p, a, camera, originKm, direction, sceneKm, noise, shadow, -1.0f, screenUV, closest, noCloudDepthKm);
        if (foreground.depthWeightsSum > 0.0f) {
            float4 frontRGBT = cloudViewRGBT(p, a, foreground, camera.eye, originKm, direction, shadow);
            float transmittance = frontRGBT.a * rgbt.a;
            float opacity = 1.0f - transmittance;
            float weightedDepth = foreground.representativeDepthMeters() * (1.0f - frontRGBT.a) +
                depthMeters * frontRGBT.a * (1.0f - rgbt.a);
            depthMeters = opacity > 0.0f ? min(weightedDepth / opacity, sceneKm * 1000.0f) : 0.0f;
            rgbt = float4(frontRGBT.rgb + frontRGBT.a * rgbt.rgb, transmittance);
        }
    }
    float4 scene = resolveUniform(p.sceneColor).Load(int3(pixel, 0));
    float3 cloudRadiance = p.preExposedHdr != 0u ? (rgbt.rgb * p.hdrPreExposure) : rgbt.rgb;
    float3 composed = cloudRadiance + rgbt.a * scene.rgb;
    if (p.preExposedHdr != 0u) {
        cloudRadiance = min(max(cloudRadiance, 0.0f), 65000.0f);
        composed = min(max(composed, 0.0f), 65000.0f);
    }
    resolveUniform(p.scattering)[pixel] = float4(cloudRadiance, 1.0f - rgbt.a);
    resolveUniform(p.transmittance)[pixel] = rgbt.a;
    resolveUniform(p.cloudDepth)[pixel] = depthMeters;
    resolveUniform(p.color)[pixel] = float4(composed, scene.a);
}
