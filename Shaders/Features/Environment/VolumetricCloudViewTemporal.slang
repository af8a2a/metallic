implementing VolumetricCloudView;

// UE 5.7.4 VolumetricRenderTarget.usf: mode 0 with min/max tracing,
// checkerboard reconstruction and bilateral upsampling (mode 4).
static const float kCloudMaxDepthKm = 65504.0f;
static const float kCloudTraceEndTransmittance = 0.99f;

struct CloudTargetSample
{
    float4 farRGBT, nearRGBT;
    float4 depthKm; // Reprojection front, traced scene depth, near and far scene depth.
    float2 weightedDepthMeters; // Metallic graph output, far and near, weighted by opacity.
};

float cloudSceneDepthKm(ScreenTraceProjection camera, float deviceDepth, float cosView)
{
    if (deviceDepth == 0.0f) { return kCloudMaxDepthKm; }
    return min(kCloudMaxDepthKm, screenTraceConvertFromDeviceZ(camera, deviceDepth) * 0.001f / cosView);
}

float4 cloudViewRGBT(VolumetricCloudViewParams p, GPUAtmosphereParameters a, CloudViewIntegral cloud,
    float3 originMeters, float3 originKm, float3 direction, DirectionalAtmosphereShadow shadow)
{
    if (cloud.depthWeightsSum == 0.0f) { return float4(0, 0, 0, 1); }
    AtmosphereSegment aerial = cloudAerialPerspective(p, a, originMeters, originKm, direction,
        cloud.representativeDepthMeters(), shadow);
    return float4(aerial.radiance * (1.0f - cloud.transmittance) +
        aerial.transmittance * spectralToWorking(cloud.luminance),
        cloud.transmittance < kStopTracingTransmittance ? 0.0f : cloud.transmittance);
}

void writeCloudTargets(VolumetricCloudViewParams p, uint2 coord, CloudTargetSample s)
{
    resolveUniform(p.writeFar)[coord] = s.farRGBT;
    resolveUniform(p.writeNear)[coord] = s.nearRGBT;
    resolveUniform(p.writeDepth)[coord] = s.depthKm;
    resolveUniform(p.writeRepresentativeDepth)[coord] = s.weightedDepthMeters;
}

uint2 cloudHistorySize(VolumetricCloudViewParams p)
{
    uint2 size = uint2(p.camera.viewport.yz);
    return p.historyDivisor == 1u ? size : (size + 1u) / 2u;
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
    // UE removes the scene TAA jitter from the tracing camera, then jitters it
    // to the scheduled half-resolution pixel. Use the actual rounded extents.
    uint2 scheduledPixel = min(id.xy * 2u + p.tracingPixelOffset, historySize - 1u);
    float2 uv = p.historyDivisor == 1u ? (float2(scheduledPixel) + 0.5f) / float2(fullSize) :
        (float2(id.xy) + 0.5f) / float2(traceSize) + (float2(p.tracingPixelOffset) - 0.5f) / float2(historySize);
    ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, 0.0f);
    float2 offset = screenTraceScreenPosition(uv) * camera.halfExtent;
    float3 rayOffset = camera.right * offset.x + camera.up * offset.y;
    float3 direction = camera.orthographic ? camera.forward : normalize(camera.forward + rayOffset);
    float3 originMeters = camera.orthographic ? camera.eye + rayOffset : camera.eye;
    float cosView = dot(direction, camera.forward);

    // Each ray carries the reversed-Z range of its actual screen footprint.
    float nearZ = 0.0f, farZ = 1.0f;
    uint tileSize = 2u * p.historyDivisor;
    uint2 firstPixel = id.xy * tileSize, lastPixel = fullSize - 1u;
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
    float noise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), id.xy * tileSize + p.historyDivisor, p.noiseFrameIndex % 4u);
    if (p.staticSamplePhase != 0xffffffffu && nearZ == 0.0f) {
        // Interleave the low and high strata over successive checkerboard cycles.
        uint phase = p.staticSamplePhase % kCloudStaticBaseStrata;
        uint stratum = ((phase & 1u) << 1u) | (phase >> 1u);
        float pixelNoise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), id.xy * 2u + p.tracingPixelOffset, 0u);
        noise = (float(stratum) + pixelNoise) / float(kCloudStaticBaseStrata);
        // The warped material fills the gaps between the original four depth samples.
        if (p.staticSamplePhase >= kCloudStaticBaseStrata) {
            noise = frac(noise + 0.5f / float(kCloudStaticBaseStrata));
        }
    }
    CloudViewIntegral nearCloud;
    float noCloudDepthKm;
    // These targets bracket opaque scene depth; both integrate the far suffix in split mode.
    CloudViewIntegral farCloud = traceViewCloud<false, traceFarSegment, false>(p, a, camera, originKm, direction, farKm, noise, shadow,
        nearKm * 1000.0f, nearCloud, noCloudDepthKm);
    CloudTargetSample s;
    s.farRGBT = cloudViewRGBT(p, a, farCloud, originMeters, originKm, direction, shadow);
    s.nearRGBT = cloudViewRGBT(p, a, nearCloud, originMeters, originKm, direction, shadow);
    float farCloudDepth = farCloud.representativeDepthMeters();
    s.depthKm = float4(s.farRGBT.a > kCloudTraceEndTransmittance ? noCloudDepthKm : farCloudDepth * 0.001f, farKm, nearKm, farKm);
    s.weightedDepthMeters = float2(farCloudDepth, nearCloud.representativeDepthMeters()) *
        (1.0f - float2(s.farRGBT.a, s.nearRGBT.a));
    uint2 outputPixel = id.xy * p.traceStorageStride;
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

struct CloudBilinear
{
    int2 lo, hi;
    float2 f;
};

CloudBilinear cloudBilinear(float2 uv, uint2 size)
{
    float2 pos = clamp(uv * float2(size) - 0.5f, 0.0f, float2(size - 1u));
    CloudBilinear b;
    b.lo = int2(pos);
    b.hi = min(b.lo + 1, int2(size) - 1);
    b.f = frac(pos);
    return b;
}

float4 sampleCloudImage(Texture2D<float4> image, CloudBilinear b)
{
    return lerp(lerp(image.Load(int3(b.lo, 0)), image.Load(int3(b.hi.x, b.lo.y, 0)), b.f.x),
        lerp(image.Load(int3(b.lo.x, b.hi.y, 0)), image.Load(int3(b.hi, 0)), b.f.x), b.f.y);
}

float2 sampleCloudImage(Texture2D<float2> image, CloudBilinear b)
{
    return lerp(lerp(image.Load(int3(b.lo, 0)), image.Load(int3(b.hi.x, b.lo.y, 0)), b.f.x),
        lerp(image.Load(int3(b.lo.x, b.hi.y, 0)), image.Load(int3(b.hi, 0)), b.f.x), b.f.y);
}

CloudTargetSample sampleCloudTargets(VolumetricCloudViewParams p, bool previous, CloudBilinear b)
{
    if (!previous) {
        b.lo *= int(p.traceStorageStride);
        b.hi *= int(p.traceStorageStride);
    }
    CloudTargetSample s;
    s.farRGBT = sampleCloudImage(resolveUniform(previous ? p.previousFar : p.currentFar), b);
    s.nearRGBT = sampleCloudImage(resolveUniform(previous ? p.previousNear : p.currentNear), b);
    s.depthKm = sampleCloudImage(resolveUniform(previous ? p.previousDepth : p.currentDepth), b);
    s.weightedDepthMeters = sampleCloudImage(resolveUniform(previous ? p.previousRepresentativeDepth : p.currentRepresentativeDepth), b);
    return s;
}

CloudTargetSample loadCloudTargets(VolumetricCloudViewParams p, bool previous, uint2 coord)
{
    CloudTargetSample s;
    s.farRGBT = resolveUniform(previous ? p.previousFar : p.currentFar).Load(int3(coord, 0));
    s.nearRGBT = resolveUniform(previous ? p.previousNear : p.currentNear).Load(int3(coord, 0));
    s.depthKm = resolveUniform(previous ? p.previousDepth : p.currentDepth).Load(int3(coord, 0));
    s.weightedDepthMeters = resolveUniform(previous ? p.previousRepresentativeDepth : p.currentRepresentativeDepth).Load(int3(coord, 0));
    return s;
}

bool rejectCloudHistory(VolumetricCloudViewParams p, ScreenTraceProjection camera,
    CloudTargetSample fresh, CloudTargetSample history)
{
    float3 cameraMotion = camera.eye - p.previousCamera.eye.xyz;
    float historyOpacity = 1.0f - history.farRGBT.a;
    if (fresh.farRGBT.a > kCloudTraceEndTransmittance) {
        // A nearly clear ray reprojects its trace end. A cloud beyond this reach
        // from the previous eye cannot lie on the current ray segment.
        float maxPreviousDistanceMeters = fresh.depthKm.x * 1000.0f + length(cameraMotion);
        if (history.weightedDepthMeters.x > historyOpacity * maxPreviousDistanceMeters) { return true; }
    }
    const float kTransmittanceTolerance = 0.02f;
    if (abs(fresh.farRGBT.a - history.farRGBT.a) <= kTransmittanceTolerance) { return false; }

    // Either a newly visible cloud or an old one can have the smaller footprint.
    // After translating across that footprint, prefer the current trace neighborhood.
    float nearestDepthMeters = fresh.depthKm.x * 1000.0f;
    if (historyOpacity > 0.0f) {
        nearestDepthMeters = min(nearestDepthMeters, history.weightedDepthMeters.x / historyOpacity);
    }
    float traceTexelSize = 4.0f * float(p.historyDivisor) * camera.halfExtent.y / p.camera.viewport.z;
    float footprintMeters = camera.orthographic ? traceTexelSize : traceTexelSize * nearestDepthMeters;
    return dot(cameraMotion, cameraMotion) > footprintMeters * footprintMeters;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudReconstructMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<VolumetricCloudViewParams>();
    uint2 historySize = cloudHistorySize(p);
    if (any(id.xy >= historySize)) { return; }
    uint2 traceSize = (historySize + 1u) / 2u;
    float2 uv = (float2(id.xy) + 0.5f) / float2(historySize);
    float2 traceUV = p.historyDivisor == 1u ?
        ((float2(id.xy) - float2(p.tracingPixelOffset)) * 0.5f + 0.5f) / float2(traceSize) : uv;
    bool writesStaticCount = p.writeStaticSampleCount.index != 0xffffffffu;
    // All previous textures are bound together when the history is valid.
    if (p.previousFar.index == 0xffffffffu) {
        if (writesStaticCount) { resolveUniform(p.writeStaticSampleCount)[id.xy] = 0u; }
        writeCloudTargets(p, id.xy, sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize)));
        return;
    }

    CloudTargetSample fresh = loadCloudTargets(p, false, (id.xy / 2u) * p.traceStorageStride);
    bool useNew = all((id.xy % 2u) == p.tracingPixelOffset);
    if (p.staticSamplePhase != 0xffffffffu && fresh.depthKm.z == kCloudMaxDepthKm) {
        // The unjittered camera is unchanged, so load the exact history texel.
        CloudTargetSample past = loadCloudTargets(p, true, id.xy);
        if (past.depthKm.z == kCloudMaxDepthKm) {
            uint count = resolveUniform(p.previousStaticSampleCount).Load(int3(id.xy, 0));
            CloudTargetSample s = past;
            if (useNew && count < p.staticSampleCount) {
                s = fresh;
                if (count != 0u) {
                    float weight = rcp(float(count + 1u));
                    s.farRGBT = lerp(past.farRGBT, fresh.farRGBT, weight);
                    s.nearRGBT = lerp(past.nearRGBT, fresh.nearRGBT, weight);
                    s.weightedDepthMeters = lerp(past.weightedDepthMeters, fresh.weightedDepthMeters, weight);
                }
                ++count;
            }
            resolveUniform(p.writeStaticSampleCount)[id.xy] = count;
            writeCloudTargets(p, id.xy, s);
            return;
        }
    }
    if (writesStaticCount) { resolveUniform(p.writeStaticSampleCount)[id.xy] = 0u; }

    // UE ConvertToDeviceZ(front depth) treats ray distance as view-axis depth.
    // Current and previous unjittered projections implement ClipToPrevClip.
    ScreenTraceProjection camera = makeScreenTraceProjection(p.camera, 0.0f);
    float3 world = screenTraceScreenToWorld(camera, screenTraceScreenPosition(uv), fresh.depthKm.x * 1000.0f);
    float4 clip = screenTraceWorldToClip(makeScreenTraceProjection(p.previousCamera, 0.0f), world);
    float2 previousUV = screenTraceScreenUV(clip.xy / clip.w);
    bool validUV = all(previousUV > 0.0f) && all(previousUV < 1.0f) && fresh.depthKm.x >= 0.0f;
    fresh.depthKm = select(fresh.depthKm > 60000.0f, kCloudMaxDepthKm, fresh.depthKm);
    // UE tests depth changes before choosing even the offscreen fallback. Its
    // previous depth sampler clamps outside the viewport.
    CloudBilinear historyFilter = cloudBilinear(clip.w == 0.0f ? uv : previousUV, historySize);
    float4 historyDepth = sampleCloudImage(resolveUniform(p.previousDepth), historyFilter);
    historyDepth = select(historyDepth > 60000.0f, kCloudMaxDepthKm, historyDepth);
    if (any(fresh.depthKm.yzw < 5.0f) || any(historyDepth.yzw < 5.0f)) {
        if ((abs(fresh.depthKm.z - fresh.depthKm.w) > 2.0f &&
             abs(fresh.depthKm.z - fresh.depthKm.y) < abs(fresh.depthKm.w - fresh.depthKm.y)) ||
            historyDepth.y < fresh.depthKm.y - 2.0f || historyDepth.y > fresh.depthKm.y + 2.0f) {
            useNew = true;
        }
    }
    CloudTargetSample s;
    if (useNew) {
        s = fresh;
    } else if (validUV) {
        if (abs(fresh.depthKm.z - historyDepth.z) > 1.0f) {
            s = fresh;
        } else {
            s = sampleCloudTargets(p, true, historyFilter);
            s.depthKm = historyDepth;
            if (rejectCloudHistory(p, camera, fresh, s)) {
                s = sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize));
            }
        }
        if (!(all(isfinite(s.farRGBT)) && all(isfinite(s.nearRGBT)) && all(isfinite(s.depthKm.xy)))) {
            s.farRGBT = s.nearRGBT = float4(0, 0, 0, 1);
            s.depthKm = 1000.0f;
            s.weightedDepthMeters = 0.0f;
        }
    } else {
        s = sampleCloudTargets(p, false, cloudBilinear(traceUV, traceSize));
    }
    writeCloudTargets(p, id.xy, s);
}

void filterSkyCloudSample<let radius : int>(VolumetricCloudViewParams p, int2 center, float2 subpixel, uint2 historySize,
    inout float4 rgbt, inout float weightedDepth)
{
    let radiance = resolveUniform(p.currentFar);
    let depth = resolveUniform(p.currentDepth);
    let distance = resolveUniform(p.currentRepresentativeDepth);
    float invOpacityScale = rcp(0.035f + 0.15f * (1.0f - rgbt.a));
    float4 scatteringOpacitySum = 0.0f;
    float distanceSum = 0.0f, weightSum = 0.0f;
    [unroll] for (int y = -radius; y <= radius; ++y) {
        [unroll] for (int x = -radius; x <= radius; ++x) {
            int2 tap = int2(x, y);
            int2 coord = clamp(center + tap, int2(0), int2(historySize) - 1);
            // Exclude tiles containing opaque depth even when the output pixel sees sky.
            if (depth.Load(int3(coord, 0)).z == kCloudMaxDepthKm) {
                float4 sample = radiance.Load(int3(coord, 0));
                // The filter spans two render pixels on either side at both history resolutions.
                float2 delta = (float2(tap) - subpixel) / float(radius);
                float opacityDelta = (sample.a - rgbt.a) * invOpacityScale;
                float weight = exp2(-1.4f * dot(delta, delta)) / (1.0f + opacityDelta * opacityDelta);
                scatteringOpacitySum += weight * float4(sample.rgb, 1.0f - sample.a);
                distanceSum += weight * distance.Load(int3(coord, 0)).x;
                weightSum += weight;
            }
        }
    }
    // The pure-sky center guarantees a non-zero weight.
    float4 scatteringOpacity = scatteringOpacitySum / weightSum;
    rgbt = float4(scatteringOpacity.rgb, 1.0f - scatteringOpacity.a);
    weightedDepth = distanceSum / weightSum;
}

// Default UE bilateral resolve for opaque geometry and sky. Metallic carries
// one additional interpolant through exactly the same tap choice as the RGBT.
float4 composeCloudSample(VolumetricCloudViewParams p, uint2 pixel, uint2 historySize,
    float sceneKm, out float depthMeters)
{
    depthMeters = 0.0f;
    int2 center = int2(p.historyDivisor == 1u ? pixel : pixel / 2u);
    float2 subpixel = p.historyDivisor == 1u ? p.jitter : float2(int2(pixel % 2u) * 2 - 1) * 0.25f;
    int2 offset = int2(sign(subpixel));
    int2 coords[4] = {center, center + int2(offset.x, 0), center + offset, center + int2(0, offset.y)};
    float depthDifference = 0.0f;
    bool sampleNear = false;
    int2 bestCoord = center;
    float minDepth = kCloudMaxDepthKm, maxDepth = 0.0f;
    bool allBehind = true, allInFrontOfNear = true, allDistant = true;
    [unroll] for (uint i = 0; i < 4; ++i) {
        int2 coord = clamp(coords[i], int2(0), int2(historySize) - 1);
        float4 d = resolveUniform(p.currentDepth).Load(int3(coord, 0));
        // The reference visits the far then the near sample; keep the first on ties.
        float diff = abs(sceneKm - d.w);
        if (i == 0u || diff < depthDifference) {
            bestCoord = coord; sampleNear = false; depthDifference = diff;
        }
        diff = abs(sceneKm - d.z);
        if (diff < depthDifference) {
            bestCoord = coord; sampleNear = true; depthDifference = diff;
        }
        minDepth = min(minDepth, min(d.z, d.w));
        maxDepth = max(maxDepth, max(d.z, d.w));
        allBehind = allBehind && d.x > sceneKm + 0.001f;
        allInFrontOfNear = allInFrontOfNear && d.x <= d.z;
        allDistant = allDistant && all(d.yzw >= 5.0f);
    }
    if (allBehind) { return float4(0, 0, 0, 1); }
    float4 rgbt;
    float weightedDepth;
    if ((allInFrontOfNear && maxDepth - minDepth < 1.0f) || (allInFrontOfNear && allDistant)) {
        float2 sampleUV = (float2(center) + 0.5f + subpixel) / float2(historySize);
        CloudBilinear b = cloudBilinear(sampleUV, historySize);
        rgbt = sampleCloudImage(resolveUniform(p.currentFar), b);
        weightedDepth = sampleCloudImage(resolveUniform(p.currentRepresentativeDepth), b).x;
        if (p.skySpatialFilter != 0u && sceneKm == kCloudMaxDepthKm && minDepth == kCloudMaxDepthKm) {
            if (p.historyDivisor == 1u) {
                filterSkyCloudSample<2>(p, center, subpixel, historySize, rgbt, weightedDepth);
            } else {
                filterSkyCloudSample<1>(p, center, subpixel, historySize, rgbt, weightedDepth);
            }
        }
    } else {
        rgbt = resolveUniform(sampleNear ? p.currentNear : p.currentFar).Load(int3(bestCoord, 0));
        float2 weights = resolveUniform(p.currentRepresentativeDepth).Load(int3(bestCoord, 0));
        weightedDepth = sampleNear ? weights.y : weights.x;
    }
    float opacity = 1.0f - rgbt.a;
    if (opacity > 0.0f) { depthMeters = min(weightedDepth / opacity, sceneKm * 1000.0f); }
    return rgbt;
}

void cloudCompose<let composeNearSegment : bool>(uint3 id)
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
        float2 screen = screenTraceScreenPosition((float2(pixel) + 0.5f + p.jitter) / float2(fullSize));
        float cosView = camera.orthographic ? 1.0f : rsqrt(1.0f + dot(screen * camera.halfExtent, screen * camera.halfExtent));
        float sceneKm = cloudSceneDepthKm(camera, z, cosView);
        if (!composeNearSegment || sceneKm > kCloudSplitDistanceMeters * 0.001f) {
            rgbt = composeCloudSample(p, pixel, cloudHistorySize(p), sceneKm, depthMeters);
        }
        if (composeNearSegment) {
            GPUAtmosphereParameters a = resolveUniform(p.atmosphereParameters)[0];
            float2 offset = screen * camera.halfExtent;
            float3 direction = (camera.forward + camera.right * offset.x + camera.up * offset.y) * cosView;
            float3 originKm = worldToAtmosphereKm(a, camera.eye);
            let shadow = DirectionalAtmosphereShadow::forRay(p.worldShadowFaces.index, p.shadowMask, camera.eye);
            float noise = lumenProbeBlueNoiseScalar(resolveUniform(p.blueNoise), pixel, 0u);
            CloudViewIntegral closest;
            float noCloudDepthKm;
            CloudViewIntegral foreground = traceViewCloud<true, false, false>(p, a, camera, originKm, direction, sceneKm, noise,
                shadow, -1.0f, closest, noCloudDepthKm);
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
    }
    float4 scene = resolveUniform(p.sceneColor).Load(int3(pixel, 0));
    resolveUniform(p.scattering)[pixel] = float4(rgbt.rgb, 1.0f - rgbt.a);
    resolveUniform(p.transmittance)[pixel] = rgbt.a;
    resolveUniform(p.cloudDepth)[pixel] = depthMeters;
    resolveUniform(p.color)[pixel] = float4(rgbt.rgb + rgbt.a * scene.rgb, scene.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudComposeMain(uint3 id : SV_DispatchThreadID)
{
    cloudCompose<false>(id);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cloudComposeSplitMain(uint3 id : SV_DispatchThreadID)
{
    cloudCompose<true>(id);
}
