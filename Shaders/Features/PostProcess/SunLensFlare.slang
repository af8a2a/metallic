module SunLensFlare;

import ShaderCore;
import ParameterRoot;
import Atmosphere;
import LumenScreenTrace;
using Metallic;
using Metallic.Atmosphere;
using Metallic.Lumen;

#include "../../../Source/Runtime/Render/Core/SunLensFlareParameters.h"

static const float kGuardBandScale = 2.0f;

// UE 5.7.4 PostProcessCommon.ush.
float discMask(float2 screenPos)
{
    float x = saturate(1.0f - dot(screenPos, screenPos));
    return x * x;
}

// Project a box enclosing the sphere tangent to the solar cone. Only bounds
// use the box. Individual raster rays still test the exact angular disk.
int4 solarTileBounds(SunLensFlareParams p, ScreenTraceProjection camera, float4 sun)
{
    float3 direction = normalize(sun.xyz);
    float radius = sin(sun.w);
    float z = dot(direction, camera.forward);
    if (z + radius <= 0.0f) { return int4(0, 0, -1, -1); }
    if (z - radius <= 0.0f) { return int4(0, 0, int2(p.flareExtent) - 1); }

    float2 center = float2(dot(direction, camera.right), dot(direction, -camera.up));
    float2 lower = min((center - radius) / (z - radius), (center - radius) / (z + radius));
    float2 upper = max((center + radius) / (z - radius), (center + radius) / (z + radius));
    float2 jitterUV = p.jitter / p.camera.viewport.yz;
    float2 minUV = lower / camera.halfExtent * 0.5f + 0.5f - jitterUV;
    float2 maxUV = upper / camera.halfExtent * 0.5f + 0.5f - jitterUV;
    if (any(minUV >= 1.0f) || any(maxUV <= 0.0f)) { return int4(0, 0, -1, -1); }
    return int4(int2(saturate(minUV) * p.flareExtent),
        min(int2(p.flareExtent) - 1, int2(saturate(maxUV) * p.flareExtent) + 1));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sunLensFlareSourceMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<SunLensFlareParams>();
    if (any(id.xy >= p.flareExtent)) { return; }

    let output = resolveUniform(p.sunOutput);
    if (p.elementCount == 0u) {
        output[id.xy] = 0.0f;
        return;
    }
    let camera = makeScreenTraceProjection(p.camera, p.jitter);
    GPUAtmosphereParameters atmosphere = resolveUniform(p.atmosphereParameters)[0];
    int4 bounds = solarTileBounds(p, camera, atmosphere.sunDirectionRadius);
    if (any(int2(id.xy) < bounds.xy) || any(int2(id.xy) > bounds.zw)) {
        output[id.xy] = 0.0f;
        return;
    }

    bool hasViewClouds = p.cloudTransmittance.index != 0xffffffffu;
    if (hasViewClouds) { atmosphere.cloudOptics.w = 0.0f; }
    let depth = resolveUniform(p.depth);
    let transmittanceLut = resolveUniform(p.transmittanceLut);
    float3 originKm = worldToAtmosphereKm(atmosphere, camera.eye);
    uint2 rasterExtent = uint2(p.camera.viewport.yz);
    uint2 begin = id.xy * rasterExtent / p.flareExtent;
    uint2 end = (id.xy + 1u) * rasterExtent / p.flareExtent;
    float3 radiance = 0.0f;
    for (uint y = begin.y; y < end.y; ++y) {
        for (uint x = begin.x; x < end.x; ++x) {
            int3 pixel = int3(x, y, 0);
            if (depth.Load(pixel) > 0.0f) { continue; }
            float2 uv = (float2(x, y) + 0.5f + p.jitter) / p.camera.viewport.yz;
            float2 offset = screenTraceScreenPosition(uv) * camera.halfExtent;
            float3 direction = normalize(camera.forward + camera.right * offset.x + camera.up * offset.y);
            float3 disk = sourceDiskRadiance(atmosphere, transmittanceLut, 0u, originKm, direction);
            if (hasViewClouds) { disk *= resolveUniform(p.cloudTransmittance).Load(pixel); }
            radiance += disk;
        }
    }
    float exposure = resolveUniform(p.exposure)[0].x;
    output[id.xy] = float4(radiance * (exposure * p.environmentIntensity / float((end.x - begin.x) * (end.y - begin.y))), 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sunLensFlareBlurMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<SunLensFlareParams>();
    if (any(id.xy >= p.flareExtent)) { return; }

    let output = resolveUniform(p.blurOutput);
    if (p.elementCount == 0u) {
        output[id.xy] = 0.0f;
        return;
    }
    let camera = makeScreenTraceProjection(p.camera, p.jitter);
    let sun = resolveUniform(p.atmosphereParameters)[0].sunDirectionRadius;
    int4 bounds = solarTileBounds(p, camera, sun);
    if (any(bounds.xy > bounds.zw)) {
        output[id.xy] = 0.0f;
        return;
    }
    float2 size = float2(p.flareExtent);
    float2 pixel = float2(id.xy) + 0.5f;
    float2 center = size * 0.5f;
    // Invert the raster footprint of the UE additive quads to gather the same
    // contributions. The center of tile i is i / GuardBandScale about the viewport center.
    float2 sourceCenter = (pixel - center) * kGuardBandScale + center;
    float tileRadius = p.kernelSize * 0.5f * kGuardBandScale;
    int2 first = max(bounds.xy, int2(ceil(sourceCenter - tileRadius)));
    int2 last = min(min(bounds.zw + 1, int2(p.flareExtent) - 1), int2(floor(sourceCenter + tileRadius)));
    float areaInverse = 1.0f / max(1.0f, p.kernelSize * p.kernelSize);
    let input = resolveUniform(p.sunInput);
    let sampler = resolveUniform(p.linearClamp);
    float3 sum = 0.0f;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            float2 tile = float2(x, y);
            float2 tileScreenPos = screenTraceScreenPosition(tile / size) / kGuardBandScale;
            float2 outputCenter = (tile - center) / kGuardBandScale + center;
            float2 local = (pixel - outputCenter) / p.kernelSize + 0.5f;
            if (any(local >= 1.0f) || any(local < 0.0f)) { continue; }
            // UE samples at the integer tile coordinate using a bilinear clamp sampler.
            float3 color = input.SampleLevel(sampler, tile / size, 0.0f).rgb * discMask(tileScreenPos);
            if (dot(color, 1.0f) < p.threshold) { continue; }
            float3 kernel;
            if (p.bokeh.index != 0xffffffffu) {
                kernel = resolveUniform(p.bokeh).SampleLevel(sampler, local, 0.0f).rgb;
            } else {
                // Built-in aperture for graphs without an authored bokeh texture.
                kernel = 1.0f - smoothstep(0.05f, 1.0f, dot(2.0f * local - 1.0f, 2.0f * local - 1.0f));
            }
            sum += (color * areaInverse) * kernel;
        }
    }
    output[id.xy] = float4(sum, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sunLensFlareCompositeMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<SunLensFlareParams>();
    let source = resolveUniform(p.source);
    uint2 extent;
    source.GetDimensions(extent.x, extent.y);
    if (any(id.xy >= extent)) { return; }

    float4 scene = source.Load(int3(id.xy, 0));
    if (p.elementCount != 0u) {
        float2 uv = (float2(id.xy) + 0.5f) / float2(extent);
        float2 screenPos = screenTraceScreenPosition(uv);
        float screenborderMask = discMask(screenPos);
        screenborderMask *= discMask(screenPos * 0.8f);
        float alphaScale = float(p.elementCount - 1u);
        float alphaBias = -alphaScale * 0.5f;
        float guardBandAreaInverse = 1.0f / (kGuardBandScale * kGuardBandScale);
        float3 hdrColor = p.tintIntensity.rgb * p.tintIntensity.a * guardBandAreaInverse;
        let blur = resolveUniform(p.blurInput);
        let sampler = resolveUniform(p.linearClamp);
        for (uint i = 0; i < p.elementCount; ++i) {
            float4 tint = p.elements[i];
            float finalOutputScale = (tint.a * alphaScale + alphaBias) * kGuardBandScale;
            if (finalOutputScale == 0.0f) { continue; }
            float2 flareUV = (uv - 0.5f) / finalOutputScale + 0.5f;
            if (any(flareUV < 0.0f) || any(flareUV >= 1.0f)) { continue; }
            scene.rgb += blur.SampleLevel(sampler, flareUV, 0.0f).rgb * (hdrColor * tint.rgb) * screenborderMask;
        }
        scene.rgb = min(scene.rgb, 65504.0f);
    }
    resolveUniform(p.color)[id.xy] = scene;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sunLensFlareEmptyCompositeMain(uint3 id : SV_DispatchThreadID)
{
    let p = getParameters<SunLensFlareParams>();
    let source = resolveUniform(p.source);
    uint2 extent;
    source.GetDimensions(extent.x, extent.y);
    if (any(id.xy >= extent)) { return; }

    float4 scene = source.Load(int3(id.xy, 0));
    scene.rgb = min(scene.rgb, 65504.0f);
    resolveUniform(p.color)[id.xy] = scene;
}
