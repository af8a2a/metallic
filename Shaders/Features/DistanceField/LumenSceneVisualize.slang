module LumenSceneVisualize;

import ShaderCore;
import ParameterRoot;
import GlobalDistanceField;
import LumenGlobalRay;

using Metallic;
using Metallic.DistanceField;
using Metallic.Lumen;

typealias LumenVisualizeTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;
typealias LumenVisualizeDiagnosticTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 10>;

static const uint kInvalidResourceIndex = 0xffffffffu;
static const int kOverviewTilesPerRow = 3;
static const int kOverviewTileMargin = 4;

struct LumenSceneVisualizeParams
{
    LumenGlobalTraceBindings scene;
    ResourceHandle<Texture2D<float4>> cardIndirect;
    ResourceHandle<Texture2D<float4>> cardAlbedo;
    ResourceHandle<Texture2D<float4>> cardDirectIrradiance;
    ResourceHandle<Texture2D<float4>> cardEmissive;
    ResourceHandle<LumenVisualizeTexture> sceneRadiance;
    ResourceHandle<LumenVisualizeTexture> geometryNormals;
    ResourceHandle<LumenVisualizeTexture> surfaceCache;
    ResourceHandle<LumenVisualizeDiagnosticTexture> radiosityNumFrames;
    ResourceHandle<LumenVisualizeDiagnosticTexture> cardAlbedoView;
    ResourceHandle<LumenVisualizeTexture> cardDirectView;
    ResourceHandle<LumenVisualizeTexture> cardEmissiveView;
    uint clipmapCount;
    uint padding;
    ViewCameraConstants camera;
};

struct LumenSceneOverviewParams
{
    ResourceHandle<Texture2D<float4>> sceneRadiance;
    ResourceHandle<Texture2D<float4>> geometryNormals;
    ResourceHandle<Texture2D<float4>> surfaceCache;
    ResourceHandle<LumenVisualizeDiagnosticTexture> overview;
    SamplerHandle sampler;
    uint width;
    uint height;
    uint padding;
};

LumenGlobalTraceRay makeVisualizeCameraRay(uint2 pixel, uint2 extent, ViewCameraConstants camera)
{
    float2 viewportUV = (float2(pixel) + 0.5f) / float2(extent);
    // UE 5.7.4 LumenVisualize.usf, VisualizeQuadsCS. RenderView supplies an unjittered camera.
    float2 screenPosition = float2(2.0f, -2.0f) * viewportUV + float2(-1.0f, 1.0f);
    float3 forward = normalize(camera.center.xyz - camera.eye.xyz);
    float3 right = normalize(cross(forward, camera.upProjection.xyz));
    float3 up = cross(right, forward);
    float3 lateral = right * (screenPosition.x * camera.viewport.x) + up * screenPosition.y;

    LumenGlobalTraceRay ray;
    if (camera.upProjection.w > 0.5f) {
        float3 origin = camera.eye.xyz + forward * camera.clipOrtho.x + lateral * (0.5f * camera.clipOrtho.z);
        ray.originAndMinDistance = float4(origin, 0.0f);
        ray.directionAndMaxDistance = float4(forward, camera.clipOrtho.y - camera.clipOrtho.x);
    } else {
        float3 direction = normalize(forward + lateral * tan(0.5f * camera.viewport.w));
        ray.originAndMinDistance = float4(camera.eye.xyz, camera.clipOrtho.x);
        ray.directionAndMaxDistance = float4(direction, camera.clipOrtho.y);
    }
    return ray;
}

float3 sampleCardAtlas(Texture2D<float4> atlas, SamplerState sampler, float2 atlasUV, float4 texelWeights)
{
    float4 sampleX4 = atlas.GatherRed(sampler, atlasUV);
    float4 sampleY4 = atlas.GatherGreen(sampler, atlasUV);
    float4 sampleZ4 = atlas.GatherBlue(sampler, atlasUV);
    return float3(dot(sampleX4, texelWeights), dot(sampleY4, texelWeights), dot(sampleZ4, texelWeights));
}

float3 linearToSrgbBranchless(float3 linearColor)
{
    float3 c = max(linearColor, 0.0f);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, 1.0f / 2.4f) - 0.055f;
    return float3(
        c.x <= 0.0031308f ? lo.x : hi.x,
        c.y <= 0.0031308f ? lo.y : hi.y,
        c.z <= 0.0031308f ? lo.z : hi.z);
}

float3 visualizeTonemap(float3 linearColor)
{
    float3 c = max(linearColor, 0.0f);
    float3 mapped = (c * (2.51f * c + 0.03f)) / (c * (2.43f * c + 0.59f) + 0.14f);
    return linearToSrgbBranchless(saturate(mapped));
}

// UE6 StochasticLightingVisualize.ush:47-66, IsInsideVisualizeRect.
bool isInsideVisualizeRect(int2 pixelCoord, int2 outputViewSize, int2 outputViewOffset, out float borderSdf)
{
    borderSdf = 1.0f;
    if (any(pixelCoord < 0) || any(pixelCoord >= outputViewSize)) {
        return false;
    }
    if (any(outputViewOffset > 0)) {
        float border = min(12.0f, 0.25f * float(min(outputViewSize.x, outputViewSize.y)));
        float2 rectMin = border.xx;
        float2 rectMax = float2(outputViewSize) - border - 1.0f;
        float2 distance2 = max(max(rectMin - float2(pixelCoord), float2(pixelCoord) - rectMax), 0.0f);
        borderSdf = length(distance2) - border;
        return borderSdf < 0.5f;
    }
    borderSdf = -10.0f;
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenSceneVisualizeMain(uint3 thread : SV_DispatchThreadID)
{
    LumenSceneVisualizeParams params = getParameters<LumenSceneVisualizeParams>();
    LumenVisualizeTexture sceneRadiance = resolveUniform(params.sceneRadiance);
    uint2 extent;
    sceneRadiance.GetDimensions(extent.x, extent.y);
    if (any(thread.xy >= extent)) {
        return;
    }

    LumenGlobalTraceScene scene = resolveLumenGlobalTraceScene(params.scene, params.clipmapCount);
    LumenGlobalTraceRay ray = makeVisualizeCameraRay(thread.xy, extent, params.camera);
    float4 cardTexelWeights;
    LumenGlobalTraceResult trace = traceLumenGlobalRayWithCardWeights(scene, ray, cardTexelWeights);

    // UE6 LumenVisualizationFinalize: keep sky/miss (bRayHit == false) separated so
    // attribute and Surface Cache diagnostics never encode or highlight missed rays.
    const bool bRayHit = trace.state.x == kGlobalDistanceFieldHit;
    const bool uncovered = bRayHit && trace.metrics.w > 0.0f && trace.metrics.z <= 0.0f;
    const bool cardSampled = bRayHit && trace.state.w == kCacheSampled;

    float3 sceneColor = bRayHit ? trace.radiance.xyz : float3(0.0f);
    float3 geometryNormal = float3(0.0f);
    float3 coverage = sceneColor;
    float3 radiosityNumFrames = float3(0.0f);
    float3 cardAlbedo = float3(0.0f);
    float3 cardDirect = float3(0.0f);
    float3 cardEmissive = float3(0.0f);

    if (bRayHit) {
        // UE 5.7.4 EvaluateRayHitFromCardSampleAccumulator. The fixed card atlas
        // exposes coverage and weight; it has no independent mesh-card cull flag.
        geometryNormal = trace.normal.xyz * 0.5f + 0.5f;
        if (uncovered) {
            const float3 magenta = float3(1.0f, 0.0f, 1.0f);
            coverage = magenta;
            radiosityNumFrames = magenta;
            cardAlbedo = magenta;
            cardDirect = magenta;
            cardEmissive = magenta;
        } else if (cardSampled) {
            const float2 physicalAtlasUV = asfloat(trace.card.zw);
            const SamplerState cardSampler = scene.cache.sampler;

            // UE6 Mode 24 (LumenSurfaceCacheSampling.ush:399-408): sample accumulated
            // radiosity frames in [0..4] with 1/8-texel UVGrid overlay.
            if (params.cardIndirect.index != kInvalidResourceIndex) {
                Texture2D<float4> indirectTex = resolveUniform(params.cardIndirect);
                uint atlasW, atlasH;
                indirectTex.GetDimensions(atlasW, atlasH);
                float2 atlasSize = float2(atlasW, atlasH);
                float2 uvGrid = frac(physicalAtlasUV * atlasSize / 8.0f);
                uvGrid = abs(uvGrid * 2.0f - 1.0f);
                float gridX = uvGrid.x > 0.98f ? 0.0f : 1.0f;
                float gridY = uvGrid.y > 0.98f ? 0.0f : 1.0f;
                int2 atlasCoord = clamp(int2(physicalAtlasUV * atlasSize),
                    int2(0, 0), int2(int(atlasW) - 1, int(atlasH) - 1));
                float numFramesAccumulated = indirectTex.Load(int3(atlasCoord, 0)).a;
                radiosityNumFrames = saturate(numFramesAccumulated / 4.0f).xxx * (gridX * gridY);
            }

            if (params.cardAlbedo.index != kInvalidResourceIndex) {
                // SurfaceCacheCapture.slang stores sqrt(diffuseColor) in RGBA8Unorm.
                float3 encodedAlbedo = sampleCardAtlas(resolveUniform(params.cardAlbedo),
                    cardSampler, physicalAtlasUV, cardTexelWeights);
                cardAlbedo = linearToSrgbBranchless(encodedAlbedo * encodedAlbedo);
            }

            if (params.cardDirectIrradiance.index != kInvalidResourceIndex) {
                cardDirect = sampleCardAtlas(resolveUniform(params.cardDirectIrradiance),
                    cardSampler, physicalAtlasUV, cardTexelWeights);
            }

            if (params.cardEmissive.index != kInvalidResourceIndex) {
                cardEmissive = sampleCardAtlas(resolveUniform(params.cardEmissive),
                    cardSampler, physicalAtlasUV, cardTexelWeights);
            }
        }
    }

    sceneRadiance[thread.xy] = float4(sceneColor, 1.0f);
    resolveUniform(params.geometryNormals)[thread.xy] = float4(geometryNormal, 1.0f);
    resolveUniform(params.surfaceCache)[thread.xy] = float4(coverage, 1.0f);
    resolveUniform(params.radiosityNumFrames)[thread.xy] = float4(radiosityNumFrames, 1.0f);
    resolveUniform(params.cardAlbedoView)[thread.xy] = float4(cardAlbedo, 1.0f);
    resolveUniform(params.cardDirectView)[thread.xy] = float4(cardDirect, 1.0f);
    resolveUniform(params.cardEmissiveView)[thread.xy] = float4(cardEmissive, 1.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lumenSceneOverviewMain(uint3 thread : SV_DispatchThreadID)
{
    LumenSceneOverviewParams params = getParameters<LumenSceneOverviewParams>();
    if (thread.x >= params.width || thread.y >= params.height) {
        return;
    }

    Texture2D<float4> sceneTex = resolveUniform(params.sceneRadiance);
    Texture2D<float4> normalsTex = resolveUniform(params.geometryNormals);
    Texture2D<float4> surfaceCacheTex = resolveUniform(params.surfaceCache);
    SamplerState samp = resolveUniform(params.sampler);

    const int2 extent = int2(params.width, params.height);
    const int2 pixel = int2(thread.xy);
    const float2 fullUV = (float2(pixel) + 0.5f) / float2(extent);
    float3 background = visualizeTonemap(sceneTex.SampleLevel(samp, fullUV, 0.0f).rgb * 0.55f);
    float3 outColor = background;

    // UE6 StochasticLightingVisualize.cpp:40-49: 3 horizontal top-row tiles with 4px margins.
    const int2 tileSize = max((extent - kOverviewTileMargin * (kOverviewTilesPerRow + 1)) / kOverviewTilesPerRow,
        int2(1, 1));
    [unroll]
    for (int tileIndex = 0; tileIndex < kOverviewTilesPerRow; ++tileIndex) {
        const int2 tileOffset = int2(tileSize.x * tileIndex + kOverviewTileMargin * (tileIndex + 1),
            kOverviewTileMargin);
        const int2 localCoord = pixel - tileOffset;
        float borderSdf;
        if (isInsideVisualizeRect(localCoord, tileSize, tileOffset, borderSdf)) {
            const float2 tileUV = (float2(localCoord) + 0.5f) / float2(tileSize);
            float3 tileColor;
            if (tileIndex == 0) {
                tileColor = saturate(normalsTex.SampleLevel(samp, tileUV, 0.0f).rgb);
            } else if (tileIndex == 1) {
                tileColor = visualizeTonemap(sceneTex.SampleLevel(samp, tileUV, 0.0f).rgb);
            } else {
                tileColor = visualizeTonemap(surfaceCacheTex.SampleLevel(samp, tileUV, 0.0f).rgb);
            }
            if (borderSdf > -1.0f) {
                tileColor = lerp(tileColor, float3(0.85f, 0.88f, 0.94f), 0.35f);
            }
            outColor = lerp(tileColor, background, saturate(borderSdf + 0.5f));
            break;
        }
    }

    resolveUniform(params.overview)[thread.xy] = float4(saturate(outColor), 1.0f);
}
