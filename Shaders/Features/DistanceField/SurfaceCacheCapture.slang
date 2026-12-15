module SurfaceCacheCapture;

import ShaderCore;
import AtmosphereTypes;
import ParameterRoot;
import MaterialTextureDecode;
import LumenSurfaceCache;
import GlobalDistanceField;
import GlobalDistanceFieldPages;
import Lighting;
import RectLightLTC;
import RectLightSolidAngle;
using Metallic;
using Metallic.DistanceField;
using Metallic.Lighting;
using Metallic.Lumen;

struct SurfaceCacheCaptureVertex
{
    float4 worldPosition;
    float4 worldNormal;
    float4 worldTangent;
    float4 uv;
};

struct SurfaceCacheCaptureParams
{
    uint4 geometry;
    float4 clipRow0;
    float4 clipRow1;
    float4 clipRow2;
    float4 normalAxisX;
    float4 normalAxisY;
    float4 baseColor;
    float4 emissive;
    float4 material;
    uint4 textures;
    float4 textureTransformRows[8];
};

struct SurfaceCacheCaptureInterpolants
{
    float4 position : SV_Position;
    float3 worldNormal : TEXCOORD0;
    float4 worldTangent : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

struct SurfaceCacheCaptureOutputs
{
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
    float4 emissive : SV_Target2;
};

static const uint kInvalidTexture = 0xffffffffu;
static const float kPi = 3.1415926535897932f;

float4 sampleCardMaterialTexture(uint texture, SamplerState sampler, float2 uv, float4 row0, float4 row1)
{
    Texture2D<float4> image = resolveUniform(ResourceHandle<Texture2D<float4>>(texture));
    float2 transformedUv = float2(dot(row0.xy, uv) + row0.z, dot(row1.xy, uv) + row1.z);
    return decodeMaterialTextureSample(image.Sample(sampler, transformedUv), row0.w);
}

bool3 isFiniteSurfaceCacheValue(float3 value)
{
    return (asuint(value) & 0x7f800000u) != 0x7f800000u;
}

[shader("vertex")]
SurfaceCacheCaptureInterpolants surfaceCacheCaptureVertexMain(uint vertexIndex : SV_VertexID)
{
    SurfaceCacheCaptureParams params = getParameters<SurfaceCacheCaptureParams>();
    StructuredBuffer<SurfaceCacheCaptureVertex> vertices =
        resolveUniform(ResourceHandle<StructuredBuffer<SurfaceCacheCaptureVertex>>(params.geometry.x));
    SurfaceCacheCaptureVertex vertex = vertices[params.geometry.y + vertexIndex];
    float4 worldPosition = float4(vertex.worldPosition.xyz, 1.0f);

    SurfaceCacheCaptureInterpolants output;
    output.position = float4(dot(worldPosition, params.clipRow0), dot(worldPosition, params.clipRow1),
        dot(worldPosition, params.clipRow2), 1.0f);
    output.worldNormal = vertex.worldNormal.xyz;
    output.worldTangent = vertex.worldTangent;
    output.uv = vertex.uv.xy;
    return output;
}

[shader("fragment")]
SurfaceCacheCaptureOutputs surfaceCacheCaptureFragmentMain(SurfaceCacheCaptureInterpolants input)
{
    SurfaceCacheCaptureParams params = getParameters<SurfaceCacheCaptureParams>();
    SamplerState sampler = resolveUniform(SamplerHandle(params.geometry.z));
    float3 baseColor = params.baseColor.xyz;
    float metallic = params.material.x;
    float3 emissive = params.emissive.xyz;
    const bool isUnlit = params.emissive.w > 0.5f;
    float3 worldNormal = input.worldNormal;

    if (params.textures.x != kInvalidTexture) {
        float4 sample = sampleCardMaterialTexture(params.textures.x, sampler, input.uv,
            params.textureTransformRows[0], params.textureTransformRows[1]);
        baseColor = materialTextureModulate(baseColor, sample.rgb, params.textureTransformRows[0].w);
    }
    if (params.textures.y != kInvalidTexture) {
        metallic *= sampleCardMaterialTexture(params.textures.y, sampler, input.uv,
            params.textureTransformRows[2], params.textureTransformRows[3]).b;
    }
    if (params.textures.z != kInvalidTexture) {
        float4 sample = sampleCardMaterialTexture(params.textures.z, sampler, input.uv,
            params.textureTransformRows[4], params.textureTransformRows[5]);
        emissive = materialTextureModulate(emissive, sample.rgb, params.textureTransformRows[4].w);
    }
    if (params.textures.w != kInvalidTexture && input.worldTangent.w != 0.0f) {
        float3 tangentNormal = sampleCardMaterialTexture(params.textures.w, sampler, input.uv,
            params.textureTransformRows[6], params.textureTransformRows[7]).xyz * 2.0f - 1.0f;
        tangentNormal.xy *= params.material.w;
        tangentNormal = normalize(tangentNormal);
        worldNormal = normalize(worldNormal);
        float3 tangent = normalize(input.worldTangent.xyz - worldNormal * dot(worldNormal, input.worldTangent.xyz));
        float3 bitangent = cross(worldNormal, tangent) * (input.worldTangent.w >= 0.0f ? 1.0f : -1.0f);
        worldNormal = tangent * tangentNormal.x + bitangent * tangentNormal.y + worldNormal * tangentNormal.z;
    }

    // UE 5.7.4 LumenCardBasePass.ush & UE6 LumenCardMaterial.ush:126-131.
    // KHR_materials_unlit: base color is final emitted radiance and diffuse albedo is zero.
    float3 diffuseColor = float3(0.0f);
    float3 outEmissive = emissive * params.material.z;
    if (isUnlit) {
        outEmissive = baseColor;
    } else {
        float specular = 0.5f * params.material.y;
        diffuseColor = baseColor - baseColor * metallic;
        float3 specularColor = lerp(0.08f * specular.xxx, baseColor, metallic.xxx);
        // EnvBRDFApproxFullyRough in BRDF.ush.
        diffuseColor += specularColor * 0.45f;
    }

    float2 cardSpaceNormalXY = float2(0.0f, 0.0f);
    if (all(isFiniteSurfaceCacheValue(worldNormal))) {
        worldNormal = normalize(worldNormal);
        cardSpaceNormalXY = float2(dot(worldNormal, params.normalAxisX.xyz), dot(worldNormal, params.normalAxisY.xyz));
    }

    SurfaceCacheCaptureOutputs output;
    output.albedo = float4(sqrt(diffuseColor), 1.0f);
    output.normal = float4(cardSpaceNormalXY * 0.5f + 0.5f, 0.0f, 1.0f);
    output.emissive = float4(outEmissive, 0.0f);
    return output;
}

// Bindless texture formats must be carried by the Slang resource type itself.
// _Texture format identifiers 13 and 2 select r16 and rgba16f with float texels.
typealias SurfaceCacheDepthTexture = _Texture<float, __Shape2D, 0, 0, 0, 1, 0, 0, 13>;
typealias SurfaceCacheLightingTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 2>;
typealias SurfaceCacheIrradianceTexture = _Texture<float4, __Shape2D, 0, 0, 0, 1, 0, 0, 1>;

struct SurfaceCacheRectLightingParams
{
    ResourceHandle<StructuredBuffer<GPURectLight>> lights;
    uint count;
    ResourceHandle<StructuredBuffer<uint4>> grid;
    ResourceHandle<Texture2D<float>> pdf;
    uint sampleCount;
};

struct SurfaceCacheSunAtmosphereParams
{
    ResourceHandle<StructuredBuffer<GPUAtmosphereParameters>> parameters;
    ResourceHandle<Texture2D<float4>> transmittance;
    ResourceHandle<Texture2D<float4>> cloudShadow;
};

float3 surfaceCacheSunIrradiance(SurfaceCacheSunAtmosphereParams atmosphere, float3 authoredIrradiance, float3 worldPosition)
{
#if defined(METALLIC_SURFACE_CACHE_AUTHORED_SUN)
    return authoredIrradiance;
#else
    if (atmosphere.parameters.index == 0xffffffffu) { return authoredIrradiance; }
    return physicalCelestialIrradiance(resolveUniform(atmosphere.parameters)[0], resolveUniform(atmosphere.transmittance),
        atmosphere.cloudShadow, 0u, worldPosition);
#endif
}

struct SurfaceCacheResolveParams
{
    ResourceHandle<Texture2D<float4>> albedo;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> emissive;
    ResourceHandle<Texture2D<float>> hardwareDepth;
    ResourceHandle<SurfaceCacheDepthTexture> depth;
    ResourceHandle<SurfaceCacheLightingTexture> lighting;
    ResourceHandle<StructuredBuffer<SurfaceCacheCard>> cards;
    uint tileResolution;
    float4 lightDirection;
    float4 illuminance;
    ResourceHandle<StructuredBuffer<uint>> updateTiles;
    uint updateCount;
    SurfaceCacheRectLightingParams rectLighting;
    ResourceHandle<SurfaceCacheIrradianceTexture> deterministicIrradiance;
    uint separateLighting;
    SurfaceCacheSunAtmosphereParams atmosphere;
};

// Fixed-resolution cards have equal-sized rectangles. Pack the update list
// across X and Z so even the largest supported atlas fits the dispatch limits.
bool surfaceCacheUpdateTexel(uint3 threadID, uint atlasSize, uint tileResolution,
    ResourceHandle<StructuredBuffer<uint>> updateTiles, uint updateCount, out uint2 texel)
{
    texel = threadID.xy;
    if (updateCount == 0u) {
        return all(texel < atlasSize);
    }

    const uint groupsPerTile = (tileResolution + 7u) / 8u;
    const uint paddedTileWidth = groupsPerTile * 8u;
    const uint listIndex = threadID.z * 128u + threadID.x / paddedTileWidth;
    const uint2 tileTexel = uint2(threadID.x % paddedTileWidth, threadID.y);
    if (listIndex >= updateCount || any(tileTexel >= tileResolution)) {
        return false;
    }

    const uint slot = resolveUniform(updateTiles)[listIndex];
    const uint tilesPerAxis = atlasSize / tileResolution;
    texel = uint2(slot % tilesPerAxis, slot / tilesPerAxis) * tileResolution + tileTexel;
    return true;
}

// UE 5.7.4 SurfaceCache/LumenSurfaceCache.ush:13. Reserve 1 for invalid texels.
float encodeSurfaceCacheDepth(float depth)
{
    float maxValidDepth = float(0xffff - 1 - 0.5f) / float(0xffff);
    return min(depth, maxValidDepth);
}

void writeSurfaceCacheLighting(SurfaceCacheLightingTexture finalLightingAtlas, uint2 texel,
    Texture2D<float4> albedoAtlas, Texture2D<float4> emissiveAtlas, float3 directLighting)
{
    float3 encodedAlbedo = albedoAtlas.Load(int3(texel, 0)).xyz;
    float3 albedo = encodedAlbedo * encodedAlbedo;
    float3 emissive = emissiveAtlas.Load(int3(texel, 0)).xyz;
    // CombineFinalLighting, with default diffuse boost and an initially empty indirect atlas.
    float3 diffuseLambert = albedo * (1.0f / kPi);
    float3 finalLighting = directLighting * diffuseLambert + emissive;
    finalLighting = max(select(!isFiniteSurfaceCacheValue(finalLighting), 0.0f, finalLighting), 0.0f);
    finalLightingAtlas[texel] = float4(finalLighting, 0.0f);
}

bool selectSurfaceCacheRectLight(SurfaceCacheRectLightingParams params, StructuredBuffer<uint4> grid, bool inGrid,
    uint slotBase, uint slotCount, inout uint seed, out uint index, out float inverseSourcePdf)
{
    if (inGrid) {
        return selectReGIRLightSlot(grid, slotBase, slotCount, params.count, seed, index, inverseSourcePdf);
    }
    return selectLocalLightPower(resolveUniform(params.pdf), params.count, seed, index, inverseSourcePdf);
}

float3 surfaceCacheRectIrradiance(SurfaceCacheRectLightingParams params, uint2 texel, uint samplePhase,
    float3 position, float3 normal)
{
    let lights = resolveUniform(params.lights);
    const float3x3 basis = rectLightLambertBasis(normal);
    float3 irradiance = float3(0.0);
    if (params.sampleCount == 0u) {
        for (uint index = 0u; index < params.count; ++index) {
            irradiance += evaluateRectLightDiffuseIrradiance(lights[index], position, basis);
        }
        return irradiance;
    }

    uint seed = punctualSamplingHash((texel.x | (texel.y << 16u)) ^ punctualSamplingHash(samplePhase));
    let grid = resolveUniform(params.grid);
    uint slotBase, slotCount;
    bool inGrid = findReGIRLightCell(grid, position, seed, slotBase, slotCount);
    for (uint sampleIndex = 0u; sampleIndex < params.sampleCount; ++sampleIndex) {
        uint index;
        float inverseSourcePdf;
        if (selectSurfaceCacheRectLight(params, grid, inGrid, slotBase, slotCount, seed, index, inverseSourcePdf)) {
            irradiance += evaluateRectLightDiffuseIrradiance(lights[index], position, basis) * inverseSourcePdf;
        }
    }
    return irradiance / float(params.sampleCount);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void surfaceCacheResolveMain(uint3 threadID : SV_DispatchThreadID)
{
    SurfaceCacheResolveParams params = getParameters<SurfaceCacheResolveParams>();
    Texture2D<float4> normalAtlas = resolveUniform(params.normal);
    uint width, height;
    normalAtlas.GetDimensions(width, height);
    uint2 texel;
    if (!surfaceCacheUpdateTexel(threadID, width, params.tileResolution, params.updateTiles, params.updateCount, texel)) {
        return;
    }

    SurfaceCacheDepthTexture depthAtlas = resolveUniform(params.depth);
    SurfaceCacheLightingTexture finalLightingAtlas = resolveUniform(params.lighting);
    float4 encodedNormal = normalAtlas.Load(int3(texel, 0));
    if (encodedNormal.w <= 0.5f) {
        depthAtlas[texel] = 1.0f;
        if (params.separateLighting != 0u) {
            resolveUniform(params.deterministicIrradiance)[texel] = float4(0.0f);
        } else {
            finalLightingAtlas[texel] = float4(0.0f);
        }
        return;
    }

    Texture2D<float> hardwareDepthAtlas = resolveUniform(params.hardwareDepth);
    const float depth = encodeSurfaceCacheDepth(1.0f - hardwareDepthAtlas.Load(int3(texel, 0)));
    depthAtlas[texel] = depth;

    StructuredBuffer<SurfaceCacheCard> cards = resolveUniform(params.cards);
    uint2 tile = texel / params.tileResolution;
    uint cardIndex = tile.x + tile.y * (width / params.tileResolution);
    const SurfaceCacheCard card = cards[cardIndex];
    float3 worldNormal = decodeSurfaceCacheNormal(card, encodedNormal.xy);
    // DeferredLightingCommon.ush:545, an unshadowed directional light at default diffuse scale.
    float cosine = saturate(dot(worldNormal, params.lightDirection.xyz));
    float3 directLighting = params.illuminance.xyz * cosine;
    if (params.atmosphere.parameters.index != 0xffffffffu || params.rectLighting.count != 0u) {
        float2 cardUV = (float2(texel - tile * params.tileResolution) + 0.5f) / float(params.tileResolution);
        // Match the R16 UNORM depth read by the separate lighting pass.
        float cardDepth = round(depth * 65535.0f) * (1.0f / 65535.0f);
        float3 worldPosition = surfaceCacheWorldPosition(card, cardUV, cardDepth);
        directLighting = surfaceCacheSunIrradiance(params.atmosphere, params.illuminance.xyz, worldPosition) * cosine;
        if (params.rectLighting.count != 0u) {
            directLighting += surfaceCacheRectIrradiance(params.rectLighting, texel, 0u, worldPosition, worldNormal);
        }
    }

    if (params.separateLighting != 0u) {
        resolveUniform(params.deterministicIrradiance)[texel] = float4(directLighting, 0.0f);
    } else {
        writeSurfaceCacheLighting(finalLightingAtlas, texel, resolveUniform(params.albedo),
            resolveUniform(params.emissive), directLighting);
    }
}

struct SurfaceCacheEncodeDepthParams
{
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float>> hardwareDepth;
    ResourceHandle<SurfaceCacheDepthTexture> depth;
    uint atlasSize;
    uint tileResolution;
    ResourceHandle<StructuredBuffer<uint>> updateTiles;
    uint updateCount;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void surfaceCacheEncodeDepthMain(uint3 threadID : SV_DispatchThreadID)
{
    SurfaceCacheEncodeDepthParams params = getParameters<SurfaceCacheEncodeDepthParams>();
    uint2 texel;
    if (!surfaceCacheUpdateTexel(threadID, params.atlasSize, params.tileResolution, params.updateTiles, params.updateCount, texel)) {
        return;
    }

    Texture2D<float4> normalAtlas = resolveUniform(params.normal);
    Texture2D<float> hardwareDepthAtlas = resolveUniform(params.hardwareDepth);
    SurfaceCacheDepthTexture depthAtlas = resolveUniform(params.depth);
    depthAtlas[texel] = normalAtlas.Load(int3(texel, 0)).w > 0.5f
        ? encodeSurfaceCacheDepth(1.0f - hardwareDepthAtlas.Load(int3(texel, 0))) : 1.0f;
}

struct SurfaceCacheShadowedLightingParams
{
    ResourceHandle<Texture2D<float4>> albedo;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> emissive;
    ResourceHandle<Texture2D<float>> depth;
    ResourceHandle<SurfaceCacheLightingTexture> lighting;
    ResourceHandle<StructuredBuffer<SurfaceCacheCard>> cards;
    uint tileResolution;
    uint sunCastsShadow;
    float4 lightDirection;
    float4 illuminance;
    ResourceHandle<Texture3D<uint>> pageTable;
    ResourceHandle<Texture3D<float>> pageAtlas;
    ResourceHandle<Texture3D<float>> coarseMip;
    ResourceHandle<StructuredBuffer<GlobalDistanceFieldDomain>> domains;
    ResourceHandle<StructuredBuffer<GPUPunctualLight>> localLights;
    SamplerHandle distanceSampler;
    uint clipmapCount;
    uint atlasSize;
    ResourceHandle<SurfaceCacheIrradianceTexture> directIrradiance;
    uint exportDirectIrradiance;
    ResourceHandle<StructuredBuffer<uint>> updateTiles;
    uint updateCount;
    SurfaceCacheRectLightingParams rectLighting;
    ResourceHandle<SurfaceCacheIrradianceTexture> deterministicIrradiance;
    uint separateLighting;
    SurfaceCacheSunAtmosphereParams atmosphere;
    uint reserved;
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS) || defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
    uint64_t scene;
#endif
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
    uint samplePhase;
#endif
};

// UE 5.7.4 defaults in Scene.cpp (20000 cm) and LumenSceneDirectLighting.cpp.
static const float kMaxCardShadowTraceDistance = 200.0f;
static const float kGlobalSDFShadowRayBias = 1.0f;

float3 shadowedSurfaceCacheLight(QuantizedGlobalDistanceFieldSampler distanceField,
    StructuredBuffer<GlobalDistanceFieldDomain> domains, uint clipmapCount,
    float3 worldPosition, float3 worldNormal, PunctualLightSample light, bool castsShadow, bool localLight)
{
    const float3 directLighting = light.illuminance * saturate(dot(worldNormal, light.direction));
    if (!castsShadow || !any(directLighting > 0.0f)) {
        return directLighting;
    }

    // UE 5.7.4 LumenSceneDirectLightingSoftwareRayTracing.usf TraceOffscreenShadows,
    // full-coverage Global SDF path; LumenSceneLighting.ush GetCardBiasForShadowing.
    float traceDistance = kMaxCardShadowTraceDistance;
    if (localLight) {
        traceDistance = min(light.distance, traceDistance);
    }
    const float slopeScaledSurfaceBias = 2.0f * kGlobalSDFShadowRayBias;
    const float voxelSizeRelativeBias = kGlobalSDFShadowRayBias +
        slopeScaledSurfaceBias * saturate(1.0f - dot(light.direction, worldNormal));
    const float voxelSizeRelativeRayEndBias = localLight ? kGlobalSDFShadowRayBias : 0.0f;
    uint hitClipmap;
    GlobalDistanceFieldTrace result = traceGlobalDistanceFieldClipmaps(distanceField, domains, clipmapCount,
        worldPosition, light.direction, 0.0f, traceDistance, hitClipmap, voxelSizeRelativeBias,
        voxelSizeRelativeRayEndBias);
    const float shadowFactor = result.classification == kGlobalDistanceFieldHit ? 0.0f : 1.0f;
    return directLighting * shadowFactor;
}

#if defined(METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS) || defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
bool traceSurfaceCacheHardwareShadow(RaytracingAccelerationStructure scene, float3 worldPosition,
    float3 direction, float distance, float normalCosine)
{
    // The card shadow origin uses the UE 5.7.4 hardware bias of one centimeter.
    const float surfaceBias = 0.01f;
    const float slopeScaledSurfaceBias = 2.0f * surfaceBias;
    RayDesc ray;
    ray.Origin = worldPosition + direction * (surfaceBias + slopeScaledSurfaceBias * (1.0f - normalCosine));
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = min(kMaxCardShadowTraceDistance, distance);

    // Metallic's CLAS TLAS uses instance flags to distinguish opaque geometry.
    const uint rayFlags = RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES |
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<rayFlags> query;
    query.TraceRayInline(scene, rayFlags, 0xffu, ray);
    while (query.Proceed()) {}
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
#endif

#if defined(METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS)
float3 hardwareShadowedSurfaceCacheLight(RaytracingAccelerationStructure scene,
    float3 worldPosition, float3 worldNormal, PunctualLightSample light)
{
    const float normalCosine = saturate(dot(worldNormal, light.direction));
    const float3 directLighting = light.illuminance * normalCosine;
    if (!any(directLighting > 0.0f)) { return directLighting; }
    return traceSurfaceCacheHardwareShadow(scene, worldPosition, light.direction, light.distance, normalCosine) ?
        float3(0.0f) : directLighting;
}
#endif

#if defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
float3 hardwareShadowedSurfaceCacheRect(RaytracingAccelerationStructure scene, GPURectLight light,
    float3 position, float3 normal, inout uint seed)
{
    const float3 center = light.positionRange.xyz - position;
    if (dot(light.direction.xyz, center) >= 0.0f) { return float3(0.0f); }

    const float inverseRange = light.positionRange.w > 0.0f ? rcp(light.positionRange.w) : 0.0f;
    const float normalizedDistanceSquared = dot(center, center) * (inverseRange * inverseRange);
    const float fade = saturate(1.0f - normalizedDistanceSquared * normalizedDistanceSquared);
    const float attenuation = fade * fade;
    if (attenuation == 0.0f) { return float3(0.0f); }

    const float2 random = float2(punctualSamplingRandom(seed), punctualSamplingRandom(seed));
    const RectLightSolidAngleSample sample = sampleRectLightSolidAngle(light, center, random);
    if (!(sample.solidAngle > 0.0f)) { return float3(0.0f); }
    const float noL = saturate(dot(normal, sample.direction));
    if (noL == 0.0f || traceSurfaceCacheHardwareShadow(scene, position, sample.direction, sample.distance, noL)) {
        return float3(0.0f);
    }
    // NvRTX's Rect conditional PDF is 1 / solid angle, including the small-angle branch.
    return (light.radiance.rgb * attenuation * noL) * sample.solidAngle;
}

float3 hardwareSurfaceCacheRectIrradiance(RaytracingAccelerationStructure scene,
    SurfaceCacheRectLightingParams params, uint2 texel, uint samplePhase, float3 position, float3 normal)
{
    let lights = resolveUniform(params.lights);
    uint seed = punctualSamplingHash((texel.x | (texel.y << 16u)) ^ punctualSamplingHash(samplePhase));
    float3 irradiance = float3(0.0f);
    if (params.sampleCount == 0u) {
        for (uint index = 0u; index < params.count; ++index) {
            irradiance += hardwareShadowedSurfaceCacheRect(scene, lights[index], position, normal, seed);
        }
        return irradiance;
    }

    let grid = resolveUniform(params.grid);
    uint slotBase, slotCount;
    bool inGrid = findReGIRLightCell(grid, position, seed, slotBase, slotCount);
    for (uint sampleIndex = 0u; sampleIndex < params.sampleCount; ++sampleIndex) {
        uint index;
        float inverseSourcePdf;
        if (selectSurfaceCacheRectLight(params, grid, inGrid, slotBase, slotCount, seed, index, inverseSourcePdf)) {
            irradiance += hardwareShadowedSurfaceCacheRect(scene, lights[index], position, normal, seed) * inverseSourcePdf;
        }
    }
    return irradiance / float(params.sampleCount);
}
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void surfaceCacheShadowedLightingMain(uint3 threadID : SV_DispatchThreadID)
{
    SurfaceCacheShadowedLightingParams params = getParameters<SurfaceCacheShadowedLightingParams>();
    uint2 texel;
    if (!surfaceCacheUpdateTexel(threadID, params.atlasSize, params.tileResolution, params.updateTiles, params.updateCount, texel)) {
        return;
    }

    Texture2D<float> depthAtlas = resolveUniform(params.depth);
    SurfaceCacheLightingTexture finalLightingAtlas = resolveUniform(params.lighting);
    float depth = depthAtlas.Load(int3(texel, 0));
    if (depth >= 1.0f) {
        if (params.separateLighting != 0u) {
            resolveUniform(params.deterministicIrradiance)[texel] = float4(0.0f);
        } else {
            finalLightingAtlas[texel] = float4(0.0f);
            if (params.exportDirectIrradiance != 0u) {
                resolveUniform(params.directIrradiance)[texel] = float4(0.0f);
            }
        }
        return;
    }

    StructuredBuffer<SurfaceCacheCard> cards = resolveUniform(params.cards);
    uint2 tile = texel / params.tileResolution;
    uint cardIndex = tile.x + tile.y * (params.atlasSize / params.tileResolution);
    SurfaceCacheCard card = cards[cardIndex];
    float2 cardUV = (float2(texel - tile * params.tileResolution) + 0.5f) / float(params.tileResolution);
    float3 worldPosition = surfaceCacheWorldPosition(card, cardUV, depth);
    Texture2D<float4> normalAtlas = resolveUniform(params.normal);
    float3 worldNormal = decodeSurfaceCacheNormal(card, normalAtlas.Load(int3(texel, 0)).xy);

    StructuredBuffer<GlobalDistanceFieldDomain> domains = resolveUniform(params.domains);
    QuantizedGlobalDistanceFieldSampler distanceField = {resolveUniform(params.pageTable),
        resolveUniform(params.pageAtlas), resolveUniform(params.coarseMip), resolveUniform(params.distanceSampler),
        domains[0], 0u};
    PunctualLightSample sun;
    sun.direction = params.lightDirection.xyz;
    sun.illuminance = surfaceCacheSunIrradiance(params.atmosphere, params.illuminance.xyz, worldPosition);
    sun.distance = kMaxCardShadowTraceDistance;
    float3 directLighting = shadowedSurfaceCacheLight(distanceField, domains, params.clipmapCount,
        worldPosition, worldNormal, sun, params.sunCastsShadow != 0u, false);
    StructuredBuffer<GPUPunctualLight> localLights = resolveUniform(params.localLights);
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS) || defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
    RaytracingAccelerationStructure scene = resolveAccelerationStructure(params.scene);
#endif
    const uint lightCount = punctualLightCount(localLights);
    for (uint lightIndex = 0u; lightIndex < lightCount; ++lightIndex) {
        PunctualLightSample light = samplePunctualLight(localLights, lightIndex, worldPosition);
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_LOCAL_SHADOWS)
        directLighting += hardwareShadowedSurfaceCacheLight(scene, worldPosition, worldNormal, light);
#else
        directLighting += shadowedSurfaceCacheLight(distanceField, domains, params.clipmapCount,
            worldPosition, worldNormal, light, true, true);
#endif
    }
    if (params.rectLighting.count != 0u) {
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
        directLighting += hardwareSurfaceCacheRectIrradiance(scene, params.rectLighting, texel,
            params.samplePhase, worldPosition, worldNormal);
#else
        directLighting += surfaceCacheRectIrradiance(params.rectLighting, texel, 0u, worldPosition, worldNormal);
#endif
    }

    if (params.separateLighting != 0u) {
        resolveUniform(params.deterministicIrradiance)[texel] = float4(directLighting, 0.0f);
        return;
    }
    if (params.exportDirectIrradiance != 0u) {
        resolveUniform(params.directIrradiance)[texel] = float4(directLighting, 0.0f);
    }
    writeSurfaceCacheLighting(finalLightingAtlas, texel, resolveUniform(params.albedo),
        resolveUniform(params.emissive), directLighting);
}

struct SurfaceCacheComposeLightingParams
{
    ResourceHandle<Texture2D<float4>> albedo;
    ResourceHandle<Texture2D<float4>> normal;
    ResourceHandle<Texture2D<float4>> emissive;
    ResourceHandle<Texture2D<float>> depth;
    ResourceHandle<Texture2D<float4>> deterministicIrradiance;
    ResourceHandle<SurfaceCacheIrradianceTexture> stochasticDirectHistory;
    ResourceHandle<SurfaceCacheLightingTexture> lighting;
    ResourceHandle<SurfaceCacheIrradianceTexture> directIrradiance;
    ResourceHandle<StructuredBuffer<SurfaceCacheCard>> cards;
    ResourceHandle<StructuredBuffer<uint>> cardUpdates;
    ResourceHandle<StructuredBuffer<uint>> updateTiles;
    uint atlasSize;
    uint tileResolution;
    uint updateCount;
    uint samplePhase;
    uint exportDirectIrradiance;
    SurfaceCacheRectLightingParams rectLighting;
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
    uint64_t scene;
#endif
};

[shader("compute")]
[numthreads(8, 8, 1)]
void surfaceCacheComposeLightingMain(uint3 threadID : SV_DispatchThreadID)
{
    SurfaceCacheComposeLightingParams params = getParameters<SurfaceCacheComposeLightingParams>();
    uint2 texel;
    if (!surfaceCacheUpdateTexel(threadID, params.atlasSize, params.tileResolution, params.updateTiles, params.updateCount, texel)) {
        return;
    }

    let historyAtlas = resolveUniform(params.stochasticDirectHistory);
    let lightingAtlas = resolveUniform(params.lighting);
    float depth = resolveUniform(params.depth).Load(int3(texel, 0));
    if (depth >= 1.0f) {
        historyAtlas[texel] = float4(0.0f);
        lightingAtlas[texel] = float4(0.0f);
        if (params.exportDirectIrradiance != 0u) {
            resolveUniform(params.directIrradiance)[texel] = float4(0.0f);
        }
        return;
    }

    float4 history = float4(0.0f);
    if (params.rectLighting.count != 0u) {
        uint2 tile = texel / params.tileResolution;
        uint slot = tile.x + tile.y * (params.atlasSize / params.tileResolution);
        uint flags = resolveUniform(params.cardUpdates)[slot];
        if ((flags & kLumenCardResetStochasticLighting) == 0u) {
            history = historyAtlas[texel];
        }
        if ((flags & kLumenCardStochasticRelit) != 0u) {
            SurfaceCacheCard card = resolveUniform(params.cards)[slot];
            float2 uv = (float2(texel - tile * params.tileResolution) + 0.5f) / float(params.tileResolution);
            float3 position = surfaceCacheWorldPosition(card, uv, depth);
            float3 normal = decodeSurfaceCacheNormal(card, resolveUniform(params.normal).Load(int3(texel, 0)).xy);
#if defined(METALLIC_SURFACE_CACHE_HARDWARE_RECT_SHADOWS)
            float3 estimate = hardwareSurfaceCacheRectIrradiance(resolveAccelerationStructure(params.scene),
                params.rectLighting, texel, params.samplePhase, position, normal);
#else
            float3 estimate = surfaceCacheRectIrradiance(params.rectLighting, texel, params.samplePhase, position, normal);
#endif
            estimate = select(isFiniteSurfaceCacheValue(estimate), estimate, 0.0f);
            const float count = min(history.w + 1.0f, 32.0f);
            history = float4(lerp(history.xyz, estimate, 1.0f / count), count);
            historyAtlas[texel] = history;
        }
    } else {
        historyAtlas[texel] = history;
    }

    float3 directLighting = resolveUniform(params.deterministicIrradiance).Load(int3(texel, 0)).xyz + history.xyz;
    if (params.exportDirectIrradiance != 0u) {
        resolveUniform(params.directIrradiance)[texel] = float4(directLighting, 0.0f);
    }
    writeSurfaceCacheLighting(lightingAtlas, texel, resolveUniform(params.albedo),
        resolveUniform(params.emissive), directLighting);
}
