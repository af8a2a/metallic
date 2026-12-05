implementing ScenePathTracing;

import Core;
import MaterialTextureDecode;
import RTXCRMaterialAdapter;
import RayMaterialExecution;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import Atmosphere;
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
import SHARC;
using Metallic.SHARC;
#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
import SceneStandardGuides;
using Metallic.SceneStandardGuides;
#endif

namespace Metallic.ScenePathTracing
{
#if defined(METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION) && METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION != 0 && METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION != 1
#error METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION must be 0 or 1.
#endif
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
#if !defined(SHARC_QUERY) || SHARC_QUERY != 1 || (defined(SHARC_UPDATE) && SHARC_UPDATE != 0)
#error Standard cache-query specialization requires globally configured QUERY1 and UPDATE0.
#endif
#if defined(METALLIC_PT_SINGLE_SAMPLE) || defined(MATERIAL_CLASS) || defined(MATERIAL_PROGRAM_ID) || defined(METALLIC_DEFERRED_FP16) || defined(METALLIC_DEFERRED_RUNTIME_PRECISION) || defined(METALLIC_DEFERRED_CLASS_SPECIALIZATION)
#error Standard cache-query specialization excludes SINGLE and manual material/deferred shapes.
#endif
#if !defined(METALLIC_CUSTOM_MATERIALS) || METALLIC_CUSTOM_MATERIALS != 0 || !defined(METALLIC_GLOBAL_VIEW) || METALLIC_GLOBAL_VIEW != 0 || !defined(METALLIC_HAS_RTXCR) || METALLIC_HAS_RTXCR != 1
#error Standard cache-query specialization requires the builtin local-view RTXCR family.
#endif
#if !defined(METALLIC_DEFERRED_LIGHT_GRID) || METALLIC_DEFERRED_LIGHT_GRID != 0 || !defined(METALLIC_REALTIME_DEFERRED) || METALLIC_REALTIME_DEFERRED != 0 || !defined(METALLIC_DEFERRED_UPSCALER_GUIDES) || METALLIC_DEFERRED_UPSCALER_GUIDES != 0
#error Standard cache-query specialization excludes Deferred source families.
#endif
#if !defined(METALLIC_WORKING_SPACE_ACESCG) || METALLIC_WORKING_SPACE_ACESCG != 1
#error Standard cache-query specialization is restricted to ACEScg.
#endif
// Native policy requires a separately observed actual ID/type before use.
[SpecializationConstant]
public const bool kStandardPathCacheQueryEnabled = false;
#endif
#if defined(METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION) && METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION != 0 && METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION != 1
#error METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION must be 0 or 1.
#endif
#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
#if !defined(METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION) || METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION != 1 || !defined(SHARC_QUERY) || SHARC_QUERY != 1 || (defined(SHARC_UPDATE) && SHARC_UPDATE != 0)
#error Standard guide specialization requires the independent standard cache marker1, QUERY1 and UPDATE0.
#endif
#if METALLIC_PT_CACHE_QUERY_SPECIALIZATION || METALLIC_PT_GUIDE_SPECIALIZATION || METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION
#error Standard guide specialization excludes OpenPBR and Single specialization markers.
#endif
// Guide output only; actual auto-ID and native purpose mapping remain unqualified.
[SpecializationConstant]
public const bool kStandardPathGuideEnabled = false;
#endif


// ---------------------------------------------------------------------------
// Radiance cache integration (reference: RTXGI v2 SDK)
//
// The same entry point is compiled into several permutations:
//   (no defines)      plain path tracing
//   SHARC_UPDATE=1    sparse SHaRC update pass (populates the hash-grid cache)
//   SHARC_QUERY=1     full-resolution pass with SHaRC early termination
// ---------------------------------------------------------------------------
// Ray traversal, cache types, and fiber path integration are exported from
// SceneRayTraversal, ScenePathCache, and SceneFiberPath via ScenePathTracing.slang.

public float3 pathTrace(
    Ray ray,
    RayCone rayCone,
    ScenePathTracePush push,
    inout PathTraceCacheContext cache,
    inout uint seed,
    out float specularHitDistance,
    out Metallic.Atmosphere::AtmosphereSegment primaryAerial,
    out bool primaryFound,
    out HitInfo primaryHit)
{
    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 throughput = float3(1.0, 1.0, 1.0);
    float previousBsdfPdf = 0.0;
    bool previousScatterDelta = true;
    uint maxDepth = clamp(push.maxDepth, 1u, 32u);
    cache.materialRoughnessPrev = 1.0;
    specularHitDistance = 0.0;
    bool captureSpecularHitDistance = false;
    float3 primaryEndpoint = float3(0.0);
    float3 primaryOrigin = ray.origin;
    bool primarySurface = false;
    primaryFound = false;
    primaryHit = (HitInfo)0;
    primaryAerial.transmittance = float3(1.0);
    primaryAerial.radiance = float3(0.0);

    for (uint depth = 0u; depth < maxDepth; ++depth) {
        HitInfo hit;
        if (!traceClosest(ray, push, hit)) {
            if (captureSpecularHitDistance) {
                specularHitDistance = 65504.0;
                captureSpecularHitDistance = false;
            }
            float misWeight = depth == 0u
                ? 1.0
                : environmentBsdfMisWeight(push, previousBsdfPdf, ray.direction, previousScatterDelta);
            float3 missRadiance = environmentRadiance(ray.direction, push, depth == 0u, primaryOrigin) * misWeight;
            if (depth > 0u && previousScatterDelta && push.environmentMode != kEnvironmentModeDisabled) {
                missRadiance += physicalDeltaMissDisks(getSceneEnvironmentResources(),
                    ray.direction, ray.origin) * max(push.environmentIntensity, 0.0);
            }
            radiance += throughput * missRadiance;
#if (SHARC_UPDATE || SHARC_QUERY) && SHARC_UPDATE
            sharcUpdateMiss(cache.sharc, cache.sharcState, missRadiance);
#endif
            break;
        }
        if (captureSpecularHitDistance) {
            specularHitDistance = hit.t;
            captureSpecularHitDistance = false;
        }
        if (depth == 0u) {
            primaryEndpoint = hit.position;
            primarySurface = true;
            primaryFound = true;
            primaryHit = hit;
        }

#if (SHARC_UPDATE || SHARC_QUERY) && SHARC_UPDATE
        // SHaRC accumulates each path segment independently: drop the signal
        // gathered for the previous segment before evaluating this hit.
        radiance = float3(0.0, 0.0, 0.0);
        throughput = float3(1.0, 1.0, 1.0);
#endif

        rayCone = propagateRayCone(rayCone, hit.t);
        SceneMaterialData sceneMaterial = loadSceneMaterial(hit.materialIndex);
        if (materialDomain(sceneMaterial) == kMaterialDomainFiber) {
            // Fiber keeps the authored frame. Surface maps, emission and their
            // texture RNG never participate in Fiber evaluation or transport.
            float3 stableShadingNormal = hit.normal;
            hit.normal = faceForwardShadingNormal(hit.normal, hit.geometryNormal, ray.direction);
            if (!shadeSceneFiber(sceneFiberParameters(sceneMaterial), hit, stableShadingNormal, push, depth,
                    ray, rayCone, seed, throughput, radiance, previousBsdfPdf, previousScatterDelta)) { break; }
            continue;
        }
        OpenPBRMaterialParameters material = sceneOpenPBRParameters(sceneMaterial);
        bool deterministicGlassTextures = materialNeedsDeterministicTextureMip0(material);
        TextureFootprint footprint = (TextureFootprint)0;
        if (!deterministicGlassTextures && sceneHasMaterialTextures(push)) {
            footprint = resolveRayConeTextureFootprint(hit, rayCone, ray.direction, footprint);
        }
        float4 baseColorSample = float4(1.0);
        float4 metallicRoughnessSample = float4(1.0);
        float4 emissiveSample = float4(1.0);
        float4 normalSample = float4(0.5, 0.5, 1.0, 1.0);
        float4 occlusionSample = float4(1.0);
        float4 transmissionSample = float4(1.0);
        float4 thicknessSample = float4(1.0);
        float4 diffuseTransmissionSample = float4(1.0);
        float4 diffuseTransmissionColorSample = float4(1.0);
        if (sceneHasMaterialTextures(push)) {
            baseColorSample = loadMaterialTextureForMaterialResolved(
                material.baseColorTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            metallicRoughnessSample = loadMaterialTextureForMaterialResolved(
                material.metallicRoughnessTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            emissiveSample = loadMaterialTextureForMaterialResolved(
                material.emissiveTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            normalSample = loadMaterialTextureForMaterialResolved(
                material.normalTexture,
                hit.texcoord,
                float4(0.5, 0.5, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            occlusionSample = loadMaterialTextureForMaterialResolved(
                material.occlusionTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            transmissionSample = loadMaterialTextureForMaterialResolved(
                material.transmissionTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            thicknessSample = loadMaterialTextureForMaterialResolved(
                material.thicknessTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            diffuseTransmissionSample = loadMaterialTextureForMaterialResolved(
                material.diffuseTransmissionTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
            diffuseTransmissionColorSample = loadMaterialTextureForMaterialResolved(
                material.diffuseTransmissionColorTexture,
                hit.texcoord,
                float4(1.0, 1.0, 1.0, 1.0),
                push,
                deterministicGlassTextures,
                seed, footprint);
        }
        hit.normal = applyNormalMap(hit.normal, hit.geometryNormal, hit.tangent, hit.bitangent, normalSample, material.textureParams.x);
        hit.normal = faceForwardShadingNormal(hit.normal, hit.geometryNormal, ray.direction);
        float occlusion = lerp(1.0, saturate(occlusionSample.r), saturate(material.textureParams.y));

        float3 baseColor = saturate(materialTextureModulate(material.baseColor.rgb, baseColorSample.rgb, material.baseColorTexture.transform0.w));
        float metallic = saturate(material.params.x * metallicRoughnessSample.b);
        float roughness = clamp(material.params.y * metallicRoughnessSample.g, 0.02, 1.0);
        float transmission = saturate(material.glassParams.x * transmissionSample.r);
        float ior = clamp(material.glassParams.y, 1.0, 3.0);
        float thickness = max(material.glassParams.z * thicknessSample.g, 0.0);
        float attenuationDistance = max(material.glassParams.w, 0.0);
        float3 attenuationColor = max(saturate(material.attenuationColor.rgb), float3(0.001, 0.001, 0.001));
        float diffuseTransmission = saturate(material.diffuseTransmission.a * diffuseTransmissionSample.a);
        float3 diffuseTransmissionColor = max(
            saturate(materialTextureModulate(material.diffuseTransmission.rgb, diffuseTransmissionColorSample.rgb, material.diffuseTransmissionColorTexture.transform0.w)),
            float3(0.001, 0.001, 0.001));
        float dielectricF0 = (ior - 1.0) / (ior + 1.0);
        dielectricF0 *= dielectricF0;
        float3 f0 = lerp(float3(dielectricF0, dielectricF0, dielectricF0), baseColor, metallic);

        float3 emissive = max(materialTextureModulate(material.emissive.rgb, emissiveSample.rgb, material.emissiveTexture.transform0.w), float3(0.0, 0.0, 0.0));
        radiance += throughput * emissive;

        if (transmission > 0.01) {
            float eta = hit.frontFace ? 1.0 / max(ior, 1.001) : max(ior, 1.001);
            float3 refractedDirection = float3(0.0, 0.0, 0.0);
            bool canRefract = refractDirection(ray.direction, hit.normal, eta, refractedDirection);
            float reflectProbability = canRefract
                ? fresnelDielectric(ior, saturate(dot(-ray.direction, hit.normal)))
                : 1.0;
            if (!canRefract || rand(seed) < reflectProbability) {
                ray.direction = Metallic.ScenePath::safeNormalize(reflect(ray.direction, hit.normal), hit.normal);
                if (depth == 0u) {
                    captureSpecularHitDistance = true;
                }
            } else {
                ray.direction = Metallic.ScenePath::safeNormalize(refractedDirection, ray.direction);
                throughput *= volumeTransmittance(
                    baseColor,
                    transmission,
                    thickness,
                    attenuationDistance,
                    attenuationColor,
                    max(thickness, 0.001)) * transmission;
            }
            previousBsdfPdf = 1.0;
            previousScatterDelta = true;
            ray.origin = offsetRay(hit.position, dot(ray.direction, hit.geometryNormal) > 0.0 ? hit.geometryNormal : -hit.geometryNormal);
            continue;
        }

        // ------------------------------------------------------------------
        // Radiance cache (RTXGI SHaRC reference integration).
        // Delta-lobe segments (ideal transmission, hair) skip the cache,
        // mirroring the reference treatment of skipped delta vertices.
        // ------------------------------------------------------------------
#if (SHARC_UPDATE || SHARC_QUERY)
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
        if (kStandardPathCacheQueryEnabled) {
#endif
        SHARCHitData sharcHitData;
        sharcHitData.positionWorld = hit.position;
        sharcHitData.normalWorld = hit.geometryNormal;

#if SHARC_QUERY
        // Camera hits must retain exact material/normal and direct-light detail.
        // The cache is only filtered enough to query after a surface bounce.
        if (depth >= max(scenePathCacheParams()[0].sharcQueryMinDepth, 1u)) {
            uint gridLevel = hashGridGetLevel(hit.position, cache.sharc.hashGridParameters);
            float voxelSize = hashGridGetVoxelSize(gridLevel, cache.sharc.hashGridParameters);
            bool isValidHit = hit.t > voxelSize * sqrt(3.0);

            float roughnessPrev = min(cache.materialRoughnessPrev, 0.99);
            float alpha = roughnessPrev * roughnessPrev;
            float footprint = hit.t * sqrt(max(0.5 * alpha * alpha / max(1.0 - alpha * alpha, 1e-6), 0.0));
            isValidHit &= footprint > voxelSize;

            float3 sharcRadiance;
            if (isValidHit && sharcGetCachedRadiance(cache.sharc, sharcHitData, sharcRadiance)) {
                radiance += sharcRadiance * throughput;
                break; // Terminate the path once we've looked up into the cache
            }
        }
#endif
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
        }
#endif
#endif

        EnvironmentLightSample lightSample;
        // Sun and Moon remain fixed sources outside local RIS; physical mode
        // samples each finite disk before its projected BSDF and visibility.
        for (uint celestialSlot = 0u; celestialSlot < kCelestialLightCount; ++celestialSlot) {
            let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
                getSceneEnvironmentResources().celestialLights);
            PunctualLightSample light = samplePathCelestialLightAtPosition(celestial, celestialSlot, hit.position, seed);
            float3 bsdf = punctualStandardBsdf(hit.normal, -ray.direction, light.direction,
                baseColor, f0, metallic, roughness, max(transmission, diffuseTransmission));
            if (luminanceMax(bsdf * light.illuminance) > 0.0) {
                float3 origin = offsetRay(hit.position,
                    dot(light.direction, hit.geometryNormal) >= 0.0 ? hit.geometryNormal : -hit.geometryNormal);
                if (!celestialLightCastsShadow(celestial, celestialSlot) ||
                    !traceShadow(origin, light.direction, light.distance, push)) {
                    radiance += throughput * bsdf * light.illuminance;
                }
            }
        }
        uint punctualLightIndex;
        float punctualInverseSourcePdf;
        let punctualLights = sceneLights();
        if (selectPunctualLight(PunctualSamplingResources(punctualLights, sceneReGIRGrid(), sceneLightsPdf()),
                hit.position, seed, punctualLightIndex, punctualInverseSourcePdf)) {
            PunctualLightSample light = samplePunctualLight(punctualLights, punctualLightIndex, hit.position);
            float3 bsdf = punctualStandardBsdf(hit.normal, -ray.direction, light.direction,
                baseColor, f0, metallic, roughness, max(transmission, diffuseTransmission));
            if (luminanceMax(bsdf * light.illuminance) > 0.0) {
                float3 origin = offsetRay(hit.position,
                    dot(light.direction, hit.geometryNormal) >= 0.0 ? hit.geometryNormal : -hit.geometryNormal);
                if (!traceShadow(origin, light.direction,
                        max(light.distance - length(origin - hit.position), 0.0), push)) {
                    // This is the ReGIR RIS inverse source weight, not an
                    // environment solid-angle PDF. Delta-light MIS is one.
                    radiance += throughput * bsdf * light.illuminance * punctualInverseSourcePdf;
                }
            }
        }
        if (sampleEnvironmentLight(push, seed, lightSample)) {
            float3 lightDirection = lightSample.direction;
            float lightMisWeight = environmentLightMisWeight(
                push,
                lightSample.pdfSolidAngle,
                fallbackBsdfPdf(ray.direction, hit.normal, lightDirection, metallic, roughness, diffuseTransmission));
            float3 lightRadianceOverPdf =
                lightSample.radiance * lightMisWeight / max(lightSample.pdfSolidAngle, 0.000001);
            float nDotL = saturate(dot(hit.normal, lightDirection));
            if (nDotL > 0.0) {
                bool occluded = traceShadow(offsetRay(hit.position, hit.geometryNormal), lightDirection, 10000.0, push);
                if (!occluded) {
                    float3 viewDirection = -ray.direction;
                    float3 halfVector = Metallic.ScenePath::safeNormalize(lightDirection + viewDirection, hit.normal);
                    float nDotH = saturate(dot(hit.normal, halfVector));
                    float specularPower = lerp(96.0, 8.0, roughness);
                    float3 diffuse = baseColor * occlusion * (1.0 - metallic) * (1.0 - diffuseTransmission) * (nDotL / kPi);
                    float3 specular = f0 * pow(nDotH, specularPower) * nDotL;
                    radiance += throughput * (diffuse + specular) * lightRadianceOverPdf;
                }
            }
            if (diffuseTransmission > 0.01) {
                float backNDotL = saturate(dot(-hit.normal, lightDirection));
                if (backNDotL > 0.0) {
                    float3 transmittedDiffuse =
                        baseColor *
                        diffuseTransmissionColor *
                        diffuseTransmission *
                        volumeTransmittance(
                            baseColor,
                            transmission,
                            thickness,
                            attenuationDistance,
                            attenuationColor,
                            max(thickness, 0.01)) *
                        (backNDotL / kPi);
                    radiance += throughput * transmittedDiffuse * lightRadianceOverPdf;
                }
            }
        }

#if (SHARC_UPDATE || SHARC_QUERY) && SHARC_UPDATE
        // Feed the signal accumulated for this segment (emissive + direct
        // lighting) into the cache. Returning false means the path must stop.
        if (!sharcUpdateHit(cache.sharc, cache.sharcState, sharcHitData, radiance, rand(seed))) {
            break;
        }
#endif

        float3 diffuseDirection = sampleCosineHemisphere(hit.normal, seed);
        float3 incidentDirection = ray.direction;
        float3 reflectedDirection = reflect(incidentDirection, hit.normal);
        float specularChance = saturate(0.08 + metallic * 0.72 + (1.0 - roughness) * 0.18);
        bool sampledSpecularLobe = false;
        if (rand(seed) < specularChance) {
            sampledSpecularLobe = true;
            float glossMix = roughness * roughness;
            ray.direction = Metallic.ScenePath::safeNormalize(lerp(reflectedDirection, diffuseDirection, glossMix), reflectedDirection);
            throughput *= lerp(f0, baseColor, metallic * 0.35);
        } else if (rand(seed) < diffuseTransmission * (1.0 - metallic)) {
            ray.direction = sampleCosineHemisphere(-hit.normal, seed);
            throughput *=
                baseColor *
                diffuseTransmissionColor *
                diffuseTransmission *
                volumeTransmittance(
                    baseColor,
                    transmission,
                    thickness,
                    attenuationDistance,
                    attenuationColor,
                    max(thickness, 0.01));
        } else {
            ray.direction = diffuseDirection;
            throughput *= baseColor * occlusion * (1.0 - metallic) * (1.0 - diffuseTransmission);
        }
        if (depth == 0u) {
            captureSpecularHitDistance = sampledSpecularLobe;
        }
        previousBsdfPdf = max(
            fallbackBsdfPdf(incidentDirection, hit.normal, ray.direction, metallic, roughness, diffuseTransmission),
            0.000001);
        previousScatterDelta = false;
        rayCone = expandRayConeAfterScatter(rayCone, previousBsdfPdf);
        ray.origin = offsetRay(hit.position, dot(ray.direction, hit.geometryNormal) > 0.0 ? hit.geometryNormal : -hit.geometryNormal);

#if (SHARC_UPDATE || SHARC_QUERY)
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
        if (kStandardPathCacheQueryEnabled) {
#endif
        // Track the effective cone spread of the path so far for the glossy
        // footprint test performed on the next hit.
        cache.materialRoughnessPrev += sampledSpecularLobe ? roughness : 1.0;
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
        }
#endif
#endif
#if (SHARC_UPDATE || SHARC_QUERY) && SHARC_UPDATE
        // Hand the segment throughput to the cache; each segment is
        // accumulated independently afterwards.
        sharcSetThroughput(cache.sharcState, throughput);
#endif

        if (depth >= 2u) {
            float continueProbability = min(luminanceMax(throughput) + 0.05, 0.92);
            if (rand(seed) > continueProbability) {
                break;
            }
            throughput /= max(continueProbability, 0.001);
        }
    }

    if (primarySurface) {
        primaryAerial = physicalAerialSegment(getSceneEnvironmentResources(), primaryEndpoint, primaryOrigin);
    }
#if SHARC_UPDATE
    // Cache radiance stays local to the shaded point.
    return radiance;
#else
    return primaryAerial.transmittance * radiance + primaryAerial.radiance;
#endif
}

public PathTraceCacheContext makeCacheContext()
{
    PathTraceCacheContext cache;
#if METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION
    cache.sharc = makeSelectedSharcParameters(kStandardPathCacheQueryEnabled);
#elif (SHARC_UPDATE || SHARC_QUERY)
    cache.sharc = makeDefaultSharcParameters();
#if SHARC_UPDATE
    sharcInit(cache.sharcState);
#endif
#endif
    cache.materialRoughnessPrev = 1.0;
    return cache;
}
public void dispatchScenePathTrace(uint3 dispatchThreadId)
{
    ScenePathTracePush push = withTextureFeedbackSampling(getConstants<ScenePathTracePush>(), dispatchThreadId.xy);
    uint2 pixel = dispatchThreadId.xy;
    uint samples = clamp(push.samples, 1u, 16u);
    uint2 outputPixel = pixel;
    uint seed = 0u;

#if SHARC_UPDATE
    // Sparse update: one random sample per stride x stride block of pixels,
    // with coverage distributed over time through the jitter and frame index.
    ScenePathTraceCacheParams cacheParams = scenePathCacheParams()[0];
    uint stride = max(cacheParams.sharcUpdateStride, 1u);
    if (pixel.x >= (push.width + stride - 1u) / stride || pixel.y >= (push.height + stride - 1u) / stride) {
        return;
    }
    seed = hash(
        pixel.x +
        pixel.y * push.width +
        (cacheParams.frameIndex + 1u) * 0x9e3779b9u);
    float2 updateJitter = float2(rand(seed), rand(seed));
    float2 samplePixel = (float2(pixel) + updateJitter) * float(stride);
    if (samplePixel.x >= float(push.width) || samplePixel.y >= float(push.height)) {
        return;
    }
    samples = 1u;
#else
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }
    seed = hash(
        pixel.x +
        pixel.y * push.width +
        (push.sampleFrame + 1u) * 0x9e3779b9u);
    float2 samplePixel = float2(pixel);
#endif

#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
    DLSSRRGuideData guides = makeDefaultDlssRrGuideData(push);
    float firstSampleSpecularHitDistance = 0.0;
#endif
    PathTraceCacheContext cache = makeCacheContext();

    float3 color = float3(0.0, 0.0, 0.0);
    for (uint sampleIndex = 0u; sampleIndex < samples; ++sampleIndex) {
#if SHARC_UPDATE
        float2 jitter = float2(0.0, 0.0);
#else
#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
        float2 jitter = float2(0.0, 0.0);
        if (kStandardPathGuideEnabled) {
            jitter = float2(0.5, 0.5) + float2(push.jitterOffsetX, push.jitterOffsetY);
        }
        if (!kStandardPathGuideEnabled) {
            jitter = push.temporalJitter != 0u
            ? float2(0.5, 0.5) + float2(push.jitterOffsetX, push.jitterOffsetY)
            : (samples == 1u ? float2(0.5, 0.5) : float2(rand(seed), rand(seed)));
        }
#else
        float2 jitter = push.temporalJitter != 0u
            ? float2(0.5, 0.5) + float2(push.jitterOffsetX, push.jitterOffsetY)
            : (samples == 1u ? float2(0.5, 0.5) : float2(rand(seed), rand(seed)));
#endif
#endif
#if !SHARC_UPDATE
        samplePixel = float2(outputPixel) + jitter;
#endif

        Ray ray;
        ray.origin = rayOriginFromPixel(samplePixel, push);
        ray.direction = rayDirectionFromPixel(samplePixel, push);
        RayCone rayCone = primaryRayConeFromPixel(samplePixel, push);
        float ignoredSpecularHitDistance;
        Metallic.Atmosphere::AtmosphereSegment primaryAerial;
        bool primaryFound;
        HitInfo primaryHit;
        color += pathTrace(ray, rayCone, push, cache, seed, ignoredSpecularHitDistance, primaryAerial, primaryFound, primaryHit);
#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
        if (kStandardPathGuideEnabled) {
        if (sampleIndex == 0u) {
            firstSampleSpecularHitDistance = ignoredSpecularHitDistance;
            guides = evaluateStandardDlssRrGuidesFromPrimaryHit(
                ray,
                rayCone,
                float2(pixel) + float2(0.5, 0.5),
                push,
                seed,
                primaryFound,
                primaryHit);
            guides.specularHitDistance = firstSampleSpecularHitDistance;
        }
        }
#endif
    }
#if SHARC_UPDATE
    // Cache update passes produce no image output.
    return;
#endif
    color /= float(samples);

#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
    if (kStandardPathGuideEnabled) {
    color = max(color, float3(0.0, 0.0, 0.0));

    if (push.enableAccumulation != 0u) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }

    sceneOutput()[pixel] = float4(color * (push.outputLinear != 0u ? 1.0 : lightingExposure(sceneLights())), 1.0);
    writeDlssRrGuides(pixel, guides, push);
    }
    if (!kStandardPathGuideEnabled) {
#endif
    if (push.outputLinear == 0u) {
        color = Metallic.WorkingColor::toLinearRec709(color);
        color *= lightingExposure(sceneLights());
        color = color / (color + float3(1.0, 1.0, 1.0));
        color = pow(max(color, float3(0.0, 0.0, 0.0)), 1.0 / 2.2);
        color = saturate(color);
    }

    if (push.enableAccumulation != 0u) {
        color = accumulateStreamPathTrace(pixel, color, push);
    }

    sceneOutput()[pixel] = float4(color, 1.0);
#if METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION
    }
#endif
}
} // namespace Metallic.ScenePathTracing
