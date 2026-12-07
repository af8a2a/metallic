implementing OpenPBRPathTracing;

import Core;
import PathDiagnostics;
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
import OpenPBR;
import OpenPBRClosure;
import OpenPBRSurface;
import SceneSurfaceMaterial;
import SurfaceLighting;
import SceneRayTraversal;
import ScenePathCache;
import SHARC;
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
using Metallic.ScenePathTracing;
using Metallic.SHARC;

namespace Metallic.OpenPBRPathTracing
{
// OpenPBR keeps the two native BSDF components through direct lighting and
// continuation. Sampling still uses the complete mixture PDF.
public OpenPBRDiffuseSpecular openPbrSelectComponents(OpenPBRDiffuseSpecular value, uint replacedMask)
{
    if (replacedMask & 1u) { value.diffuse = float3(0); }
    if (replacedMask & 2u) { value.specular = float3(0); }
    return value;
}

// PathSurfaceLights samples two celestial sources and one local source. Keep
// their factors separate to preserve the original multiplication order when
// visibility is evaluated after the prepared BSDF's last use.
public static const uint kOpenPBRPathDirectLightCount = kCelestialLightCount + 1u;

public struct OpenPBRDirectLight
{
    public SurfaceLightSample light;
    public OpenPBRDiffuseSpecular weight;
};

public struct OpenPBRDirectLighting
{
    public OpenPBRDirectLight samples[kOpenPBRPathDirectLightCount];
    public uint activeMask;
};

public OpenPBRDirectLighting openPbrPrepareDirectAndEnvComponents(
    SceneOpenPBRPreparedClosure prepared,
    inout PathSurfaceLights lights,
    uint replacedMask,
    ScenePathTracePush push,
    inout uint seed,
    out bool sampledEnvironment,
    out EnvironmentLightSample envSample,
    out float envBsdfPdf,
    out OpenPBRDiffuseSpecular envComponents)
{
    OpenPBRDirectLighting result = (OpenPBRDirectLighting)0;
    uint count = lights.count();
    uint candidateMask = 0u;
    [loop]
    for (uint index = 0u; index < kOpenPBRPathDirectLightCount; ++index) {
        if (index >= count) { break; }
        SurfaceLightSample light = lights.sample(index);
        if (light.inverseSourcePdf <= 0.0) { continue; }
        result.samples[index].light = light;
        candidateMask |= 1u << index;
    }
    seed = lights.seed;
    bool directLightingEnabled = !openPbrDebugFlag(push, kOpenPBRDebugDisableDirectLighting);
    envSample = (EnvironmentLightSample)0;
    sampledEnvironment = directLightingEnabled && sampleEnvironmentLight(push, seed, envSample);
    envBsdfPdf = 0.0;
    envComponents = openPBRMakeZeroDiffuseSpecular();
    if (sampledEnvironment) {
        candidateMask |= 1u << kOpenPBRPathDirectLightCount;
        envBsdfPdf = prepared.pdf(envSample.direction);
    }

    // Evaluate all direct + environment NEE candidates through ONE non-unrolled
    // call site so Slang emits a single copy of openPBREval instead of 4x inlined copies.
    [loop]
    for (uint slot = 0u; slot <= kOpenPBRPathDirectLightCount; ++slot) {
        if ((candidateMask & (1u << slot)) == 0u) { continue; }
        float3 direction = slot < kOpenPBRPathDirectLightCount
            ? result.samples[slot].light.direction
            : envSample.direction;
        OpenPBRDiffuseSpecular weight = openPbrSelectComponents(
            prepared.evalProjectedComponents(direction), replacedMask);
        if (slot < kOpenPBRPathDirectLightCount) {
            float3 contribution = openPBRGetSumOfDiffuseSpecular(weight) * result.samples[slot].light.illuminance;
            if (max(contribution.x, max(contribution.y, contribution.z)) <= 0.0) { continue; }
            result.samples[slot].weight = weight;
            result.activeMask |= 1u << slot;
        } else {
            envComponents = weight;
        }
    }
    return result;
}

public OpenPBRDiffuseSpecular openPbrResolveDirectComponents(
    OpenPBRDirectLighting lighting, PathSurfaceLights lights
#if METALLIC_PT_PATH_DIAGNOSTICS
    , uint diagnosticRow = 0xffffffffu, uint diagnosticDepth = 0u
#endif
)
{
    OpenPBRDiffuseSpecular result = openPBRMakeZeroDiffuseSpecular();
    [loop]
    for (uint index = 0u; index < kOpenPBRPathDirectLightCount; ++index) {
        if ((lighting.activeMask & (1u << index)) == 0u) { continue; }
        SurfaceLightSample light = lighting.samples[index].light;
#if METALLIC_PT_PATH_DIAGNOSTICS
        float3 visibility = lights.visibility(light);
        float3 incident = light.illuminance * visibility * light.inverseSourcePdf;
        Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 23u + 3u * index, float4(light.direction, light.distance));
        Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 24u + 3u * index, float4(visibility, asfloat(light.source)));
        Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 25u + 3u * index, float4(openPBRGetSumOfDiffuseSpecular(openPBRScaleDiffuseSpecular(lighting.samples[index].weight, incident)), light.inverseSourcePdf));
#else
        float3 incident = light.illuminance * lights.visibility(light) * light.inverseSourcePdf;
#endif
        result = openPBRAddDiffuseSpecular(result, openPBRScaleDiffuseSpecular(lighting.samples[index].weight, incident));
    }
    return result;
}

public OpenPBRDiffuseSpecular openPbrResolveDirectAndEnvComponents(
    OpenPBRDirectLighting lighting,
    PathSurfaceLights lights,
    bool evaluateEnvironmentShadow,
    float3 envLightDirection,
    out float3 envShadowTransmittance
#if METALLIC_PT_PATH_DIAGNOSTICS
    , uint diagnosticRow = 0xffffffffu, uint diagnosticDepth = 0u
#endif
)
{
    OpenPBRDiffuseSpecular result = openPBRMakeZeroDiffuseSpecular();
    envShadowTransmittance = float3(0.0, 0.0, 0.0);
    // Resolve direct-light and environment shadows through ONE non-unrolled
    // call site so Slang emits a single copy of openPbrShadowTransmittance.
    [loop]
    for (uint slot = 0u; slot <= kOpenPBRPathDirectLightCount; ++slot) {
        bool isEnv = slot == kOpenPBRPathDirectLightCount;
        if (!isEnv && (lighting.activeMask & (1u << slot)) == 0u) { continue; }
        if (isEnv && !evaluateEnvironmentShadow) { continue; }

        SurfaceLightSample light = (SurfaceLightSample)0;
        float3 direction = envLightDirection;
        float distance = 10000.0;
        bool traceNeeded = true;
        if (!isEnv) {
            light = lighting.samples[slot].light;
            direction = light.direction;
            if ((light.source & kCelestialSourceBit) != 0u &&
                !celestialLightCastsShadow(resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
                    getSceneEnvironmentResources().celestialLights),
                    light.source & ~kCelestialSourceBit)) {
                traceNeeded = false;
            }
        }
        float3 origin = offsetRay(lights.hit.position, openPbrRayOffsetNormal(direction, lights.hit.geometryNormal));
        if (!isEnv) {
            distance = max(light.distance - length(origin - lights.hit.position), 0.0);
        }

        float3 visibility = float3(1.0);
        if (traceNeeded && !openPbrDebugFlag(lights.push, kOpenPBRDebugDisableShadows)) {
            OpenPBRInteriorStack shadowStack = lights.interiorStack;
            if (lights.transmittingSurface &&
                dot(lights.viewDirection, lights.hit.geometryNormal) * dot(direction, lights.hit.geometryNormal) < 0.0) {
                if (lights.hit.frontFace) { openPbrInteriorStackPush(shadowStack, lights.hit.materialIndex, lights.surfaceIor); }
                else { openPbrInteriorStackPopMaterial(shadowStack, lights.hit.materialIndex); }
            }
#if !(defined(METALLIC_SCENE_STRICT_OPAQUE_SHADOWS) && METALLIC_SCENE_STRICT_OPAQUE_SHADOWS && !METALLIC_PT_RAY_PIPELINE && !METALLIC_REALTIME_DEFERRED)
            if (isEnv && openPbrDebugFlag(lights.push, kOpenPBRDebugUseOpaqueShadows)) {
                visibility = traceShadow(origin, direction, distance, lights.push) ? float3(0.0) : float3(1.0);
            } else
#endif
            {
                visibility = openPbrShadowTransmittance(origin, direction, distance, shadowStack, lights.push);
            }
        }

        if (!isEnv) {
            float3 incident = light.illuminance * visibility * light.inverseSourcePdf;
#if METALLIC_PT_PATH_DIAGNOSTICS
            Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 23u + 3u * slot, float4(light.direction, light.distance));
            Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 24u + 3u * slot, float4(visibility, asfloat(light.source)));
            Metallic.PathDiagnostics.vertex(diagnosticRow, diagnosticDepth, 25u + 3u * slot, float4(openPBRGetSumOfDiffuseSpecular(openPBRScaleDiffuseSpecular(lighting.samples[slot].weight, incident)), light.inverseSourcePdf));
#endif
            result = openPBRAddDiffuseSpecular(result, openPBRScaleDiffuseSpecular(lighting.samples[slot].weight, incident));
        } else {
            envShadowTransmittance = visibility;
        }
    }
    return result;
}

#if (SHARC_UPDATE || SHARC_QUERY)
// Independent half-tables in the existing allocation: diffuse outgoing radiance
// and directional specular outgoing radiance, both in scene-linear units.
// No changes to SHaRC's vendor key format or the standard-material cache.
// OpenPBR resolve disables adjacent-level reprojection: these are opaque keys.
public static const uint kOpenPBRCacheTrackedVertices = 2u;

public struct OpenPBRCacheAddress
{
    public uint64_t diffuse;
    public uint64_t specular;
    public uint eligibleMask;
    public uint absentMask;
};

public struct OpenPBRCacheContext
{
    public SHARCParameters sharc;
#if SHARC_UPDATE
    public uint2 indices[kOpenPBRCacheTrackedVertices];
    public OpenPBRDiffuseSpecular weights[kOpenPBRCacheTrackedVertices];
    public uint count;
#endif
};

public OpenPBRCacheContext makeOpenPbrCacheContext()
{
    OpenPBRCacheContext result;
    result.sharc = makeDefaultSharcParameters();
#if SHARC_UPDATE
    result.count = 0u;
#endif
    return result;
}

public OpenPBRCacheContext makeOpenPbrPathCacheContext()
{
#if METALLIC_PT_CACHE_QUERY_SPECIALIZATION || METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION
    OpenPBRCacheContext result = { makeSelectedSharcParameters(openPbrCacheQueryActive()) };
    return result;
#else
    return makeOpenPbrCacheContext();
#endif
}

public uint openPbrCacheDirectionBin(float3 direction, uint resolution)
{
    float3 n = direction / max(dot(abs(direction), float3(1)), 1e-8);
    float2 p = n.xy;
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    }
    uint2 cell = min(uint2(saturate(p * 0.5 + 0.5) * float(resolution)), resolution - 1u);
    return cell.x + cell.y * resolution;
}

public uint64_t openPbrCacheMixKey(uint64_t value)
{
    value = (value ^ (value >> 30)) * uint64_t(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * uint64_t(0x94d049bb133111eb);
    return (value ^ (value >> 31)) | uint64_t(1); // Never the empty key (zero).
}

public OpenPBRCacheAddress openPbrCacheAddress(OpenPBRCacheContext cache, HitInfo hit,
    OpenPBRResolvedInputs inputs, OpenPBRMaterialParameters material, OpenPBRInteriorStack interiorStack, float3 wo)
{
    OpenPBRCacheAddress address = (OpenPBRCacheAddress)0;
    // Media and layered/transmitting closures continue exact transport. Sharp
    // dielectric surfaces can still cache their diffuse component independently.
    bool eligible = interiorStack.count == 0u && material.textureParams.w < 0.5 && material.emissive.w == 0.0 &&
        inputs.geometry_opacity >= 0.999 && inputs.emission_luminance <= 0.0 &&
        inputs.transmission_weight <= 0.001 && inputs.subsurface_weight <= 0.001 &&
        inputs.coat_weight <= 0.001 && inputs.fuzz_weight <= 0.001 && inputs.thin_film_weight <= 0.001 &&
        abs(inputs.specular_roughness_anisotropy) <= 0.001;
    if (!eligible) { return address; }
    // Pure metal has no diffuse lobe. All other components must either hit a
    // cache entry or be traced; low amplitude alone never counts as a cache hit.
    if (inputs.base_metalness == 1.0) { address.absentMask = 1u; }
    address.eligibleMask = address.absentMask == 0u ? 1u : 0u;
    if (inputs.specular_roughness >= max(scenePathCacheParams()[0].sharcMinRoughness, 0.2)) {
        address.eligibleMask |= 2u;
    }
    address.eligibleMask &= scenePathCacheParams()[0].sharcLobeMask;
    if (address.eligibleMask == 0u) { return address; }
    uint64_t spatial = hashGridComputeSpatialHash(hit.position, hit.geometryNormal, cache.sharc.hashGridParameters);
    // Distinguish materials, shading normals and local textured parameters so
    // neighboring surfaces cannot share a bright lobe solely by voxel position.
    uint normal = openPbrCacheDirectionBin(inputs.geometry_basis.n, 64u);
    uint3 color = uint3(saturate(inputs.base_color) * 31.0 + 0.5);
    uint materialClass = color.x | (color.y << 5) | (color.z << 10) |
        (uint(saturate(inputs.base_metalness) * 31.0 + 0.5) << 15) |
        (uint(saturate(inputs.specular_roughness) * 31.0 + 0.5) << 20);
    uint64_t surface = openPbrCacheMixKey(spatial ^ (uint64_t(hit.materialIndex) << 32));
    surface = openPbrCacheMixKey(surface ^ (uint64_t(materialClass) << 12) ^ uint64_t(normal));
    address.diffuse = openPbrCacheMixKey(surface ^ uint64_t(0x243f6a8885a308d3));
    // Angular cells shrink with the specular lobe. Roughness is already in the
    // surface key; include resolution explicitly at quantization boundaries.
    if (address.eligibleMask & 2u) {
        uint resolution = uint(clamp(ceil(4.0 / max(inputs.specular_roughness * inputs.specular_roughness, 0.0625)), 4.0, 64.0));
        uint direction = openPbrCacheDirectionBin(wo, resolution) | (resolution << 16);
        address.specular = openPbrCacheMixKey(surface ^ uint64_t(direction) ^ uint64_t(0x13198a2e03707344));
    }
    return address;
}

public uint openPbrCacheBaseSlot(OpenPBRCacheContext cache, uint64_t key, uint component)
{
    uint capacity = cache.sharc.hashGridData.capacity / 2u;
    return component * capacity + hashGridGetBaseSlot(key, capacity);
}

public bool openPbrCacheFind(OpenPBRCacheContext cache, uint64_t key, uint component, out float3 radiance)
{
    radiance = float3(0);
    uint index, bucketOffset;
    if (!hashGridFind(cache.sharc.hashGridData, key, openPbrCacheBaseSlot(cache, key, component),
        kHashGridHashMapBucketSize, index, bucketOffset)) { return false; }
    SHARCVoxelData data = sharcGetVoxelData(cache.sharc.resolvedBuffer, index);
    // A directional bin needs multiple independent samples before reuse.
    if (data.accumulatedSampleNum < (component == 0u ? 2.0 : 8.0) || data.accumulatedFrameNum < 2u) { return false; }
    radiance = data.accumulatedRadiance.radiance;
    return true;
}

public bool openPbrCacheCanQuery(OpenPBRCacheContext cache, HitInfo hit, RayCone cone,
    uint depth, bool previousScatterDelta)
{
    if (depth < max(scenePathCacheParams()[0].sharcQueryMinDepth, 1u) || previousScatterDelta) { return false; }
    uint level = hashGridGetLevel(hit.position, cache.sharc.hashGridParameters);
    float voxelSize = hashGridGetVoxelSize(level, cache.sharc.hashGridParameters);
    if (hit.t <= voxelSize * sqrt(3.0) || cone.width <= voxelSize) { return false; }
    return true;
}

// Call only after openPbrCacheCanQuery; rejected query paths need no address.
public uint openPbrCacheQuery(OpenPBRCacheContext cache, OpenPBRCacheAddress address, out float3 radiance)
{
    radiance = float3(0);
    if (address.eligibleMask == 0u) { return 0u; }
    uint mask = 0u;
    float3 value;
    if ((address.eligibleMask & 1u) && openPbrCacheFind(cache, address.diffuse, 0u, value)) {
        radiance += value;
        mask |= 1u;
    }
    if ((address.eligibleMask & 2u) && openPbrCacheFind(cache, address.specular, 1u, value)) {
        radiance += value;
        mask |= 2u;
    }
    return mask;
}

// Count each registered component once. Every later light/miss contributes to
// that sample with its own first-vertex component weight, then total BSDF weights.
public void openPbrCacheAddLighting(inout OpenPBRCacheContext cache, float3 lighting)
{
#if SHARC_UPDATE
    for (uint i = 0u; i < cache.count; ++i) {
        if (cache.indices[i].x != kHashGridInvalidCacheIndex) {
            sharcAddVoxelData(cache.sharc, cache.indices[i].x, lighting, cache.weights[i].diffuse, 0u);
        }
        if (cache.indices[i].y != kHashGridInvalidCacheIndex) {
            sharcAddVoxelData(cache.sharc, cache.indices[i].y, lighting, cache.weights[i].specular, 0u);
        }
    }
#endif
}

public void openPbrCacheSetThroughput(inout OpenPBRCacheContext cache, float3 throughput)
{
#if SHARC_UPDATE
    for (uint i = 0u; i < cache.count; ++i) {
        cache.weights[i] = openPBRScaleDiffuseSpecular(cache.weights[i], throughput);
    }
#endif
}

public bool openPbrCacheRecordHit(inout OpenPBRCacheContext cache, OpenPBRCacheAddress address,
    OpenPBRDiffuseSpecular lighting, float3 emission)
{
#if SHARC_UPDATE
    openPbrCacheAddLighting(cache, openPBRGetSumOfDiffuseSpecular(lighting) + emission);
    if (cache.count >= kOpenPBRCacheTrackedVertices || address.eligibleMask == 0u) { return false; }
    uint2 indices = uint2(kHashGridInvalidCacheIndex);
    uint bucketOffset;
    if ((address.eligibleMask & 1u) && hashGridInsert(cache.sharc.hashGridData, address.diffuse,
        openPbrCacheBaseSlot(cache, address.diffuse, 0u), kHashGridHashMapBucketSize, indices.x, bucketOffset)) {
        sharcAddVoxelData(cache.sharc, indices.x, lighting.diffuse, float3(1), 1u);
    }
    if ((address.eligibleMask & 2u) && hashGridInsert(cache.sharc.hashGridData, address.specular,
        openPbrCacheBaseSlot(cache, address.specular, 1u), kHashGridHashMapBucketSize, indices.y, bucketOffset)) {
        sharcAddVoxelData(cache.sharc, indices.y, lighting.specular, float3(1), 1u);
    }
    if (all(indices == uint2(kHashGridInvalidCacheIndex))) { return false; }
    cache.indices[cache.count] = indices;
    cache.weights[cache.count] = openPBRMakeZeroDiffuseSpecular();
    ++cache.count;
    return true;
#else
    return false;
#endif
}

public void openPbrCacheScatter(inout OpenPBRCacheContext cache, OpenPBRDiffuseSpecular weight, bool registered)
{
#if SHARC_UPDATE
    openPbrCacheSetThroughput(cache, openPBRGetSumOfDiffuseSpecular(weight));
    if (registered) { cache.weights[cache.count - 1u] = weight; }
    // Full suffixes stay attached to the first two registered vertices. Never
    // drop their tail when the tracking budget is full or a bootstrap misses.
#endif
}
#endif
} // namespace Metallic.OpenPBRPathTracing
