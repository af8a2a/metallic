#language slang 2026
implementing SceneRTXDI;

import Core;
import MaterialTextureDecode;
import AlphaCoverage;
import Material;
import OpenPBRMaterialParameters;
import StreamTextureSampling;
import ScenePathTypes;
import SceneSurface;
import StreamRayGeometry;
using Metallic;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.StreamGeometry;

#define gScene resolveAccelerationStructure(getResourceParameters<SceneResourceParameters>().scene)

bool hasMaterialTexture(MaterialTextureInfo textureInfo, SceneRTXDIPush push)
{
    return textureInfo.textureIndex != kInvalidMaterialTextureIndex &&
        textureInfo.textureIndex < push.materialTextureCount;
}

float4 loadMaterialTexture(
    MaterialTextureInfo textureInfo,
    float2 uv,
    float4 fallback,
    SceneRTXDIPush push)
{
    if (!hasMaterialTexture(textureInfo, push)) {
        return fallback;
    }
    uint width = 1u, height = 1u, mipCount = 0u;
    uint textureIndex = textureInfo.textureIndex;
    requestStreamTextureMip0(sceneTextureSamplingMetadata(), sceneTextureDemandMip(), sceneTextureDemandHits(), textureIndex);
    uint mip = uint(ceil(streamTextureSamplingFloor(sceneTextureSamplingMetadata(), textureIndex)));
    sceneMaterialTexture(textureIndex).GetDimensions(mip, width, height, mipCount);
    if (width == 0u || height == 0u) {
        return fallback;
    }
    float2 wrappedUv = frac(transformMaterialUv(textureInfo, uv));
    uint2 texel = min(uint2(wrappedUv * float2(width, height)), uint2(width - 1u, height - 1u));
    return decodeMaterialTextureSample(sceneMaterialTexture(textureIndex).Load(int3(texel, mip)), textureInfo.transform0.w);
}

bool alphaMaskAcceptsCandidate(uint instanceIndex, uint clusterId, uint primitiveIndex, float2 bary, SceneRTXDIPush push)
{
    uint materialIndex;
    if (!streamRayMaterialIndex(instanceIndex, materialIndex)) {
        return false;
    }
    OpenPBRMaterialParameters material = loadSceneOpenPBRMaterial(materialIndex);
    bool blend = abs(material.textureParams.w - 2.0) < 0.25;
    if (!blend && abs(material.textureParams.w - 1.0) > 0.25) {
        return true;
    }
    CoverageContext context;
    context.uv = streamRayTexcoord(clusterId, primitiveIndex, bary);
    context.baseAlpha = material.baseColor.a;
    context.cutoff = material.params.z;
    context.alphaMode = material.textureParams.w;
    CoverageProgram program;
    // Keep the buffer out of branch phis (no VariablePointersStorageBuffer).
    program.inputs = sceneMaterialValues();
    bool custom = material.attenuationColor.w > 0.5;
    bool needsAlpha = !custom || program.usesBaseAlpha(coverageInstanceRef(materialIndex));
    if (needsAlpha && hasMaterialTexture(material.baseColorTexture, push)) {
        uint texIndex = material.baseColorTexture.textureIndex;
        requestStreamTextureMip0(sceneTextureSamplingMetadata(), sceneTextureDemandMip(), sceneTextureDemandHits(), texIndex);
        uint mip = uint(ceil(streamTextureSamplingFloor(sceneTextureSamplingMetadata(), texIndex)));
        context.baseAlpha *= sampleAlphaCoverage(sceneMaterialTexture(texIndex), transformMaterialUv(material.baseColorTexture, context.uv), mip);
    }
    return custom
        ? program.evaluateCoverage(context, coverageInstanceRef(materialIndex)).accepted
        : coverageFromOpacity(context, context.baseAlpha).accepted;
}

bool traceClosest(Ray ray, float tMin, float tMax, SceneRTXDIPush push, out HitInfo hit)
{
    hit = HitInfo();
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.Direction = ray.direction;
    desc.TMin = max(tMin, 0.0001);
    desc.TMax = max(tMax, desc.TMin + 0.0001);
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(gScene, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, desc);
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) { continue; }
        if (alphaMaskAcceptsCandidate(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), push)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT &&
        streamRaySurface(query.CommittedInstanceID(), uint(query.CommittedClusterID()),
            query.CommittedPrimitiveIndex(), query.CommittedTriangleBarycentrics(), ray,
            query.CommittedRayT(), push.bitangentFlip, hit);
}

bool traceShadow(float3 origin, float3 direction, float maxDistance, SceneRTXDIPush push)
{
    RayDesc desc;
    desc.Origin = origin;
    desc.Direction = direction;
    desc.TMin = 0.001;
    desc.TMax = max(maxDistance, 0.0011);
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(gScene, RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff, desc);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            alphaMaskAcceptsCandidate(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), push)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

Surface makeSurface(HitInfo hit, Ray ray, SceneRTXDIPush push)
{
    OpenPBRMaterialParameters material = loadSceneOpenPBRMaterial(hit.materialIndex);
    float4 baseColorSample = loadMaterialTexture(material.baseColorTexture, hit.texcoord, float4(1.0), push);
    float4 metallicRoughnessSample = loadMaterialTexture(material.metallicRoughnessTexture, hit.texcoord, float4(1.0), push);
    float4 normalSample = loadMaterialTexture(material.normalTexture, hit.texcoord, float4(0.5, 0.5, 1.0, 1.0), push);
    float4 emissiveSample = loadMaterialTexture(material.emissiveTexture, hit.texcoord, float4(1.0), push);

    Surface surface;
    surface.position = hit.position;
    surface.geometryNormal = hit.geometryNormal;
    surface.normal = faceForwardShadingNormal(
        applyNormalMap(hit.normal, hit.geometryNormal, hit.tangent, hit.bitangent, normalSample, material.textureParams.x),
        surface.geometryNormal,
        ray.direction);
    surface.viewDirection = -ray.direction;
    surface.baseColor = saturate(materialTextureModulate(material.baseColor.rgb, baseColorSample.rgb, material.baseColorTexture.transform0.w));
    surface.metalness = saturate(material.params.x * metallicRoughnessSample.b);
    surface.roughness = clamp(material.params.y * metallicRoughnessSample.g, 0.03, 1.0);
    surface.diffuseAlbedo = surface.baseColor * (1.0 - surface.metalness);
    surface.specularF0 = lerp(float3(0.04, 0.04, 0.04), surface.baseColor, surface.metalness);
    surface.emissive = max(materialTextureModulate(material.emissive.rgb, emissiveSample.rgb, material.emissiveTexture.transform0.w), 0.0);
    return surface;
}
