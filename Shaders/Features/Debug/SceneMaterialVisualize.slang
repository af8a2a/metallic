#language slang 2026
module SceneMaterialVisualize;
import Core;
import Material;
import MaterialTextureDecode;
import AlphaCoverage;
import OpenPBRMaterialParameters;
import ScenePathTypes;
import SceneSurface;
import StreamTextureSampling;
import StreamRayGeometry;
using Metallic;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.StreamGeometry;

#define gScene resolveAccelerationStructure(getResourceParameters<SceneResourceParameters>().scene)

static const uint kModeMaterial = 0u;
static const uint kModeBaseColor = 1u;
static const uint kModeNormal = 2u;
static const uint kModeRoughness = 3u;
static const uint kModeMetallic = 4u;
static const uint kModeAo = 5u;
static const uint kModeGeometryNormal = 6u;
static const uint kModeVertexNormal = 7u;
static const uint kModeNormalTexture = 8u;
static const uint kModeTangent = 9u;
static const uint kModeBitangent = 10u;
static const uint kModeNRDNormalRoughness = 11u;
static const uint kModeNormalDeviation = 12u;

struct SceneMaterialVisualizationPush
{
    uint width;
    uint height;
    uint mode;
    uint materialTextureCount;
    float bitangentFlip;
};

float3 packNrdNormalRoughnessForDisplay(float3 normal, float roughness)
{
    float3 n = safeNormalize(normal, float3(0.0, 1.0, 0.0));
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 0.000001);

    float3 packed;
    packed.y = n.y * 0.5 + 0.5;
    packed.x = n.x * 0.5 + packed.y;
    packed.y -= n.x * 0.5;

    roughness = max(saturate(roughness), 1.5 / 512.0);
    float signedRoughness = n.z < 0.0 ? -roughness : roughness;
    packed.z = signedRoughness * 0.5 + 0.5;
    return saturate(packed);
}

bool hasMaterialTexture(MaterialTextureInfo textureInfo, uint materialTextureCount)
{
    return textureInfo.textureIndex != kInvalidMaterialTextureIndex &&
        textureInfo.textureIndex < materialTextureCount;
}

float4 loadMaterialTexture(
    MaterialTextureInfo textureInfo,
    float2 uv,
    float4 fallback,
    uint materialTextureCount)
{
    if (!hasMaterialTexture(textureInfo, materialTextureCount)) {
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

bool alphaMaskAcceptsCandidate(uint instanceIndex, uint clusterId, uint primitiveIndex, float2 bary, uint materialTextureCount)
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
    // Initialize the resource before branching: a buffer-valued phi with an
    // undefined legacy arm requires VariablePointersStorageBuffer in SPIR-V.
    program.inputs = sceneMaterialValues();
    bool custom = material.attenuationColor.w > 0.5;
    bool needsAlpha = !custom || program.usesBaseAlpha(coverageInstanceRef(materialIndex));
    if (needsAlpha && hasMaterialTexture(material.baseColorTexture, materialTextureCount)) {
        uint texIndex = material.baseColorTexture.textureIndex;
        requestStreamTextureMip0(sceneTextureSamplingMetadata(), sceneTextureDemandMip(), sceneTextureDemandHits(), texIndex);
        uint mip = uint(ceil(streamTextureSamplingFloor(sceneTextureSamplingMetadata(), texIndex)));
        context.baseAlpha *= sampleAlphaCoverage(sceneMaterialTexture(texIndex), transformMaterialUv(material.baseColorTexture, context.uv), mip);
    }
    return custom
        ? program.evaluateCoverage(context, coverageInstanceRef(materialIndex)).accepted
        : coverageFromOpacity(context, context.baseAlpha).accepted;
}

bool traceClosest(Ray ray, ViewConstants view, SceneMaterialVisualizationPush push, out HitInfo hit)
{
    hit = HitInfo();
    RayDesc desc;
    desc.Origin = ray.origin;
    desc.Direction = ray.direction;
    desc.TMin = max(view.current.clipOrtho.x, 0.0001);
    desc.TMax = max(view.current.clipOrtho.y, desc.TMin + 0.0001);
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> query;
    query.TraceRayInline(gScene, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, desc);
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) { continue; }
        if (alphaMaskAcceptsCandidate(query.CandidateInstanceID(), uint(query.CandidateClusterID()),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), push.materialTextureCount)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT &&
        streamRaySurface(query.CommittedInstanceID(), uint(query.CommittedClusterID()),
            query.CommittedPrimitiveIndex(), query.CommittedTriangleBarycentrics(), ray,
            query.CommittedRayT(), push.bitangentFlip, hit);
}

float3 visualizeHit(HitInfo hit, SceneMaterialVisualizationPush push)
{
    OpenPBRMaterialParameters material = loadSceneOpenPBRMaterial(hit.materialIndex);
    switch (push.mode) {
    case kModeBaseColor: {
        float4 baseColorSample = loadMaterialTexture(material.baseColorTexture, hit.texcoord, float4(1.0), push.materialTextureCount);
        return saturate(Metallic.WorkingColor::toLinearRec709(materialTextureModulate(material.baseColor.rgb, baseColorSample.rgb, material.baseColorTexture.transform0.w)));
    }
    case kModeNormal: {
        float4 normalSample = loadMaterialTexture(material.normalTexture, hit.texcoord, float4(0.5, 0.5, 1.0, 1.0), push.materialTextureCount);
        return saturate(applyNormalMap(hit.normal, hit.geometryNormal, hit.tangent, hit.bitangent, normalSample, material.textureParams.x) * 0.5 + 0.5);
    }
    case kModeGeometryNormal:
        return saturate(hit.geometryNormal * 0.5 + 0.5);
    case kModeVertexNormal:
        return saturate(hit.normal * 0.5 + 0.5);
    case kModeNormalTexture:
        return saturate(loadMaterialTexture(material.normalTexture, hit.texcoord, float4(0.5, 0.5, 1.0, 1.0), push.materialTextureCount).rgb);
    case kModeTangent:
        return saturate(safeNormalize(hit.tangent.xyz, float3(1.0, 0.0, 0.0)) * 0.5 + 0.5);
    case kModeBitangent:
        return saturate(safeNormalize(hit.bitangent, float3(0.0, 1.0, 0.0)) * 0.5 + 0.5);
    case kModeNRDNormalRoughness: {
        float4 normalSample = loadMaterialTexture(material.normalTexture, hit.texcoord, float4(0.5, 0.5, 1.0, 1.0), push.materialTextureCount);
        float4 mrSample = loadMaterialTexture(material.metallicRoughnessTexture, hit.texcoord, float4(1.0), push.materialTextureCount);
        float3 normal = applyNormalMap(hit.normal, hit.geometryNormal, hit.tangent, hit.bitangent, normalSample, material.textureParams.x);
        return packNrdNormalRoughnessForDisplay(normal, saturate(material.params.y * mrSample.g));
    }
    case kModeNormalDeviation: {
        float normalDot = abs(dot(safeNormalize(hit.normal, hit.geometryNormal), safeNormalize(hit.geometryNormal, hit.normal)));
        float deviation = saturate(acos(clamp(normalDot, -1.0, 1.0)) / 0.7853981633974483);
        return lerp(float3(0.02, 0.14, 0.03), float3(1.0, 0.08, 0.02), deviation);
    }
    case kModeRoughness: {
        float4 mrSample = loadMaterialTexture(material.metallicRoughnessTexture, hit.texcoord, float4(1.0), push.materialTextureCount);
        return float3(saturate(material.params.y * mrSample.g));
    }
    case kModeMetallic: {
        float4 mrSample = loadMaterialTexture(material.metallicRoughnessTexture, hit.texcoord, float4(1.0), push.materialTextureCount);
        return float3(saturate(material.params.x * mrSample.b));
    }
    case kModeAo: {
        float4 aoSample = loadMaterialTexture(material.occlusionTexture, hit.texcoord, float4(1.0), push.materialTextureCount);
        return float3(lerp(1.0, saturate(aoSample.r), saturate(material.textureParams.y)));
    }
    default:
        return debugHashColor(hit.materialIndex + 1u);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void sceneMaterialVisualizeMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    SceneMaterialVisualizationPush push = getConstants<SceneMaterialVisualizationPush>();
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) {
        return;
    }

    ViewConstants view = sceneView();
    float2 pixelCenter = float2(pixel) + 0.5;
    Ray ray;
    ray.origin = rayOriginFromPixel(pixelCenter, view);
    ray.direction = rayDirectionFromPixel(pixelCenter, view);

    HitInfo hit;
    float3 color = traceClosest(ray, view, push, hit)
        ? visualizeHit(hit, push)
        : float3(0.010, 0.012, 0.016);

    sceneOutput()[pixel] = float4(color, 1.0);
}
