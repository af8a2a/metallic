#language slang 2026
module VisibilityBufferDeferred;
import Core;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import TerrainVirtualTexture;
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
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
import GPUDriven;
using Metallic.GPUDriven;

#ifndef METALLIC_DEFERRED_CLASS_SPECIALIZATION
#define METALLIC_DEFERRED_CLASS_SPECIALIZATION 0
#endif
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION != 0 && METALLIC_DEFERRED_CLASS_SPECIALIZATION != 1
#error METALLIC_DEFERRED_CLASS_SPECIALIZATION must be 0 or 1
#endif
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION
// This family is reserved for the four built-in binned ACEScg class policies.
// Pipeline specialization must explicitly supply the matching policy tuple.
#if !defined(METALLIC_WORKING_SPACE_ACESCG) || METALLIC_WORKING_SPACE_ACESCG != 1
#error Deferred class specialization requires ACEScg
#endif
#if !defined(METALLIC_CUSTOM_MATERIALS) || METALLIC_CUSTOM_MATERIALS != 0 || !defined(METALLIC_HAS_RTXCR) || METALLIC_HAS_RTXCR != 0
#error Deferred class specialization requires the built-in OpenPBR family
#endif
#if !defined(METALLIC_DEFERRED_LIGHT_GRID) || METALLIC_DEFERRED_LIGHT_GRID != 1 || !defined(METALLIC_REALTIME_DEFERRED) || METALLIC_REALTIME_DEFERRED != 1 || !defined(METALLIC_DEFERRED_RUNTIME_PRECISION) || METALLIC_DEFERRED_RUNTIME_PRECISION != 1
#error Deferred class specialization requires the existing runtime-precision deferred family
#endif
#ifdef MATERIAL_CLASS
#error Deferred class specialization does not accept MATERIAL_CLASS
#endif
[SpecializationConstant]
const int kDeferredFixedMetalness = -1;
[SpecializationConstant]
const bool kDeferredOpaquePrimary = false;
#endif

#ifndef MATERIAL_CLASS
#define MATERIAL_CLASS -1
#endif

#ifndef METALLIC_DEFERRED_FAST_PATH
#define METALLIC_DEFERRED_FAST_PATH 0
#endif

#ifndef METALLIC_DEFERRED_TERRAIN_ONLY
#define METALLIC_DEFERRED_TERRAIN_ONLY 0
#endif

import VisibilityBufferLighting;
using Metallic.VisibilityLighting;

ScenePathTracePush deferredViewPush()
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    if ((push.deferredSettings & kScenePathTraceUseGlobalView) != 0u) {
        ViewConstants view = resolveBuffer<StructuredBuffer<ViewConstants>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneViewOffset))[0];
        push.eye = view.current.eye;
        push.center = view.current.center;
        push.upProjection = view.current.upProjection;
        push.viewport = view.current.viewport;
        push.clipOrtho = view.current.clipOrtho;
        push.previousEye = view.previous.eye;
        push.previousCenter = view.previous.center;
        push.previousUpProjection = view.previous.upProjection;
        push.previousViewport = view.previous.viewport;
        push.previousClipOrtho = view.previous.clipOrtho;
        push.jitterOffsetX = view.jitter.x;
        push.jitterOffsetY = view.jitter.y;
        push.previousCameraValid = view.frame.y;
        push.temporalJitter = view.frame.z;
    }
    return push;
}

#define gVisibility resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<uint>>>(kSceneVisibilityOffset))
#define gVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gRasterInstances resolveBuffer<StructuredBuffer<GPUDrivenPreviewInstance>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterInstancesOffset))
#define gRasterMaterials resolveBuffer<StructuredBuffer<GPUDrivenPreviewMaterial>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterMaterialsOffset))
#define gStreamRecords resolveBuffer<StructuredBuffer<CompactStreamVisibleRecord>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamRecordsOffset))
#define gStreamGroups resolveBuffer<StructuredBuffer<StreamActiveGroup>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamGroupsOffset))
#define gStreamPages resolveBuffer<StructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPagesOffset))
#define gStreamPageTable resolveBuffer<StructuredBuffer<uint2>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPageTableOffset))
#define gRasterFrameInfo resolveBuffer<ByteAddressBuffer>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneRasterFrameInfoOffset))
#define gRasterDomain resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float4>>>(kSceneRasterDomainOffset))

float4 rasterDomain(uint2 pixel)
{
    return (gRasterFrameInfo.Load(96) & 1u) != 0u ? gRasterDomain.Load(int3(pixel, 0)) : float4(-1, -1, 0, 0);
}
float3 domainNormal(float packed)
{
    uint bits = uint(packed);
    float2 xy = float2(bits & 4095u, (bits >> 12u) & 4095u) / 4095.0 * 2.0 - 1.0;
    float3 n = float3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    if (n.z < 0.0) { n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0); }
    return normalize(n);
}
float rasterRayDistance(uint2 pixel, Ray ray, ScenePathTracePush push)
{
    float depth = gVisibilityDepth.Load(int3(pixel, 0));
#if METALLIC_DEFERRED_FAST_PATH
    float viewDepth = push.clipOrtho.x * push.clipOrtho.y / max(push.clipOrtho.x + depth * (push.clipOrtho.y - push.clipOrtho.x), 1e-6);
#else
    float viewDepth = push.upProjection.w > 0.5 ? lerp(push.clipOrtho.y, push.clipOrtho.x, depth)
        : push.clipOrtho.x * push.clipOrtho.y / max(push.clipOrtho.x + depth * (push.clipOrtho.y - push.clipOrtho.x), 1e-6);
#endif
    float3 forward = cameraForwardFrom(push.eye, push.center);
    return (viewDepth - dot(ray.origin - push.eye.xyz, forward)) / max(dot(ray.direction, forward), 1e-6);
}
#define gMaterialBins typedBufferSpan<MaterialBin>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialBinsOffset))
#define gMaterialTiles typedBufferSpan<MaterialTile>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialTilesOffset))
#define gUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

float3 rasterWorldPosition(GPUDrivenPreviewInstance instance, float3 position)
{
    return instance.world0.xyz * position.x + instance.world1.xyz * position.y +
        instance.world2.xyz * position.z + instance.world3.xyz;
}

float3 rasterWorldNormal(GPUDrivenPreviewInstance instance, float3 normal)
{
    float3 c0 = cross(instance.world1.xyz, instance.world2.xyz);
    float3 c1 = cross(instance.world2.xyz, instance.world0.xyz);
    float3 c2 = cross(instance.world0.xyz, instance.world1.xyz);
    float determinant = dot(instance.world0.xyz, c0);
    // Preserve authored orientation under mirrored transforms, as the ray path does.
    return Metallic.ScenePath::safeNormalize((c0 * normal.x + c1 * normal.y + c2 * normal.z) *
        (determinant < 0.0 ? -1.0 : 1.0), normal);
}

float3 rasterWorldVector(GPUDrivenPreviewInstance instance, float3 v)
{
    return instance.world0.xyz * v.x + instance.world1.xyz * v.y + instance.world2.xyz * v.z;
}

float rasterHandedness(GPUDrivenPreviewInstance instance)
{
    return dot(instance.world0.xyz, cross(instance.world1.xyz, instance.world2.xyz)) < 0.0 ? -1.0 : 1.0;
}

bool reconstructStreamSurface(uint2 pixel, uint recordIndex, uint triangleIndex, Ray ray, ScenePathTracePush push,
    out HitInfo hit, out float3 previousPosition)
{
    hit = (HitInfo)0;
    previousPosition = 0.0f;
    VisibleClusterRecord record;
    float3 a, b, c;
    StreamTriangleDecodeContext decodeContext;
    let streamPages = gStreamPages;
    if (!decodeStreamTriangle(recordIndex, triangleIndex, gStreamRecords, gStreamGroups,
        streamPages, gStreamPageTable, streamPageWordCount(resolveBuffer<ByteAddressBuffer>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneStreamPageCountOffset))), record, a, b, c, decodeContext)) { return false; }
    GPUDrivenPreviewInstance instance = gRasterInstances[record.instanceIndex];
    float3 ab = b - a;
    float3 ac = c - a;
    float3 localNormal = safeTriangleNormal(ab, ac, float3(0, 1, 0));
    float3 p = rasterWorldPosition(instance, a);
    hit.geometryNormal = rasterWorldNormal(instance, localNormal);
    hit.normal = hit.geometryNormal;

    float3 e0 = rasterWorldVector(instance, ab);
    float3 e1 = rasterWorldVector(instance, ac);
    float3 crossEdges = cross(e0, e1);
    float area = dot(crossEdges, crossEdges);
    if (area < 1e-20) { return false; }

    bool hasDomain = (gRasterFrameInfo.Load(96) & 1u) != 0u;
    float3 bary;
    float4 domain = float4(-1, -1, 0, 0);
    if (hasDomain) {
        domain = gRasterDomain.Load(int3(pixel, 0));
        hit.t = rasterRayDistance(pixel, ray, push);
        hit.position = ray.origin + ray.direction * hit.t;
        hit.geometryNormal = domainNormal(domain.w);
        bary = float3(1.0 - domain.x - domain.y, domain.xy);
    } else {
        float denominator = dot(ray.direction, hit.geometryNormal);
        if (abs(denominator) < 1e-8) { return false; }
        hit.t = dot(p - ray.origin, hit.geometryNormal) / denominator;
        hit.position = ray.origin + ray.direction * hit.t;
        float2 yz = float2(dot(cross(hit.position - p, e1), crossEdges), dot(cross(e0, hit.position - p), crossEdges)) / area;
        bary = float3(1.0 - yz.x - yz.y, yz);
    }

#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
    // Add rigid mesh motion to the actual current raster hit, preserving its
    // depth and jitter convention when the two instance transforms match.
    float3 localPosition = a * bary.x + b * bary.y + c * bary.z;
    previousPosition = hit.position + (
        (instance.previousWorld0.xyz - instance.world0.xyz) * localPosition.x +
        (instance.previousWorld1.xyz - instance.world1.xyz) * localPosition.y +
        (instance.previousWorld2.xyz - instance.world2.xyz) * localPosition.z +
        (instance.previousWorld3.xyz - instance.world3.xyz));
#endif
    float3 normals[3]; float2 uv[3]; float4 tangents[3];
    uint attributes = decodeStreamAttributes(streamPages, decodeContext, normals, uv, tangents, !hasDomain);
    if (!hasDomain) {
        hit.normal = rasterWorldNormal(instance,
            Metallic.ScenePath::safeNormalize(normals[0] * bary.x + normals[1] * bary.y + normals[2] * bary.z, localNormal));
    }
    hit.texcoord = uv[0] * bary.x + uv[1] * bary.y + uv[2] * bary.z;
    float2 du = uv[1] - uv[0], dv = uv[2] - uv[0];
    float det = du.x * dv.y - du.y * dv.x;
    float uvArea = abs(det);
    hit.rayConeLodConstant = hasDomain ? domain.z : (uvArea > 1e-7 ? 0.5 * log2(uvArea / sqrt(area)) : 0.0);

    hit.frontFace = dot(hit.geometryNormal, -ray.direction) >= 0.0;
    // Keep the authored geometric normal stable until normal map evaluation.
    float3 tangent = float3(1.0, 0.0, 0.0);
    float tangentSign = 1.0;
    bool hasAuthoredTangent = (attributes & 16u) != 0u && !hasDomain;
    bool needFallbackTangent = true;
    if (hasAuthoredTangent) {
        float4 authored = tangents[0] * bary.x + tangents[1] * bary.y + tangents[2] * bary.z;
        float3 worldTangent = rasterWorldVector(instance, authored.xyz);
        float3 projectedTangent = worldTangent - hit.normal * dot(hit.normal, worldTangent);
        float projectedLenSq = dot(projectedTangent, projectedTangent);
        tangentSign = (authored.w < 0.0 ? -1.0 : 1.0) * rasterHandedness(instance);
        if (projectedLenSq > 0.00000001) {
            tangent = projectedTangent * rsqrt(projectedLenSq);
            needFallbackTangent = false;
        }
    }
    if (needFallbackTangent) {
        float3 uvTangent, uvBitangent;
        if (uvArea <= 0.0000001) {
            float3 referenceAxis = abs(hit.normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
            uvTangent = Metallic.ScenePath::safeNormalize(cross(referenceAxis, hit.normal), float3(1.0, 0.0, 0.0));
            uvBitangent = Metallic.ScenePath::safeNormalize(cross(hit.normal, uvTangent), float3(0.0, 1.0, 0.0));
        } else {
            float invDet = 1.0 / det;
            uvTangent = (e0 * dv.y - e1 * du.y) * invDet;
            uvBitangent = (e1 * du.x - e0 * dv.x) * invDet;
        }
        float3 axis = abs(hit.normal.z) < 0.999 ? float3(0, 0, 1) : float3(0, 1, 0);
        tangent = Metallic.ScenePath::safeNormalize(uvTangent - hit.normal * dot(hit.normal, uvTangent), Metallic.ScenePath::safeNormalize(cross(axis, hit.normal), float3(1, 0, 0)));
        if (!hasAuthoredTangent) {
            tangentSign = dot(cross(hit.normal, tangent), uvBitangent) < 0.0 ? -1.0 : 1.0;
        }
    }
    hit.tangent = float4(tangent, tangentSign * push.bitangentFlip);
    hit.bitangent = cross(hit.normal, tangent) * tangentSign * push.bitangentFlip;

    hit.materialIndex = gRasterMaterials[instance.identity.y].identity.z;
    hit.instanceIndex = instance.identity.z;
    hit.primitiveIndex = gStreamGroups[record.dataIndex].primitiveIndex;
    hit.triangleIndex = triangleIndex;
    return true;
}

bool reconstructVisibilitySurface(uint2 pixel, Ray ray, ScenePathTracePush push, out HitInfo hit,
    out float3 previousPosition)
{
    hit = (HitInfo)0;
    previousPosition = 0.0f;
    uint recordIndex, triangleIndex;
    if (!unpackVisibilityId(gVisibility.Load(int3(pixel, 0)), recordIndex, triangleIndex)) { return false; }
    return reconstructStreamSurface(pixel, recordIndex, triangleIndex, ray, push, hit, previousPosition);
}

// Both schedules resolve the same raster surface. The RNG is used only by
// optional stochastic texture filtering, never for light/path sampling.
struct CameraRayBasis
{
    float3 origin;
    float3 forward;
    float3 rightHalfFov;
    float3 upHalfFov;
    float2 invResolution;
    bool isOrthographic;
};

CameraRayBasis makeCameraRayBasis(ScenePathTracePush push)
{
    CameraRayBasis basis;
#if METALLIC_DEFERRED_FAST_PATH
    basis.isOrthographic = false;
#else
    basis.isOrthographic = push.upProjection.w > 0.5;
#endif
    basis.origin = push.eye.xyz;
    basis.forward = Metallic.ScenePath::safeNormalize(push.center.xyz - push.eye.xyz, float3(0.0, 0.0, -1.0));
    float3 cameraUp = Metallic.ScenePath::safeNormalize(push.upProjection.xyz, float3(0.0, 1.0, 0.0));
    float3 right = Metallic.ScenePath::safeNormalize(cross(basis.forward, cameraUp), float3(1.0, 0.0, 0.0));
    float3 up = Metallic.ScenePath::safeNormalize(cross(right, basis.forward), float3(0.0, 1.0, 0.0));
    float aspect = max(push.viewport.x, 0.001);
    basis.invResolution = 1.0 / float2(max(push.width, 1u), max(push.height, 1u));

#if !METALLIC_DEFERRED_FAST_PATH
    if (basis.isOrthographic) {
        float halfHeight = max(push.clipOrtho.z * 0.5, 0.0001);
        basis.rightHalfFov = right * (halfHeight * aspect);
        basis.upHalfFov = up * halfHeight;
    } else
#endif
    {
        float fovRadians = clamp(push.viewport.w, 0.017453292, 3.12413936);
        float halfHeight = tan(fovRadians * 0.5);
        basis.rightHalfFov = right * (aspect * halfHeight);
        basis.upHalfFov = up * halfHeight;
    }
    return basis;
}

Ray cameraRayFromPixel(CameraRayBasis basis, float2 pixel)
{
    float2 ndc = float2(pixel.x * basis.invResolution.x * 2.0 - 1.0, 1.0 - pixel.y * basis.invResolution.y * 2.0);
    Ray ray;
#if !METALLIC_DEFERRED_FAST_PATH
    if (basis.isOrthographic) {
        ray.origin = basis.origin + basis.rightHalfFov * ndc.x + basis.upHalfFov * ndc.y;
        ray.direction = basis.forward;
    } else
#endif
    {
        ray.origin = basis.origin;
        ray.direction = Metallic.ScenePath::safeNormalize(basis.forward + basis.rightHalfFov * ndc.x + basis.upHalfFov * ndc.y, basis.forward);
    }
    return ray;
}

void shadeVisibilityPixel(uint2 pixel, ScenePathTracePush push, CameraRayBasis basis)
{
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + float2(push.jitterOffsetX, push.jitterOffsetY);
    Ray ray = cameraRayFromPixel(basis, rayPixel);
    HitInfo hit;
    float3 previousPosition = 0.0f;
    float3 radiance;
    DeferredLumenReceiver receiver = {};
#if MATERIAL_CLASS == 0
    bool hasSurface = ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u ||
        push.debugView != kOpenPBRDebugViewFinal) && reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition);
    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gVisibilityDepth.Load(int3(pixel, 0));
        // Upscaler guides retain the standard-depth contract.
        gUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gUpscalerMotion[pixel] = hasSurface ? motionVectorToPrevious(hit.position, samplePixel, push)
            : skyMotionVectorToPrevious(ray.direction, samplePixel, push);
    }
    radiance = (push.debugView != kOpenPBRDebugViewFinal && !hasSurface)
        ? float3(0.0)
        : environmentRadiance(ray.direction, push, true, ray.origin, deferredAtmosphereShadow(ray.origin));
#else
    bool hasSurface = reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition);
    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gVisibilityDepth.Load(int3(pixel, 0));
        // Upscaler guides retain the standard-depth contract.
        gUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gUpscalerMotion[pixel] = hasSurface ? motionVectorToPrevious(hit.position, samplePixel, push)
            : skyMotionVectorToPrevious(ray.direction, samplePixel, push);
    }
    if (!hasSurface) {
#if METALLIC_DEFERRED_FAST_PATH
        radiance = environmentIndirectRadiance(ray.direction, push);
#else
        radiance = push.debugView != kOpenPBRDebugViewFinal
            ? float3(0.0)
#if MATERIAL_CLASS > 0 || METALLIC_DEFERRED_CLASS_SPECIALIZATION
            // Binned non-background shaders only hit !hasSurface on unready or degenerate hits.
            : environmentIndirectRadiance(ray.direction, push);
#else
            : environmentRadiance(ray.direction, push, true, ray.origin, deferredAtmosphereShadow(ray.origin));
#endif
#endif
    }
    else {
#if !(METALLIC_DEFERRED_TERRAIN_ONLY && METALLIC_TERRAIN_VT)
        push = withTextureFeedbackSampling(push, pixel);
#endif
        uint seed = hash(pixel.x + pixel.y * push.width);
        Metallic.TerrainVT::TerrainVTProjection terrainVTProjection = {};
#if METALLIC_TERRAIN_VT
        // Perspective steps are measured at the hit's view depth. In
        // orthographic projection the same steps offset the ray origin.
#if METALLIC_DEFERRED_FAST_PATH
        float projectionDepth = hit.t * dot(ray.direction, basis.forward);
#else
        float projectionDepth = basis.isOrthographic ? 1.0f : hit.t * dot(ray.direction, basis.forward);
#endif
        float2 pixelScale = float2(2.0f, -2.0f) * basis.invResolution * projectionDepth;
        terrainVTProjection.stepX = basis.rightHalfFov * pixelScale.x;
        terrainVTProjection.stepY = basis.upHalfFov * pixelScale.y;
#endif
        radiance = shadeVisibilitySurface(ray, hit, pixel, rayPixel, push, seed, receiver, terrainVTProjection,
#if METALLIC_DEFERRED_CLASS_SPECIALIZATION
            kDeferredFixedMetalness, kDeferredOpaquePrimary);
#else
            MATERIAL_CLASS == 1 ? 0 : (MATERIAL_CLASS == 2 ? 1 : -1),
            MATERIAL_CLASS >= 1 && MATERIAL_CLASS <= 3);
#endif
    }
#endif
#if !METALLIC_DEFERRED_FAST_PATH
    if (resolveBuffer<StructuredBuffer<ShadowParameters>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneShadowParametersOffset))[0].control.w != 0u) {
        float encoded = resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneShadowVisibilityOffset)).Load(int3(pixel, 0));
        radiance = float3(encoded * encoded);
        if (kExportLumenReceivers) { receiver = {}; }
    }
#endif
    if (kExportLumenReceivers) {
        let resources = getSceneResourceParameters();
        resolveUniform(resources.positionCurrent)[pixel] = receiver.positionAndDepth;
        resolveUniform(resources.normalCurrent)[pixel] = float4(receiver.normal, 0.0f);
        resolveUniform(resources.baseColorMetalness)[pixel] = float4(receiver.diffuse, 0.0f);
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
        resolveUniform(resources.noisyDiffuse)[pixel] = float4(receiver.diffuseAlbedo, receiver.positionAndDepth.w > 0.0f ? 1.0f : 0.0f);
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
        resolveUniform(resources.noisySpecular)[pixel] = receiver.specularAndRoughness;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
        resolveUniform(resources.positionPrevious)[pixel] = receiver.positionAndDepth.w > 0.0f && push.previousCameraValid != 0u
            ? float4(previousPosition, 1.0f) : 0.0f;
#endif
    }
    sceneOutput()[pixel] = float4(max(radiance, float3(0.0)), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferDeferredMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = deferredViewPush();
    CameraRayBasis basis = makeCameraRayBasis(push);
    shadeVisibilityPixel(dispatchId.xy, push, basis);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void visibilityBufferDeferredBinnedMain(uint3 group : SV_GroupID)
{
    ScenePathTracePush push = deferredViewPush();
    CameraRayBasis basis = makeCameraRayBasis(push);
    uint binIndex = push.deferredSettings & 0xffffu;
    if (!gMaterialBins.contains(binIndex)) { return; }
    MaterialBin bin = gMaterialBins[binIndex];
    uint index = group.y * kMaterialBinMaxGroupsX + group.x;
    uint tileCount = gMaterialTiles.length();
    if (index >= bin.count || bin.offset >= tileCount || index >= tileCount - bin.offset) { return; }
    MaterialTile tile = gMaterialTiles[bin.offset + index];
    uint lane = WaveGetLaneIndex();
    if ((tile.laneMask & (1u << lane)) == 0u) { return; }
    shadeVisibilityPixel(materialTilePixel(tile, lane, push.width), push, basis);
}
