#language slang 2026
module LumenHardwareRayTracing;

import ShaderCore;
import LumenSurfaceCache;
import LumenSky;
import Material;
import MaterialTextureDecode;
import GPUDriven;
#include "../Interop/MeshletStreamBLAS.h"
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
#include "../Interop/StreamCLASTessellation.h"
#include "../Interop/StreamCLASSkinning.h"
#endif

using Metallic;
using Metallic.GPUDriven;
using Metallic.Material;

namespace Metallic.Lumen
{
public static const uint kLumenHWRTGroomInstanceIdBit  = 0x00800000u;
public static const uint kLumenHWRTVoxelInstanceIdBit  = kStreamVoxelRayInstanceIdBit;

public static const uint kLumenHWRTInstanceDoubleSided = 1u << 0;
public static const uint kLumenHWRTInstanceAlphaMasked = 1u << 1;
public static const uint kLumenHWRTInstanceAlphaBlend  = 1u << 2;
public static const uint kLumenHWRTInstanceVisible     = 1u << 3;
public static const uint kLumenHWRTInstanceCastShadow  = 1u << 4;
public static const uint kLumenHWRTInstanceMoving      = 1u << 5;

public static const uint kLumenHWRTFlagGpuSceneOpaque    = 1u << 0;
public static const uint kLumenHWRTFlagHasTessSidecar    = 1u << 1;
public static const uint kLumenHWRTFlagAllowGroomHits    = 1u << 2;
public static const uint kLumenHWRTFlagStandardTriangles = 1u << 3;
public static const uint kLumenHWRTFlagHasSkinSidecar    = 1u << 4;
public static const uint kLumenHWRTFlagHasVoxelSidecar   = 1u << 5;

// Semantic 8-bit TLAS instance visibility masks (matching MeshletStreamTLASMask / LumenHWRTInstanceMask).
public static const uint kLumenHWRTMaskOpaque          = 1u << 0;
public static const uint kLumenHWRTMaskAlphaMasked     = 1u << 1;
public static const uint kLumenHWRTMaskAlphaBlend      = 1u << 2;
public static const uint kLumenHWRTMaskCastShadow      = 1u << 3;
public static const uint kLumenHWRTMaskGroom           = 1u << 4;
public static const uint kLumenHWRTMaskDoubleSided     = 1u << 5;
public static const uint kLumenHWRTMaskOpaqueAndMasked = kLumenHWRTMaskOpaque | kLumenHWRTMaskAlphaMasked;

bool canUseLumenHardwareForceOpaque(LumenHardwareTraceScene scene, uint effectiveMask)
{
    return (scene.flags & kLumenHWRTFlagGpuSceneOpaque) != 0u &&
        (scene.flags & kLumenHWRTFlagHasVoxelSidecar) == 0u &&
        effectiveMask != 0u &&
        (effectiveMask & ~(kLumenHWRTMaskOpaque | kLumenHWRTMaskAlphaMasked | kLumenHWRTMaskCastShadow)) == 0u;
}

bool loadLumenHardwareVoxelSidecar(LumenHardwareTraceScene scene, out StreamVoxelRayGeometry outGeom)
{
    outGeom = (StreamVoxelRayGeometry)0;
    if ((scene.flags & kLumenHWRTFlagHasVoxelSidecar) == 0u ||
        (scene.flags & kLumenHWRTFlagStandardTriangles) != 0u) {
        return false;
    }
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    uint changesIdx = scene.streamChanges.index;
#else
    uint changesIdx = scene.triangleGeometryTable.index;
#endif
    if (changesIdx == 0xffffffffu) {
        return false;
    }
    StructuredBuffer<uint> changes = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(changesIdx));
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) {
        return false;
    }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_VOXEL_ADDRESS_WORD + 1u]) << 32u);
    if (address == 0u) {
        return false;
    }
    outGeom = *((StreamVoxelRayGeometry*)address);
    return (outGeom.flags & 1u) != 0u;
}

public struct LumenHWRTInstanceMeta
{
    public uint objectId;
    public uint flags;
};

// 32-byte tightly packed vertex matching C++ LumenHWRTTriangleVertex (GPUSceneSubsystem.h).
public struct LumenHWRTTriangleVertex
{
    public float4 positionAndU; // xyz = object-space position, w = texcoord0.x
    public float4 normalAndV;   // xyz = object-space normal,   w = texcoord0.y
};

// 16-byte per-instance descriptor matching C++ LumenHWRTTriangleInstanceDesc (GPUSceneSubsystem.h).
public struct LumenHWRTTriangleInstanceDesc
{
    public uint vertexOffset;
    public uint indexOffset;
    public uint materialIndex;
    public uint triangleCount;
};

// 64-byte bindless parameter block matching C++ ShaderLumenHardwareTraceBindings.
public struct LumenHardwareTraceBindings
{
    public uint64_t tlas;
    public ResourceHandle<StructuredBuffer<LumenHWRTInstanceMeta>> instanceMeta;
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    public ResourceHandle<StructuredBuffer<uint>> streamPages;
    public ResourceHandle<StructuredBuffer<uint2>> streamPageTable;
    public ResourceHandle<StructuredBuffer<uint>> streamChanges;
#else
    public ResourceHandle<StructuredBuffer<LumenHWRTTriangleVertex>> triangleVertices;
    public ResourceHandle<StructuredBuffer<uint>> triangleIndices;
    public ResourceHandle<StructuredBuffer<LumenHWRTTriangleInstanceDesc>> triangleGeometryTable;
#endif
    public ResourceHandle<StructuredBuffer<SurfaceCacheCard>> cards;
    public ResourceHandle<StructuredBuffer<uint>> cardScene;
    public ResourceHandle<Texture2D<float>> cardDepth;
    public ResourceHandle<Texture2D<float4>> cardLighting;
    public SamplerHandle sampler;
    public uint instanceMetaCount;
    public uint flags;
    public float skipBackFaceHitDistance;
    public float skipTwoSidedHitDistance;
    public float defaultSurfaceCacheBias;
};

public struct LumenHardwareTraceScene
{
    public RaytracingAccelerationStructure tlas;
    public StructuredBuffer<LumenHWRTInstanceMeta> instanceMeta;
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    public StructuredBuffer<uint> streamPages;
    public StructuredBuffer<uint2> streamPageTable;
    public ResourceHandle<StructuredBuffer<uint>> streamChanges;
#else
    public ResourceHandle<StructuredBuffer<LumenHWRTTriangleVertex>> triangleVertices;
    public ResourceHandle<StructuredBuffer<uint>> triangleIndices;
    public ResourceHandle<StructuredBuffer<LumenHWRTTriangleInstanceDesc>> triangleGeometryTable;
#endif
    public LumenSurfaceCache cache;
    public uint instanceMetaCount;
    public uint flags;
    public float skipBackFaceHitDistance;
    public float skipTwoSidedHitDistance;
    public float defaultSurfaceCacheBias;
};

// 80-byte additive material & lighting parameter block matching C++ ShaderLumenHardwareMaterialBindings.
public struct LumenHardwareMaterialBindings
{
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    public ResourceHandle<StructuredBuffer<StreamInstance>> streamInstances;
#else
    public ResourceHandle<StructuredBuffer<LumenHWRTTriangleInstanceDesc>> triangleGeometryTable;
#endif
    public ResourceHandle<StructuredBuffer<SceneMaterialData>> materials;
    public BufferSpan<uint> materialTextures;
    public SamplerHandle materialSampler;
    public uint streamInstanceCount;
    public uint materialCount;
    public float4 sunDirection; // xyz = unit direction TO sun, w = sun shadow enabled (>0.5)
    public float4 sunRadiance;  // xyz = working-color sun illuminance, w = reserved
    public LumenSkyParameters sky;
};

public struct LumenHardwareMaterialScene
{
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    public StructuredBuffer<StreamInstance> streamInstances;
#else
    public StructuredBuffer<LumenHWRTTriangleInstanceDesc> triangleGeometryTable;
#endif
    public StructuredBuffer<SceneMaterialData> materials;
    public BufferSpan<uint> materialTextures;
    public SamplerState materialSampler;
    public uint streamInstanceCount;
    public uint materialCount;
    public float3 sunDirection;
    public bool sunShadowEnabled;
    public float3 sunRadiance;
    public LumenSkyParameters sky;
};

public struct LumenHardwareRayInput
{
    public float3 origin;
    public float tMin;
    public float3 direction;
    public float tMax;
    public float surfaceCacheBias;
    public float minSurfaceCacheDistance;
    public uint instanceMask;
    public bool avoidSelfIntersections;
    public bool sampleSurfaceCache;
    public bool forceHitLighting = false;
};

public struct LumenHardwareRayResult
{
    public bool bHit;
    public bool bFrontFace;
    public bool bTwoSided;
    public bool bValidSurfaceCache;
    public bool bIsMoving;
    public bool bHitLightingEvaluated;
    public bool bIsGroomOrUnbacked;
    public float hitDistance;
    public float3 hitPosition;
    public float3 geometryWorldNormal;
    public float3 radiance;
    public uint objectId;
    public uint instanceId;
    public uint dominantCardIndex;
    public float2 cardAtlasUV;
    public float4 cardTexelWeights;
#if defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
    public uint hitClusterId;
    public uint hitTriangleIndex;
    public float2 hitBarycentrics;
#endif
};

public LumenHardwareTraceScene resolveLumenHardwareTraceScene(LumenHardwareTraceBindings bindings)
{
    LumenHardwareTraceScene scene;
    scene.tlas = resolveDescriptor(DescriptorHandle<RaytracingAccelerationStructure>(
        uint2(uint(bindings.tlas), uint(bindings.tlas >> 32u))));
    scene.instanceMeta = resolveUniform(bindings.instanceMeta);
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    scene.streamPages = resolveUniform(bindings.streamPages);
    scene.streamPageTable = resolveUniform(bindings.streamPageTable);
    scene.streamChanges = bindings.streamChanges;
#else
    scene.triangleVertices = bindings.triangleVertices;
    scene.triangleIndices = bindings.triangleIndices;
    scene.triangleGeometryTable = bindings.triangleGeometryTable;
#endif
    StructuredBuffer<uint> cardScene = resolveUniform(bindings.cardScene);
    SamplerState linearSampler = resolveUniform(bindings.sampler);
    scene.cache = {resolveUniform(bindings.cards), resolveUniform(bindings.cardDepth),
        resolveUniform(bindings.cardLighting), linearSampler, cardScene, cardScene[0], cardScene[1]};
    scene.instanceMetaCount = bindings.instanceMetaCount;
    scene.flags = bindings.flags;
    scene.skipBackFaceHitDistance = bindings.skipBackFaceHitDistance;
    scene.skipTwoSidedHitDistance = bindings.skipTwoSidedHitDistance;
    scene.defaultSurfaceCacheBias = bindings.defaultSurfaceCacheBias;
    return scene;
}

public LumenHardwareMaterialScene resolveLumenHardwareMaterialScene(LumenHardwareMaterialBindings bindings)
{
    LumenHardwareMaterialScene matScene;
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    matScene.streamInstances = resolveUniform(bindings.streamInstances);
#else
    matScene.triangleGeometryTable = resolveUniform(bindings.triangleGeometryTable);
#endif
    matScene.materials = resolveUniform(bindings.materials);
    matScene.materialTextures = bindings.materialTextures;
    matScene.materialSampler = resolveUniform(bindings.materialSampler);
    matScene.streamInstanceCount = bindings.streamInstanceCount;
    matScene.materialCount = bindings.materialCount;
    matScene.sunDirection = bindings.sunDirection.xyz;
    matScene.sunShadowEnabled = bindings.sunDirection.w > 0.5f;
    matScene.sunRadiance = bindings.sunRadiance.xyz;
    matScene.sky = bindings.sky;
    return matScene;
}

static const float kLumenHWRTPi = 3.14159265359f;

uint resolveLumenHardwareMaterialIndex(LumenHardwareMaterialScene matScene, uint instanceId)
{
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    return matScene.streamInstances[instanceId].materialIndex;
#else
    return matScene.triangleGeometryTable[instanceId].materialIndex;
#endif
}

#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
float2 decodeLumenHardwareTexcoord(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    uint instanceId,
    uint clusterId,
    uint triangleIndex,
    float2 bary)
{
    uint resolvedClusterId = clusterId;
    uint resolvedTriangle = triangleIndex;
    float2 resolvedBary = bary;
    if ((scene.flags & kLumenHWRTFlagHasTessSidecar) != 0u && scene.streamChanges.index != 0xffffffffu) {
        StructuredBuffer<uint> changes = resolveUniform(scene.streamChanges);
        uint count, stride;
        changes.GetDimensions(count, stride);
        if (count >= METALLIC_STREAM_BLAS_HEADER_WORDS) {
            uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD]) |
                (uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD + 1u]) << 32u);
            if (address != 0u) {
                StreamCLASTessellationGeometry geometry = *((StreamCLASTessellationGeometry*)address);
                if (clusterId >= geometry.baseClusterId && clusterId - geometry.baseClusterId < geometry.maxPatches) {
                    uint index = clusterId - geometry.baseClusterId;
                    StreamCLASTessellationLeaf leaf = ((StreamCLASTessellationLeaf*)geometry.leaves)[index];
                    uint3 indices = ((uint3*)geometry.triangles)[index * METALLIC_TESS_TRIANGLES_PER_PATCH + triangleIndex];
                    StreamCLASTessellationVertex v0 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.x];
                    StreamCLASTessellationVertex v1 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.y];
                    StreamCLASTessellationVertex v2 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.z];
                    float3 d0 = float3(1.0f - v0.sourceU - v0.sourceV, v0.sourceU, v0.sourceV);
                    float3 d1 = float3(1.0f - v1.sourceU - v1.sourceV, v1.sourceU, v1.sourceV);
                    float3 d2 = float3(1.0f - v2.sourceU - v2.sourceV, v2.sourceU, v2.sourceV);
                    float3 w = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
                    resolvedBary = (d0 * w.x + d1 * w.y + d2 * w.z).yz;
                    resolvedClusterId = leaf.pageIndex * METALLIC_STREAM_CLAS_CLUSTER_STRIDE + leaf.clusterIndex;
                    resolvedTriangle = leaf.sourceTriangle;
                }
            }
        }
    }
    uint pageIndex = resolvedClusterId >> METALLIC_STREAM_CLAS_CLUSTER_SHIFT;
    uint localCluster = resolvedClusterId & (METALLIC_STREAM_CLAS_CLUSTER_STRIDE - 1u);
    float2 uvs[3];
    decodeStreamTexcoordsAtPage(pageIndex, localCluster, resolvedTriangle,
        scene.streamPages, scene.streamPageTable, uvs);
    float3 weights = float3(1.0f - resolvedBary.x - resolvedBary.y, resolvedBary.x, resolvedBary.y);
    return uvs[0] * weights.x + uvs[1] * weights.y + uvs[2] * weights.z;
}
#else
bool decodeLumenHardwareStandardTrianglePositions(
    LumenHardwareTraceScene scene,
    uint instanceId,
    uint triangleIndex,
    out float3 a,
    out float3 b,
    out float3 c)
{
    a = b = c = float3(0.0f);
    if ((scene.flags & kLumenHWRTFlagStandardTriangles) == 0u ||
        scene.triangleGeometryTable.index == 0xffffffffu ||
        scene.triangleVertices.index == 0xffffffffu ||
        scene.triangleIndices.index == 0xffffffffu ||
        instanceId >= scene.instanceMetaCount) {
        return false;
    }
    StructuredBuffer<LumenHWRTTriangleInstanceDesc> geomTable = resolveUniform(scene.triangleGeometryTable);
    LumenHWRTTriangleInstanceDesc desc = geomTable[instanceId];
    if (triangleIndex >= desc.triangleCount) {
        return false;
    }
    StructuredBuffer<uint> indices = resolveUniform(scene.triangleIndices);
    StructuredBuffer<LumenHWRTTriangleVertex> vertices = resolveUniform(scene.triangleVertices);
    uint baseIdx = desc.indexOffset + triangleIndex * 3u;
    uint i0 = desc.vertexOffset + indices[baseIdx + 0u];
    uint i1 = desc.vertexOffset + indices[baseIdx + 1u];
    uint i2 = desc.vertexOffset + indices[baseIdx + 2u];
    a = vertices[i0].positionAndU.xyz;
    b = vertices[i1].positionAndU.xyz;
    c = vertices[i2].positionAndU.xyz;
    return true;
}

float2 decodeLumenHardwareTexcoord(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    uint instanceId,
    uint clusterId,
    uint triangleIndex,
    float2 bary)
{
    if ((scene.flags & kLumenHWRTFlagStandardTriangles) == 0u ||
        scene.triangleVertices.index == 0xffffffffu ||
        scene.triangleIndices.index == 0xffffffffu ||
        instanceId >= matScene.streamInstanceCount) {
        return float2(0.0f);
    }
    LumenHWRTTriangleInstanceDesc desc = matScene.triangleGeometryTable[instanceId];
    if (triangleIndex >= desc.triangleCount) {
        return float2(0.0f);
    }
    StructuredBuffer<uint> indices = resolveUniform(scene.triangleIndices);
    StructuredBuffer<LumenHWRTTriangleVertex> vertices = resolveUniform(scene.triangleVertices);
    uint baseIdx = desc.indexOffset + triangleIndex * 3u;
    LumenHWRTTriangleVertex v0 = vertices[desc.vertexOffset + indices[baseIdx + 0u]];
    LumenHWRTTriangleVertex v1 = vertices[desc.vertexOffset + indices[baseIdx + 1u]];
    LumenHWRTTriangleVertex v2 = vertices[desc.vertexOffset + indices[baseIdx + 2u]];
    float2 uv0 = float2(v0.positionAndU.w, v0.normalAndV.w);
    float2 uv1 = float2(v1.positionAndU.w, v1.normalAndV.w);
    float2 uv2 = float2(v2.positionAndU.w, v2.normalAndV.w);
    float3 weights = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    return uv0 * weights.x + uv1 * weights.y + uv2 * weights.z;
}
#endif

bool trySampleLumenHardwareMaterialTexture(
    LumenHardwareMaterialScene matScene,
    MaterialTextureInfo texInfo,
    float2 baseUv,
    out float4 sampleValue)
{
    sampleValue = float4(1.0f);
    if (texInfo.textureIndex == 0xffffffffu || !matScene.materialTextures.contains(texInfo.textureIndex)) {
        return false;
    }
    uint handle = matScene.materialTextures.load(texInfo.textureIndex);
    if (handle == 0xffffffffu) {
        return false;
    }
    float2 uv = transformMaterialUv(texInfo, baseUv);
    Texture2D<float4> tex = resolveNonUniform(ResourceHandle<Texture2D<float4>>(handle));
    sampleValue = tex.SampleLevel(matScene.materialSampler, uv, 0.0f);
    return true;
}

bool evaluateLumenHardwareAlphaMask(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    uint instanceId,
    uint clusterId,
    uint triangleIndex,
    float2 bary)
{
    if (instanceId >= matScene.streamInstanceCount || matScene.materialCount == 0u) {
        return true;
    }
    uint materialIndex = resolveLumenHardwareMaterialIndex(matScene, instanceId);
    if (materialIndex >= matScene.materialCount) {
        return true;
    }
    float alpha = matScene.materials[materialIndex].baseColor.a;
    float alphaCutoff = matScene.materials[materialIndex].params.z;
    MaterialTextureInfo texInfo = matScene.materials[materialIndex].baseColorTexture;
    if (texInfo.textureIndex != 0xffffffffu && matScene.materialTextures.contains(texInfo.textureIndex)) {
        float2 baseUv = decodeLumenHardwareTexcoord(scene, matScene, instanceId, clusterId, triangleIndex, bary);
        float4 texSample;
        if (trySampleLumenHardwareMaterialTexture(matScene, texInfo, baseUv, texSample)) {
            alpha *= texSample.a;
        }
    }
    return alpha >= alphaCutoff;
}

bool acceptLumenHardwareCandidateMaterial(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    uint candidateInstanceId,
    uint clusterId,
    uint triangleIndex,
    float2 bary,
    bool visibilityRay)
{
    if ((candidateInstanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        candidateInstanceId >= scene.instanceMetaCount) {
        return false;
    }
    LumenHWRTInstanceMeta meta = scene.instanceMeta[candidateInstanceId];
    // Skip AlphaBlend translucents cleanly.
    if ((meta.flags & kLumenHWRTInstanceAlphaBlend) != 0u) {
        return false;
    }
    if (visibilityRay && (meta.flags & kLumenHWRTInstanceCastShadow) == 0u) {
        return false;
    }
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    if ((meta.flags & kLumenHWRTInstanceAlphaMasked) != 0u) {
        return evaluateLumenHardwareAlphaMask(scene, matScene, candidateInstanceId, clusterId, triangleIndex, bary);
    }
#endif
    return true;
}

#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
bool decodeLumenHardwareTessellationTriangle(LumenHardwareTraceScene scene, uint clusterId, uint triangle,
    out float3 a, out float3 b, out float3 c)
{
    a = b = c = float3(0.0f);
    if ((scene.flags & kLumenHWRTFlagHasTessSidecar) == 0u || scene.streamChanges.index == 0xffffffffu) {
        return false;
    }
    StructuredBuffer<uint> changes = resolveUniform(scene.streamChanges);
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) {
        return false;
    }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_TESS_ADDRESS_WORD + 1u]) << 32u);
    if (address == 0u) {
        return false;
    }
    StreamCLASTessellationGeometry geometry = *((StreamCLASTessellationGeometry*)address);
    if (clusterId < geometry.baseClusterId || clusterId - geometry.baseClusterId >= geometry.maxPatches) {
        return false;
    }
    uint index = clusterId - geometry.baseClusterId;
    uint3 indices = ((uint3*)geometry.triangles)[index * METALLIC_TESS_TRIANGLES_PER_PATCH + triangle];
    StreamCLASTessellationVertex v0 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.x];
    StreamCLASTessellationVertex v1 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.y];
    StreamCLASTessellationVertex v2 = ((StreamCLASTessellationVertex*)geometry.vertices)[index * METALLIC_TESS_VERTICES_PER_PATCH + indices.z];
    a = float3(v0.x, v0.y, v0.z);
    b = float3(v1.x, v1.y, v1.z);
    c = float3(v2.x, v2.y, v2.z);
    return true;
}

void deformLumenHardwareSkinnedTriangle(
    LumenHardwareTraceScene scene,
    uint instanceId,
    uint pageIndex,
    uint3 pageVertices,
    inout float3 a,
    inout float3 b,
    inout float3 c)
{
    if ((scene.flags & kLumenHWRTFlagHasSkinSidecar) == 0u || scene.streamChanges.index == 0xffffffffu) {
        return;
    }
    StructuredBuffer<uint> changes = resolveUniform(scene.streamChanges);
    uint count, stride;
    changes.GetDimensions(count, stride);
    if (count < METALLIC_STREAM_BLAS_HEADER_WORDS) {
        return;
    }
    uint64_t address = uint64_t(changes[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD]) |
        (uint64_t(changes[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD + 1u]) << 32u);
    if (address == 0u) {
        return;
    }
    StreamCLASSkinningGeometry geometry = *((StreamCLASSkinningGeometry*)address);
    if (geometry.streamInstances == 0u || instanceId >= geometry.streamInstanceCount) {
        return;
    }
    StreamInstance streamInst = ((StreamInstance*)geometry.streamInstances)[instanceId];
    StreamSkinningInstanceHeader skinHeader = loadStreamSkinInstanceBDA(
        geometry.skinInstances, geometry.instanceCount, streamInst.gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) == 0u) {
        return;
    }
    a = deformStreamLocalPositionBDA(
        geometry.skinBones, geometry.boneCount, geometry.skinWeights, geometry.weightCount,
        geometry.skinPageTable, geometry.pageCount, skinHeader, pageIndex, pageVertices.x, false, a);
    b = deformStreamLocalPositionBDA(
        geometry.skinBones, geometry.boneCount, geometry.skinWeights, geometry.weightCount,
        geometry.skinPageTable, geometry.pageCount, skinHeader, pageIndex, pageVertices.y, false, b);
    c = deformStreamLocalPositionBDA(
        geometry.skinBones, geometry.boneCount, geometry.skinWeights, geometry.weightCount,
        geometry.skinPageTable, geometry.pageCount, skinHeader, pageIndex, pageVertices.z, false, c);
}
#endif

float3 transformLumenHitNormalToWorld(float3x4 objectToWorld, float3 localNormal, float3 fallback)
{
    float3 w0 = mul(objectToWorld, float4(1.0f, 0.0f, 0.0f, 0.0f));
    float3 w1 = mul(objectToWorld, float4(0.0f, 1.0f, 0.0f, 0.0f));
    float3 w2 = mul(objectToWorld, float4(0.0f, 0.0f, 1.0f, 0.0f));
    float3 c0 = cross(w1, w2);
    float3 c1 = cross(w2, w0);
    float3 c2 = cross(w0, w1);
    float detSign = dot(w0, c0) < 0.0f ? -1.0f : 1.0f;
    float3 worldN = (c0 * localNormal.x + c1 * localNormal.y + c2 * localNormal.z) * detSign;
    float len2 = dot(worldN, worldN);
    return len2 > 1e-24f ? worldN * rsqrt(len2) : fallback;
}

bool acceptLumenHardwareCandidate(LumenHardwareTraceScene scene, uint candidateInstanceId, bool visibilityRay)
{
    if ((candidateInstanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        candidateInstanceId >= scene.instanceMetaCount) {
        return false;
    }
    LumenHWRTInstanceMeta meta = scene.instanceMeta[candidateInstanceId];
    // Tier A (aligned with UE6 LumenMinimalRayAnyHitShader): skip AlphaBlend translucents.
    if ((meta.flags & kLumenHWRTInstanceAlphaBlend) != 0u) {
        return false;
    }
    if (visibilityRay && (meta.flags & kLumenHWRTInstanceCastShadow) == 0u) {
        return false;
    }
    return true;
}

struct LumenMinimalHardwareHit
{
    bool bHit;
    bool bFrontFace;
    bool bTwoSided;
    bool bIsMoving;
    bool bIsGroomOrUnbacked;
    bool bIsVoxel;
    float hitT;
    float3 outwardWorldNormal;
    uint objectId;
    uint instanceId;
    uint voxelMaterialIndex;
    float2 voxelUV;
#if defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
    uint clusterId;
    uint triangleIndex;
    float2 barycentrics;
#endif
};

LumenMinimalHardwareHit traceLumenHardwareMinimalRay(
    LumenHardwareTraceScene scene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask)
{
    LumenMinimalHardwareHit hit = (LumenMinimalHardwareHit)0;
    hit.hitT = tMax;
    hit.objectId = 0xffffffffu;
    hit.instanceId = 0xffffffffu;
    if (!(tMax > tMin)) {
        return hit;
    }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    uint status = COMMITTED_NOTHING;
    float committedRayT = tMax;
    uint committedInstanceId = 0xffffffffu;
    uint committedClusterId = 0u;
    uint committedTriangleIndex = 0u;
    float2 committedBarycentrics = float2(0.0f);
    float3x4 committedObjectToWorld = float3x4(
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f);
    float3 fetchedA = float3(0.0f);
    float3 fetchedB = float3(0.0f);
    float3 fetchedC = float3(0.0f);

    if (canUseLumenHardwareForceOpaque(scene, instanceMask)) {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(scene.tlas, RAY_FLAG_FORCE_OPAQUE, instanceMask, ray);
        while (query.Proceed()) {}
        status = query.CommittedStatus();
        if (status != COMMITTED_NOTHING) {
            committedRayT = query.CommittedRayT();
            committedInstanceId = query.CommittedInstanceID();
            if (status == COMMITTED_TRIANGLE_HIT &&
                (committedInstanceId & kLumenHWRTGroomInstanceIdBit) == 0u &&
                committedInstanceId < scene.instanceMetaCount) {
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
                committedClusterId = uint(query.CommittedClusterID());
#endif
                committedTriangleIndex = query.CommittedPrimitiveIndex();
                committedBarycentrics = query.CommittedTriangleBarycentrics();
                committedObjectToWorld = query.CommittedObjectToWorld3x4();
#if defined(METALLIC_LUMEN_HWRT_POSITION_FETCH) && METALLIC_LUMEN_HWRT_POSITION_FETCH
                float3 verts[3] = query.CommittedGetIntersectionTriangleVertexPositions();
                fetchedA = verts[0];
                fetchedB = verts[1];
                fetchedC = verts[2];
#endif
            }
        }
    } else {
        StreamVoxelRayGeometry voxelGeom;
        bool hasVoxel = loadLumenHardwareVoxelSidecar(scene, voxelGeom);
        uint bestVoxelLocalIdx = 0u;
        float bestVoxelT = tMax;

        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(scene.tlas, RAY_FLAG_NONE, instanceMask, ray);
        while (query.Proceed()) {
            uint candType = query.CandidateType();
            if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
                acceptLumenHardwareCandidate(scene, query.CandidateInstanceID(), false)) {
                query.CommitNonOpaqueTriangleHit();
            } else if (hasVoxel && candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
                (query.CandidateInstanceID() & kLumenHWRTVoxelInstanceIdBit) != 0u) {
                uint candVoxelIdx = 0u;
                float candT = query.CommittedRayT();
                if (streamVoxelIntersectCandidateBDA(
                        voxelGeom,
                        query.CandidateInstanceID(),
                        query.CandidatePrimitiveIndex(),
                        query.CandidateObjectRayOrigin(),
                        query.CandidateObjectRayDirection(),
                        ray.TMin,
                        query.CommittedRayT(),
                        candVoxelIdx,
                        candT)) {
                    if (candT < bestVoxelT) {
                        bestVoxelT = candT;
                        bestVoxelLocalIdx = candVoxelIdx;
                    }
                    query.CommitProceduralPrimitiveHit(candT);
                }
            }
        }
        status = query.CommittedStatus();
        if (status != COMMITTED_NOTHING) {
            committedRayT = query.CommittedRayT();
            committedInstanceId = query.CommittedInstanceID();
            if (status == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && hasVoxel &&
                (committedInstanceId & kLumenHWRTVoxelInstanceIdBit) != 0u) {
                float3 localN;
                float2 voxelUv;
                uint voxelMat;
                streamVoxelDecodeRayHitBDA(
                    voxelGeom, committedInstanceId, query.CommittedPrimitiveIndex(),
                    bestVoxelLocalIdx, localN, voxelUv, voxelMat);
                hit.bHit = true;
                hit.bIsVoxel = true;
                hit.bTwoSided = true;
                hit.hitT = committedRayT;
                hit.instanceId = committedInstanceId;
                hit.voxelMaterialIndex = voxelMat;
                hit.voxelUV = voxelUv;
                hit.outwardWorldNormal = transformLumenHitNormalToWorld(
                    query.CommittedObjectToWorld3x4(), localN, -direction);
                hit.bFrontFace = dot(hit.outwardWorldNormal, -direction) >= 0.0f;
                return hit;
            }
            if (status == COMMITTED_TRIANGLE_HIT &&
                (committedInstanceId & kLumenHWRTGroomInstanceIdBit) == 0u &&
                (committedInstanceId & kLumenHWRTVoxelInstanceIdBit) == 0u &&
                committedInstanceId < scene.instanceMetaCount) {
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
                committedClusterId = uint(query.CommittedClusterID());
#endif
                committedTriangleIndex = query.CommittedPrimitiveIndex();
                committedBarycentrics = query.CommittedTriangleBarycentrics();
                committedObjectToWorld = query.CommittedObjectToWorld3x4();
#if defined(METALLIC_LUMEN_HWRT_POSITION_FETCH) && METALLIC_LUMEN_HWRT_POSITION_FETCH
                float3 verts[3] = query.CommittedGetIntersectionTriangleVertexPositions();
                fetchedA = verts[0];
                fetchedB = verts[1];
                fetchedC = verts[2];
#endif
            }
        }
    }

    if (status == COMMITTED_NOTHING) {
        return hit;
    }

    hit.bHit = true;
    hit.hitT = committedRayT;
    hit.instanceId = committedInstanceId;

    if (status != COMMITTED_TRIANGLE_HIT ||
        (hit.instanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        hit.instanceId >= scene.instanceMetaCount) {
        hit.bIsGroomOrUnbacked = true;
        hit.bFrontFace = true;
        hit.outwardWorldNormal = -direction;
        return hit;
    }

    LumenHWRTInstanceMeta meta = scene.instanceMeta[hit.instanceId];
    hit.objectId = meta.objectId;
    hit.bTwoSided = (meta.flags & kLumenHWRTInstanceDoubleSided) != 0u;
    hit.bIsMoving = (meta.flags & kLumenHWRTInstanceMoving) != 0u;
#if defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
    hit.clusterId = committedClusterId;
    hit.triangleIndex = committedTriangleIndex;
    hit.barycentrics = committedBarycentrics;
#endif

    float3 a = fetchedA;
    float3 b = fetchedB;
    float3 c = fetchedC;
#if defined(METALLIC_LUMEN_HWRT_POSITION_FETCH) && METALLIC_LUMEN_HWRT_POSITION_FETCH
    bool decoded = true;
#elif defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    bool decoded = decodeLumenHardwareTessellationTriangle(scene, committedClusterId, committedTriangleIndex, a, b, c);
    if (!decoded) {
        uint pageIndex = committedClusterId >> METALLIC_STREAM_CLAS_CLUSTER_SHIFT;
        uint localCluster = committedClusterId & (METALLIC_STREAM_CLAS_CLUSTER_STRIDE - 1u);
        StreamTriangleDecodeContext decodeCtx;
        decoded = decodeStreamCommittedTriangleAtPage(
            pageIndex, localCluster, committedTriangleIndex,
            scene.streamPages, scene.streamPageTable, a, b, c, decodeCtx);
        if (decoded) {
            deformLumenHardwareSkinnedTriangle(scene, hit.instanceId, pageIndex, decodeCtx.vertices, a, b, c);
        }
    }
#else
    bool decoded = decodeLumenHardwareStandardTrianglePositions(scene, hit.instanceId, committedTriangleIndex, a, b, c);
#endif

    if (decoded) {
        float3 localN = cross(b - a, c - a);
        float localLen2 = dot(localN, localN);
        if (localLen2 > 0.0f) {
            hit.outwardWorldNormal = transformLumenHitNormalToWorld(
                committedObjectToWorld, localN * rsqrt(localLen2), -direction);
        } else {
            hit.outwardWorldNormal = -direction;
        }
    } else {
        hit.outwardWorldNormal = -direction;
    }
    hit.bFrontFace = dot(hit.outwardWorldNormal, -direction) >= 0.0f;
    return hit;
}

// Fast occlusion / visibility ray for ReSTIR Temporal Validation, Spatial Visibility, and shadows.
// Returns true if occluded (blocked), false if visible (clear).
public bool traceLumenHardwareVisibilityRay(
    LumenHardwareTraceScene scene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask = kLumenHWRTMaskCastShadow)
{
    if (!(tMax > tMin)) {
        return false;
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    uint effectiveMask = (instanceMask != 0u && instanceMask != 0xffu) ? instanceMask : kLumenHWRTMaskCastShadow;
    if (canUseLumenHardwareForceOpaque(scene, effectiveMask)) {
        const uint fastFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE;
        RayQuery<fastFlags> query;
        query.TraceRayInline(scene.tlas, fastFlags, effectiveMask, ray);
        while (query.Proceed()) {}
        return query.CommittedStatus() != COMMITTED_NOTHING;
    }

    StreamVoxelRayGeometry voxelGeom;
    bool hasVoxel = loadLumenHardwareVoxelSidecar(scene, voxelGeom);

    const uint rayFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<rayFlags> query;
    query.TraceRayInline(scene.tlas, rayFlags, effectiveMask, ray);
    while (query.Proceed()) {
        uint candType = query.CandidateType();
        if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptLumenHardwareCandidate(scene, query.CandidateInstanceID(), true)) {
            query.CommitNonOpaqueTriangleHit();
        } else if (hasVoxel && candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
            (query.CandidateInstanceID() & kLumenHWRTVoxelInstanceIdBit) != 0u) {
            uint candVoxelIdx = 0u;
            float candT = query.CommittedRayT();
            if (streamVoxelIntersectCandidateBDA(
                    voxelGeom,
                    query.CandidateInstanceID(),
                    query.CandidatePrimitiveIndex(),
                    query.CandidateObjectRayOrigin(),
                    query.CandidateObjectRayDirection(),
                    ray.TMin,
                    query.CommittedRayT(),
                    candVoxelIdx,
                    candT)) {
                query.CommitProceduralPrimitiveHit(candT);
            }
        }
    }
    return query.CommittedStatus() != COMMITTED_NOTHING;
}

// Shared inline RayQuery + Surface Cache evaluation (aligned with UE6 TraceSurfaceCacheRay).
public LumenHardwareRayResult traceLumenHardwareRaySurfaceCache(
    LumenHardwareTraceScene scene,
    LumenHardwareRayInput input)
{
    LumenHardwareRayResult result = (LumenHardwareRayResult)0;
    result.hitDistance = input.tMax;
    result.objectId = 0xffffffffu;
    result.instanceId = 0xffffffffu;
    result.dominantCardIndex = 0xffffffffu;

    uint mask = (input.instanceMask != 0u && input.instanceMask != 0xffu)
        ? input.instanceMask
        : kLumenHWRTMaskOpaqueAndMasked;
    float rayTMin = max(input.tMin, 0.0f);
    LumenMinimalHardwareHit hit = traceLumenHardwareMinimalRay(
        scene, input.origin, input.direction, rayTMin, input.tMax, mask);

    // UE6 AVOID_SELF_INTERSECTIONS_MODE_RETRACE: single retrace on short backface or two-sided self-hits.
    if (input.avoidSelfIntersections && hit.bHit && !hit.bIsGroomOrUnbacked) {
        float skipDistance = -1.0f;
        if (hit.bTwoSided) {
            if (hit.hitT < scene.skipTwoSidedHitDistance) {
                skipDistance = hit.hitT + 0.001f;
            }
        } else if (!hit.bFrontFace) {
            if (hit.hitT < scene.skipBackFaceHitDistance) {
                skipDistance = scene.skipBackFaceHitDistance;
            }
        }
        if (skipDistance > rayTMin && skipDistance < input.tMax) {
            hit = traceLumenHardwareMinimalRay(
                scene, input.origin, input.direction, skipDistance, input.tMax, mask);
        }
    }

    if (!hit.bHit) {
        return result;
    }

    result.bHit = true;
    result.bFrontFace = hit.bFrontFace;
    result.bTwoSided = hit.bTwoSided;
    result.bIsMoving = hit.bIsMoving;
    result.bIsGroomOrUnbacked = hit.bIsGroomOrUnbacked;
    result.hitDistance = hit.hitT;
    result.hitPosition = input.origin + input.direction * hit.hitT;
    result.objectId = hit.objectId;
    result.instanceId = hit.instanceId;
#if defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
    result.hitClusterId = hit.clusterId;
    result.hitTriangleIndex = hit.triangleIndex;
    result.hitBarycentrics = hit.barycentrics;
#endif
    // Flip toward incident ray for two-sided backface hits so shading & SurfaceCache sample the facing side.
    result.geometryWorldNormal = (hit.bTwoSided && !hit.bFrontFace)
        ? -hit.outwardWorldNormal
        : hit.outwardWorldNormal;

    if (!input.sampleSurfaceCache || hit.bIsGroomOrUnbacked) {
        return result;
    }

    // Single-sided backface hit: return dark hit (blocks leaks, never samples exterior card).
    if (!hit.bFrontFace && !hit.bTwoSided) {
        return result;
    }

    // UE6 MinTraceDistanceToSampleSurfaceCache: suppress near-field GI feedback loops cleanly.
    if (hit.hitT < input.minSurfaceCacheDistance) {
        result.bValidSurfaceCache = true;
        result.radiance = float3(0.0f);
        return result;
    }

    float surfaceCacheBias = input.surfaceCacheBias > 0.0f
        ? input.surfaceCacheBias
        : scene.defaultSurfaceCacheBias;
    LumenCardSampleAccumulator acc = initLumenCardSampleAccumulator();
    sampleLumenMeshCards(scene.cache, hit.objectId, result.hitPosition, result.geometryWorldNormal,
        surfaceCacheBias, acc);
    if (acc.sampleWeightSum > 0.0f) {
        result.bValidSurfaceCache = true;
        result.radiance = evaluateLumenCardRadiance(acc);
        result.dominantCardIndex = acc.cardIndex;
        result.cardAtlasUV = acc.physicalAtlasUV;
        result.cardTexelWeights = acc.texelWeights;
    }
    return result;
}

struct LumenMinimalHardwareMaterialHit
{
    LumenMinimalHardwareHit base;
    uint clusterId;
    uint triangleIndex;
    float2 barycentrics;
};

LumenMinimalHardwareMaterialHit traceLumenHardwareMinimalRayMaterial(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask)
{
    LumenMinimalHardwareMaterialHit outHit = (LumenMinimalHardwareMaterialHit)0;
    outHit.base.hitT = tMax;
    outHit.base.objectId = 0xffffffffu;
    outHit.base.instanceId = 0xffffffffu;
    if (!(tMax > tMin)) {
        return outHit;
    }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    StreamVoxelRayGeometry voxelGeom;
    bool hasVoxel = loadLumenHardwareVoxelSidecar(scene, voxelGeom);
    uint bestVoxelLocalIdx = 0u;
    float bestVoxelT = tMax;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene.tlas, RAY_FLAG_NONE, instanceMask, ray);
    while (query.Proceed()) {
        uint candType = query.CandidateType();
        if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptLumenHardwareCandidateMaterial(scene, matScene, query.CandidateInstanceID(),
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
                uint(query.CandidateClusterID()),
#else
                0u,
#endif
                query.CandidatePrimitiveIndex(),
                query.CandidateTriangleBarycentrics(), false)) {
            query.CommitNonOpaqueTriangleHit();
        } else if (hasVoxel && candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
            (query.CandidateInstanceID() & kLumenHWRTVoxelInstanceIdBit) != 0u) {
            uint candVoxelIdx = 0u;
            float candT = query.CommittedRayT();
            if (streamVoxelIntersectCandidateBDA(
                    voxelGeom,
                    query.CandidateInstanceID(),
                    query.CandidatePrimitiveIndex(),
                    query.CandidateObjectRayOrigin(),
                    query.CandidateObjectRayDirection(),
                    ray.TMin,
                    query.CommittedRayT(),
                    candVoxelIdx,
                    candT)) {
                if (candT < bestVoxelT) {
                    bestVoxelT = candT;
                    bestVoxelLocalIdx = candVoxelIdx;
                }
                query.CommitProceduralPrimitiveHit(candT);
            }
        }
    }

    uint status = query.CommittedStatus();
    if (status == COMMITTED_NOTHING) {
        return outHit;
    }

    outHit.base.bHit = true;
    outHit.base.hitT = query.CommittedRayT();
    outHit.base.instanceId = query.CommittedInstanceID();

    if (status == COMMITTED_PROCEDURAL_PRIMITIVE_HIT && hasVoxel &&
        (outHit.base.instanceId & kLumenHWRTVoxelInstanceIdBit) != 0u) {
        float3 localN;
        float2 voxelUv;
        uint voxelMat;
        streamVoxelDecodeRayHitBDA(
            voxelGeom, outHit.base.instanceId, query.CommittedPrimitiveIndex(),
            bestVoxelLocalIdx, localN, voxelUv, voxelMat);
        outHit.base.bIsVoxel = true;
        outHit.base.bTwoSided = true;
        outHit.base.voxelMaterialIndex = voxelMat;
        outHit.base.voxelUV = voxelUv;
        outHit.base.outwardWorldNormal = transformLumenHitNormalToWorld(
            query.CommittedObjectToWorld3x4(), localN, -direction);
        outHit.base.bFrontFace = dot(outHit.base.outwardWorldNormal, -direction) >= 0.0f;
        return outHit;
    }

    if (status != COMMITTED_TRIANGLE_HIT ||
        (outHit.base.instanceId & kLumenHWRTGroomInstanceIdBit) != 0u ||
        (outHit.base.instanceId & kLumenHWRTVoxelInstanceIdBit) != 0u ||
        outHit.base.instanceId >= scene.instanceMetaCount) {
        outHit.base.bIsGroomOrUnbacked = true;
        outHit.base.bFrontFace = true;
        outHit.base.outwardWorldNormal = -direction;
        return outHit;
    }

    LumenHWRTInstanceMeta meta = scene.instanceMeta[outHit.base.instanceId];
    outHit.base.objectId = meta.objectId;
    outHit.base.bTwoSided = (meta.flags & kLumenHWRTInstanceDoubleSided) != 0u;
    outHit.base.bIsMoving = (meta.flags & kLumenHWRTInstanceMoving) != 0u;

#if (defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING) || \
    (defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK)
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    outHit.clusterId = uint(query.CommittedClusterID());
#else
    outHit.clusterId = 0u;
#endif
    outHit.triangleIndex = query.CommittedPrimitiveIndex();
    outHit.barycentrics = query.CommittedTriangleBarycentrics();
#endif

    float3 a = float3(0.0f);
    float3 b = float3(0.0f);
    float3 c = float3(0.0f);
#if defined(METALLIC_LUMEN_HWRT_POSITION_FETCH) && METALLIC_LUMEN_HWRT_POSITION_FETCH
    float3 verts[3] = query.CommittedGetIntersectionTriangleVertexPositions();
    a = verts[0];
    b = verts[1];
    c = verts[2];
    bool decoded = true;
#elif defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
    uint clusterId = uint(query.CommittedClusterID());
    uint triangleIndex = query.CommittedPrimitiveIndex();
    bool decoded = decodeLumenHardwareTessellationTriangle(scene, clusterId, triangleIndex, a, b, c);
    if (!decoded) {
        uint pageIndex = clusterId >> METALLIC_STREAM_CLAS_CLUSTER_SHIFT;
        uint localCluster = clusterId & (METALLIC_STREAM_CLAS_CLUSTER_STRIDE - 1u);
        StreamTriangleDecodeContext decodeCtx;
        decoded = decodeStreamCommittedTriangleAtPage(
            pageIndex, localCluster, triangleIndex,
            scene.streamPages, scene.streamPageTable, a, b, c, decodeCtx);
        if (decoded) {
            deformLumenHardwareSkinnedTriangle(scene, outHit.base.instanceId, pageIndex, decodeCtx.vertices, a, b, c);
        }
    }
#else
    uint triangleIndex = query.CommittedPrimitiveIndex();
    bool decoded = decodeLumenHardwareStandardTrianglePositions(scene, outHit.base.instanceId, triangleIndex, a, b, c);
#endif

    if (decoded) {
        float3 localN = cross(b - a, c - a);
        float localLen2 = dot(localN, localN);
        if (localLen2 > 0.0f) {
            outHit.base.outwardWorldNormal = transformLumenHitNormalToWorld(
                query.CommittedObjectToWorld3x4(), localN * rsqrt(localLen2), -direction);
        } else {
            outHit.base.outwardWorldNormal = -direction;
        }
    } else {
        outHit.base.outwardWorldNormal = -direction;
    }
    outHit.base.bFrontFace = dot(outHit.base.outwardWorldNormal, -direction) >= 0.0f;
    return outHit;
}

// Tier B Alpha-Mask-aware visibility ray (returns true if occluded, false if clear).
// When METALLIC_LUMEN_HWRT_ALPHA_MASK is disabled, compiles straight to the Tier A fast path.
public bool traceLumenHardwareVisibilityRay(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    float3 origin,
    float3 direction,
    float tMin,
    float tMax,
    uint instanceMask = kLumenHWRTMaskCastShadow)
{
#if defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK
    if (!(tMax > tMin)) {
        return false;
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = max(tMin, 0.0f);
    ray.TMax = tMax;

    StreamVoxelRayGeometry voxelGeom;
    bool hasVoxel = loadLumenHardwareVoxelSidecar(scene, voxelGeom);

    const uint rayFlags = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    RayQuery<rayFlags> query;
    query.TraceRayInline(scene.tlas, rayFlags, instanceMask, ray);
    while (query.Proceed()) {
        uint candType = query.CandidateType();
        if (candType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptLumenHardwareCandidateMaterial(scene, matScene, query.CandidateInstanceID(),
#if defined(METALLIC_LUMEN_HWRT_CLUSTER_AS) && METALLIC_LUMEN_HWRT_CLUSTER_AS
                uint(query.CandidateClusterID()),
#else
                0u,
#endif
                query.CandidatePrimitiveIndex(),
                query.CandidateTriangleBarycentrics(), true)) {
            query.CommitNonOpaqueTriangleHit();
        } else if (hasVoxel && candType == CANDIDATE_PROCEDURAL_PRIMITIVE &&
            (query.CandidateInstanceID() & kLumenHWRTVoxelInstanceIdBit) != 0u) {
            uint candVoxelIdx = 0u;
            float candT = query.CommittedRayT();
            if (streamVoxelIntersectCandidateBDA(
                    voxelGeom,
                    query.CandidateInstanceID(),
                    query.CandidatePrimitiveIndex(),
                    query.CandidateObjectRayOrigin(),
                    query.CandidateObjectRayDirection(),
                    ray.TMin,
                    query.CommittedRayT(),
                    candVoxelIdx,
                    candT)) {
                query.CommitProceduralPrimitiveHit(candT);
            }
        }
    }
    return query.CommittedStatus() != COMMITTED_NOTHING;
#else
    return traceLumenHardwareVisibilityRay(scene, origin, direction, tMin, tMax, instanceMask);
#endif
}

// Tier 2 Hit-Lighting Lite evaluation (inline compute, zero RayGen/SBT).
// Formula:
//   - Unlit (KHR_materials_unlit): max(baseColor, 0)
//   - Lit: emissive + directSun (1 alpha-mask-aware HWRT visibility ray) + skyAmbient (0.25 * sky(N, 2.0) * diffuse / pi)
// where diffuse = saturate(baseColor) * (1 - metallic) + lerp(0.04, saturate(baseColor), metallic) * 0.45.
float3 evaluateLumenHardwareHitLighting(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    LumenMinimalHardwareMaterialHit hit,
    float3 hitPosition,
    float3 shadingNormal,
    uint instanceMask,
    bool bAlphaMaskSunShadow = true)
{
    if (matScene.materialCount == 0u) {
        return float3(0.0f);
    }
    uint materialIndex = 0u;
    if (hit.base.bIsVoxel) {
        materialIndex = hit.base.voxelMaterialIndex;
    } else {
        if (hit.base.instanceId >= matScene.streamInstanceCount) {
            return float3(0.0f);
        }
        materialIndex = resolveLumenHardwareMaterialIndex(matScene, hit.base.instanceId);
    }
    if (materialIndex >= matScene.materialCount) {
        return float3(0.0f);
    }

    float4 baseColorFactor = matScene.materials[materialIndex].baseColor;
    float4 emissiveFactor = matScene.materials[materialIndex].emissive;
    float metallicFactor = matScene.materials[materialIndex].params.x;
    MaterialTextureInfo baseTex = matScene.materials[materialIndex].baseColorTexture;
    MaterialTextureInfo mrTex = matScene.materials[materialIndex].metallicRoughnessTexture;
    MaterialTextureInfo emissiveTex = matScene.materials[materialIndex].emissiveTexture;

    bool hasAnyTex = (baseTex.textureIndex != 0xffffffffu) ||
        (mrTex.textureIndex != 0xffffffffu) ||
        (emissiveTex.textureIndex != 0xffffffffu);
    float2 baseUv = hit.base.bIsVoxel
        ? hit.base.voxelUV
        : (hasAnyTex
            ? decodeLumenHardwareTexcoord(scene, matScene, hit.base.instanceId, hit.clusterId, hit.triangleIndex, hit.barycentrics)
            : float2(0.0f));

    float3 baseColor = baseColorFactor.rgb;
    float4 baseSample;
    if (trySampleLumenHardwareMaterialTexture(matScene, baseTex, baseUv, baseSample)) {
        baseColor = materialTextureModulate(baseColor, baseSample.rgb, baseTex.transform0.w);
    }

    // KHR_materials_unlit: base color is emitted radiance directly; diffuse & sun terms are zero.
    if (emissiveFactor.w > 0.5f) {
        return select(isnan(baseColor) || isinf(baseColor), float3(0.0f), max(baseColor, float3(0.0f)));
    }

    float metallic = saturate(metallicFactor);
    float4 mrSample;
    if (trySampleLumenHardwareMaterialTexture(matScene, mrTex, baseUv, mrSample)) {
        metallic = saturate(metallicFactor * mrSample.b);
    }

    float3 emissive = max(emissiveFactor.rgb, float3(0.0f));
    float4 emissiveSample;
    if (trySampleLumenHardwareMaterialTexture(matScene, emissiveTex, baseUv, emissiveSample)) {
        emissive = max(materialTextureModulate(emissiveFactor.rgb, emissiveSample.rgb, emissiveTex.transform0.w), float3(0.0f));
    }

    float3 clampedBase = saturate(baseColor);
    float3 diffuseColor = clampedBase * (1.0f - metallic) + lerp(float3(0.04f), clampedBase, metallic) * 0.45f;
    float3 diffuseLambert = diffuseColor * (1.0f / kLumenHWRTPi);

    float3 directSun = float3(0.0f);
    float sunLum = max(matScene.sunRadiance.x, max(matScene.sunRadiance.y, matScene.sunRadiance.z));
    float NoL = dot(shadingNormal, matScene.sunDirection);
    if (sunLum > 0.0f && NoL > 0.0f) {
        float3 shadowOrigin = hitPosition + shadingNormal * 0.01f;
        bool occluded = false;
        if (matScene.sunShadowEnabled) {
            uint shadowMask = (instanceMask != 0u && instanceMask != 0xffu) ? instanceMask : kLumenHWRTMaskCastShadow;
            occluded = bAlphaMaskSunShadow
                ? traceLumenHardwareVisibilityRay(scene, matScene, shadowOrigin, matScene.sunDirection, 0.001f, 200.0f, shadowMask)
                : traceLumenHardwareVisibilityRay(scene, shadowOrigin, matScene.sunDirection, 0.001f, 200.0f, shadowMask);
        }
        if (!occluded) {
            directSun = diffuseLambert * matScene.sunRadiance * NoL;
        }
    }

    float3 indirectFallback = sampleLumenSky(matScene.sky, shadingNormal, 2.0f) * diffuseLambert * 0.25f;
    float3 hitRadiance = emissive + directSun + indirectFallback;
    return select(isnan(hitRadiance) || isinf(hitRadiance), float3(0.0f), max(hitRadiance, float3(0.0f)));
}

public float3 evaluateLumenHardwareHitLightingBookmark(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    uint instanceId,
    uint clusterId,
    uint triangleIndex,
    float2 barycentrics,
    float3 hitPosition,
    float3 shadingNormal,
    uint instanceMask = 0xffu)
{
    LumenMinimalHardwareMaterialHit hit = (LumenMinimalHardwareMaterialHit)0;
    hit.base.bHit = true;
    hit.base.instanceId = instanceId;
    hit.clusterId = clusterId;
    hit.triangleIndex = triangleIndex;
    hit.barycentrics = barycentrics;
    // Indirect-bounce ReSTIR Hit-Lighting uses fixed-function Tier A opaque sun shadow rays to avoid
    // shader-loop Alpha-Mask RayQuery overhead inside compacted indirect dispatches.
    return evaluateLumenHardwareHitLighting(scene, matScene, hit, hitPosition, shadingNormal, instanceMask, false);
}

// Material-aware overload supporting Tier B Alpha-Mask (METALLIC_LUMEN_HWRT_ALPHA_MASK=1)
// and Tier 2 Hit-Lighting Lite (METALLIC_LUMEN_HWRT_HIT_LIGHTING=1).
// When both macros are disabled, compiles straight to the Phase 1/2 Tier A SurfaceCache path.
public LumenHardwareRayResult traceLumenHardwareRaySurfaceCache(
    LumenHardwareTraceScene scene,
    LumenHardwareMaterialScene matScene,
    LumenHardwareRayInput input)
{
#if (defined(METALLIC_LUMEN_HWRT_ALPHA_MASK) && METALLIC_LUMEN_HWRT_ALPHA_MASK) || \
    (defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING)
    LumenHardwareRayResult result = (LumenHardwareRayResult)0;
    result.hitDistance = input.tMax;
    result.objectId = 0xffffffffu;
    result.instanceId = 0xffffffffu;
    result.dominantCardIndex = 0xffffffffu;

    uint mask = (input.instanceMask != 0u && input.instanceMask != 0xffu)
        ? input.instanceMask
        : kLumenHWRTMaskOpaqueAndMasked;
    float rayTMin = max(input.tMin, 0.0f);
    LumenMinimalHardwareMaterialHit hit = traceLumenHardwareMinimalRayMaterial(
        scene, matScene, input.origin, input.direction, rayTMin, input.tMax, mask);

    // UE6 AVOID_SELF_INTERSECTIONS_MODE_RETRACE: single retrace on short backface or two-sided self-hits.
    if (input.avoidSelfIntersections && hit.base.bHit && !hit.base.bIsGroomOrUnbacked) {
        float skipDistance = -1.0f;
        if (hit.base.bTwoSided) {
            if (hit.base.hitT < scene.skipTwoSidedHitDistance) {
                skipDistance = hit.base.hitT + 0.001f;
            }
        } else if (!hit.base.bFrontFace) {
            if (hit.base.hitT < scene.skipBackFaceHitDistance) {
                skipDistance = scene.skipBackFaceHitDistance;
            }
        }
        if (skipDistance > rayTMin && skipDistance < input.tMax) {
            hit = traceLumenHardwareMinimalRayMaterial(
                scene, matScene, input.origin, input.direction, skipDistance, input.tMax, mask);
        }
    }

    if (!hit.base.bHit) {
        return result;
    }

    result.bHit = true;
    result.bFrontFace = hit.base.bFrontFace;
    result.bTwoSided = hit.base.bTwoSided;
    result.bIsMoving = hit.base.bIsMoving;
    result.bIsGroomOrUnbacked = hit.base.bIsGroomOrUnbacked;
    result.hitDistance = hit.base.hitT;
    result.hitPosition = input.origin + input.direction * hit.base.hitT;
    result.objectId = hit.base.objectId;
    result.instanceId = hit.base.instanceId;
#if defined(METALLIC_LUMEN_HWRT_HIT_BOOKMARK) && METALLIC_LUMEN_HWRT_HIT_BOOKMARK
    result.hitClusterId = hit.clusterId;
    result.hitTriangleIndex = hit.triangleIndex;
    result.hitBarycentrics = hit.barycentrics;
#endif
    result.geometryWorldNormal = (hit.base.bTwoSided && !hit.base.bFrontFace)
        ? -hit.base.outwardWorldNormal
        : hit.base.outwardWorldNormal;

    if (!input.sampleSurfaceCache || hit.base.bIsGroomOrUnbacked) {
        return result;
    }

    // Single-sided backface hit: return dark hit (blocks leaks, never samples exterior card or Hit-Lighting).
    if (!hit.base.bFrontFace && !hit.base.bTwoSided) {
        return result;
    }

    // UE6 MinTraceDistanceToSampleSurfaceCache: suppress near-field GI feedback loops cleanly.
    if (hit.base.hitT < input.minSurfaceCacheDistance) {
        result.bValidSurfaceCache = true;
        result.radiance = float3(0.0f);
        return result;
    }

#if defined(METALLIC_LUMEN_HWRT_HIT_LIGHTING) && METALLIC_LUMEN_HWRT_HIT_LIGHTING
    if (!input.forceHitLighting && !hit.base.bIsVoxel) {
        float surfaceCacheBias = input.surfaceCacheBias > 0.0f
            ? input.surfaceCacheBias
            : scene.defaultSurfaceCacheBias;
        LumenCardSampleAccumulator acc = initLumenCardSampleAccumulator();
        sampleLumenMeshCards(scene.cache, hit.base.objectId, result.hitPosition, result.geometryWorldNormal,
            surfaceCacheBias, acc);
        if (acc.sampleWeightSum > 0.0f) {
            result.bValidSurfaceCache = true;
            result.radiance = evaluateLumenCardRadiance(acc);
            result.dominantCardIndex = acc.cardIndex;
            result.cardAtlasUV = acc.physicalAtlasUV;
            result.cardTexelWeights = acc.texelWeights;
        }
    }
    if (input.forceHitLighting || hit.base.bIsVoxel || !result.bValidSurfaceCache) {
        result.radiance = evaluateLumenHardwareHitLighting(
            scene, matScene, hit, result.hitPosition, result.geometryWorldNormal, input.instanceMask);
        result.bHitLightingEvaluated = true;
    }
#else
    float surfaceCacheBias = input.surfaceCacheBias > 0.0f
        ? input.surfaceCacheBias
        : scene.defaultSurfaceCacheBias;
    LumenCardSampleAccumulator acc = initLumenCardSampleAccumulator();
    sampleLumenMeshCards(scene.cache, hit.base.objectId, result.hitPosition, result.geometryWorldNormal,
        surfaceCacheBias, acc);
    if (acc.sampleWeightSum > 0.0f) {
        result.bValidSurfaceCache = true;
        result.radiance = evaluateLumenCardRadiance(acc);
        result.dominantCardIndex = acc.cardIndex;
        result.cardAtlasUV = acc.physicalAtlasUV;
        result.cardTexelWeights = acc.texelWeights;
    }
#endif
    return result;
#else
    return traceLumenHardwareRaySurfaceCache(scene, input);
#endif
}
} // namespace Metallic.Lumen
