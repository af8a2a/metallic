implementing SceneSurface;

import Core;
import Material;
import OpenPBRMaterialParameters;
import RTXCRMaterialParameters;
import Lighting;
import StreamTextureSampling;

namespace Metallic.SceneSurface
{
using Metallic;
using Metallic.Material;
using Metallic.Lighting;

#if SHARC_UPDATE
#define SCENE_RESOURCE_FIELD(fieldName, FieldType, fieldOffset) (getSceneResourceParameters().fieldName)
#else
#define SCENE_RESOURCE_FIELD(fieldName, FieldType, fieldOffset) (getSceneResourceParameterField<FieldType>(fieldOffset))
#endif

public RWTexture2D<float4> sceneOutput()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(output, ResourceHandle<RWTexture2D<float4>>, kSceneOutputOffset));
}

public struct PathTracePrimitive
{
    public uint firstVertex;
    public uint vertexCount;
    public uint firstIndex;
    public uint indexCount;
    public uint flags;
    public uint padding0;
    public uint padding1;
    public uint padding2;
};

public struct PathTraceInstance
{
    public uint primitiveIndex;
    public uint materialIndex;
    public uint flags;
    public float rayConeLodConstant;
};

internal ResourceHandle<ByteAddressBuffer> sceneMaterialBufferHandle()
{
    return SCENE_RESOURCE_FIELD(materials, ResourceHandle<ByteAddressBuffer>, kSceneMaterialsOffset);
}

public StructuredBuffer<SceneMaterialData> sceneMaterials()
{
    return resolveBuffer<StructuredBuffer<SceneMaterialData>>(sceneMaterialBufferHandle());
}

public ByteAddressBuffer sceneMaterialBuffer()
{
    return resolveUniform(sceneMaterialBufferHandle());
}

public RWTexture2D<float4> sceneHistoryCurrent()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(accumulationCurrent, ResourceHandle<RWTexture2D<float4>>, kSceneAccumulationCurrentOffset));
}

public RWTexture2D<float4> sceneHistoryPrevious()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(accumulationPrevious, ResourceHandle<RWTexture2D<float4>>, kSceneAccumulationPreviousOffset));
}

[ForceInline]
public Texture2D<float4> sceneMaterialTexture(uint index)
{
    return resolveNonUniform(ResourceHandle<Texture2D<float4>>(getSceneResourceParameterField<BufferSpan<uint>>(kSceneMaterialTexturesOffset).load(index)));
}

[ForceInline]
public SamplerState sceneMaterialSampler()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(materialSampler, SamplerHandle, kSceneMaterialSamplerOffset));
}

[ForceInline]
public StructuredBuffer<TextureSamplingMetadata> sceneTextureSamplingMetadata()
{
    return resolveBuffer<StructuredBuffer<TextureSamplingMetadata>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneTextureSamplingMetadataOffset));
}

[ForceInline]
public ByteAddressBuffer sceneMaterialValues()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(materialValues, ResourceHandle<ByteAddressBuffer>, kSceneMaterialValuesOffset));
}

[ForceInline]
public Texture2D<float4> sceneEnvironmentMap()
{
    return resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float4>>>(kSceneEnvironmentMapOffset));
}

[ForceInline]
public Texture2D<float> sceneEnvironmentImportancePdf()
{
    return resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneEnvironmentPdfOffset));
}

[ForceInline]
public RWStructuredBuffer<uint> sceneTextureDemandMip()
{
    return resolveBuffer<RWStructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneTextureDemandMipOffset));
}

[ForceInline]
public RWStructuredBuffer<uint> sceneTextureDemandHits()
{
    return resolveBuffer<RWStructuredBuffer<uint>>(getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneTextureDemandHitsOffset));
}

public StructuredBuffer<GPUPunctualLight> sceneLights()
{
    return resolveBuffer<StructuredBuffer<GPUPunctualLight>>(SCENE_RESOURCE_FIELD(lights, ResourceHandle<ByteAddressBuffer>, kSceneLightsOffset));
}

public Texture2D<float> sceneLightsPdf()
{
    return resolveUniform(SCENE_RESOURCE_FIELD(lightsPdf, ResourceHandle<Texture2D<float>>, kSceneLightsPdfOffset));
}

public StructuredBuffer<uint4> sceneReGIRGrid()
{
    return resolveBuffer<StructuredBuffer<uint4>>(SCENE_RESOURCE_FIELD(regirGrid, ResourceHandle<ByteAddressBuffer>, kSceneReGIRGridOffset));
}

public EnvironmentResourceParameters getSceneEnvironmentResources()
{
    return SCENE_RESOURCE_FIELD(environment, EnvironmentResourceParameters, kSceneEnvironmentOffset);
}

#undef SCENE_RESOURCE_FIELD


public static const uint kInvalidMaterialTextureIndex = 0xffffffffu;
public static const uint kPrimitiveHasAuthoredTangents = 1u;
public static const uint kEnvironmentModeProcedural = 0u;
public static const uint kEnvironmentModeMap = 1u;
public static const uint kEnvironmentModeDisabled = 2u;
public static const uint kGroomRayInstanceIdBit = 0x00800000u;
public static const uint kGroomMaterialIndexBit = 0x80000000u;

#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
public ByteAddressBuffer sceneGroomSegmentsBuffer()
{
#if defined(METALLIC_GROOM_SEGMENTS_OFFSET) && (METALLIC_GROOM_SEGMENTS_OFFSET == 440)
    return resolveUniform(getResourceParameterField<SceneWavefrontResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneWavefrontGroomSegmentsOffset));
#else
    return resolveUniform(getResourceParameterField<SceneGroomResourceParameters, ResourceHandle<ByteAddressBuffer>>(
        kSceneGroomSegmentsOffset));
#endif
}

public StructuredBuffer<SceneMaterialData> sceneGroomMaterials()
{
#if defined(METALLIC_GROOM_MATERIALS_OFFSET) && (METALLIC_GROOM_MATERIALS_OFFSET == 444)
    return resolveBuffer<StructuredBuffer<SceneMaterialData>>(
        getResourceParameterField<SceneWavefrontResourceParameters, ResourceHandle<ByteAddressBuffer>>(
            kSceneWavefrontGroomMaterialsOffset));
#else
    return resolveBuffer<StructuredBuffer<SceneMaterialData>>(
        getResourceParameterField<SceneGroomResourceParameters, ResourceHandle<ByteAddressBuffer>>(
            kSceneGroomMaterialsOffset));
#endif
}

// Reconstructs the previous-frame world position of an animated Groom segment hit
// from StrandSegmentHot (64 B) + StrandSegmentCold (48 B, total stride 112 B)
// so DLSS-RR receives exact camera + XPBD/DeformScalp hair motion vectors.
public float3 resolveGroomPreviousWorldPosition(uint segIdx, float3 worldPos)
{
    ByteAddressBuffer segs = sceneGroomSegmentsBuffer();
    uint totalBytes = 0u;
    segs.GetDimensions(totalBytes);
    uint segCap = totalBytes / 112u;
    if (segIdx >= segCap) {
        return worldPos;
    }
    uint hotBase = segIdx * 64u;
    float3 p0 = asfloat(segs.Load4(hotBase + 0u)).xyz;
    float3 p1 = asfloat(segs.Load4(hotBase + 16u)).xyz;
    float3 axis = p1 - p0;
    float axisLen2 = dot(axis, axis);
    float u = axisLen2 > 1e-12 ? saturate(dot(worldPos - p0, axis) / axisLen2) : 0.5;
    float3 spinePos = lerp(p0, p1, u);
    float3 radial = worldPos - spinePos;

    uint coldBase = segCap * 64u + segIdx * 48u;
    float3 prevA = asfloat(segs.Load4(coldBase + 16u)).xyz;
    float3 prevB = asfloat(segs.Load4(coldBase + 32u)).xyz;
    return lerp(prevA, prevB, u) + radial;
}
#endif

public SceneMaterialData loadSceneMaterial(uint materialIndex)
{
#if defined(METALLIC_GROOM_RAY_TRACING) && METALLIC_GROOM_RAY_TRACING
    if ((materialIndex & kGroomMaterialIndexBit) != 0u) {
        return sceneGroomMaterials()[materialIndex & 0x7fffffffu];
    }
#endif
    return sceneMaterials()[materialIndex];
}

public uint sceneMaterialCount()
{
    uint bufferCount, stride;
    sceneMaterials().GetDimensions(bufferCount, stride);
    if (bufferCount == 0u) { return 0u; }
    // The material array can be followed by optional terrain binding records.
    uint materialCount = sceneMaterials()[0].terrainLayerBinding.y;
    return materialCount != 0u ? materialCount : bufferCount;
}

public OpenPBRMaterialParameters loadSceneOpenPBRMaterial(uint materialIndex)
{
    return sceneOpenPBRParameters(loadSceneMaterial(materialIndex));
}

public RTXCRHairMaterialParameters loadSceneFiberMaterial(uint materialIndex)
{
    return sceneFiberParameters(loadSceneMaterial(materialIndex));
}

} // namespace Metallic.SceneSurface
