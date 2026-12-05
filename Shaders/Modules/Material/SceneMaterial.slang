#language slang 2026
implementing Material;

namespace Metallic.Material
{
// Shared upload ABI for path tracing and deferred material classification.
public struct MaterialTextureInfo
{
    public uint textureIndex;
    public uint texCoord;
    // Nonnegative: exact POT dimension LOD. Negative: source pixel area,
    // retaining GPU log2 rounding for NPOT dimensions.
    public float sourceLodTerm;
    public uint sourceMipCount;
    public float4 transform0;
    public float4 transform1;
};

public float2 transformMaterialUv(MaterialTextureInfo textureInfo, float2 uv)
{
    return float2(
        dot(textureInfo.transform0.xy, uv) + textureInfo.transform0.z,
        dot(textureInfo.transform1.xy, uv) + textureInfo.transform1.z);
}

public struct TerrainLayerTextureBindings
{
    public MaterialTextureInfo baseColor;
    public MaterialTextureInfo normal;
    public MaterialTextureInfo roughness;
    public float4 triplanar; // xy: inverse tile size (m), z: normal strength, w: base color texture mix
    public float4 triplanarBaseColor; // xyz: mean base color in the working color space
};

public static const uint kTerrainPackedRoughnessShift = 8u;

public struct TerrainLayerMaterialHeader
{
    public MaterialTextureInfo weightMaps[2];
    // x: layer count, y: default layer index, z: weight map count, w: triplanar and packed roughness masks
    public uint4 settings;
    public uint4 weightSlots[2]; // weightMap * 4 + channel
};

public struct TerrainLayerMaterialData
{
    public TerrainLayerMaterialHeader header;
    public TerrainLayerTextureBindings layers[8];
};

public struct SceneMaterialData
{
    public float4 baseColor;
    public float4 emissive;
    public float4 params;
    public float4 textureParams;
    public float4 glassParams;
    public float4 attenuationColor;
    public float4 diffuseTransmission;
    public float4 rtxcrHairBaseColor;
    public float4 rtxcrHairParams0;
    public float4 rtxcrHairParams1;
    public float4 rtxcrHairDiffuseTint;
    public MaterialTextureInfo baseColorTexture;
    public MaterialTextureInfo metallicRoughnessTexture;
    public MaterialTextureInfo normalTexture;
    public MaterialTextureInfo occlusionTexture;
    public MaterialTextureInfo emissiveTexture;
    public MaterialTextureInfo transmissionTexture;
    public MaterialTextureInfo thicknessTexture;
    public MaterialTextureInfo diffuseTransmissionTexture;
    public MaterialTextureInfo diffuseTransmissionColorTexture;
    public float4 specular;
    public MaterialTextureInfo specularTexture;
    public MaterialTextureInfo specularColorTexture;
    public uint4 terrainLayerBinding; // x: byte offset into the material buffer, zero if absent
};

// Value expressions consume authoring inputs and texture slots, independently
// of the scattering model selected by the scene. This is not a BSDF payload.
public struct MaterialValueParameters
{
    public float4 baseColor;
    public float4 emissive;
    public float4 params;
    public MaterialTextureInfo baseColorTexture;
    public MaterialTextureInfo metallicRoughnessTexture;
    public MaterialTextureInfo normalTexture;
    public MaterialTextureInfo occlusionTexture;
    public MaterialTextureInfo emissiveTexture;
    public MaterialTextureInfo specularTexture;
};

public MaterialValueParameters materialValueParameters(MaterialValueParameters parameters)
{
    return parameters;
}

public MaterialValueParameters sceneMaterialValueParameters(SceneMaterialData data)
{
    MaterialValueParameters result;
    result.baseColor = data.baseColor;
    result.emissive = data.emissive;
    result.params = data.params;
    result.baseColorTexture = data.baseColorTexture;
    result.metallicRoughnessTexture = data.metallicRoughnessTexture;
    result.normalTexture = data.normalTexture;
    result.occlusionTexture = data.occlusionTexture;
    result.emissiveTexture = data.emissiveTexture;
    result.specularTexture = data.specularTexture;
    return result;
}

} // namespace Metallic.Material
