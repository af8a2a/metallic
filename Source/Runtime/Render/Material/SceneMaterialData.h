#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace metallic::render {

// Scene upload transport shared by PT, VBuffer and streaming consumers.
// Shader models extract their own parameter types; this record is not a
// material interface and must not grow to hold additional material models.
struct SceneMaterialData
{
    float baseColor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float emissive[4] = {};
    float params[4] = {};
    // z: stable MaterialProgramId, normalized before GPU publication.
    float textureParams[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    float glassParams[4] = {0.0f, 1.5f, 0.0f, 0.0f};
    float attenuationColor[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    float diffuseTransmission[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    float rtxcrHairBaseColor[4] = {0.2f, 0.2f, 0.2f, 0.0f};
    float rtxcrHairParams0[4] = {0.3f, 0.3f, 1.55f, 3.0f};
    // w holds thin-fabric grazing opacity multiplier [0, 4] for ALPHA_BLEND surfaces (1.0 = default).
    float rtxcrHairParams1[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    // w holds explicit thin-fabric denier rating [0, 120] for ALPHA_BLEND surfaces (0.0 = auto).
    float rtxcrHairDiffuseTint[4] = {};
    struct TextureInfo
    {
        uint32_t textureIndex = UINT32_MAX;
        uint32_t texCoord = 0;
        // Immutable source LOD metadata occupies the former alignment padding.
        // Nonnegative: exact power-of-two LOD; negative: source area for GPU log2.
        float sourceLodTerm = 0.0f;
        uint32_t sourceMipCount = 1;
        float transform0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float transform1[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    };
    TextureInfo baseColorTexture;
    TextureInfo metallicRoughnessTexture;
    TextureInfo normalTexture;
    TextureInfo occlusionTexture;
    TextureInfo emissiveTexture;
    TextureInfo transmissionTexture;
    TextureInfo thicknessTexture;
    TextureInfo diffuseTransmissionTexture;
    TextureInfo diffuseTransmissionColorTexture;
    float specular[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    TextureInfo specularTexture;
    TextureInfo specularColorTexture;
    // x is the terrain sidecar byte offset (0 means no terrain layer material).
    // y of record zero holds the material count when the buffer has a sidecar.
    uint32_t terrainLayerBinding[4] = {};
};

inline constexpr size_t kMaxTerrainWeightMaps = 2;
inline constexpr size_t kMaxTerrainMaterialLayers = 4 * kMaxTerrainWeightMaps;
inline constexpr uint32_t kTerrainPackedRoughnessShift = 8;
static_assert(kMaxTerrainMaterialLayers <= kTerrainPackedRoughnessShift);

struct TerrainLayerTextureBindings
{
    SceneMaterialData::TextureInfo baseColor;
    SceneMaterialData::TextureInfo normal;
    SceneMaterialData::TextureInfo roughness;
    float triplanar[4] = {}; // Inverse world tile size in meters, normal strength, base-color texture mix.
    float triplanarBaseColor[4] = {}; // Mean RGB in the scene working color space.
};

struct alignas(16) TerrainLayerMaterialData
{
    SceneMaterialData::TextureInfo weightMaps[kMaxTerrainWeightMaps];
    // x: layer count, y: default layer index, z: weight map count, w: triplanar and packed roughness masks
    uint32_t settings[4] = {};
    uint32_t weightSlots[kMaxTerrainMaterialLayers] = {}; // weightMap * 4 + channel
    TerrainLayerTextureBindings layers[kMaxTerrainMaterialLayers];
};

static_assert(std::is_trivially_copyable_v<SceneMaterialData>);
// Match Slang StructuredBuffer std430 offsets, including required float4 alignment.
static_assert(sizeof(SceneMaterialData::TextureInfo) == 48);
static_assert(offsetof(SceneMaterialData::TextureInfo, sourceLodTerm) == 8);
static_assert(offsetof(SceneMaterialData::TextureInfo, sourceMipCount) == 12);
static_assert(offsetof(SceneMaterialData::TextureInfo, transform0) == 16);
static_assert(offsetof(SceneMaterialData::TextureInfo, transform1) == 32);
static_assert(sizeof(SceneMaterialData) == 736);
static_assert(offsetof(SceneMaterialData, baseColorTexture) == 176);
static_assert(offsetof(SceneMaterialData, specular) == 608);
static_assert(offsetof(SceneMaterialData, terrainLayerBinding) == 720);
static_assert(std::is_trivially_copyable_v<TerrainLayerMaterialData>);
static_assert(sizeof(TerrainLayerMaterialData) == 1552);
static_assert(sizeof(TerrainLayerTextureBindings) == 176);
static_assert(offsetof(TerrainLayerTextureBindings, triplanar) == 144);
static_assert(offsetof(TerrainLayerTextureBindings, triplanarBaseColor) == 160);
static_assert(offsetof(TerrainLayerMaterialData, settings) == 96);
static_assert(offsetof(TerrainLayerMaterialData, weightSlots) == 112);
static_assert(offsetof(TerrainLayerMaterialData, layers) == 144);

} // namespace metallic::render
