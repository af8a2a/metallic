#pragma once


#include <cstdint>
#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "ml.h"
#include "Runtime/Scene/SceneLoad.h"
#include "Runtime/Scene/SceneGraph.h"
#include "Runtime/Material/MaterialFeatures.h"
#include "Runtime/Render/Core/ColorSpace.h"

namespace metallic::material { struct ResolvedMaterialInstance; class MaterialAssetLibrary; }
namespace metallic::environment {
struct WorldEnvironment;
struct EnvironmentSnapshot;
}

namespace metallic::scene {

class DeferredMeshletBuild;
struct LightingSettings;

inline constexpr int32_t kInvalidSceneIndex = -1;

struct Bounds {
    float3 min{0.0f};
    float3 max{0.0f};
    bool valid = false;

    void reset();
    void include(const float3& point);
    void include(const Bounds& bounds);
    float3 center() const;
    float radius() const;
};

struct LoadResult {
    bool success = false;
    std::filesystem::path filename;
    std::string warning;
    std::string error;
    int32_t sceneIndex = kInvalidSceneIndex;
    bool meshletCacheLoaded = false;
    bool meshletCacheSaved = false;
    std::filesystem::path meshletCachePath;
    glTFInstanceExpansion gpuInstancing;
    // Original metadata-only glTF material descriptions, indexed by source material.
    // Preserves extensions not consumed by RenderMaterial yet; not a shading contract.
    std::vector<std::string> gltfMaterialDescriptions;
};

struct SceneStats {
    uint64_t meshCount = 0;
    uint64_t materialCount = 0;
    uint64_t textureCount = 0;
    uint64_t imageCount = 0;
    uint64_t primitiveCount = 0;
    uint64_t renderNodeCount = 0;
    uint64_t triangleCount = 0;
    uint64_t meshletClusterCount = 0;
    uint64_t meshletVertexReferenceCount = 0;
    uint64_t meshletTriangleIndexCount = 0;
    uint64_t meshletLodLevelCount = 0;
    uint64_t meshletLodGroupCount = 0;
    uint64_t meshletLodClusterCount = 0;
    uint64_t meshletLodVertexReferenceCount = 0;
    uint64_t meshletLodTriangleIndexCount = 0;
};

struct SceneAssetInfo {
    std::string version;
    std::string generator;
    std::string copyright;
    std::string minVersion;
};

struct SceneMesh {
    std::string name;
    uint64_t primitiveCount = 0;
};

struct MeshletCluster {
    uint32_t vertexOffset = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleOffset = 0;
    uint32_t triangleCount = 0;
    uint32_t lodLevel = 0;
    uint32_t lodGroupChildIndex = 0;
    int32_t lodGroupIndex = kInvalidSceneIndex;
    int32_t refinedGroupIndex = kInvalidSceneIndex;
    float lodError = 0.0f;
    Bounds bounds;
    float3 boundingSphereCenter{0.0f, 0.0f, 0.0f};
    float boundingSphereRadius = 0.0f;
    float3 coneApex{0.0f, 0.0f, 0.0f};
    float3 coneAxis{0.0f, 0.0f, 1.0f};
    float coneCutoff = 1.0f;
    std::array<int8_t, 4> packedCone{0, 0, 127, 127};
};

struct MeshletLODGroup {
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    uint32_t lodLevel = 0;
    Bounds bounds;
    float3 boundingSphereCenter{0.0f, 0.0f, 0.0f};
    float boundingSphereRadius = 0.0f;
    float maxQuadricError = 0.0f;
};

struct MeshletLODLevel {
    uint32_t groupOffset = 0;
    uint32_t groupCount = 0;
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    float minBoundingSphereRadius = 0.0f;
    float minMaxQuadricError = 0.0f;
};

// Read-only compatibility projection of the ECS-owned scene object data.
struct SceneNode {
    std::string name;
    int32_t parent = kInvalidSceneIndex;
    std::vector<int32_t> children;
    int32_t meshIndex = kInvalidSceneIndex;
    int32_t cameraIndex = kInvalidSceneIndex;
    int32_t lightIndex = kInvalidSceneIndex;
    float4x4 authoredLocalMatrix = float4x4::Identity();
    float4x4 localMatrix = float4x4::Identity();
    float4x4 worldMatrix = float4x4::Identity();
    uint64_t transformRevision = 0;
    bool visible = true;
};


struct RenderPrimitive {
    std::string name;
    int32_t meshIndex = kInvalidSceneIndex;
    int32_t primitiveIndex = kInvalidSceneIndex;
    int32_t materialIndex = kInvalidSceneIndex;
    int32_t mode = 4;
    uint64_t vertexCount = 0;
    uint64_t indexCount = 0;
    uint64_t triangleCount = 0;
    Bounds localBounds;
    std::vector<float3> positions;
    std::vector<float3> normals;
    std::vector<float4> tangents;
    std::vector<float2> texcoords0;
    bool hasAuthoredNormals = false;
    bool hasAuthoredTangents = false;
    bool lockMeshletLODBoundary = false;
    std::vector<uint32_t> indices;
    std::vector<MeshletCluster> meshletClusters;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    std::vector<MeshletLODLevel> meshletLodLevels;
    std::vector<MeshletLODGroup> meshletLodGroups;
    std::vector<MeshletCluster> meshletLodClusters;
    std::vector<uint32_t> meshletLodVertices;
    std::vector<uint8_t> meshletLodTriangles;
};

struct RenderImage {
    struct ChannelSource {
        std::string uri;
        std::vector<uint8_t> encodedData;
    };

    struct ChannelComposition {
        std::vector<ChannelSource> sources;
        std::array<int32_t, 4> sourceIndices{-1, -1, -1, -1};
        std::array<uint8_t, 4> sourceChannels{0, 1, 2, 3};
        std::array<uint8_t, 4> constants{0, 0, 0, 255};
    };

    enum class PixelFormat : uint8_t {
        RGBA8Unorm = 0,
        RGBA32Sfloat = 1,
    };

    struct EXRDecodeMetadata {
        bool valid = false;
        bool hasChromaticities = false;
        std::array<float, 8> chromaticities{
            0.64f, 0.33f, 0.30f, 0.60f, 0.15f, 0.06f, 0.3127f, 0.3290f
        };
        bool hasWhiteLuminance = false;
        float whiteLuminance = 1.0f;
        bool hasAcesImageContainerFlag = false;
        int32_t acesImageContainerFlag = 0;
        std::string colorSpaceName;
        bool sawRgb = false;
        bool sawAlpha = false;
        bool sawLuma = false;
        bool operator==(const EXRDecodeMetadata&) const = default;
    };

    std::string name;
    std::string uri;
    std::string mimeType;
    int32_t bufferView = kInvalidSceneIndex;
    std::vector<uint8_t> encodedData;
    std::optional<ChannelComposition> channelComposition;
    struct Mip {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> pixels;
    };
    std::vector<Mip> decodedMips;
    PixelFormat decodedFormat = PixelFormat::RGBA8Unorm;
    EXRDecodeMetadata exrMetadata{};
    std::string decodeWarning;
    bool decodeAttempted = false;
};

struct RenderTexture {
    std::string name;
    int32_t imageIndex = kInvalidSceneIndex;
    int32_t samplerIndex = kInvalidSceneIndex;
};

struct RenderTextureInfo {
    int32_t textureIndex = kInvalidSceneIndex;
    int32_t texCoord = 0;
    std::array<float, 6> uvTransform{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    render::TextureColorMetadata colorMetadata{};
    bool operator==(const RenderTextureInfo&) const = default;
};

struct RenderTerrainTriplanar {
    std::array<float, 2> worldTileSize;
    float normalStrength;
    float baseColorTextureMix;
    std::array<float, 3> baseColorMeanLinear; // Linear Rec.709.
    bool operator==(const RenderTerrainTriplanar&) const = default;
};

struct RenderTerrainMaterialLayer {
    std::string name;
    uint32_t weightMap = 0;
    uint32_t channel = 0;
    RenderTextureInfo baseColor{.colorMetadata = render::ksRGBColorTexture};
    RenderTextureInfo normal;
    RenderTextureInfo roughness;
    bool roughnessInNormalAlpha = false;
    std::optional<RenderTerrainTriplanar> triplanar;
    bool operator==(const RenderTerrainMaterialLayer&) const = default;
};

struct RenderTerrainLayerBindings {
    std::vector<RenderTextureInfo> weightMaps;
    uint32_t defaultLayerIndex = 0;
    std::vector<RenderTerrainMaterialLayer> layers;
    bool operator==(const RenderTerrainLayerBindings&) const = default;
};

// World-space projector. Its local volume is [-0.5, 0.5]^3 and XY maps to UV.
struct RenderDecal {
    uint32_t id = 0;
    int32_t priority = 0;
    bool enabled = true;
    float4x4 worldFromDecal = float4x4::Identity();
    float4 baseColor{1.0f, 1.0f, 1.0f, 1.0f}; // Linear Rec.709 RGB and opacity
    int32_t baseColorTexture = kInvalidSceneIndex;
    float roughness = 1.0f;
    float roughnessOpacity = 0.0f;
    int32_t roughnessTexture = kInvalidSceneIndex; // Linear R
    uint32_t receiverMask = 1;
};

// First-class Groom strand asset instance in Scene/SceneDocument.
struct GroomInstance {
    uint32_t id = 0;
    std::string name;
    std::filesystem::path assetPath;
    float4x4 localTransform = float4x4::Identity();
    int32_t attachedRenderNode = kInvalidSceneIndex;
    std::vector<std::string> materialOverrides;
    float lodBias = 1.0f;
    float densityScale = 1.0f;
    bool visible = true;
    bool operator==(const GroomInstance&) const = default;
};

enum class ShellFurRenderMode : uint8_t {
    DeferredStochastic = 0,
    ForwardAlphaBlend = 1,
};

enum class ShellFurShadingModel : uint8_t {
    KajiyaKayFuzz = 0,
    RTXCRFarField = 1,
};

// First-class Shell-Fur instance attached to a scene RenderNode.
struct ShellFurInstance {
    uint32_t id = 0;
    std::string name;
    int32_t attachedRenderNode = kInvalidSceneIndex;
    ShellFurRenderMode renderMode = ShellFurRenderMode::DeferredStochastic;
    ShellFurShadingModel shadingModel = ShellFurShadingModel::RTXCRFarField;
    uint32_t shellCount = 24;
    float furLength = 0.045f;
    float shellDistributionPower = 1.15f;
    float strandDensity = 140.0f;
    float strandRadius = 0.48f;
    float taperPower = 0.85f;
    float clumpScale = 18.0f;
    float clumpStrength = 0.35f;
    float curlAmplitude = 0.008f;
    float curlFrequency = 10.0f;
    float combStrength = 0.45f;
    float3 combDirection{0.0f, -1.0f, 0.0f};
    float3 gravity{0.0f, -0.018f, 0.0f};
    float windStrength = 0.004f;
    float windFrequency = 1.6f;
    float3 rootColor{0.14f, 0.09f, 0.06f};
    float3 tipColor{0.58f, 0.44f, 0.30f};
    float colorCurve = 1.15f;
    float colorVariation = 0.18f;
    float roughness = 0.32f;
    float azimuthalRoughness = 0.38f;
    float aoRoot = 0.22f;
    float aoPower = 1.35f;
    float selfShadowDensity = 2.2f;
    float backscatterStrength = 0.55f;
    float microParallaxSteps = 2.0f;
    // Optional Bindless texture maps driving per-texel grooming and coloration:
    // - lengthDensityMap (Linear RGBA): R=length scale, G=density/radius scale, B=curl scale, A=coverage mask
    // - combFlowMap (Linear RGBA): RG=tangent-space flow [0..1]->[-1..1], B=comb strength, A=gravity compliance
    // - colorTintMap (sRGB RGBA): RGB=fur pattern/albedo tint, A=per-texel tint mask
    std::filesystem::path lengthDensityMap;
    std::filesystem::path combFlowMap;
    std::filesystem::path colorTintMap;
    float colorMapStrength = 1.0f;
    // M2 Wind, Inertial Lag Dynamics, Silhouette Fins, and Adaptive Screen-Space LOD:
    float3 windDirection{1.0f, 0.08f, 0.35f};
    float windTurbulence = 0.45f;
    float stiffness = 28.0f;
    float damping = 6.5f;
    float inertiaScale = 1.0f;
    float maxDisplacement = 0.85f;
    bool enableFins = true;
    float finGrazingThreshold = 0.42f;
    float finOpacity = 0.85f;
    float lodFullScreenPixels = 16.0f;
    float lodCullScreenPixels = 0.45f;
    // High-density base-mesh proxy simplification for fur shell/fin geometry:
    bool enableProxySimplification = true;
    uint32_t proxyTargetTriangles = 16000u;
    float proxyMaxError = 0.015f;
    // Dual-frequency Undercoat + Guard Hair microstructure & UV-derivative band-limited AA:
    float guardHairStrength = 0.55f;     // [0..1]: 0 disables guard hair layer; >0 separates plush undercoat from long glossy guard hairs
    float guardHairDensityRatio = 0.42f; // [0.15..0.85]: spatial frequency ratio of guard hairs relative to undercoat
    float guardHairTipBoost = 0.35f;     // [0..1]: warm specular/tip sheen boost on protruding guard hairs
    float uvFilterStrength = 1.0f;       // [0..2]: band-limited UV-derivative Voronoi anti-flicker filter strength
    bool visible = true;
    bool operator==(const ShellFurInstance& rhs) const
    {
        auto eq3 = [](const float3& a, const float3& b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        return id == rhs.id &&
            name == rhs.name &&
            attachedRenderNode == rhs.attachedRenderNode &&
            renderMode == rhs.renderMode &&
            shadingModel == rhs.shadingModel &&
            shellCount == rhs.shellCount &&
            furLength == rhs.furLength &&
            shellDistributionPower == rhs.shellDistributionPower &&
            strandDensity == rhs.strandDensity &&
            strandRadius == rhs.strandRadius &&
            taperPower == rhs.taperPower &&
            clumpScale == rhs.clumpScale &&
            clumpStrength == rhs.clumpStrength &&
            curlAmplitude == rhs.curlAmplitude &&
            curlFrequency == rhs.curlFrequency &&
            combStrength == rhs.combStrength &&
            eq3(combDirection, rhs.combDirection) &&
            eq3(gravity, rhs.gravity) &&
            windStrength == rhs.windStrength &&
            windFrequency == rhs.windFrequency &&
            eq3(rootColor, rhs.rootColor) &&
            eq3(tipColor, rhs.tipColor) &&
            colorCurve == rhs.colorCurve &&
            colorVariation == rhs.colorVariation &&
            roughness == rhs.roughness &&
            azimuthalRoughness == rhs.azimuthalRoughness &&
            aoRoot == rhs.aoRoot &&
            aoPower == rhs.aoPower &&
            selfShadowDensity == rhs.selfShadowDensity &&
            backscatterStrength == rhs.backscatterStrength &&
            microParallaxSteps == rhs.microParallaxSteps &&
            lengthDensityMap == rhs.lengthDensityMap &&
            combFlowMap == rhs.combFlowMap &&
            colorTintMap == rhs.colorTintMap &&
            colorMapStrength == rhs.colorMapStrength &&
            eq3(windDirection, rhs.windDirection) &&
            windTurbulence == rhs.windTurbulence &&
            stiffness == rhs.stiffness &&
            damping == rhs.damping &&
            inertiaScale == rhs.inertiaScale &&
            maxDisplacement == rhs.maxDisplacement &&
            enableFins == rhs.enableFins &&
            finGrazingThreshold == rhs.finGrazingThreshold &&
            finOpacity == rhs.finOpacity &&
            lodFullScreenPixels == rhs.lodFullScreenPixels &&
            lodCullScreenPixels == rhs.lodCullScreenPixels &&
            enableProxySimplification == rhs.enableProxySimplification &&
            proxyTargetTriangles == rhs.proxyTargetTriangles &&
            proxyMaxError == rhs.proxyMaxError &&
            guardHairStrength == rhs.guardHairStrength &&
            guardHairDensityRatio == rhs.guardHairDensityRatio &&
            guardHairTipBoost == rhs.guardHairTipBoost &&
            uvFilterStrength == rhs.uvFilterStrength &&
            visible == rhs.visible;
    }
};

struct RenderNode {
    SceneEntity object = kNullSceneEntity;
    int32_t nodeIndex = kInvalidSceneIndex;
    int32_t renderPrimitiveIndex = kInvalidSceneIndex;
    int32_t materialIndex = kInvalidSceneIndex;
    float4x4 worldMatrix = float4x4::Identity();
    uint64_t transformRevision = 0;
    bool visible = true;
    float4x4 localTransform = float4x4::Identity(); // Relative to the owning scene node.
    float3 localOffset = float3(0.0f, 0.0f, 0.0f); // Translation of localTransform.
};

inline constexpr uint32_t kMaterialValueParameterSlots = 16;
inline constexpr uint32_t kMaterialValueParameterFloats = kMaterialValueParameterSlots * 4;
inline constexpr uint32_t kMaterialCustomTextureSlots = 8;

struct RenderMaterialValueParameterDesc {
    uint32_t slot = 0;
    std::string name;
    std::string type = "vector"; // "scalar", "color", "vector"
    float minimum = 0.0f;
    float maximum = 1.0f;
    bool operator==(const RenderMaterialValueParameterDesc&) const = default;
};

struct RenderMaterial {
    material::MaterialFeaturePolicies featurePolicies;
    // M2 controlled JSON source; empty means the existing model inputs.
    std::string valueProgram;
    std::string materialGraphSource; // Optional authoring Metallic.MaterialGraph JSON for bidirectional editing.
    std::array<float, kMaterialValueParameterFloats> valueParameters{};
    std::vector<RenderMaterialValueParameterDesc> valueParameterMetadata;
    std::shared_ptr<const RenderTerrainLayerBindings> terrainLayers;
    std::string name;
    float4 baseColorFactor{1.0f, 1.0f, 1.0f, 1.0f};
    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float3 emissiveFactor{0.0f, 0.0f, 0.0f};
    float alphaCutoff = 0.5f;
    std::string alphaMode = "OPAQUE";
    // ALPHA_BLEND thin-fabric porous-weave grazing Fresnel opacity multiplier [0, 4] (1 = physical default).
    float thinFabricGrazing = 1.0f;
    // Explicit hosiery/sheer-fabric denier rating [0, 120] (0 = auto from texture alpha; e.g. 15D/30D/80D).
    float thinFabricDenier = 0.0f;
    bool doubleSided = false;
    uint32_t decalReceiverMask = 1;
    // Packed 8-bit stylized toon surface semantics: [2:0] class, [3] stylized bit, [7:4] outline group.
    uint32_t toonSurfaceMask = 0;
    float normalTextureScale = 1.0f;
    // GPU raster displacement in world units: (linear height.r - centre) * magnitude.
    float displacementMagnitude = 0.0f;
    float displacementCenter = 0.5f;
    float occlusionTextureStrength = 1.0f;
    float specularFactor = 1.0f;
    float3 specularColorFactor{1.0f, 1.0f, 1.0f};
    bool unlit = false;
    float transmissionFactor = 0.0f;
    float ior = 1.5f;
    float thicknessFactor = 0.0f;
    float attenuationDistance = 0.0f;
    float3 attenuationColor{1.0f, 1.0f, 1.0f};
    float diffuseTransmissionFactor = 0.0f;
    float3 diffuseTransmissionColor{1.0f, 1.0f, 1.0f};
    enum class HairAbsorptionModel : uint32_t
    {
        NormalizedMelanin = 0,
        Color = 1,
        PhysicsMelanin = 2,
    };

    bool rtxcrHair = false;
    bool rtxcrHairFarField = false;
    HairAbsorptionModel rtxcrHairAbsorptionModel = HairAbsorptionModel::NormalizedMelanin;
    float3 rtxcrHairBaseColor{0.2f, 0.2f, 0.2f};
    float rtxcrHairMelanin = 1.0f;
    float rtxcrHairMelaninRedness = 0.0f;
    float rtxcrHairLongitudinalRoughness = 0.3f;
    float rtxcrHairAzimuthalRoughness = 0.3f;
    float rtxcrHairIor = 1.55f;
    float rtxcrHairCuticleAngleDegrees = 3.0f;
    float rtxcrHairDiffuseReflectionWeight = 0.0f;
    float3 rtxcrHairDiffuseReflectionTint{0.0f, 0.0f, 0.0f};
    RenderTextureInfo baseColorTexture{.colorMetadata = render::ksRGBColorTexture};
    RenderTextureInfo metallicRoughnessTexture;
    RenderTextureInfo normalTexture;
    RenderTextureInfo displacementTexture;
    RenderTextureInfo occlusionTexture;
    RenderTextureInfo emissiveTexture{.colorMetadata = render::ksRGBColorTexture};
    RenderTextureInfo transmissionTexture;
    RenderTextureInfo thicknessTexture;
    RenderTextureInfo diffuseTransmissionTexture;
    RenderTextureInfo diffuseTransmissionColorTexture{.colorMetadata = render::ksRGBColorTexture};
    RenderTextureInfo specularTexture;
    RenderTextureInfo specularColorTexture{.colorMetadata = render::ksRGBColorTexture};
    std::array<RenderTextureInfo, kMaterialCustomTextureSlots> customTextures{};
};

bool buildMeshletsForPrimitive(RenderPrimitive& primitive);

struct MeshletLODAttributeDifferenceStats {
    static constexpr std::array<double, 5> kThresholds{1e-7, 1e-6, 1e-5, 1e-4, 1e-3};
    // Compare each noncanonical vertex with its exact-position remap vertex.
    uint64_t differentVertexCount = 0;
    uint64_t nonFiniteDifferenceVertexCount = 0;
    // Maximum over vertices whose component differences are all finite.
    double maxComponentAbsoluteDifference = 0.0;
    // Cumulative counts of nonzero, finite max-component differences <= threshold.
    std::array<uint64_t, kThresholds.size()> atOrBelowThresholdCounts{};
};

struct MeshletLODDepthBuildStats {
    uint32_t depth = 0;
    uint64_t inputGroupCount = 0;
    uint64_t inputClusterCount = 0;
    uint64_t inputTriangleCount = 0;
    uint64_t simplificationAttemptCount = 0;
    uint64_t targetTriangleCount = 0;
    // Includes rejected simplification results; a final singleton root has no attempt.
    uint64_t simplifiedTriangleCount = 0;
    uint64_t terminalGroupCount = 0;
    uint64_t terminalClusterCount = 0;
    uint64_t terminalTriangleCount = 0;
    uint64_t emptyResultGroupCount = 0;
    // The simplifier retained more than simplify_threshold (currently 85%).
    uint64_t noReductionGroupCount = 0;
};

struct MeshletLODBuildStats {
    uint64_t sourceVertexCount = 0;
    uint64_t sourceTriangleCount = 0;
    // Referenced source IDs before welding and exact attribute tuples after welding.
    uint64_t referencedSourceVertexCount = 0;
    uint64_t uniqueAttributeVertexCount = 0;
    uint64_t uniquePositionCount = 0;
    uint64_t remappedVertexCount = 0;
    // Actual noncanonical vertices with meshopt_SimplifyVertex_Protect set.
    uint64_t protectedVertexCount = 0;
    MeshletLODAttributeDifferenceStats normalDifferences;
    MeshletLODAttributeDifferenceStats uvDifferences;
    uint64_t tangentSignDifferentVertexCount = 0;
    std::vector<MeshletLODDepthBuildStats> depths;
};

struct MeshletBuildOptions {
    // Zero preserves the normal importer worker limit. Does not change geometry.
    uint32_t maxWorkers = 0;
    // Optional diagnostics, reset per primitive build; do not share concurrent builds.
    MeshletLODBuildStats* lodStats = nullptr;
};
bool buildStreamMeshletsForPrimitive(RenderPrimitive& primitive, const MeshletBuildOptions& options = {});

struct RenderCamera {
    SceneEntity object = kNullSceneEntity;
    std::string name;
    int32_t nodeIndex = kInvalidSceneIndex;
    int32_t cameraIndex = kInvalidSceneIndex;
    CameraType type = CameraType::Perspective;
    float3 eye{0.0f, 0.0f, 0.0f};
    float3 center{0.0f, 0.0f, -1.0f};
    float3 up{0.0f, 1.0f, 0.0f};
    double yfov = 0.0;
    double aspectRatio = 0.0;
    double xmag = 0.0;
    double ymag = 0.0;
    double znear = 0.0;
    double zfar = 0.0;
    uint64_t contentRevision = 0;
    bool fallback = false;
    bool visible = true;
};

struct RenderLight {
    SceneEntity object = kNullSceneEntity;
    std::string name;
    std::string type;
    int32_t nodeIndex = kInvalidSceneIndex;
    int32_t lightIndex = kInvalidSceneIndex;
    float3 color{1.0f, 1.0f, 1.0f};
    double intensity = 1.0;
    double range = 0.0;
    double innerConeAngle = 0.0;
    double outerConeAngle = 0.7853981633974483;
    double sourceRadius = 0.0;
    double volumetricScatteringIntensity = 1.0;
    bool castVolumetricShadow = false;
    LightUnit intensityUnit = LightUnit::SI;
    float4x4 worldMatrix = float4x4::Identity();
    uint64_t contentRevision = 0;
    bool visible = true;
    // Source-node metadata only when nonzero: a native PunctualLight owns emission.
    uint64_t virtualLightSceneIdentity = 0;
};

// Compare/validate only editable factors. Imported names, texture bindings and
// hair model parameters are preserved by setMaterialProperties().
bool materialPropertiesEqual(const RenderMaterial& lhs, const RenderMaterial& rhs);
bool validMaterialProperties(const RenderMaterial& properties);

struct SceneMaterialSource {
    std::string sourceId;
    int32_t materialIndex = kInvalidSceneIndex;
};

// Stable description of one 3D asset mounted into a composed scene. The id,
// not its vector position or an EnTT entity value, is the serialized identity.
struct SceneSourceDesc {
    std::string id;
    std::filesystem::path path;
    float4x4 mountMatrix = float4x4::Identity();
    bool enabled = true;
};

struct RealtimeGISettings {
    // Bakes identify mesh indices in the loaded scene. Paths are resolved by the scene document.
    std::vector<std::filesystem::path> distanceFieldPaths;
    std::vector<std::filesystem::path> meshCardPaths;
    std::vector<std::filesystem::path> detailDistanceFieldPaths;
    std::optional<std::array<double, 3>> center;
    std::optional<float> extent;
    std::optional<uint32_t> clipmapCount;
};

class Scene {
public:
    Scene();
    ~Scene();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
    Scene(Scene&&) noexcept;
    Scene& operator=(Scene&&) noexcept;

    bool load(const std::filesystem::path& filename);
    bool load(
        const std::filesystem::path& filename,
        const SceneLoadProgressCallback& progressCallback);
    bool loadDeferredMeshlets(
        const std::filesystem::path& filename,
        const SceneLoadProgressCallback& progressCallback);
    // Static glTF metadata only: the matching StreamAsset owns geometry bytes.
    bool loadStreamMetadata(const std::filesystem::path& filename,
        const SceneLoadProgressCallback& progressCallback = {});
    bool hasStreamGeometry() const { return streamGeometry_; }
    bool compose(
        std::vector<SceneSourceDesc> sources,
        std::string& error,
        const std::filesystem::path& resourcePath = {},
        const SceneLoadProgressCallback& progressCallback = {},
        bool deferMeshletBuild = false);
    bool hasDeferredMeshlets() const { return deferredMeshletBuild_; }
    bool buildDeferredMeshlet(size_t primitiveIndex);
    // The caller owns this primitive exclusively until the staged job drains.
    // Resident-cached primitives do not create a staged job.
    std::unique_ptr<DeferredMeshletBuild> createDeferredMeshletBuild(
        size_t primitiveIndex, uint32_t workerCount);
    bool finalizeDeferredMeshlets();
    void clear();
    bool setObjectLocalMatrix(SceneEntity object, const float4x4& localMatrix);
    bool setObjectWorldMatrix(SceneEntity object, const float4x4& worldMatrix);
    bool setRenderNodeLocalTransform(int32_t renderNodeIndex, const float4x4& localTransform);
    bool setRenderNodeWorldTransform(int32_t renderNodeIndex, const float4x4& worldTransform);
    bool setRenderNodeLocalOffset(int32_t renderNodeIndex, const float3& localOffset);
    bool setRenderNodeWorldPosition(int32_t renderNodeIndex, const float3& worldPosition);
    bool setObjectVisible(SceneEntity object, bool visible);
    bool setObjectCameraProperties(SceneEntity object, const CameraProperties& properties);
    bool setObjectLightProperties(SceneEntity object, const LightProperties& properties);
    bool setMaterialProperties(int32_t materialIndex, const RenderMaterial& properties);
    // Insert or update by stable ID. Optional files replace the corresponding logical texture indices.
    bool setDecal(RenderDecal decal, const std::filesystem::path& baseColorFile = {},
        const std::filesystem::path& roughnessFile = {});
    bool removeDecal(uint32_t id);
    // Insert or update a first-class Groom strand instance by stable ID (> 0).
    bool setGroomInstance(GroomInstance instance);
    bool removeGroomInstance(uint32_t id);
    bool setGroomInstanceTransform(uint32_t id, const float4x4& localTransform);
    bool setGroomInstanceVisible(uint32_t id, bool visible);
    // Insert or update a first-class Shell-Fur instance by stable ID (> 0).
    bool setShellFurInstance(ShellFurInstance instance);
    bool removeShellFurInstance(uint32_t id);
    bool setShellFurInstanceVisible(uint32_t id, bool visible);
    // Resolve semantic resources transactionally. New texture bindings invalidate
    // scene resource identity; factor-only changes retain the old upload fast path.
    bool applyMaterialInstance(int32_t materialIndex, const material::ResolvedMaterialInstance& instance,
        const material::MaterialAssetLibrary& library, const RenderMaterial& imported, std::string& error,
        bool replaceOwnedValueProgram = false);
    // SceneDocument import transfers emission ownership while preserving source
    // nodes, transform inheritance and editable LightComponent metadata.
    bool virtualizeImportedLight(SceneEntity object);
    bool setSourceMountMatrix(std::string_view sourceId, const float4x4& mountMatrix);
    bool setSourceEnabled(std::string_view sourceId, bool enabled);
    bool setNodeLocalMatrix(int32_t nodeIndex, const float4x4& localMatrix);
    bool setImageDecodeResult(
        size_t imageIndex,
        std::vector<RenderImage::Mip> mips,
        std::string warning,
        RenderImage::PixelFormat format = RenderImage::PixelFormat::RGBA8Unorm,
        RenderImage::EXRDecodeMetadata exrMetadata = {});

    bool valid() const { return lastLoadResult_.success; }
    const LoadResult& lastLoadResult() const { return lastLoadResult_; }
    const std::filesystem::path& filename() const { return filename_; }
    const std::string& sceneName() const { return sceneName_; }
    int32_t sceneIndex() const { return sceneIndex_; }
    const SceneAssetInfo& assetInfo() const { return assetInfo_; }
    const SceneStats& stats() const { return stats_; }
    const Bounds& bounds() const { return bounds_; }
    const SceneGraph& sceneGraph() const { return sceneGraph_; }
    ConstSceneObject objectForNode(int32_t nodeIndex) const;
    ConstSceneObject objectForSourceNode(
        std::string_view sourceId,
        int32_t sourceNodeIndex) const;
    int32_t renderNodeIndexForSource(
        std::string_view sourceId,
        int32_t sourceRenderNodeIndex) const;
    SceneMaterialSource materialSource(int32_t materialIndex) const;
    int32_t materialIndexForSource(std::string_view sourceId, int32_t sourceMaterialIndex) const;
    const std::vector<SceneSourceDesc>& sources() const { return sources_; }
    // compose() owns a mount per source, including single-source compositions.
    // Imported assets also expose a source, but do not have composition mounts.
    bool isComposed() const { return !sourceMountObjects_.empty(); }
    const std::vector<int32_t>& rootNodeIndices() const { return rootNodeIndices_; }
    const std::vector<SceneNode>& nodes() const { return nodes_; }
    const std::vector<SceneMesh>& meshes() const { return meshes_; }
    const std::vector<RenderPrimitive>& renderPrimitives() const { return renderPrimitives_; }
    const std::vector<RenderNode>& renderNodes() const { return renderNodes_; }
    const std::vector<RenderImage>& images() const { return images_; }
    const std::vector<RenderTexture>& textures() const { return textures_; }
    const std::vector<RenderMaterial>& materials() const { return materials_; }
    const std::vector<RenderCamera>& cameras() const { return cameras_; }
    const std::vector<RenderLight>& lights() const { return lights_; }
    const std::vector<RenderDecal>& decals() const { return decals_; }
    uint64_t decalRevision() const { return decalRevision_; }
    const std::vector<GroomInstance>& groomInstances() const { return groomInstances_; }
    float4x4 groomInstanceWorldMatrix(const GroomInstance& instance) const;
    uint64_t groomRevision() const { return groomRevision_; }
    uint64_t groomGeometryRevision() const { return groomGeometryRevision_; }
    uint64_t groomMaterialRevision() const { return groomMaterialRevision_; }
    const std::vector<ShellFurInstance>& shellFurInstances() const { return shellFurInstances_; }
    uint64_t shellFurRevision() const { return shellFurRevision_; }
    uint64_t shellFurGeometryRevision() const { return shellFurGeometryRevision_; }
    // Authored document lights remain available when a render graph resolves
    // this scene independently of the editor's active RenderWorld.
    const LightingSettings& authoredLighting() const;
    const std::optional<RealtimeGISettings>& realtimeGI() const { return realtimeGI_; }
    const environment::WorldEnvironment& worldEnvironment() const;
    environment::EnvironmentSnapshot environmentSnapshot() const;
    uint64_t transformRevision() const { return sceneGraph_.transformRevision(); }
    // Only mesh-instance world transforms contribute. Track resource identity
    // and visibility separately; moving a light or camera alone is not geometry.
    uint64_t geometryTransformRevision() const;
    uint64_t contentRevision() const { return sceneGraph_.contentRevision() + materialRevision_; }
    uint64_t materialRevision() const { return materialRevision_; }
    uint64_t materialProgramRevision() const { return lastMaterialProgramRevision_; }
    // Compare with the last successful publication, not just the last edit.
    // A program/texture change followed by scalar edits still needs a rebuild.
    bool onlyMaterialParametersChangedSince(uint64_t revision) const
    {
        return lastMaterialProgramRevision_ <= revision && revision < materialRevision_;
    }
    uint64_t visibilityRevision() const { return sceneGraph_.visibilityRevision(); }
    uint64_t resourceIdentity() const { return resourceIdentity_; }

protected:
    SceneEntity instantiateMesh(SceneEntity prototype, std::string name, const float4x4& worldMatrix);
    std::unique_ptr<LightingSettings> lighting_;
    std::optional<RealtimeGISettings> realtimeGI_;
    std::unique_ptr<environment::WorldEnvironment> worldEnvironment_;
    uint64_t celestialRevision_ = 1;
    uint64_t atmosphereRevision_ = 0;
    uint64_t weatherRevision_ = 0;
    uint64_t astronomyRevision_ = 0;
    uint64_t environmentLightingRevision_ = 1;

private:
    struct DeferredMeshletCacheTarget {
        std::string sourceId;
        std::filesystem::path sourcePath;
        std::filesystem::path cachePath;
        size_t primitiveOffset = 0;
        size_t primitiveCount = 0;
        int32_t meshBase = 0;
        int32_t materialBase = 0;
    };

    struct SourceRenderNodeRange {
        std::string sourceId;
        size_t offset = 0;
        size_t count = 0;
    };

    struct SourceMaterialRange {
        std::string sourceId;
        size_t offset = 0;
        size_t count = 0;
    };

    bool loadInternal(
        const std::filesystem::path& filename,
        const SceneLoadProgressCallback& progressCallback,
        bool deferMeshletBuild,
        bool streamMetadata = false);
    bool loadUsdInternal(
        const std::filesystem::path& filename,
        const SceneLoadProgressCallback& progressCallback,
        bool deferMeshletBuild);
    void finalizeDeferredMeshletStats();
    void advanceMaterialRevision(bool parametersOnly);
    void clearParsedData();
    void refreshTransforms();
    void syncSceneNodeProjection();

    LoadResult lastLoadResult_;
    std::filesystem::path filename_;
    std::string sceneName_;
    int32_t sceneIndex_ = kInvalidSceneIndex;
    SceneAssetInfo assetInfo_;
    SceneStats stats_;
    Bounds bounds_;
    SceneGraph sceneGraph_;
    std::vector<int32_t> rootNodeIndices_;
    std::vector<SceneNode> nodes_;
    std::vector<SceneMesh> meshes_;
    std::vector<RenderPrimitive> renderPrimitives_;
    std::vector<RenderNode> renderNodes_;
    std::vector<RenderImage> images_;
    std::vector<RenderTexture> textures_;
    std::vector<RenderMaterial> materials_;
    std::vector<RenderCamera> cameras_;
    std::vector<RenderLight> lights_;
    std::vector<RenderDecal> decals_;
    uint64_t decalRevision_ = 0;
    std::vector<GroomInstance> groomInstances_;
    uint64_t groomRevision_ = 0;
    uint64_t groomGeometryRevision_ = 0;
    uint64_t groomMaterialRevision_ = 0;
    std::vector<ShellFurInstance> shellFurInstances_;
    uint64_t shellFurRevision_ = 0;
    uint64_t shellFurGeometryRevision_ = 0;
    std::vector<SceneSourceDesc> sources_;
    std::vector<SceneEntity> sourceMountObjects_;
    std::vector<SourceRenderNodeRange> sourceRenderNodeRanges_;
    std::vector<SourceMaterialRange> sourceMaterialRanges_;
    std::vector<DeferredMeshletCacheTarget> deferredMeshletCacheTargets_;
    std::vector<uint8_t> deferredMeshletBuildMask_;
    bool deferredMeshletBuild_ = false;
    bool streamGeometry_ = false;
    uint64_t resourceIdentity_ = 0;
    uint64_t materialRevision_ = 0;
    uint64_t lastMaterialProgramRevision_ = 0;
};

bool matrixNearlyEqual(const float4x4& lhs, const float4x4& rhs, float epsilon = 0.000001f);

const char* cameraTypeName(CameraType type);
std::string formatVec3(const float3& value);

} // namespace metallic::scene
