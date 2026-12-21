#pragma once
#include "StrandParameters.h"

#ifdef __cplusplus
namespace metallic::render {
using SSSSampledUInt = StrandSampled;
inline constexpr uint32_t kSSSFlagHasHairDom = 1u << 0u;
inline constexpr uint32_t kSSSFlagHasOpaqueDom = 1u << 1u;
inline constexpr uint32_t kSSSFlagHasLumenIndirect = 1u << 2u;
inline constexpr uint32_t kSSSFlagHasShortRangeAO = 1u << 3u;
inline constexpr uint32_t kSSSFlagHasSceneDepth = 1u << 4u;
inline constexpr uint32_t kSSSFlagHasDiffuseAlbedo = 1u << 5u;
inline constexpr uint32_t kSSSFlagHasStrandDepth = 1u << 6u;
inline constexpr uint32_t kSSSFlagHasToonSurfaceMask = 1u << 7u;
inline constexpr uint32_t kSSSFlagPreExposedHdr = 1u << 8u;

struct alignas(16) ScreenSpaceSubsurfaceParams
{
    StrandSampled opaqueColor{};
    StrandSampled subsurfaceDiffuse{};
    StrandSampled subsurfaceNormalDepth{};
    StrandSampled tempDiffuseIn{};
    StrandStorage outDiffuse{};
    StrandStorage outSpecularOrFinal{};
    StrandFrames strandFrame{};
    StrandReadOnlyUIntBuffer domDepth{};
    StrandUInt4Buffer domOpacity{};
    StrandSampled opaqueDomDepth{};
    StrandUIntBuffer tileMask{};
    StrandSampler opaqueDomSampler{};
    StrandSampled lumenIndirectDiffuse{};
    SSSSampledUInt shortRangeAO{};
    StrandSampledDepth sceneDepth{};
    StrandSampled diffuseAlbedo{};
    StrandSampledDepth strandDepth{};
    SSSSampledUInt toonSurfaceMask{};
    StrandUInt padHandle1 = 0u;
    StrandUInt width = 0u;
    StrandUInt height = 0u;
    StrandUInt flags = 0u;
    float hdrPreExposure = 1.0f;
    float worldRadiusAndProj[4]{};      // x: worldRadius (scene units), y: projScale (px), z: maxKernelPx, w: depthFalloff
    float meanFreePathAndStrength[4]{}; // xyz: Burley RGB mean-free-path ratio (1.0, 0.37, 0.18), w: sssStrength [0..1]
    float hairShadowParams[4]{};        // x: hairOnOpaqueShadow, y: shadowDensity, z: shadowFloor, w: specShadowScale
    float backlitParams[4]{};           // x: backlitStrength, y: backlitThicknessScale, z: backlitPower, w: normalFalloff
    float backlitTint[4]{};             // rgb: working-color hemoglobin backlit tint, w: specularOcclusionStrength
    float headShadowParams[4]{};        // x: headSelfShadow, y: headShadowFloor, z: contactShadowStrength, w: contactShadowDistance
    float detailParams[4]{};            // x: splitAlbedoStrength, y: hairlineContactAO, z: hairlineContactDist, w: lumenIndirectScale
};

inline constexpr uint64_t kScreenSpaceSubsurfaceABI = 0x5353535342555206ull;
} // namespace metallic::render
#else
namespace Metallic {
typealias SSSSampledUInt = ResourceHandle<Texture2D<uint>>;
static const uint kSSSFlagHasHairDom = 1u << 0u;
static const uint kSSSFlagHasOpaqueDom = 1u << 1u;
static const uint kSSSFlagHasLumenIndirect = 1u << 2u;
static const uint kSSSFlagHasShortRangeAO = 1u << 3u;
static const uint kSSSFlagHasSceneDepth = 1u << 4u;
static const uint kSSSFlagHasDiffuseAlbedo = 1u << 5u;
static const uint kSSSFlagHasStrandDepth = 1u << 6u;
static const uint kSSSFlagHasToonSurfaceMask = 1u << 7u;
static const uint kSSSFlagPreExposedHdr = 1u << 8u;

struct ScreenSpaceSubsurfaceParams
{
    StrandSampled opaqueColor;
    StrandSampled subsurfaceDiffuse;
    StrandSampled subsurfaceNormalDepth;
    StrandSampled tempDiffuseIn;
    StrandStorage outDiffuse;
    StrandStorage outSpecularOrFinal;
    StrandFrames strandFrame;
    StrandReadOnlyUIntBuffer domDepth;
    StrandUInt4Buffer domOpacity;
    StrandSampled opaqueDomDepth;
    StrandUIntBuffer tileMask;
    StrandSampler opaqueDomSampler;
    StrandSampled lumenIndirectDiffuse;
    SSSSampledUInt shortRangeAO;
    StrandSampledDepth sceneDepth;
    StrandSampled diffuseAlbedo;
    StrandSampledDepth strandDepth;
    SSSSampledUInt toonSurfaceMask;
    StrandUInt padHandle1;
    StrandUInt width;
    StrandUInt height;
    StrandUInt flags;
    float hdrPreExposure;
    float4 worldRadiusAndProj;
    float4 meanFreePathAndStrength;
    float4 hairShadowParams;
    float4 backlitParams;
    float4 backlitTint;
    float4 headShadowParams;
    float4 detailParams;
};
} // namespace Metallic
#endif
