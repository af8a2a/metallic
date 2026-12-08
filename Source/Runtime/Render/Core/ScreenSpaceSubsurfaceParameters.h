#pragma once
#include "StrandParameters.h"

#ifdef __cplusplus
namespace metallic::render {
struct alignas(16) ScreenSpaceSubsurfaceParams
{
    StrandSampled opaqueColor{};
    StrandSampled subsurfaceDiffuse{};
    StrandSampled subsurfaceNormalDepth{};
    StrandSampled tempDiffuseIn{};
    StrandSampled tempSpecularIn{};
    StrandStorage outDiffuse{};
    StrandStorage outSpecularOrFinal{};
    StrandFrames strandFrame{};
    StrandReadOnlyUIntBuffer domDepth{};
    StrandUInt4Buffer domOpacity{};
    StrandSampled opaqueDomDepth{};
    StrandUInt width = 0u;
    StrandUInt height = 0u;
    StrandUInt hasHairDom = 0u;
    StrandUInt hasOpaqueDom = 0u;
    float worldRadiusAndProj[4]{};      // x: worldRadius (scene units), y: projScale (px), z: maxKernelPx, w: depthFalloff
    float meanFreePathAndStrength[4]{}; // xyz: Burley RGB mean-free-path ratio (1.0, 0.37, 0.18), w: sssStrength [0..1]
    float hairShadowParams[4]{};        // x: hairOnOpaqueShadow, y: shadowDensity, z: shadowFloor, w: specShadowScale
    float backlitParams[4]{};           // x: backlitStrength, y: backlitThicknessScale, z: backlitPower, w: normalFalloff
    float backlitTint[4]{};             // rgb: working-color hemoglobin backlit tint, w: unused
};

inline constexpr uint64_t kScreenSpaceSubsurfaceABI = 0x5353535342555201ull;
} // namespace metallic::render
#else
namespace Metallic {
struct ScreenSpaceSubsurfaceParams
{
    StrandSampled opaqueColor;
    StrandSampled subsurfaceDiffuse;
    StrandSampled subsurfaceNormalDepth;
    StrandSampled tempDiffuseIn;
    StrandSampled tempSpecularIn;
    StrandStorage outDiffuse;
    StrandStorage outSpecularOrFinal;
    StrandFrames strandFrame;
    StrandReadOnlyUIntBuffer domDepth;
    StrandUInt4Buffer domOpacity;
    StrandSampled opaqueDomDepth;
    StrandUInt width;
    StrandUInt height;
    StrandUInt hasHairDom;
    StrandUInt hasOpaqueDom;
    float4 worldRadiusAndProj;
    float4 meanFreePathAndStrength;
    float4 hairShadowParams;
    float4 backlitParams;
    float4 backlitTint;
};
} // namespace Metallic
#endif
