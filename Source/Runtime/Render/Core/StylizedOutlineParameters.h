#pragma once
#include "ToonFaceCompositeParameters.h"

#ifdef __cplusplus
namespace metallic::render {

inline constexpr uint32_t kStylizedOutlineFlagEnabled    = 1u << 0u;
inline constexpr uint32_t kStylizedOutlineFlagHasNormal  = 1u << 1u;
inline constexpr uint32_t kStylizedOutlineFlagHasAlbedo  = 1u << 2u;
inline constexpr uint32_t kStylizedOutlineFlagOrtho         = 1u << 3u;
inline constexpr uint32_t kStylizedOutlineFlagRimEnabled    = 1u << 4u;
inline constexpr uint32_t kStylizedOutlineFlagPreExposedHdr = 1u << 5u;

// Semantic outlineGroup IDs packed into toonSurfaceMask bits [7:4] (0 = outline disabled):
//   0 : Disabled (Eyes, Liner, Eyebrows, Eyelashes, Lace, EarFluff, photoreal surfaces)
//   1 : Skin (FaceSkin uses delicate fine-line profile; BodySkin uses clean silhouette)
//   2 : Hair (Bangs & BackHair)
//   3 : Velvet / Gloves
//   4 : Silk / Satin / CorsetInset / Train
//   5 : Stockings
//   6 : Boots
//   7 : Metallic Gilt / Gems / Pearls (fine burnished accent line)
//   8 : Cat Ears / Tail
//   9 : Hair with ink contours only (no screen-space rim)
//  10 : Skin with ink contours only (no screen-space rim)
inline constexpr uint32_t kToonOutlineGroupDisabled = 0u;
inline constexpr uint32_t kToonOutlineGroupSkin     = 1u;
inline constexpr uint32_t kToonOutlineGroupHair     = 2u;
inline constexpr uint32_t kToonOutlineGroupVelvet   = 3u;
inline constexpr uint32_t kToonOutlineGroupSilk     = 4u;
inline constexpr uint32_t kToonOutlineGroupStocking = 5u;
inline constexpr uint32_t kToonOutlineGroupBoot     = 6u;
inline constexpr uint32_t kToonOutlineGroupMetal    = 7u;
inline constexpr uint32_t kToonOutlineGroupFur      = 8u;
inline constexpr uint32_t kToonOutlineGroupHairInk  = 9u;
inline constexpr uint32_t kToonOutlineGroupSkinInk  = 10u;

struct alignas(16) StylizedOutlineParams
{
    StrandSampled sourceColor{};
    StrandSampledDepth sceneDepth{};
    ToonSampledUInt toonSurfaceMask{};
    StrandSampled sceneNormal{};
    StrandSampled diffuseAlbedo{};
    StrandStorage outColor{};
    StrandUInt width = 0u;
    StrandUInt height = 0u;
    StrandUInt flags = 0u;
    float hdrPreExposure = 1.0f;
    StrandUInt pad1 = 0u;
    StrandUInt pad2 = 0u;
    // Camera basis for exact linear-depth reconstruction & screen-space normal projection.
    // camRight.xyz = right, camRight.w = tanHalfFovX (or ortho halfWidth)
    // camUp.xyz    = up,    camUp.w    = tanHalfFovY (or ortho halfHeight)
    // camFwd.xyz   = fwd,   camFwd.w   = zNear
    // camEye.xyz   = eye,   camEye.w   = zFar
    float camRight[4]{};
    float camUp[4]{};
    float camFwd[4]{};
    float camEye[4]{};
    // x: baseWidthPx, y: faceWidthScale, z: distanceRefM, w: outlineOpacity
    float widthParams[4]{};
    // x: depthThresholdRel, y: normalThreshold, z: groupEdgeStrength, w: colorDarken
    float edgeParams[4]{};
    // rgb: working-space skin warm ink bias; w: minWidthPx
    float skinInkBias[4]{};
    // rgb: working-space cool hair/cloth ink bias; w: maxWidthPx
    float clothInkBias[4]{};
    // Screen-Space Depth-Offset Anime Blade Rim Light (applied cleanly INSIDE chromatic ink outline):
    // xyz: unit direction TOWARD primary key light; w: rimWidthPx (equal-width blade width at ref dist)
    float rimKeyLightDirAndWidth[4]{};
    // xyz: unit direction TOWARD strongest back-rim light; w: backRimWeight [0..1.2]
    float rimBackLightDirAndScale[4]{};
    // x: rimStrength, y: rimDepthThresholdRel, z: rimFaceScale, w: rimBackLightCoolMix
    float rimParams[4]{};
    // rgb: working-space warm key rim tint; w: rimAlbedoMix [0..1]
    float rimTintAndAlbedoMix[4]{};
};

static_assert(sizeof(StylizedOutlineParams) == 240 &&
              offsetof(StylizedOutlineParams, camRight) == 48 &&
              offsetof(StylizedOutlineParams, widthParams) == 112 &&
              offsetof(StylizedOutlineParams, rimKeyLightDirAndWidth) == 176 &&
              offsetof(StylizedOutlineParams, rimTintAndAlbedoMix) == 224);

inline constexpr uint64_t kStylizedOutlineABI = 0x544F4F4E4F555403ull;

} // namespace metallic::render
#else
namespace Metallic {

static const uint kStylizedOutlineFlagEnabled    = 1u << 0u;
static const uint kStylizedOutlineFlagHasNormal  = 1u << 1u;
static const uint kStylizedOutlineFlagHasAlbedo  = 1u << 2u;
static const uint kStylizedOutlineFlagOrtho         = 1u << 3u;
static const uint kStylizedOutlineFlagRimEnabled    = 1u << 4u;
static const uint kStylizedOutlineFlagPreExposedHdr = 1u << 5u;

static const uint kToonOutlineGroupDisabled = 0u;
static const uint kToonOutlineGroupSkin     = 1u;
static const uint kToonOutlineGroupHair     = 2u;
static const uint kToonOutlineGroupVelvet   = 3u;
static const uint kToonOutlineGroupSilk     = 4u;
static const uint kToonOutlineGroupStocking = 5u;
static const uint kToonOutlineGroupBoot     = 6u;
static const uint kToonOutlineGroupMetal    = 7u;
static const uint kToonOutlineGroupFur      = 8u;
static const uint kToonOutlineGroupHairInk  = 9u;
static const uint kToonOutlineGroupSkinInk  = 10u;

struct StylizedOutlineParams
{
    StrandSampled sourceColor;
    StrandSampledDepth sceneDepth;
    ToonSampledUInt toonSurfaceMask;
    StrandSampled sceneNormal;
    StrandSampled diffuseAlbedo;
    StrandStorage outColor;
    StrandUInt width;
    StrandUInt height;
    StrandUInt flags;
    float hdrPreExposure;
    StrandUInt pad1;
    StrandUInt pad2;
    float4 camRight;
    float4 camUp;
    float4 camFwd;
    float4 camEye;
    float4 widthParams;
    float4 edgeParams;
    float4 skinInkBias;
    float4 clothInkBias;
    float4 rimKeyLightDirAndWidth;
    float4 rimBackLightDirAndScale;
    float4 rimParams;
    float4 rimTintAndAlbedoMix;
};

} // namespace Metallic
#endif
