#pragma once
#include "StrandParameters.h"

#ifdef __cplusplus
namespace metallic::render {

// Compact 8-bit semantic mask exported per pixel by VisibilityBufferDeferredPass
// into toonSurfaceMask (R8Uint) and stored in SceneMaterialData::terrainLayerBinding[2].
//   bits [2:0] : surface class (0..7)
//   bit  [3]   : stylized toon surface flag
//   bits [7:4] : outline group id (0..15, 0 = outline disabled)
inline constexpr uint32_t kToonSurfaceClassMask     = 0x7u;
inline constexpr uint32_t kToonSurfaceClassNone     = 0u;
inline constexpr uint32_t kToonSurfaceClassFaceSkin = 1u;
inline constexpr uint32_t kToonSurfaceClassBodySkin = 2u;
inline constexpr uint32_t kToonSurfaceClassEyeLiner = 3u;
inline constexpr uint32_t kToonSurfaceClassEyebrow  = 4u;
inline constexpr uint32_t kToonSurfaceClassEyelash  = 5u;
inline constexpr uint32_t kToonSurfaceClassHairBangs = 6u;
inline constexpr uint32_t kToonSurfaceClassHairMain = 7u;
inline constexpr uint32_t kToonSurfaceStylizedBit   = 1u << 3u;
inline constexpr uint32_t kToonSurfaceOutlineShift  = 4u;

inline constexpr bool isToonOverlaySurfaceClass(uint32_t surfaceMask) noexcept
{
    const uint32_t cls = surfaceMask & kToonSurfaceClassMask;
    return cls >= kToonSurfaceClassEyeLiner && cls <= kToonSurfaceClassEyelash;
}

using ToonSampledUInt = StrandSampled;

inline constexpr uint32_t kToonCompositeFlagEnabled       = 1u << 0u;
inline constexpr uint32_t kToonCompositeFlagBangsShadow   = 1u << 1u;
inline constexpr uint32_t kToonCompositeFlagSeeThrough    = 1u << 2u;
inline constexpr uint32_t kToonCompositeFlagHasOverlay    = 1u << 3u;
inline constexpr uint32_t kToonCompositeFlagOrtho         = 1u << 4u;

struct alignas(16) ToonFaceCompositeParams
{
    StrandSampled sourceColor{};
    StrandSampledDepth sceneDepth{};
    ToonSampledUInt toonSurfaceMask{};
    StrandSampled toonOverlayLayer{};
    StrandSampledDepth toonOverlayDepth{};
    StrandStorage outColor{};
    StrandUInt width = 0u;
    StrandUInt height = 0u;
    StrandUInt flags = 0u;
    StrandUInt pad0 = 0u;
    // Camera basis for exact linear-depth reconstruction & world-to-view light projection.
    // camRight.xyz = right, camRight.w = tanHalfFovX (or ortho halfWidth)
    // camUp.xyz    = up,    camUp.w    = tanHalfFovY (or ortho halfHeight)
    // camFwd.xyz   = forward, camFwd.w = zNear
    // camEye.xyz   = eye,   camEye.w   = zFar
    float camRight[4]{};
    float camUp[4]{};
    float camFwd[4]{};
    float camEye[4]{};
    // xyz: unit direction TOWARD key light in world space; w: bangsShadowOffsetM (world meters)
    float lightDirAndOffset[4]{};
    // x: bangsShadowMaxDepthDeltaM, y: bangsShadowSoftnessPx, z: bangsShadowStrength, w: bangsShadowMaxPx
    float bangsShadowParams[4]{};
    // rgb: working-space shadow tint on FaceSkin; w: bangsShadowMinPx
    float bangsShadowTint[4]{};
    // x: seeThroughMaxDepthDeltaM, y: eyeSeeThrough, z: eyebrowSeeThrough, w: eyelashSeeThrough
    float seeThroughParams[4]{};
};

inline constexpr uint64_t kToonFaceCompositeABI = 0x544F4F4E46414301ull;
} // namespace metallic::render
#else
namespace Metallic {

static const uint kToonSurfaceClassMask      = 0x7u;
static const uint kToonSurfaceClassNone      = 0u;
static const uint kToonSurfaceClassFaceSkin  = 1u;
static const uint kToonSurfaceClassBodySkin  = 2u;
static const uint kToonSurfaceClassEyeLiner  = 3u;
static const uint kToonSurfaceClassEyebrow   = 4u;
static const uint kToonSurfaceClassEyelash   = 5u;
static const uint kToonSurfaceClassHairBangs = 6u;
static const uint kToonSurfaceClassHairMain  = 7u;
static const uint kToonSurfaceStylizedBit    = 1u << 3u;
static const uint kToonSurfaceOutlineShift   = 4u;

typealias ToonSampledUInt = ResourceHandle<Texture2D<uint>>;

static const uint kToonCompositeFlagEnabled     = 1u << 0u;
static const uint kToonCompositeFlagBangsShadow = 1u << 1u;
static const uint kToonCompositeFlagSeeThrough  = 1u << 2u;
static const uint kToonCompositeFlagHasOverlay  = 1u << 3u;
static const uint kToonCompositeFlagOrtho       = 1u << 4u;

struct ToonFaceCompositeParams
{
    StrandSampled sourceColor;
    StrandSampledDepth sceneDepth;
    ToonSampledUInt toonSurfaceMask;
    StrandSampled toonOverlayLayer;
    StrandSampledDepth toonOverlayDepth;
    StrandStorage outColor;
    StrandUInt width;
    StrandUInt height;
    StrandUInt flags;
    StrandUInt pad0;
    float4 camRight;
    float4 camUp;
    float4 camFwd;
    float4 camEye;
    float4 lightDirAndOffset;
    float4 bangsShadowParams;
    float4 bangsShadowTint;
    float4 seeThroughParams;
};
} // namespace Metallic
#endif
