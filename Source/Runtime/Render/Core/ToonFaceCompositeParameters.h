#pragma once
#include "StrandParameters.h"

#ifdef __cplusplus
#include "Runtime/Render/Core/ComputeResourceEncoder.h"
#include <cstddef>
#include <cstdint>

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

inline constexpr uint32_t kToonCompositeFlagEnabled        = 1u << 0u;
inline constexpr uint32_t kToonCompositeFlagBangsShadow    = 1u << 1u;
inline constexpr uint32_t kToonCompositeFlagSeeThrough     = 1u << 2u;
inline constexpr uint32_t kToonCompositeFlagHasOverlay     = 1u << 3u;
inline constexpr uint32_t kToonCompositeFlagOrtho          = 1u << 4u;
inline constexpr uint32_t kToonCompositeFlagRayQuery3D     = 1u << 5u;
inline constexpr uint32_t kToonCompositeFlagHasWorldPos    = 1u << 6u;
inline constexpr uint32_t kToonCompositeFlagHasWorldNormal = 1u << 7u;
inline constexpr uint32_t kToonCompositeFlagOrthoShadowMap = 1u << 8u;
inline constexpr uint32_t kToonCompositeFlagPreExposedHdr  = 1u << 9u;

inline constexpr uint32_t kToonBangsShadowModeRayQuery3D   = 0u;
inline constexpr uint32_t kToonBangsShadowModeScreenSpace  = 1u;
inline constexpr uint32_t kToonBangsShadowModeOrthoHairSM  = 2u;

struct alignas(16) ToonBangsShadowRasterParams
{
    ShaderBuffer clusters{};        // uint4: {instanceIndex, pageIndex, clusterIndex, pad}
    ShaderBuffer streamInstances{}; // StreamInstance[]
    ShaderBuffer pages{};           // uint[]
    ShaderBuffer pageTable{};       // uint2[]
    StrandUInt clusterCount = 0u;
    StrandUInt maxClusterTriangles = 128u;
    StrandUInt pageWordCount = 0u;
    StrandUInt streamInstanceCount = 0u;
    // World-to-light-ortho clip rows:
    // clipX in [-1, 1] -> u = clipX*0.5 + 0.5
    // clipY in [-1, 1] -> v = clipY*0.5 + 0.5
    // clipZ in [0, 1]  (0 = closest to light)
    float orthoClipRow0[4]{};
    float orthoClipRow1[4]{};
    float orthoClipRow2[4]{};
};

static_assert(sizeof(ToonBangsShadowRasterParams) == 80 &&
              offsetof(ToonBangsShadowRasterParams, clusterCount) == 16 &&
              offsetof(ToonBangsShadowRasterParams, orthoClipRow0) == 32);

inline constexpr uint64_t kToonBangsShadowRasterABI = 0x544F4F4E42534D01ull;

struct alignas(16) ToonFaceCompositeParams
{
    StrandSampled sourceColor{};
    StrandSampledDepth sceneDepth{};
    ToonSampledUInt toonSurfaceMask{};
    StrandSampled toonOverlayLayer{};
    StrandSampledDepth toonOverlayDepth{};
    StrandSampled scenePosition{};
    StrandSampled sceneNormal{};
    StrandStorage outColor{};
    ShaderAccelerationStructure tlas{};
    ShaderBuffer streamInstances{};
    ShaderBuffer materials{};
    StrandUInt width = 0u;
    StrandUInt height = 0u;
    StrandUInt flags = 0u;
    StrandUInt frameIndex = 0u;
    StrandUInt streamInstanceCount = 0u;
    StrandUInt materialCount = 0u;
    StrandUInt rayQuerySamples = 8u;
    float hdrPreExposure = 1.0f;
    // Camera basis for exact linear-depth reconstruction & world-to-view light projection.
    // camRight.xyz = right, camRight.w = tanHalfFovX (or ortho halfWidth)
    // camUp.xyz    = up,    camUp.w    = tanHalfFovY (or ortho halfHeight)
    // camFwd.xyz   = forward, camFwd.w = zNear
    // camEye.xyz   = eye,   camEye.w   = zFar
    float camRight[4]{};
    float camUp[4]{};
    float camFwd[4]{};
    float camEye[4]{};
    // xyz: unit direction TOWARD key light in world space; w: bangsShadowOffsetM (SS fallback)
    float lightDirAndOffset[4]{};
    // x: bangsShadowMaxDepthDeltaM, y: bangsShadowSoftnessPx (SS), z: bangsShadowStrength, w: bangsShadowMaxPx (SS)
    float bangsShadowParams[4]{};
    // rgb: working-space shadow tint on FaceSkin; w: bangsShadowMinPx (SS)
    float bangsShadowTint[4]{};
    // x: seeThroughMaxDepthDeltaM, y: eyeSeeThrough, z: eyebrowSeeThrough, w: eyelashSeeThrough
    float seeThroughParams[4]{};
    // x: coneHalfAngleRad (RT & PCSS soft penumbra), y: minElevation, z: rayOriginBiasM, w: maxRayDistM
    float rayQueryParams[4]{};
    // Local Head-Focused Orthographic Hair-Bangs-Only Shadow Map + Blocker-Aware PCSS
    StrandSampled bangsShadowMap{};
    StrandSampler bangsShadowSampler{};
    StrandUInt bangsShadowMapRes = 1024u;
    StrandUInt pcssSamples = 12u;
    // u = dot(float4(posWS, 1), orthoRightRow), v = dot(float4(posWS, 1), orthoUpRow), z = dot(float4(posWS, 1), orthoDepthRow)
    float orthoRightRow[4]{};
    float orthoUpRow[4]{};
    float orthoDepthRow[4]{};
    // x: depthSpanM, y: invFullExtentM = 1 / (2 * halfExtentM), z: invMapRes, w: pcssBlockerSearchM
    float orthoMeta[4]{};
};

static_assert(sizeof(ToonFaceCompositeParams) == 304 &&
              offsetof(ToonFaceCompositeParams, tlas) == 32 &&
              offsetof(ToonFaceCompositeParams, streamInstances) == 40 &&
              offsetof(ToonFaceCompositeParams, materials) == 44 &&
              offsetof(ToonFaceCompositeParams, camRight) == 80 &&
              offsetof(ToonFaceCompositeParams, rayQueryParams) == 208 &&
              offsetof(ToonFaceCompositeParams, bangsShadowMap) == 224 &&
              offsetof(ToonFaceCompositeParams, orthoRightRow) == 240 &&
              offsetof(ToonFaceCompositeParams, orthoMeta) == 288);

inline constexpr uint64_t kToonFaceCompositeABI = 0x544F4F4E46414304ull;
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

static const uint kToonCompositeFlagEnabled        = 1u << 0u;
static const uint kToonCompositeFlagBangsShadow    = 1u << 1u;
static const uint kToonCompositeFlagSeeThrough     = 1u << 2u;
static const uint kToonCompositeFlagHasOverlay     = 1u << 3u;
static const uint kToonCompositeFlagOrtho          = 1u << 4u;
static const uint kToonCompositeFlagRayQuery3D     = 1u << 5u;
static const uint kToonCompositeFlagHasWorldPos    = 1u << 6u;
static const uint kToonCompositeFlagHasWorldNormal = 1u << 7u;
static const uint kToonCompositeFlagOrthoShadowMap = 1u << 8u;
static const uint kToonCompositeFlagPreExposedHdr  = 1u << 9u;

static const uint kToonHWRTGroomInstanceIdBit = 0x00800000u;

#if defined(METALLIC_TOON_GPUDRIVEN) && METALLIC_TOON_GPUDRIVEN
struct ToonBangsShadowRasterParams
{
    ResourceHandle<StructuredBuffer<uint4>> clusters;
    ResourceHandle<StructuredBuffer<Metallic.GPUDriven.StreamInstance>> streamInstances;
    ResourceHandle<StructuredBuffer<uint>> pages;
    ResourceHandle<StructuredBuffer<uint2>> pageTable;
    StrandUInt clusterCount;
    StrandUInt maxClusterTriangles;
    StrandUInt pageWordCount;
    StrandUInt streamInstanceCount;
    float4 orthoClipRow0;
    float4 orthoClipRow1;
    float4 orthoClipRow2;
};
#endif

struct ToonFaceCompositeParams
{
    StrandSampled sourceColor;
    StrandSampledDepth sceneDepth;
    ToonSampledUInt toonSurfaceMask;
    StrandSampled toonOverlayLayer;
    StrandSampledDepth toonOverlayDepth;
    StrandSampled scenePosition;
    StrandSampled sceneNormal;
    StrandStorage outColor;
    uint64_t tlas;
#if defined(METALLIC_TOON_RAYQUERY) && METALLIC_TOON_RAYQUERY
    ResourceHandle<StructuredBuffer<Metallic.GPUDriven.StreamInstance>> streamInstances;
    ResourceHandle<StructuredBuffer<Metallic.Material.SceneMaterialData>> materials;
#else
    ResourceHandle<ByteAddressBuffer> streamInstances;
    ResourceHandle<ByteAddressBuffer> materials;
#endif
    StrandUInt width;
    StrandUInt height;
    StrandUInt flags;
    StrandUInt frameIndex;
    StrandUInt streamInstanceCount;
    StrandUInt materialCount;
    StrandUInt rayQuerySamples;
    float hdrPreExposure;
    float4 camRight;
    float4 camUp;
    float4 camFwd;
    float4 camEye;
    float4 lightDirAndOffset;
    float4 bangsShadowParams;
    float4 bangsShadowTint;
    float4 seeThroughParams;
    float4 rayQueryParams;
    StrandSampled bangsShadowMap;
    StrandSampler bangsShadowSampler;
    StrandUInt bangsShadowMapRes;
    StrandUInt pcssSamples;
    float4 orthoRightRow;
    float4 orthoUpRow;
    float4 orthoDepthRow;
    float4 orthoMeta;
};
} // namespace Metallic
#endif
