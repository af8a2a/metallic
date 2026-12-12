#pragma once

#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace metallic::render::builtin_pass {
using DofUInt = uint32_t;
using DofUInt2 = std::array<uint32_t, 2>;
using DofFloat4 = std::array<float, 4>;
using DofColorIn = ShaderSampledImage;
using DofScalarIn = ShaderSampledImage;
using DofVec2In = ShaderSampledImage;
using DofColorOut = ShaderStorageImage;
using DofScalarOut = ShaderStorageImage;
using DofVec2Out = ShaderStorageImage;
using DofSampler = GPUSamplerHandle;
#else
import ShaderCore;
using Metallic;
namespace Metallic {
typealias DofUInt = uint;
typealias DofUInt2 = uint2;
typealias DofFloat4 = float4;
typealias DofColorIn = ResourceHandle<Texture2D<float4>>;
typealias DofScalarIn = ResourceHandle<Texture2D<float>>;
typealias DofVec2In = ResourceHandle<Texture2D<float2>>;
typealias DofColorOut = ResourceHandle<RWTexture2D<float4>>;
typealias DofScalarOut = ResourceHandle<RWTexture2D<float>>;
typealias DofVec2Out = ResourceHandle<RWTexture2D<float2>>;
typealias DofSampler = SamplerHandle;
#endif

static const DofUInt kDofFlagOrthographic = 1u << 0u;
static const DofUInt kDofFlagHasStrandDepth = 1u << 1u;
static const DofUInt kDofFlagHasTransparentDepth = 1u << 2u;
static const DofUInt kDofFlagUseJitter = 1u << 3u;

#ifdef __cplusplus
struct alignas(16) DepthOfFieldParams {
#else
struct DepthOfFieldParams {
#endif
    DofUInt2 outputExtent;
    DofUInt2 rasterExtent;
    DofUInt2 halfExtent;
    DofUInt2 tileExtent;

    // x = nearZ (m), y = farZ (m), z = Halton jitter X (raster px), w = Halton jitter Y (raster px)
    DofFloat4 depthClipJitter;
    // x = cocScalePx, y = focusDistanceM, z = maxBlurRadiusPx (output px), w = bokehHighlightBoost
    DofFloat4 opticalParams;

    DofUInt flags;
    float bladeFactor;
    DofUInt tileDilateRadius;
    DofUInt padding0;

    DofColorIn source;
    DofScalarIn opaqueDepth;
    DofScalarIn strandDepth;
    DofScalarIn transparentDepth;

    DofScalarIn fullCocIn;
    DofColorIn halfFarIn;
    DofColorIn halfNearIn;
    DofVec2In tileCocIn;

    DofVec2In tileCocDilatedIn;
    DofColorIn bokehFarIn;
    DofColorIn bokehNearIn;
    DofColorIn bokehFarFilteredIn;

    DofColorIn bokehNearFilteredIn;
    DofColorIn bokehNearBgIn;
    DofColorIn bokehNearBgFilteredIn;
    DofSampler linearClamp;

    DofColorOut outputColor;
    DofScalarOut fullCocOut;
    DofColorOut halfFarOut;
    DofColorOut halfNearOut;

    DofVec2Out tileCocOut;
    DofVec2Out tileCocDilatedOut;
    DofColorOut bokehFarOut;
    DofColorOut bokehNearOut;

    DofColorOut bokehFarFilteredOut;
    DofColorOut bokehNearFilteredOut;
    DofColorOut bokehNearBgOut;
    DofColorOut bokehNearBgFilteredOut;
};

#ifdef __cplusplus
inline constexpr uint64_t kDepthOfFieldABI = 0x444f46424f4b0002ull;
static_assert(alignof(DepthOfFieldParams) == 16);
static_assert(offsetof(DepthOfFieldParams, depthClipJitter) == 32);
static_assert(offsetof(DepthOfFieldParams, opticalParams) == 48);
static_assert(offsetof(DepthOfFieldParams, flags) == 64);
static_assert(offsetof(DepthOfFieldParams, source) == 80);
static_assert(offsetof(DepthOfFieldParams, outputColor) == 144);
static_assert(sizeof(DepthOfFieldParams) == 192);
#endif

} // namespace metallic::render::builtin_pass (C++) / Metallic (Slang)
