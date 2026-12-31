#pragma once

// Shared C++ / Slang parameter ABI for built-in lightweight Temporal Anti-Aliasing.
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <cstddef>
namespace metallic::render {
using TemporalAAUInt = uint32_t;
using TemporalAASampledColor = GPUResourceHandle<ResourceViewKind::SampledImage>;
using TemporalAASampledMotion = GPUResourceHandle<ResourceViewKind::SampledImage>;
using TemporalAASampledDepth = GPUResourceHandle<ResourceViewKind::SampledImage>;
using TemporalAAStorageColor = GPUResourceHandle<ResourceViewKind::StorageImage>;
using TemporalAASampler = GPUSamplerHandle;

inline constexpr TemporalAAUInt kTemporalAAFlagHistoryValid = 1u << 0u;
inline constexpr TemporalAAUInt kTemporalAAFlagPreExposedHdr = 1u << 1u;
inline constexpr TemporalAAUInt kTemporalAAFlagHasDepth = 1u << 2u;
inline constexpr TemporalAAUInt kTemporalAAFlagHasMotion = 1u << 3u;
inline constexpr TemporalAAUInt kTemporalAAFlagHasAlphaMask = 1u << 4u;
#else
import ShaderCore;
using Metallic;
namespace Metallic {
typealias TemporalAAUInt = uint;
typealias TemporalAASampledColor = ResourceHandle<Texture2D<float4>>;
typealias TemporalAASampledMotion = ResourceHandle<Texture2D<float2>>;
typealias TemporalAASampledDepth = ResourceHandle<Texture2D<float>>;
typealias TemporalAAStorageColor = ResourceHandle<RWTexture2D<float4>>;
typealias TemporalAASampler = SamplerHandle;

static const TemporalAAUInt kTemporalAAFlagHistoryValid = 1u << 0u;
static const TemporalAAUInt kTemporalAAFlagPreExposedHdr = 1u << 1u;
static const TemporalAAUInt kTemporalAAFlagHasDepth = 1u << 2u;
static const TemporalAAUInt kTemporalAAFlagHasMotion = 1u << 3u;
static const TemporalAAUInt kTemporalAAFlagHasAlphaMask = 1u << 4u;
#endif

struct TemporalAAParams {
    TemporalAASampledColor inputColor;
    TemporalAASampledColor historyColor;
    TemporalAASampledColor historyMeta;
    TemporalAASampledMotion motionVectors;
    TemporalAASampledDepth depth;
    TemporalAASampledDepth alphaBlendMask;
    TemporalAAStorageColor outputColor;
    TemporalAAStorageColor outHistory;
    TemporalAAStorageColor outHistoryMeta;
    TemporalAASampler linearSampler;
    TemporalAAUInt width;
    TemporalAAUInt height;
    TemporalAAUInt flags;
    float blendAlpha;
    float varianceGamma;
    float motionRejection;
    float prevToCurrExposureScale;
    float jitterX;
    float jitterY;
    TemporalAAUInt padding0;
};

#ifdef __cplusplus
inline constexpr uint64_t kTemporalAAABI = 0x54454d5041410002ull;
static_assert(sizeof(TemporalAAParams) == 80 &&
    offsetof(TemporalAAParams, inputColor) == 0 &&
    offsetof(TemporalAAParams, historyColor) == 4 &&
    offsetof(TemporalAAParams, historyMeta) == 8 &&
    offsetof(TemporalAAParams, motionVectors) == 12 &&
    offsetof(TemporalAAParams, depth) == 16 &&
    offsetof(TemporalAAParams, alphaBlendMask) == 20 &&
    offsetof(TemporalAAParams, outputColor) == 24 &&
    offsetof(TemporalAAParams, outHistory) == 28 &&
    offsetof(TemporalAAParams, outHistoryMeta) == 32 &&
    offsetof(TemporalAAParams, linearSampler) == 36 &&
    offsetof(TemporalAAParams, width) == 40 &&
    offsetof(TemporalAAParams, height) == 44 &&
    offsetof(TemporalAAParams, flags) == 48 &&
    offsetof(TemporalAAParams, blendAlpha) == 52 &&
    offsetof(TemporalAAParams, varianceGamma) == 56 &&
    offsetof(TemporalAAParams, motionRejection) == 60 &&
    offsetof(TemporalAAParams, prevToCurrExposureScale) == 64 &&
    offsetof(TemporalAAParams, jitterX) == 68 &&
    offsetof(TemporalAAParams, jitterY) == 72 &&
    offsetof(TemporalAAParams, padding0) == 76);
#endif
} // namespace metallic::render (C++) / Metallic (Slang)
