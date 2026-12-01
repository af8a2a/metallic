#pragma once

#ifdef __cplusplus
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"

namespace metallic::render {
using FlareFloat2 = std::array<float, 2>;
using FlareFloat4 = std::array<float, 4>;
using FlareUInt2 = std::array<uint32_t, 2>;
using FlareUInt = uint32_t;
using FlareScalarIn = ShaderSampledImage;
using FlareColorIn = ShaderSampledImage;
using FlareColorOut = ShaderStorageImage;
using FlareSampler = GPUSamplerHandle;
using FlareBuffer = ShaderBuffer;
using FlareExposure = ShaderBuffer;
#else
import ShaderCore;
import AtmosphereTypes;
using Metallic;
namespace Metallic {
typealias FlareFloat2 = float2;
typealias FlareFloat4 = float4;
typealias FlareUInt2 = uint2;
typealias FlareUInt = uint;
typealias FlareScalarIn = ResourceHandle<Texture2D<float>>;
typealias FlareColorIn = ResourceHandle<Texture2D<float4>>;
typealias FlareColorOut = ResourceHandle<RWTexture2D<float4>>;
typealias FlareSampler = SamplerHandle;
typealias FlareBuffer = ResourceHandle<StructuredBuffer<GPUAtmosphereParameters>>;
typealias FlareExposure = ResourceHandle<StructuredBuffer<float4>>;
#endif

struct SunLensFlareParams {
    ViewCameraConstants camera;
    FlareFloat2 jitter;
    FlareUInt2 flareExtent;
    FlareFloat4 tintIntensity;
    FlareFloat4 elements[8];
    FlareColorIn source, transmittanceLut, sunInput, blurInput, bokeh;
    FlareScalarIn depth, cloudTransmittance;
    FlareColorOut color, sunOutput, blurOutput;
    FlareSampler linearClamp;
    FlareBuffer atmosphereParameters;
    FlareUInt elementCount;
    float kernelSize, threshold;
    FlareExposure exposure;
    float environmentIntensity;
};

#ifdef __cplusplus
inline constexpr uint64_t kSunLensFlareABI = 0x53554e464c520001ull;
static_assert(sizeof(SunLensFlareParams) == 320 && offsetof(SunLensFlareParams, elements) == 112);
#endif
} // namespace metallic::render (C++) / Metallic (Slang)
