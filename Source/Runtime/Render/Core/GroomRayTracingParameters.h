#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
namespace metallic::render {
using GroomRtUInt = uint32_t;
using GroomRtHotBuf = GPUBufferSpan;
using GroomRtFloat4RWBuf = GPUBufferSpan;
using GroomRtFloatRWBuf = GPUBufferSpan;
#else
namespace Metallic {
typealias GroomRtUInt = uint;
typealias GroomRtHotBuf = BufferSpan<StrandSegmentHot>;
typealias GroomRtFloat4RWBuf = RWBufferSpan<float4>;
typealias GroomRtFloatRWBuf = RWBufferSpan<float>;
#endif

// Bit 23 of the 24-bit TLAS instanceCustomIndex marks a native Groom Curve BLAS instance.
static const GroomRtUInt kGroomRayInstanceIdBit = 0x00800000u;
// Bit 31 of HitInfo.materialIndex routes loadSceneMaterial() to SceneGroomResourceParameters::groomMaterials.
static const GroomRtUInt kGroomMaterialIndexBit = 0x80000000u;

#ifdef __cplusplus
struct alignas(16) GroomCurveBLASParams
#else
struct GroomCurveBLASParams
#endif
{
    GroomRtHotBuf segmentsHot;
    GroomRtFloat4RWBuf outLssVertices; // 2 * segmentCount float4(pos.xyz, radius) for VK_NV_ray_tracing_linear_swept_spheres
    GroomRtFloatRWBuf outAabbs;        // 6 * segmentCount floats (VkAabbPositionsKHR) for cross-vendor AABB curve BLAS
    GroomRtUInt segmentCount;
    GroomRtUInt buildLss;              // 1 = emit LSS float4 pairs, 0 = emit VkAabbPositionsKHR
    GroomRtUInt pad0;
    GroomRtUInt pad1;
};

#ifdef __cplusplus
inline constexpr uint64_t kGroomCurveBlasABI = 0x47524d424c415331ull; // "GRMBLAS1"
// 3 GPUBufferSpan (3*12=36) + 4 uint32 (16) = 52 -> padded to 64 bytes (alignas(16)).
static_assert(sizeof(GroomCurveBLASParams) == 64);
#endif
}
