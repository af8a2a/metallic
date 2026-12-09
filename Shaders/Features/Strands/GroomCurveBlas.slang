module GroomCurveBlas;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
import ParameterRoot;

// Populates device-local geometry inputs for either:
//  - VK_NV_ray_tracing_linear_swept_spheres (2 * segmentCount float4(pos.xyz, radius), LIST mode)
//  - Cross-vendor procedural AABB curve BLAS (6 * segmentCount floats = VkAabbPositionsKHR)
[shader("compute")]
[numthreads(256, 1, 1)]
void groomBuildCurveBlasInputMain(uint3 tid : SV_DispatchThreadID)
{
    GroomCurveBlasParams p = getParameters<GroomCurveBlasParams>();
    uint segIdx = tid.x;
    if (segIdx >= p.segmentCount) {
        return;
    }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    bool visible = s.params.z > 0.0;
    float rA = max(s.a.w, 1e-5);
    float rB = max(s.b.w, 1e-5);

    if (p.buildLss != 0u) {
        uint base = segIdx * 2u;
        if (visible) {
            p.outLssVertices.store(base + 0u, float4(s.a.xyz, rA));
            p.outLssVertices.store(base + 1u, float4(s.b.xyz, rB));
        } else {
            // Inactive LSS primitive (NaN position per VK_NV_ray_tracing_linear_swept_spheres spec).
            float qnan = asfloat(0x7fc00000u);
            p.outLssVertices.store(base + 0u, float4(qnan, qnan, qnan, 0.0));
            p.outLssVertices.store(base + 1u, float4(qnan, qnan, qnan, 0.0));
        }
    } else {
        uint base = segIdx * 6u;
        if (visible) {
            float3 bmin = min(s.a.xyz - float3(rA), s.b.xyz - float3(rB));
            float3 bmax = max(s.a.xyz + float3(rA), s.b.xyz + float3(rB));
            p.outAabbs.store(base + 0u, bmin.x);
            p.outAabbs.store(base + 1u, bmin.y);
            p.outAabbs.store(base + 2u, bmin.z);
            p.outAabbs.store(base + 3u, bmax.x);
            p.outAabbs.store(base + 4u, bmax.y);
            p.outAabbs.store(base + 5u, bmax.z);
        } else {
            // Inactive AABB primitive (minX = NaN per VK_KHR_acceleration_structure spec).
            float qnan = asfloat(0x7fc00000u);
            p.outAabbs.store(base + 0u, qnan);
            p.outAabbs.store(base + 1u, 0.0);
            p.outAabbs.store(base + 2u, 0.0);
            p.outAabbs.store(base + 3u, 0.0);
            p.outAabbs.store(base + 4u, 0.0);
            p.outAabbs.store(base + 5u, 0.0);
        }
    }
}
