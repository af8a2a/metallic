module TwoPassOcclusionProbe;

import Core;
using Metallic;
#include "../TestResourceParameters.h"
import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;

[shader("compute")]
[numthreads(32, 1, 1)]
void twoPassOcclusionProbeMain(uint3 id : SV_DispatchThreadID)
{
    // Full ceil-divided 17x9 pyramid: 153 + 45 + 15 + 6 + 2 + 1.
    for (uint i = id.x; i < 222u; i += 32u) {
        resolveBuffer<RWStructuredBuffer<float>>(getResourceParameters<TwoPassOcclusionProbeResources>().previousHzb)[i] = 0.75;
        resolveBuffer<RWStructuredBuffer<float>>(getResourceParameters<TwoPassOcclusionProbeResources>().currentHzb)[i] = 0.0;
    }
    AllMemoryBarrierWithGroupSync();
    GPUDrivenPreviewParams params = {};
    params.culling.center = params.previous.center = float4(0, 0, 1, 0);
    params.culling.upProjection = params.previous.upProjection = float4(0, 1, 0, 0);
    params.culling.viewport = params.previous.viewport = float4(17.0 / 9.0, 17, 9, 1.57079632679);
    params.culling.clipOrtho = params.previous.clipOrtho = float4(0.1, 10.0, 12.0, 1);
    params.width = 17;
    params.height = 9;
    params.hzbMipCount = 6;
    params.frameIndex = 1;
    params.cullingFlags = kCullMeshletHZB | kCullHZBValid;
    GPUDrivenPreviewPush push = {};
    push.hzbBuffer0 = getResourceParameters<TwoPassOcclusionProbeResources>().previousHzb.index;
    push.hzbBuffer1 = getResourceParameters<TwoPassOcclusionProbeResources>().currentHzb.index;
    float3 center = float3(0, 0, 5);
    float radius = 0.25;
    uint instanceState = 1;
    // History chooses a phase; only this frame's depth may reject permanently.
    switch (id.x) {
    case 0: params.cullingFlags &= ~kCullHZBValid; break;   // no history
    case 1: break;                                          // disoccluded this frame
    case 2: push.hzbBuffer1 = push.hzbBuffer0; break;         // occluded in both
    case 3: params.frameIndex = 0; break;                    // already drawn early
    case 4: instanceState = 3; break;                       // recovered instance
    case 5: params.cullingFlags = kCullHZBValid; break;     // disabled
    case 6: center.z = 0.2; break;                          // near-plane crossing
    case 7: params.culling.upProjection.w = params.previous.upProjection.w = 1; break;
    case 8: params.culling.clipOrtho.w = params.previous.clipOrtho.w = 0; break; // legacy flag is ignored
    case 9: instanceState = 0; break;                       // frustum rejected
    case 10: instanceState = 2; break;                      // still instance occluded
    case 11: params.cullingFlags &= ~kCullHZBValid; instanceState = 3; break;  // late uses current HZB
    default: break;
    }
    push.passIndex = 0;
    bool early = meshletVisibleInOcclusionPhase(center, radius, instanceState, params, push);
    push.passIndex = 1;
    bool late = meshletVisibleInOcclusionPhase(center, radius, instanceState, params, push);

    // An independent surface-sampling oracle exercises off-axis projection,
    // tiny/large bounds, odd sizes, orthographic views and subpixel jitter.
    float2 size = float2(799, 293);
    float3 testCenter = float3((float(id.x % 8u) - 3.5) * 1.7,
        (float(id.x / 8u) - 1.5) * 1.5, 6.0);
    float testRadius = (id.x & 1u) ? 2.0 : 0.0001;
    bool ortho = (id.x & 2u) != 0;
    float4 rect;
    bool hasRect = conservativeSphereScreenRect(testCenter, testRadius, size,
        size.x / size.y, 1.0, ortho ? 12.0 : 0.0, 0.1, rect);
    uint rectErrors = 0;
    float2 halfExtent = (ortho ? 6.0 : tan(0.5)) * float2(size.x / size.y, 1.0);
    for (uint sample = 0; sample < 512; ++sample) {
        float z = 1.0 - 2.0 * (float(sample) + 0.5) / 512.0;
        float phi = float(sample) * 2.39996322973;
        float3 direction = float3(sqrt(1.0 - z * z) * float2(cos(phi), sin(phi)), z);
        float3 point = testCenter + direction * testRadius;
        float2 xy = point.xy / (ortho ? 1.0 : point.z) / halfExtent;
        float2 pixel = (float2(xy.x, -xy.y) * 0.5 + 0.5) * size;
        pixel += float2((sample & 1u) ? 0.5 : -0.5, (sample & 2u) ? 0.5 : -0.5);
        if (all(pixel >= 0.0) && all(pixel < size)) {
            pixel = clamp(pixel, 0.0, size - 1.0);
            rectErrors += (!hasRect || any(pixel < rect.xy - 0.001) || any(pixel > rect.zw + 0.001)) ? 1u : 0u;
        }
    }
    rectErrors += conservativeSphereScreenRect(float3(0, 0, 0.2), 0.25,
        size, 1.0, 1.0, 0.0, 0.1, rect) ? 1u : 0u;

    uint depthErrors = 0;
    float nanValue = asfloat(0x7fc00000u);
    depthErrors += conservativeDepthOccluded(0.5, float4(0.5)) ? 1u : 0u;
    depthErrors += conservativeDepthOccluded(0.5, float4(nanValue)) ? 1u : 0u;
    depthErrors += conservativeDepthOccluded(nanValue, float4(0.5)) ? 1u : 0u;
    depthErrors += conservativeDepthOccluded(0.5, float4(0.0)) ? 1u : 0u;
    depthErrors += !conservativeDepthOccluded(0.5, float4(0.75)) ? 1u : 0u;
    for (uint projection = 0; projection < 2; ++projection) {
        bool orthographic = projection != 0u;
        depthErrors += abs(conservativeProjectDepth(0.1, 0.1, 10.0, orthographic) - 1.0) > 1e-6 ? 1u : 0u;
        depthErrors += abs(conservativeProjectDepth(10.0, 0.1, 10.0, orthographic)) > 1e-6 ? 1u : 0u;
    }
    SceneTransform transform = {};
    transform.world0 = float4(1, 0, 0, 0);
    transform.world1 = float4(1, 1, 0, 0);
    transform.world2 = float4(0, 0, 1, 0);
    float scale = transformMaxScale(transform);
    for (uint sample = 0; sample < 128; ++sample) {
        float angle = float(sample) * (6.28318530718 / 128.0);
        float3 point = transformPoint(transform, float3(cos(angle), sin(angle), 0));
        depthErrors += length(point) > scale + 1e-6 ? 1u : 0u;
    }
    resolveBuffer<RWStructuredBuffer<float4>>(getResourceParameters<TwoPassOcclusionProbeResources>().output)[id.x] =
        float4(early ? 1.0 : 0.0, late ? 1.0 : 0.0, float(rectErrors), float(depthErrors));
}
