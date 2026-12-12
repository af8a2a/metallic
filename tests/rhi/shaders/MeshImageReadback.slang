#language slang 2026
module MeshImageReadback;

import ShaderCore;
import VisibilityTessellation;
using Metallic;

struct Push
{
    uint table;
    uint output;
    uint2 sizes;
    uint base;
    uint selection;
};

uint2 dimensions(uint packed)
{
    return uint2(packed & 0xffffu, packed >> 16u);
}

void probeTexel(uint lane, Push push)
{
    // The third dispatch alternates texture indices within each subgroup.
    bool mixed = push.selection == 2u;
    uint slot = mixed ? lane & 1u : push.selection;
    uint index = mixed ? lane >> 1u : lane;
    uint2 extent = dimensions(push.sizes[slot]);
    if (index >= extent.x * extent.y) { return; }

    let table = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.table));
    let output = resolveUniform(ResourceHandle<RWStructuredBuffer<uint4>>(push.output));
    let material = tessMaterial(table, slot);
    let image = resolveNonUniform(ResourceHandle<Texture2D<float4>>(material.texture));
    uint width, height;
    image.GetDimensions(width, height);
    uint2 first = dimensions(push.sizes.x);
    uint target = push.base + (slot == 0u ? 0u : first.x * first.y) + index;
    if (any(extent != uint2(width, height))) {
        // Report a bad dimension before attempting any load from that image.
        output[target] = uint4(width, height, 0u, 0u);
        return;
    }

    uint2 pixel = uint2(index % width, index / width);
    uint4 rgba = uint4(round(image.Load(int3(pixel, 0)) * 255.0));
    uint packed = rgba.x | (rgba.y << 8) | (rgba.z << 16) | (rgba.w << 24);
    // Exercise the production bilinear repeat seam as well as texel centers.
    float2 uv = index == 0u ? float2(0.0) : (float2(pixel) + 0.5) / float2(extent);
    output[target] = uint4(width, height, packed, asuint(tessHeight(material, uv)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void probeCompute(uint3 id : SV_DispatchThreadID, uniform Push push)
{
    probeTexel(id.x, push);
}

struct Vertex { float4 position : SV_Position; };

[shader("mesh")]
[numthreads(64, 1, 1)]
[outputtopology("triangle")]
void probeMesh(uint3 id : SV_DispatchThreadID, uniform Push push,
    out vertices Vertex vertices[3], out indices uint3 triangles[1])
{
    SetMeshOutputCounts(0, 0);
    probeTexel(id.x, push);
}

[shader("fragment")]
uint probeFragment() : SV_Target0 { return 0; }
