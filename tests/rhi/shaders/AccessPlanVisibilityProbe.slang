module AccessPlanVisibilityProbe;

import ShaderCore;
using Metallic;

struct AccessPlanVisibilityPush
{
    uint inputResource;
    uint outputResource;
    uint width;
    uint height;
};

struct FullscreenVertexOutput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

static const float2 kFullscreenPositions[3] =
{
    float2(-1.0, -1.0),
    float2(3.0, -1.0),
    float2(-1.0, 3.0),
};

static const float2 kFullscreenUvs[3] =
{
    float2(0.0, 0.0),
    float2(2.0, 0.0),
    float2(0.0, 2.0),
};

[shader("compute")]
[numthreads(8, 8, 1)]
void accessPlanWriteTextureMain(uint3 dispatchThreadId : SV_DispatchThreadID, uniform AccessPlanVisibilityPush push)
{
    if (dispatchThreadId.x >= push.width || dispatchThreadId.y >= push.height) {
        return;
    }
    RWTexture2D<float4> outputImage =
        resolveUniform(ResourceHandle<RWTexture2D<float4>>(push.outputResource));
    outputImage[dispatchThreadId.xy] = float4(64.0 / 255.0, 128.0 / 255.0, 192.0 / 255.0, 1.0);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void accessPlanComputeReadTextureMain(uint3 dispatchThreadId : SV_DispatchThreadID, uniform AccessPlanVisibilityPush push)
{
    Texture2D<float4> inputImage =
        resolveUniform(ResourceHandle<Texture2D<float4>>(push.inputResource));
    RWByteAddressBuffer outputBuffer =
        resolveUniform(ResourceHandle<RWByteAddressBuffer>(push.outputResource));
    const float4 texel = inputImage.Load(int3(0, 0, 0));
    const uint r = uint(round(saturate(texel.r) * 255.0));
    const uint g = uint(round(saturate(texel.g) * 255.0));
    const uint b = uint(round(saturate(texel.b) * 255.0));
    const uint a = uint(round(saturate(texel.a) * 255.0));
    outputBuffer.Store(0, r | (g << 8) | (b << 16) | (a << 24));
}

[shader("vertex")]
FullscreenVertexOutput accessPlanFullscreenVertexMain(uint vertexIndex : SV_VertexID)
{
    FullscreenVertexOutput output;
    output.position = float4(kFullscreenPositions[vertexIndex], 0.0, 1.0);
    output.uv = kFullscreenUvs[vertexIndex];
    return output;
}

[shader("fragment")]
float4 accessPlanFragmentReadTextureMain(FullscreenVertexOutput input, uniform AccessPlanVisibilityPush push) : SV_Target0
{
    Texture2D<float4> inputImage =
        resolveUniform(ResourceHandle<Texture2D<float4>>(push.inputResource));
    const uint2 texel = min(uint2(saturate(input.uv) * float2(push.width, push.height)),
        uint2(max(push.width, 1u) - 1u, max(push.height, 1u) - 1u));
    return inputImage.Load(int3(texel, 0));
}

[shader("fragment")]
float4 accessPlanFragmentReadBufferMain(FullscreenVertexOutput input, uniform AccessPlanVisibilityPush push) : SV_Target0
{
    ByteAddressBuffer inputBuffer =
        resolveUniform(ResourceHandle<ByteAddressBuffer>(push.inputResource));
    const uint4 words = inputBuffer.Load4(0);
    // RenderGraphBufferWritePass writes (0x11223344, 0xAABBCCDD, 0xDEADBEEF, 0xCAFEBABE).
    // Encode the low byte of each word into RGBA8 so any stale or zero read fails immediately.
    return float4(
        float(words.x & 0xFFu) / 255.0,
        float(words.y & 0xFFu) / 255.0,
        float(words.z & 0xFFu) / 255.0,
        float(words.w & 0xFFu) / 255.0);
}
