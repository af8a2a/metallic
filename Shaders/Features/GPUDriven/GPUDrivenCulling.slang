module GPUDrivenCulling;

import ShaderCore;
using Metallic;

import GPUDriven;
using Metallic.GPUDriven;
import Material;
using Metallic.Material;

[shader("compute")]
[numthreads(64, 1, 1)]
void gpuDrivenPreviewResetMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform GPUDrivenPreviewPush push)
{
    if (push.passIndex == 0u) {
        RWStructuredBuffer<uint> visibleInstanceCounterHandle =
            resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.visibleInstanceCounterBuffer));
        if (dispatchThreadId.x == 0u) {
            visibleInstanceCounterHandle[0] = 0u;
        }
        StructuredBuffer<GPUDrivenPreviewParams> paramsHandle =
            resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewParams>>(push.paramsBuffer));
        RWStructuredBuffer<uint> visibility =
            resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.instanceVisibilityBuffer));
        // Clear every stable slot, including instances omitted from both candidate lists.
        if (dispatchThreadId.x < paramsHandle[0].instanceCount) {
            visibility[dispatchThreadId.x] = 0u;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gpuDrivenPreviewInstanceCullMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform GPUDrivenPreviewPush push)
{
    StructuredBuffer<GPUDrivenPreviewParams> paramsHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewParams>>(push.paramsBuffer));
    StructuredBuffer<GPUDrivenPreviewInstance> instanceHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(push.instanceBuffer));
    RWStructuredBuffer<uint> visibilityHandle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.instanceVisibilityBuffer));
    RWStructuredBuffer<uint> visibleInstanceIdsHandle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.visibleInstanceIdsBuffer));
    RWStructuredBuffer<uint> visibleInstanceCounterHandle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.visibleInstanceCounterBuffer));

    GPUDrivenPreviewParams params = paramsHandle[0];
    uint candidateIndex = dispatchThreadId.x;
    if (candidateIndex >= push.candidateInstanceCount) {
        return;
    }

    StructuredBuffer<uint> candidates =
        resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.candidateInstanceIdsBuffer));
    uint instanceIndex = candidates[candidateIndex];
    RWStructuredBuffer<uint> visibility = visibilityHandle;
    if (push.streamOwnerMaskBuffer != kInvalidTextureIndex) {
        StructuredBuffer<uint> streamOwnerMaskHandle =
            resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.streamOwnerMaskBuffer));
        StructuredBuffer<uint> streamOwnerMask = streamOwnerMaskHandle;
        if (streamOwnerMask[instanceIndex] != 0u) {
            // Stream owns these slots; late culling preserves its deferred state.
            return;
        }
    }
    if (push.passIndex != 0 && visibility[instanceIndex] != 2u) {
        return;
    }

    StructuredBuffer<GPUDrivenPreviewInstance> instances = instanceHandle;
    GPUDrivenPreviewInstance instance = instances[instanceIndex];
    SceneTransform transform = instanceTransform(instance);
    float3 center = transformPoint(transform, instance.localBoundingSphere.xyz);
    float radius = max(
        instance.localBoundingSphere.w * transformMaxScale(transform),
        0.000001) + params.displacementBound;
    ViewCameraConstants camera = params.culling;

    if ((params.cullingFlags & kCullInstanceFrustum) != 0 &&
        !sphereInsideFrustum(center, radius, camera)) {
        visibility[instanceIndex] = 0u;
        return;
    }

    if ((params.cullingFlags & kCullInstanceHZB) == 0 || (push.passIndex == 0u && (params.cullingFlags & kCullHZBValid) == 0u)) {
        visibility[instanceIndex] = push.passIndex == 0 ? 1u : 3u;
        uint outputIndex = 0u;
        InterlockedAdd(visibleInstanceCounterHandle[0], 1u, outputIndex);
        if (outputIndex < params.instanceCount) {
            visibleInstanceIdsHandle[outputIndex] = instanceIndex;
        }
        return;
    }

    uint currentHzb = params.frameIndex & 1u;
    uint hzbIndex = push.passIndex == 0 ? (currentHzb ^ 1u) : currentHzb;
    ViewCameraConstants hzbCamera = push.passIndex == 0 ? params.previous : camera;
    bool occluded = sphereOccluded(center, radius, hzbCamera, params, push, hzbIndex);
    visibility[instanceIndex] = occluded ? (push.passIndex == 0 ? 2u : 0u) :
        (push.passIndex == 0 ? 1u : 3u);
    if (!occluded) {
        uint outputIndex = 0u;
        InterlockedAdd(visibleInstanceCounterHandle[0], 1u, outputIndex);
        if (outputIndex < params.instanceCount) {
            visibleInstanceIdsHandle[outputIndex] = instanceIndex;
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gpuDrivenPreviewHzbMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform GPUDrivenPreviewPush push)
{
    StructuredBuffer<GPUDrivenPreviewParams> paramsHandle =
        resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewParams>>(push.paramsBuffer));
    GPUDrivenPreviewParams params = paramsHandle[0];
    uint mipWidth = mipDimension(params.width, push.mipLevel);
    uint mipHeight = mipDimension(params.height, push.mipLevel);
    if (dispatchThreadId.x >= mipWidth || dispatchThreadId.y >= mipHeight) {
        return;
    }

    uint currentHzb = params.frameIndex & 1u;
    uint hzbHandleIndex = currentHzb == 0 ? push.hzbBuffer0 : push.hzbBuffer1;
    RWStructuredBuffer<float> hzbHandle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<float>>(hzbHandleIndex));
    RWStructuredBuffer<float> hzb = hzbHandle;
    uint destinationIndex = hzbMipOffset(params, push.mipLevel) +
        dispatchThreadId.y * mipWidth + dispatchThreadId.x;

    if (push.mipLevel == 0) {
        Texture2D<float> depthHandle =
            resolveUniform(ResourceHandle<Texture2D<float>>(push.depthImage));
        Texture2D<float> depth = depthHandle;
        hzb[destinationIndex] = depth.Load(int3(dispatchThreadId.xy, 0));
        return;
    }

    uint sourceMip = push.mipLevel - 1u;
    uint sourceWidth = mipDimension(params.width, sourceMip);
    uint sourceHeight = mipDimension(params.height, sourceMip);
    uint sourceOffset = hzbMipOffset(params, sourceMip);
    uint2 sourceBase = dispatchThreadId.xy * 2u;
    uint2 source0 = min(sourceBase, uint2(sourceWidth - 1u, sourceHeight - 1u));
    uint2 source1 = min(sourceBase + uint2(1u, 0u), uint2(sourceWidth - 1u, sourceHeight - 1u));
    uint2 source2 = min(sourceBase + uint2(0u, 1u), uint2(sourceWidth - 1u, sourceHeight - 1u));
    uint2 source3 = min(sourceBase + uint2(1u, 1u), uint2(sourceWidth - 1u, sourceHeight - 1u));
    float depth0 = hzb[sourceOffset + source0.y * sourceWidth + source0.x];
    float depth1 = hzb[sourceOffset + source1.y * sourceWidth + source1.x];
    float depth2 = hzb[sourceOffset + source2.y * sourceWidth + source2.x];
    float depth3 = hzb[sourceOffset + source3.y * sourceWidth + source3.x];
    hzb[destinationIndex] = min(min(depth0, depth1), min(depth2, depth3));
}
