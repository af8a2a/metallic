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
    let params = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewParams>>(push.paramsBuffer))[0];
    uint candidateIndex = dispatchThreadId.x;
    if (candidateIndex >= push.candidateInstanceCount) {
        return;
    }

    let candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.candidateInstanceIdsBuffer));
    uint instanceIndex = candidates[candidateIndex];
    if (push.streamOwnerMaskBuffer != kInvalidTextureIndex) {
        let streamOwnerMask = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(push.streamOwnerMaskBuffer));
        if (streamOwnerMask[instanceIndex] != 0u) {
            // Stream owns these slots; late culling preserves its deferred state.
            return;
        }
    }
    let visibility = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.instanceVisibilityBuffer));
    if (push.passIndex != 0 && visibility[instanceIndex] != 2u) {
        return;
    }

    let instances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(push.instanceBuffer));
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

    bool occluded = false;
    if ((params.cullingFlags & kCullInstanceHZB) != 0 &&
        (push.passIndex != 0u || (params.cullingFlags & kCullHZBValid) != 0u)) {
        uint currentHzb = params.frameIndex & 1u;
        uint hzbIndex = push.passIndex == 0 ? (currentHzb ^ 1u) : currentHzb;
        ViewCameraConstants hzbCamera = push.passIndex == 0 ? params.previous : camera;
        occluded = sphereOccluded(center, radius, hzbCamera, params, push, hzbIndex);
    }

    visibility[instanceIndex] = occluded ? (push.passIndex == 0 ? 2u : 0u) :
        (push.passIndex == 0 ? 1u : 3u);
    if (!occluded) {
        let visibleInstanceIds = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.visibleInstanceIdsBuffer));
        let visibleInstanceCounter = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.visibleInstanceCounterBuffer));
        uint outputIndex = 0u;
        InterlockedAdd(visibleInstanceCounter[0], 1u, outputIndex);
        if (outputIndex < params.instanceCount) {
            visibleInstanceIds[outputIndex] = instanceIndex;
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gpuDrivenPreviewHzbMain(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uniform GPUDrivenPreviewPush push)
{
    let params = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewParams>>(push.paramsBuffer))[0];
    uint mipWidth = mipDimension(params.width, push.mipLevel);
    uint mipHeight = mipDimension(params.height, push.mipLevel);
    if (dispatchThreadId.x >= mipWidth || dispatchThreadId.y >= mipHeight) {
        return;
    }

    uint currentHzb = params.frameIndex & 1u;
    uint hzbHandleIndex = currentHzb == 0 ? push.hzbBuffer0 : push.hzbBuffer1;
    let hzb = resolveUniform(ResourceHandle<RWStructuredBuffer<float>>(hzbHandleIndex));
    uint destinationIndex = hzbMipOffset(params, push.mipLevel) +
        dispatchThreadId.y * mipWidth + dispatchThreadId.x;

    if (push.mipLevel == 0) {
        let depth = resolveUniform(ResourceHandle<Texture2D<float>>(push.depthImage));
        hzb[destinationIndex] = depth.Load(int3(dispatchThreadId.xy, 0));
        return;
    }

    uint sourceMip = push.mipLevel - 1u;
    uint sourceWidth = mipDimension(params.width, sourceMip);
    uint sourceHeight = mipDimension(params.height, sourceMip);
    uint sourceOffset = hzbMipOffset(params, sourceMip);
    uint2 sourceBase = dispatchThreadId.xy * 2u;
    uint2 limit = uint2(sourceWidth - 1u, sourceHeight - 1u);
    uint2 source0 = min(sourceBase, limit);
    uint2 source1 = min(sourceBase + uint2(1u, 0u), limit);
    uint2 source2 = min(sourceBase + uint2(0u, 1u), limit);
    uint2 source3 = min(sourceBase + uint2(1u, 1u), limit);
    float depth0 = hzb[sourceOffset + source0.y * sourceWidth + source0.x];
    float depth1 = hzb[sourceOffset + source1.y * sourceWidth + source1.x];
    float depth2 = hzb[sourceOffset + source2.y * sourceWidth + source2.x];
    float depth3 = hzb[sourceOffset + source3.y * sourceWidth + source3.x];
    hzb[destinationIndex] = min(min(depth0, depth1), min(depth2, depth3));
}
