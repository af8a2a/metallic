#language slang 2026
module OpenPBRPrimaryHit;

import Core;
import ScenePathTypes;
import ScenePathMath;
import StreamRayGeometry;
import SceneRayTraversal;

namespace Metallic.OpenPBRPrimaryHit
{
#include "../Interop/MeshletStreamBLAS.h"

using Metallic;
using Metallic.ScenePath;
using Metallic.StreamGeometry;
using Metallic.ScenePathTracing;

// Compact wire layout (32 bytes / active hit, preceded by a 16-byte header):
//   Header [0..15]:  uint4(groupCountX, groupCountY=1, groupCountZ=1, activeCount)
//   Record [0..15]:  uint4(pixel.x | (pixel.y << 16), instanceId, clusterId, primitiveId)
//   Record [16..31]: uint4(asuint(bary.x), asuint(bary.y), asuint(t), flags)
// Only surface-hit pixels are appended via wave-ballot compaction; sky misses
// are shaded and written directly in the primary-guides pass and skipped here.
public void appendOpenPbrActivePrimaryHit(bool activeHit, uint2 pixel, StreamRawHit rawHit)
{
    uint waveCount = WaveActiveCountBits(activeHit);
    if (waveCount == 0u) { return; }

    let handle = getResourceParameterField<ScenePrimarySplitResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(kScenePrimaryHitsOffset);
    RWByteAddressBuffer buffer = resolveBuffer<RWByteAddressBuffer>(handle);

    uint baseIndex = 0u;
    if (WaveIsFirstLane()) {
        buffer.InterlockedAdd(12u, waveCount, baseIndex);
        uint newTotal = baseIndex + waveCount;
        uint groups = (newTotal + (kOpenPBRPrimaryContinuationGroupSize - 1u)) / kOpenPBRPrimaryContinuationGroupSize;
        buffer.InterlockedMax(0u, groups);
    }
    baseIndex = WaveReadLaneFirst(baseIndex);

    if (!activeHit) { return; }
    uint slot = baseIndex + WavePrefixCountBits(activeHit);
    uint offset = kOpenPBRPrimaryHitHeaderBytes + slot * kOpenPBRPrimaryHitStride;
    uint packedPixel = (pixel.x & 0xffffu) | ((pixel.y & 0xffffu) << 16u);
    buffer.Store4(offset, uint4(packedPixel, rawHit.instanceId, rawHit.clusterId, rawHit.primitiveId));
    buffer.Store4(offset + 16u, uint4(asuint(rawHit.barycentrics.x), asuint(rawHit.barycentrics.y), asuint(rawHit.t), 0u));
}

public uint loadOpenPbrActivePrimaryHitCount()
{
    let handle = getResourceParameterField<ScenePrimarySplitResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(kScenePrimaryHitsOffset);
    ByteAddressBuffer buffer = resolveBuffer<ByteAddressBuffer>(handle);
    return buffer.Load(12u);
}

public bool loadOpenPbrActivePrimaryHit(uint activeIndex, ScenePathTracePush push,
    out uint2 pixel, out Ray ray, out RayCone rayCone, out HitInfo hit)
{
    let handle = getResourceParameterField<ScenePrimarySplitResourceParameters,
        ResourceHandle<ByteAddressBuffer>>(kScenePrimaryHitsOffset);
    ByteAddressBuffer buffer = resolveBuffer<ByteAddressBuffer>(handle);
    uint offset = kOpenPBRPrimaryHitHeaderBytes + activeIndex * kOpenPBRPrimaryHitStride;
    uint4 a = buffer.Load4(offset);
    uint4 b = buffer.Load4(offset + 16u);
    pixel = uint2(a.x & 0xffffu, a.x >> 16u);

    ViewConstants view = sceneView();
    float2 jitter = float2(0.5, 0.5) + view.jitter.xy;
    float2 samplePixel = float2(pixel) + jitter;
    ray.origin = rayOriginFromPixel(samplePixel, view.current);
    ray.direction = rayDirectionFromPixel(samplePixel, view.current);
    rayCone = primaryRayConeFromPixel(samplePixel, view.current);

    return streamRaySurface(a.y, a.z, a.w, asfloat(b.xy), ray, asfloat(b.z),
        push.bitangentFlip, hit, false, METALLIC_STREAM_CLAS_CLUSTER_STRIDE, true);
}
} // namespace Metallic.OpenPBRPrimaryHit
