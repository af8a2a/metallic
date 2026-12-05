#language slang 2026
module ScenePathCache;

import Core;
import SceneSurface;
import SHARC;

namespace Metallic.ScenePathTracing
{
using Metallic;
using Metallic.SceneSurface;
using Metallic.SHARC;

// Cache mode pushed through the per-frame parameter buffer.
public static const uint kCacheModeOff = 0u;
public static const uint kCacheModeSharc = 1u;

// Per-frame radiance-cache parameters (binding 24). Layout must match
// ScenePathTraceCacheParams in BuiltinPassCommon.h byte for byte.
public struct ScenePathTraceCacheParams
{
    public float4 sharcCameraPosition;
    public float4 sharcCameraPositionPrev;
    public float sharcSceneScale;
    public uint sharcEntriesNum;
    public uint sharcAccumulationFrameNum;
    public uint sharcStaleFrameNumMax;
    public uint frameIndex;
    public uint cacheMode;
    public uint sharcUpdateStride;
    public uint width;
    public uint height;
    public uint sharcQueryMinDepth;
    public float sharcMinRoughness;
    public uint sharcLobeMask;
};

// Match the tightly packed 80-byte CPU constants.
public typedef StructuredBuffer<ScenePathTraceCacheParams, ScalarDataLayout> ScenePathTraceCacheBuffer;

// Keep sparse training code unchanged: hash insertion/atomic order can affect
// temporal cache contents. Narrow resource reads are for the shading/query path.
#if SHARC_UPDATE
public ScenePathTraceCacheBuffer scenePathCacheParams()
{
    return resolveBuffer<ScenePathTraceCacheBuffer>(getSceneResourceParameters().cacheParams);
}
#else
public ScenePathTraceCacheBuffer scenePathCacheParams()
{
    return resolveBuffer<ScenePathTraceCacheBuffer>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneCacheParamsOffset));
}
#endif

// Per-path radiance-cache state. Members exist only in permutations that use
// them; the plain permutation carries just the glossy cone tracker.
public struct PathTraceCacheContext
{
#if (SHARC_UPDATE || SHARC_QUERY)
    public SHARCParameters sharc;
#if SHARC_UPDATE
    public SHARCState sharcState;
#endif
#endif
    public float materialRoughnessPrev;
};

#if (SHARC_UPDATE || SHARC_QUERY)
public SHARCParameters makeDefaultSharcParameters()
{
    ScenePathTraceCacheParams params = scenePathCacheParams()[0];
    SHARCParameters sharc;
    sharc.hashGridParameters.cameraPosition = params.sharcCameraPosition.xyz;
    sharc.hashGridParameters.logarithmBase = kSHARCGridLogarithmBase;
    sharc.hashGridParameters.sceneScale = max(params.sharcSceneScale, 0.0001);
    sharc.hashGridParameters.levelBias = kSHARCGridLevelBias;
    sharc.hashGridData.capacity = params.sharcEntriesNum;
#if SHARC_UPDATE
    sharc.hashGridData.hashEntriesBuffer = resolveBuffer<RWStructuredBuffer<uint64_t>>(getSceneResourceParameters().sharcHashEntries);
    sharc.accumulationBuffer = resolveBuffer<RWStructuredBuffer<SHARCAccumulationData>>(getSceneResourceParameters().sharcAccumulation);
    sharc.resolvedBuffer = resolveBuffer<RWStructuredBuffer<SHARCPackedData>>(getSceneResourceParameters().sharcResolved);
#else
    let resources = getSceneResourceParameterField<SceneSharcResourceParameters>(kSceneSharcOffset);
    sharc.hashGridData.hashEntriesBuffer = resolveBuffer<RWStructuredBuffer<uint64_t>>(resources.sharcHashEntries);
    sharc.accumulationBuffer = resolveBuffer<RWStructuredBuffer<SHARCAccumulationData>>(resources.sharcAccumulation);
    sharc.resolvedBuffer = resolveBuffer<RWStructuredBuffer<SHARCPackedData>>(resources.sharcResolved);
#endif
    sharc.radianceScale = 1.0e3;
    return sharc;
}

// Select only numeric values and engine handle indices across a specialization-constant
// policy branch so no opaque descriptor value crosses a CFG merge.
public SHARCParameters makeSelectedSharcParameters(bool enabled)
{
    // Materials is mandatory for every accepted production dispatch, including misses.
    let inactiveMaterials = getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneMaterialsOffset);
    float3 cacheCameraPosition = float3(0.0, 0.0, 0.0);
    float cacheLogarithmBase = 0.0;
    float cacheSceneScale = 0.0;
    float cacheLevelBias = 0.0;
    uint cacheCapacity = 0u;
    float cacheRadianceScale = 0.0;
    ResourceHandle<ByteAddressBuffer> cacheHashEntries = inactiveMaterials;
    ResourceHandle<ByteAddressBuffer> cacheAccumulation = inactiveMaterials;
    ResourceHandle<ByteAddressBuffer> cacheResolved = inactiveMaterials;
    if (enabled) {
        ScenePathTraceCacheParams params = scenePathCacheParams()[0];
        let resources = getSceneResourceParameterField<SceneSharcResourceParameters>(kSceneSharcOffset);
        cacheCameraPosition = params.sharcCameraPosition.xyz;
        cacheLogarithmBase = kSHARCGridLogarithmBase;
        cacheSceneScale = max(params.sharcSceneScale, 0.0001);
        cacheLevelBias = kSHARCGridLevelBias;
        cacheCapacity = params.sharcEntriesNum;
        cacheHashEntries = resources.sharcHashEntries;
        cacheAccumulation = resources.sharcAccumulation;
        cacheResolved = resources.sharcResolved;
        cacheRadianceScale = 1.0e3;
    }
    SHARCParameters selectedSharc;
    selectedSharc.hashGridParameters.cameraPosition = cacheCameraPosition;
    selectedSharc.hashGridParameters.logarithmBase = cacheLogarithmBase;
    selectedSharc.hashGridParameters.sceneScale = cacheSceneScale;
    selectedSharc.hashGridParameters.levelBias = cacheLevelBias;
    selectedSharc.hashGridData.capacity = cacheCapacity;
    selectedSharc.hashGridData.hashEntriesBuffer = resolveBuffer<RWStructuredBuffer<uint64_t>>(cacheHashEntries);
    selectedSharc.accumulationBuffer = resolveBuffer<RWStructuredBuffer<SHARCAccumulationData>>(cacheAccumulation);
    selectedSharc.resolvedBuffer = resolveBuffer<RWStructuredBuffer<SHARCPackedData>>(cacheResolved);
    selectedSharc.radianceScale = cacheRadianceScale;
    return selectedSharc;
}
#endif

} // namespace Metallic.ScenePathTracing
