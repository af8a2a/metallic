#ifndef METALLIC_STREAM_CLAS_SKINNING_INTEROP
#define METALLIC_STREAM_CLAS_SKINNING_INTEROP

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define METALLIC_STREAM_SKIN_CLAS_PUBLIC
#else
#define METALLIC_STREAM_SKIN_CLAS_PUBLIC public
#endif

// Published by StreamCLASSkinning into blasHeader[METALLIC_STREAM_BLAS_SKIN_ADDRESS_WORD..+1].
// Read via BDA by StreamRayGeometry.slang and LumenHardwareRayTracing.slang so Path Tracing,
// RT shadows/reflections, and Lumen HWRT decode the exact same deformed vertices/normals as CLAS.
METALLIC_STREAM_SKIN_CLAS_PUBLIC struct StreamCLASSkinningGeometry
{
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t skinInstances;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t skinBones;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t skinWeights;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t skinPageTable;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t streamInstances;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t instanceCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t boneCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t weightCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t pageCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t streamInstanceCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t maxClusters;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t maxVertices;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t revisionLow;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t revisionHigh;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t reserved0;
};

METALLIC_STREAM_SKIN_CLAS_PUBLIC struct StreamCLASSkinningClusterJob
{
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t instanceIndex;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t pageIndex;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t localCluster;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t vertexOffset;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t vertexCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t triangleCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t pageVertexOffset;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t clusterId;
};

METALLIC_STREAM_SKIN_CLAS_PUBLIC struct StreamCLASSkinningInstanceState
{
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t status; // 0=rigid/skip, 1=admitted, 2=budget-rejected, 3=invalid
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t firstCluster;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t clusterCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t buildIndex;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t firstVertex;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t vertexCount;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t hash0;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t hash1;
};

// Note: geometry is at offset 0 so gPush.parameters doubles as the published
// StreamCLASSkinningGeometry* BDA address stored in blasHeader.
METALLIC_STREAM_SKIN_CLAS_PUBLIC struct StreamCLASSkinningParameters
{
    METALLIC_STREAM_SKIN_CLAS_PUBLIC StreamCLASSkinningGeometry geometry;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t pagesAddress;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t primitives;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t groups;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t streamParams;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t representations;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t representationGroups;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t representationState;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t instanceStates;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t clusterJobs;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t deformedVertices;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t counts;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t clasBuildInfos;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t clasAddresses;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t blasBuildInfos;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t blasAddresses;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t blasHeader;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t tlasInstances;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t history;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t pageDescriptor;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t pageTableDescriptor;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t enabled;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t initializeHistory;
};

METALLIC_STREAM_SKIN_CLAS_PUBLIC struct StreamCLASSkinningPush
{
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint64_t parameters;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t phase;
    METALLIC_STREAM_SKIN_CLAS_PUBLIC uint32_t reserved;
};

#ifdef __cplusplus
static_assert(sizeof(StreamCLASSkinningGeometry) == 80);
static_assert(offsetof(StreamCLASSkinningParameters, geometry) == 0);
static_assert(sizeof(StreamCLASSkinningClusterJob) == 32);
static_assert(sizeof(StreamCLASSkinningInstanceState) == 32);
static_assert(sizeof(StreamCLASSkinningParameters) == 240);
static_assert(sizeof(StreamCLASSkinningPush) == 16);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_SKIN_CLAS_PUBLIC

#endif
