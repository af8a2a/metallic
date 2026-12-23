#ifndef METALLIC_STREAM_ASSEMBLY_INTEROP
#define METALLIC_STREAM_ASSEMBLY_INTEROP

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define METALLIC_STREAM_ASM_PUBLIC
#else
#define METALLIC_STREAM_ASM_PUBLIC public
#endif

// Bit set on StreamActiveGroup::flags for groups emitted by StreamAssemblyExpand.
// Preserves bit 0 (kActiveGroupResident = 1u) and flags Deferred surface decode to read
// activeGroup.world0..3, activeGroup.materialIndex, and previous-frame world matrix from
// streamAssemblyTransforms[activeGroup.padding1].
#define METALLIC_STREAM_ASSEMBLY_GROUP_FLAG_PART (1u << 8u)

// StreamAssemblyDescriptor::flags
#define METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED (1u << 0u)

// StreamAssemblyPartPlacement::flags
#define METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE (1u << 0u)
#define METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND          (1u << 1u)

// StreamAssemblyInstance::flags
#define METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE (1u << 0u)
#define METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED (1u << 1u)
#define METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND    (1u << 2u)

#define METALLIC_STREAM_ASSEMBLY_INVALID_INDEX 0xffffffffu

// 48 B descriptor of one composite Nanite Assembly (e.g. a tree made of trunk + shared branches).
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyDescriptor
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t basePrimitiveIndex; // Optional trunk / coarse proxy (UINT32_MAX if none)
    METALLIC_STREAM_ASM_PUBLIC uint32_t baseMaterialIndex;  // UINT32_MAX = keep primitive's material
    METALLIC_STREAM_ASM_PUBLIC uint32_t partOffset;
    METALLIC_STREAM_ASM_PUBLIC uint32_t partCount;
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterX;
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterY;
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterZ;
    METALLIC_STREAM_ASM_PUBLIC float boundsRadius;
    METALLIC_STREAM_ASM_PUBLIC float coarseSwitchError;     // World-space error threshold; <= 0 disables coarse proxy
    METALLIC_STREAM_ASM_PUBLIC uint32_t flags;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved1;
};

// 96 B placement of a shared Part primitive inside an Assembly.
// Mirrors UE6 NaniteAssemblyTransform.ush: boneInfluenceCount == 1 stores SingleBoneIndex inline
// in boneInfluenceOffset (zero extra load); >= 2 indexes StreamAssemblyBoneInfluence[].
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyPartPlacement
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t partPrimitiveIndex;
    METALLIC_STREAM_ASM_PUBLIC uint32_t materialOverrideIndex; // UINT32_MAX = part primitive default
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneInfluenceOffset;
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneInfluenceCount;
    METALLIC_STREAM_ASM_PUBLIC float localToAssemblyRow0[4];
    METALLIC_STREAM_ASM_PUBLIC float localToAssemblyRow1[4];
    METALLIC_STREAM_ASM_PUBLIC float localToAssemblyRow2[4];
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterX;
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterY;
    METALLIC_STREAM_ASM_PUBLIC float boundsCenterZ;
    METALLIC_STREAM_ASM_PUBLIC float boundsRadius;
    METALLIC_STREAM_ASM_PUBLIC float windAmplitudeScale;
    METALLIC_STREAM_ASM_PUBLIC float windPhaseOffset;
    METALLIC_STREAM_ASM_PUBLIC uint32_t flags;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved0;
};

// 8 B bone influence for multi-bone rigid assembly part skinning (UE6 FBoneInfluence).
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyBoneInfluence
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneIndex;
    METALLIC_STREAM_ASM_PUBLIC float weight;
};

// 176 B top-level placed Assembly instance (world transform + curr/prev bone palette + wind phase).
// World matrices use column basis (world0..3) matching StreamInstance / StreamActiveGroup.
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyInstance
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t assemblyIndex;
    METALLIC_STREAM_ASM_PUBLIC uint32_t templateInstanceIndex;
    METALLIC_STREAM_ASM_PUBLIC uint32_t templateGpuSceneInstanceIndex;
    METALLIC_STREAM_ASM_PUBLIC uint32_t flags;
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t currBoneOffset;
    METALLIC_STREAM_ASM_PUBLIC uint32_t prevBoneOffset;
    METALLIC_STREAM_ASM_PUBLIC float windStrength;
    METALLIC_STREAM_ASM_PUBLIC float windPhase;
    METALLIC_STREAM_ASM_PUBLIC float prevWindPhase;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_ASM_PUBLIC float currWorld0[4];
    METALLIC_STREAM_ASM_PUBLIC float currWorld1[4];
    METALLIC_STREAM_ASM_PUBLIC float currWorld2[4];
    METALLIC_STREAM_ASM_PUBLIC float currWorld3[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld0[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld1[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld2[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld3[4];
};

// 64 B transient previous-frame partToWorld matrix indexed by StreamActiveGroup::padding1.
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyRuntimeTransform
{
    METALLIC_STREAM_ASM_PUBLIC float prevWorld0[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld1[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld2[4];
    METALLIC_STREAM_ASM_PUBLIC float prevWorld3[4];
};

// 32 B per-frame GPU expansion telemetry & counters.
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyExpandStats
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t visibleAssemblies;
    METALLIC_STREAM_ASM_PUBLIC uint32_t coarseProxyAssemblies;
    METALLIC_STREAM_ASM_PUBLIC uint32_t expandedParts;
    METALLIC_STREAM_ASM_PUBLIC uint32_t culledParts;
    METALLIC_STREAM_ASM_PUBLIC uint32_t emittedGroups;
    METALLIC_STREAM_ASM_PUBLIC uint32_t transformCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t overflowGroups;
    METALLIC_STREAM_ASM_PUBLIC uint32_t overflowTransforms;
};

// 96 B push-constant packet for StreamAssemblyExpand.slang (fits well inside 128 B limit).
METALLIC_STREAM_ASM_PUBLIC struct StreamAssemblyExpandPush
{
    METALLIC_STREAM_ASM_PUBLIC uint32_t assembliesBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t partsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneInfluencesBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t assemblyInstancesBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t skinBonesBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t runtimeTransformsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t statsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t activeGroupsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t activeHeaderBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t drawIndirectBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t primitivesBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t groupsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t pageTableBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t paramsBuffer;
    METALLIC_STREAM_ASM_PUBLIC uint32_t assemblyCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t partCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t boneInfluenceCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t assemblyInstanceCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t skinBoneCount;
    METALLIC_STREAM_ASM_PUBLIC uint32_t runtimeTransformCapacity;
    METALLIC_STREAM_ASM_PUBLIC uint32_t phase; // 0 = reset stats, 1 = expand assemblies, 2 = publish drawIndirect
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved0;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved1;
    METALLIC_STREAM_ASM_PUBLIC uint32_t reserved2;
};

#ifdef __cplusplus
static_assert(sizeof(StreamAssemblyDescriptor) == 48);
static_assert(sizeof(StreamAssemblyPartPlacement) == 96);
static_assert(sizeof(StreamAssemblyBoneInfluence) == 8);
static_assert(sizeof(StreamAssemblyInstance) == 176);
static_assert(sizeof(StreamAssemblyRuntimeTransform) == 64);
static_assert(sizeof(StreamAssemblyExpandStats) == 32);
static_assert(sizeof(StreamAssemblyExpandPush) == 96);
} // namespace metallic::render
#endif
#undef METALLIC_STREAM_ASM_PUBLIC

#endif
