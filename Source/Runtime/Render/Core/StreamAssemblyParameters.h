#pragma once

#include "../../../../Shaders/Interop/StreamAssembly.h"

#include <cstdint>
#include <span>

namespace metallic::render {

class Buffer;

// CPU-side conservative shadow/RT metadata for one expanded Nanite Assembly base or part slot.
struct StreamAssemblyShadowSlot {
    uint32_t slotIndex = 0u;
    uint32_t assemblyInstanceIndex = 0u;
    uint32_t partIndex = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
    uint32_t primitiveIndex = 0u;
    uint32_t materialIndex = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
    uint32_t templateInstanceIndex = 0u;
    float boundsMin[3] = {0.0f, 0.0f, 0.0f};
    float boundsMax[3] = {0.0f, 0.0f, 0.0f};
    bool visible = false;
    bool dynamic = false;
    bool hasVoxelProxy = false;
};

// Non-owning GPU binding view for Nanite-style hierarchical Assemblies attached to a
// MeshletStreamRuntime. Reuses StreamSkinningBone ring buffers for per-part rigid skinning.
struct StreamAssemblyBindingView {
    Buffer* assemblies = nullptr;      // StructuredBuffer<StreamAssemblyDescriptor>
    Buffer* parts = nullptr;           // StructuredBuffer<StreamAssemblyPartPlacement>
    Buffer* boneInfluences = nullptr;  // StructuredBuffer<StreamAssemblyBoneInfluence> (optional)
    Buffer* instances = nullptr;       // StructuredBuffer<StreamAssemblyInstance>
    Buffer* skinBones = nullptr;       // StructuredBuffer<StreamSkinningBone> (optional)
    Buffer* slots = nullptr;           // StructuredBuffer<StreamAssemblyInstanceSlot> (VSM + RT)
    uint32_t assemblyCount = 0u;
    uint32_t partCount = 0u;
    uint32_t boneInfluenceCount = 0u;
    uint32_t instanceCount = 0u;
    uint32_t skinBoneCount = 0u;
    uint32_t slotCount = 0u;
    uint64_t revision = 0u;
    uint64_t topologyRevision = 0u;
    std::span<const StreamAssemblyShadowSlot> cpuShadowSlots;

    bool valid() const
    {
        return assemblies != nullptr && parts != nullptr && instances != nullptr &&
            assemblyCount > 0u && partCount > 0u && instanceCount > 0u;
    }
};

} // namespace metallic::render
