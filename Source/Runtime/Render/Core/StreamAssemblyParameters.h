#pragma once

#include "../../../../Shaders/Interop/StreamAssembly.h"

#include <cstdint>

namespace metallic::render {

class Buffer;

// Non-owning GPU binding view for Nanite-style hierarchical Assemblies attached to a
// MeshletStreamRuntime. Reuses StreamSkinningBone ring buffers for per-part rigid skinning.
struct StreamAssemblyBindingView {
    Buffer* assemblies = nullptr;      // StructuredBuffer<StreamAssemblyDescriptor>
    Buffer* parts = nullptr;           // StructuredBuffer<StreamAssemblyPartPlacement>
    Buffer* boneInfluences = nullptr;  // StructuredBuffer<StreamAssemblyBoneInfluence> (optional)
    Buffer* instances = nullptr;       // StructuredBuffer<StreamAssemblyInstance>
    Buffer* skinBones = nullptr;       // StructuredBuffer<StreamSkinningBone> (optional)
    uint32_t assemblyCount = 0u;
    uint32_t partCount = 0u;
    uint32_t boneInfluenceCount = 0u;
    uint32_t instanceCount = 0u;
    uint32_t skinBoneCount = 0u;
    uint64_t revision = 0u;

    bool valid() const
    {
        return assemblies != nullptr && parts != nullptr && instances != nullptr &&
            assemblyCount > 0u && partCount > 0u && instanceCount > 0u;
    }
};

} // namespace metallic::render
