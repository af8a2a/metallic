#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace metallic::render {

class Buffer;

// ============================================================================
// Pipeline-Native Nanite / Stream Skinning ABI (Immutable Stream Pages)
// ============================================================================
// Shared layout between C++ (StreamSkinningRuntime, MeshletStreamRuntime,
// VisibilityBufferPass, ScenePathTracePass) and Slang
// (Shaders/Modules/GPUDriven/StreamSkinningCommon.slang).
//
// Resident MeshletStream pages remain 100% immutable (rest-pose geometry).
// Each GPU scene instance carries a 32-byte StreamSkinningInstanceHeader that
// points into a double-buffered bone palette (curr + prev for exact temporal
// motion vectors without per-vertex prevPositions storage) and/or procedural
// wind foliage deformation parameters.

inline constexpr uint32_t kStreamSkinFlagEnabled           = 1u << 0u;
inline constexpr uint32_t kStreamSkinFlagDualQuaternion    = 1u << 1u;
inline constexpr uint32_t kStreamSkinFlagProceduralWind    = 1u << 2u;
inline constexpr uint32_t kStreamSkinFlagRecomputeTangents = 1u << 3u;
inline constexpr uint32_t kStreamSkinFlagRecomputeAbsolute = 1u << 4u;

// 80 B bone transform: matches CharacterBoneSkinData bit-for-bit so
// CharacterRigSubsystem palettes can bind directly without conversion.
struct alignas(16) StreamSkinningBone {
    float row0[4]{1.0f, 0.0f, 0.0f, 0.0f}; // row-major 3x4 affine (W * IBM)
    float row1[4]{0.0f, 1.0f, 0.0f, 0.0f};
    float row2[4]{0.0f, 0.0f, 1.0f, 0.0f};
    float dqReal[4]{0.0f, 0.0f, 0.0f, 1.0f}; // unit quaternion (x, y, z, w)
    float dqDual[4]{0.0f, 0.0f, 0.0f, 0.0f}; // dual part (x, y, z, w)
};

// 16 B compact read-only per-vertex skinning weights (shared per stream page):
// 4x uint16 joint indices + 4x unorm16 normalized weights (sum == 65535).
struct alignas(16) StreamSkinningVertexWeight {
    uint32_t joints01 = 0u;  // low16: j0, high16: j1
    uint32_t joints23 = 0u;  // low16: j2, high16: j3
    uint32_t weights01 = 0u; // low16: unorm16 w0, high16: unorm16 w1
    uint32_t weights23 = 0u; // low16: unorm16 w2, high16: unorm16 w3
};

// 32 B per-instance skinning / procedural-deform descriptor indexed by
// gpuSceneInstanceIndex.
struct alignas(16) StreamSkinningInstanceHeader {
    uint32_t flags = 0u;          // kStreamSkinFlag*
    uint32_t boneCount = 0u;      // Bone count in this instance's palette (0 if procedural-only)
    uint32_t currBoneOffset = 0u; // Offset into global StreamSkinningBone buffer (current frame)
    uint32_t prevBoneOffset = 0u; // Offset into global StreamSkinningBone buffer (previous frame)
    float boundsPadding = 0.0f;   // Conservative local-space sphere radius expansion for culling
    float windPhase = 0.0f;       // Current-frame procedural wind phase (radians)
    float prevWindPhase = 0.0f;   // Previous-frame procedural wind phase (radians)
    float windStrength = 0.0f;    // Max horizontal sway amplitude in local units (height-weighted)
};

// Non-owning GPU resource view bound into VisibilityBuffer raster & Deferred shading.
// For procedural-wind-only scenes, only `instances` needs to be non-null.
struct StreamSkinningBindingView {
    Buffer* instances = nullptr; // StructuredBuffer<StreamSkinningInstanceHeader>
    Buffer* bones = nullptr;     // StructuredBuffer<StreamSkinningBone> (optional)
    Buffer* weights = nullptr;   // StructuredBuffer<StreamSkinningVertexWeight> (optional)
    Buffer* pageTable = nullptr; // StructuredBuffer<uint32_t> pageIndex -> weightBaseVertex (optional)
    uint32_t instanceCount = 0u;
    uint32_t boneCount = 0u;
    uint32_t weightCount = 0u;
    uint32_t pageCount = 0u;
    float maxBoundsPadding = 0.0f; // Conservative instance-level local sphere expansion
    uint64_t revision = 0u;        // Advances on every upload/pose change for VSM/RT cache invalidation
    bool hasRecomputeTangents = false;

    bool valid() const { return instances != nullptr; }
};

static_assert(sizeof(StreamSkinningBone) == 80);
static_assert(sizeof(StreamSkinningVertexWeight) == 16);
static_assert(sizeof(StreamSkinningInstanceHeader) == 32);
static_assert(offsetof(StreamSkinningInstanceHeader, boundsPadding) == 16);
static_assert(std::is_trivially_copyable_v<StreamSkinningBone>);
static_assert(std::is_trivially_copyable_v<StreamSkinningVertexWeight>);
static_assert(std::is_trivially_copyable_v<StreamSkinningInstanceHeader>);

} // namespace metallic::render
