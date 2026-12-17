#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/ResourceRegistry.h"
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define CHAR_SKIN_FLOAT4(name) float name[4]{}
#define CHAR_SKIN_UINT4(name) uint32_t name[4]{}
using CharSkinUInt = uint32_t;
#else
namespace Metallic {
#define CHAR_SKIN_FLOAT4(name) float4 name
#define CHAR_SKIN_UINT4(name) uint4 name
typealias CharSkinUInt = uint;
#endif

// Row-major 3x4 affine skinning matrix (W_curr * IBM) plus dual quaternion (real + dual)
// so shaders evaluate artifact-free Dual-Quaternion Skinning (DQS) on elbows/wrists/knees/ankles!
struct CharacterBoneSkinData
{
    CHAR_SKIN_FLOAT4(row0);   // linear row 0 + tx
    CHAR_SKIN_FLOAT4(row1);   // linear row 1 + ty
    CHAR_SKIN_FLOAT4(row2);   // linear row 2 + tz
    CHAR_SKIN_FLOAT4(dqReal); // unit quaternion (x, y, z, w)
    CHAR_SKIN_FLOAT4(dqDual); // dual part (x, y, z, w)
};

// One bound stream-page vertex to be morphed + skinned directly into MeshletStreamRuntime::pageBuffer_.
struct CharacterSkinnedStreamVertex
{
    CHAR_SKIN_FLOAT4(restPos);     // xyz: local rest position, w: unused
    CHAR_SKIN_FLOAT4(restNormal);  // xyz: local rest normal,   w: unused
    CHAR_SKIN_FLOAT4(restTangent); // xyz: local rest tangent,  w: handedness sign
    CHAR_SKIN_FLOAT4(weights);     // 4 normalized bone weights (sum = 1)
    CHAR_SKIN_UINT4(meta0);        // x: j0 | (j1<<16), y: j2 | (j3<<16), z: pageIndex, w: pageVertexIndex
    CHAR_SKIN_UINT4(meta1);        // x: prevSlotIndex, y: morphOffset, z: morphCount, w: reserved
};

// One sparse vertex morph delta entry (16B): FP32 metric position delta + packed sliderIndex & int8 normal delta.
struct CharacterMorphEntry
{
    float dx;
    float dy;
    float dz;
    CharSkinUInt sliderAndNormal; // bits 0..7: sliderIdx, 8..15: int8 dnx, 16..23: int8 dny, 24..31: int8 dnz
};

// One dynamic cluster whose boundingSphere + backface cone are refitted in-place after skinning.
struct CharacterSkinnedCluster
{
    CharSkinUInt pageIndex;
    CharSkinUInt clusterIndex;
    CharSkinUInt pad0;
    CharSkinUInt pad1;
};

// One canonical Head vertex for zero-readback GPU Groom scalp deformation (with M3.1 facial morph CSR metadata).
struct CharacterSkinnedScalpVertex
{
    CHAR_SKIN_FLOAT4(restPos);   // xyz: local rest Head vertex position
    CHAR_SKIN_FLOAT4(weights);   // 4 normalized bone weights
    CHAR_SKIN_UINT4(jointsPad);  // x: j0 | (j1<<16), y: j2 | (j3<<16), z: scalpVertexIndex, w: reserved
    CHAR_SKIN_UINT4(morphMeta);  // x: morphOffset, y: morphCount, z: reserved, w: reserved
};

#ifdef __cplusplus
using CharSkinBoneROBuf = GPUBufferSpan;
using CharSkinVertROBuf = GPUBufferSpan;
using CharSkinClusterROBuf = GPUBufferSpan;
using CharSkinScalpVertROBuf = GPUBufferSpan;
using CharSkinUIntROBuf = GPUBufferSpan;
using CharSkinUIntRWBuf = GPUBufferSpan;
using CharSkinUInt2ROBuf = GPUBufferSpan;
using CharSkinFloat4RWBuf = GPUBufferSpan;
using CharSkinMorphROBuf = GPUBufferSpan;
using CharSkinFloatROBuf = GPUBufferSpan;
#else
typealias CharSkinBoneROBuf = BufferSpan<CharacterBoneSkinData>;
typealias CharSkinVertROBuf = BufferSpan<CharacterSkinnedStreamVertex>;
typealias CharSkinClusterROBuf = BufferSpan<CharacterSkinnedCluster>;
typealias CharSkinScalpVertROBuf = BufferSpan<CharacterSkinnedScalpVertex>;
typealias CharSkinUIntROBuf = BufferSpan<uint>;
typealias CharSkinUIntRWBuf = RWBufferSpan<uint>;
typealias CharSkinUInt2ROBuf = BufferSpan<uint2>;
typealias CharSkinFloat4RWBuf = RWBufferSpan<float4>;
typealias CharSkinMorphROBuf = BufferSpan<CharacterMorphEntry>;
typealias CharSkinFloatROBuf = BufferSpan<float>;
#endif

#ifdef __cplusplus
struct alignas(16) CharacterSkinStreamParams
#else
struct CharacterSkinStreamParams
#endif
{
    CharSkinBoneROBuf bones;
    CharSkinVertROBuf vertices;
    CharSkinUInt2ROBuf streamPageTable;
    CharSkinUIntRWBuf streamPages;
    CharSkinFloat4RWBuf prevPositions;
    CharSkinMorphROBuf morphEntries;
    CharSkinFloatROBuf morphWeights;
    CharSkinUInt vertexCount;
    CharSkinUInt boneCount;
    CharSkinUInt pageCount;
    CharSkinUInt pageWordCount;
    CharSkinUInt resetHistory;
    CharSkinUInt useDualQuaternion;
    CharSkinUInt morphActive;
    CharSkinUInt morphSliderCount;
    CharSkinUInt pad0;
    CharSkinUInt pad1;
    CharSkinUInt pad2;
};

#ifdef __cplusplus
struct alignas(16) CharacterRefitClustersParams
#else
struct CharacterRefitClustersParams
#endif
{
    CharSkinClusterROBuf clusters;
    CharSkinUInt2ROBuf streamPageTable;
    CharSkinUIntRWBuf streamPages;
    CharSkinUInt clusterCount;
    CharSkinUInt pageCount;
    CharSkinUInt pageWordCount;
    CharSkinUInt pad0;
    CharSkinUInt pad1;
    CharSkinUInt pad2;
    CharSkinUInt pad3;
};

#ifdef __cplusplus
struct alignas(16) CharacterPublishScalpParams
#else
struct CharacterPublishScalpParams
#endif
{
    CharSkinBoneROBuf bones;
    CharSkinScalpVertROBuf scalpVertices;
    CharSkinFloat4RWBuf outScalpCurrPrev; // [0..V-1]: curr world pos, [V..2V-1]: prev world pos
    CharSkinMorphROBuf morphEntries;
    CharSkinFloatROBuf morphWeights;
    CharSkinUInt vertexCount;
    CharSkinUInt boneCount;
    CharSkinUInt resetHistory;
    CharSkinUInt useDualQuaternion;
    CharSkinUInt morphActive;
    CharSkinUInt morphSliderCount;
    CharSkinUInt pad0;
    CharSkinUInt pad1;
    CharSkinUInt pad2;
    CHAR_SKIN_FLOAT4(headWorldRow0); // Head renderNode worldMatrix (row-major 3x4, e.g. high-heel mountMatrix)
    CHAR_SKIN_FLOAT4(headWorldRow1);
    CHAR_SKIN_FLOAT4(headWorldRow2);
};

// M4.3/M4.5A Dynamic Facial Wrinkle, Corneal Eye Optics, Tear-Line Meniscus, Cheek Blush & Live Head Basis Uniforms (96B)
// Bound via SceneRealtimeResourceParameters::characterWrinkles into OpenPBR / VisibilityBufferDeferred shading.
#ifdef __cplusplus
struct alignas(16) CharacterDynamicWrinkleParams
#else
struct CharacterDynamicWrinkleParams
#endif
{
    CharSkinUInt enabled;             // 1 when any dynamic wrinkle, periocular/eye/blush, or live head-basis feature is active
    CharSkinUInt targetMaterialIndex; // Exact scene sourceMaterialIndex for HeadSkin (0xffffffffu = none)
    CharSkinUInt flags;               // bit0..3 wrinkle/debug, bit4 eyeOptics, bit5 tearLine, bit6 cheekBlush, bit7 headBasis
    CharSkinUInt eyeMaterialIndex;    // Exact scene sourceMaterialIndex for Eyes (0xffffffffu = none)
    CHAR_SKIN_FLOAT4(weights0);       // x: forehead, y: glabella, z: crowsfeetL, w: crowsfeetR
    CHAR_SKIN_FLOAT4(weights1);       // x: nasolabialL, y: nasolabialR, z: normalStrength, w: cavityStrength
    CHAR_SKIN_FLOAT4(params2);        // x: roughnessStrength, y: uvCenterU, z: packed(eyeOpticsStr, eyeLidShadow), w: packed(tearLineStr, cheekBlush)
    CHAR_SKIN_FLOAT4(headForwardWS);  // xyz: live world-space head forward unit vector, w: 1.0 when valid
    CHAR_SKIN_FLOAT4(headRightWS);    // xyz: live world-space head right (+X / viewer-right) unit vector, w: 0.0
};

#ifdef __cplusplus
inline constexpr uint32_t kCharacterWrinkleFlagNormal    = 1u << 0u;
inline constexpr uint32_t kCharacterWrinkleFlagRoughness = 1u << 1u;
inline constexpr uint32_t kCharacterWrinkleFlagCavity    = 1u << 2u;
inline constexpr uint32_t kCharacterWrinkleFlagDebugMask = 1u << 3u;
inline constexpr uint32_t kCharacterWrinkleFlagEyeOptics = 1u << 4u;
inline constexpr uint32_t kCharacterWrinkleFlagTearLine  = 1u << 5u;
inline constexpr uint32_t kCharacterWrinkleFlagBlush     = 1u << 6u;
inline constexpr uint32_t kCharacterWrinkleFlagHeadBasis = 1u << 7u;
inline constexpr uint64_t kCharacterSkinStreamABI = 0x43484152534b4932ull;   // "CHARSKI2"
inline constexpr uint64_t kCharacterRefitClustersABI = 0x4348415252454654ull; // "CHARREFT"
inline constexpr uint64_t kCharacterPublishScalpABI = 0x4348415253434c32ull;  // "CHARSCL2"
static_assert(sizeof(CharacterBoneSkinData) == 80);
static_assert(sizeof(CharacterSkinnedStreamVertex) == 96);
static_assert(sizeof(CharacterMorphEntry) == 16);
static_assert(sizeof(CharacterSkinnedCluster) == 16);
static_assert(sizeof(CharacterSkinnedScalpVertex) == 64);
static_assert(sizeof(CharacterSkinStreamParams) == 128);
static_assert(sizeof(CharacterRefitClustersParams) == 64);
static_assert(sizeof(CharacterPublishScalpParams) == 144 && offsetof(CharacterPublishScalpParams, headWorldRow0) == 96);
static_assert(sizeof(CharacterDynamicWrinkleParams) == 96 &&
    offsetof(CharacterDynamicWrinkleParams, headForwardWS) == 64 &&
    offsetof(CharacterDynamicWrinkleParams, headRightWS) == 80);
#endif

#undef CHAR_SKIN_FLOAT4
#undef CHAR_SKIN_UINT4
}
