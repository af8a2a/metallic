#language slang 2026
implementing GPUDriven;

#include "../../Interop/StreamAssembly.h"

namespace Metallic.GPUDriven
{
public static const uint kStreamAssemblyGroupFlagPart            = METALLIC_STREAM_ASSEMBLY_GROUP_FLAG_PART;
public static const uint kStreamAssemblyFlagKeepBaseWhenExpanded = METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED;
public static const uint kStreamAssemblyFlagVoxelCoarseProxy     = METALLIC_STREAM_ASSEMBLY_FLAG_VOXEL_COARSE_PROXY;
public static const uint kStreamAssemblyFlagVoxelUltraFarProxy   = METALLIC_STREAM_ASSEMBLY_FLAG_VOXEL_ULTRA_FAR_PROXY;
public static const uint kStreamAssemblyPartFlagOrthogonalize    = METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE;
public static const uint kStreamAssemblyPartFlagWind             = METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND;
public static const uint kStreamAssemblyPartFlagVoxelProxy       = METALLIC_STREAM_ASSEMBLY_PART_FLAG_VOXEL_PROXY;
public static const uint kStreamAssemblyInstFlagVisible          = METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE;
public static const uint kStreamAssemblyInstFlagSkinned          = METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED;
public static const uint kStreamAssemblyInstFlagWind             = METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND;
public static const uint kStreamAssemblyInvalidIndex             = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
public static const uint kStreamInstanceFlagAssemblyPart         = METALLIC_STREAM_INSTANCE_FLAG_ASSEMBLY_PART;

// ============================================================================
// Nanite Assembly Part Transform & Rigid-Bone Skinning (UE6 NaniteAssemblyTransform.ush)
// ============================================================================
// Evaluates part-to-assembly transforms with optional single-bone fast path,
// multi-bone linear blend + Modified Gram-Schmidt orthogonalization to remove
// shear, and procedural branch wind sway, then composes with instance world.

public struct StreamAssemblyAffine3x4
{
    public float4 row0;
    public float4 row1;
    public float4 row2;
};

public StreamAssemblyAffine3x4 makeIdentityAssemblyAffine()
{
    StreamAssemblyAffine3x4 m;
    m.row0 = float4(1.0, 0.0, 0.0, 0.0);
    m.row1 = float4(0.0, 1.0, 0.0, 0.0);
    m.row2 = float4(0.0, 0.0, 1.0, 0.0);
    return m;
}

// Column-vector affine multiplication: (A * B) * p = A * (B * p).
public StreamAssemblyAffine3x4 mulAssemblyAffine(StreamAssemblyAffine3x4 a, StreamAssemblyAffine3x4 b)
{
    StreamAssemblyAffine3x4 outM;
    float4 bCol0 = float4(b.row0.x, b.row1.x, b.row2.x, 0.0);
    float4 bCol1 = float4(b.row0.y, b.row1.y, b.row2.y, 0.0);
    float4 bCol2 = float4(b.row0.z, b.row1.z, b.row2.z, 0.0);
    float4 bCol3 = float4(b.row0.w, b.row1.w, b.row2.w, 1.0);

    outM.row0 = float4(dot(a.row0, bCol0), dot(a.row0, bCol1), dot(a.row0, bCol2), dot(a.row0, bCol3));
    outM.row1 = float4(dot(a.row1, bCol0), dot(a.row1, bCol1), dot(a.row1, bCol2), dot(a.row1, bCol3));
    outM.row2 = float4(dot(a.row2, bCol0), dot(a.row2, bCol1), dot(a.row2, bCol2), dot(a.row2, bCol3));
    return outM;
}

// Modified Gram-Schmidt orthogonalization matching UE6 NaniteAssemblyTransform.ush::Orthogonalize.
// Removes shear introduced by multi-bone linear matrix blending while preserving per-axis scale
// and translation.
public StreamAssemblyAffine3x4 orthogonalizeAssemblyAffine(StreamAssemblyAffine3x4 input)
{
    float3 x = float3(input.row0.x, input.row1.x, input.row2.x);
    float3 y = float3(input.row0.y, input.row1.y, input.row2.y);
    float3 z = float3(input.row0.z, input.row1.z, input.row2.z);

    float xx = dot(x, x);
    if (xx > 1e-12) {
        y -= (dot(y, x) / xx) * x;
        z -= (dot(z, x) / xx) * x;
    }
    float yy = dot(y, y);
    if (yy > 1e-12) {
        z -= (dot(z, y) / yy) * y;
    }

    StreamAssemblyAffine3x4 outM;
    outM.row0 = float4(x.x, y.x, z.x, input.row0.w);
    outM.row1 = float4(x.y, y.y, z.y, input.row1.w);
    outM.row2 = float4(x.z, y.z, z.z, input.row2.w);
    return outM;
}

// Procedural branch/leaf sway around the part's attachment pivot (assembly local space).
StreamAssemblyAffine3x4 evaluateAssemblyWindSway(
    float windPhase,
    float windStrength,
    float amplitudeScale,
    float phaseOffset,
    StreamAssemblyAffine3x4 partToAssembly)
{
    float amp = windStrength * amplitudeScale;
    if (abs(amp) <= 1e-6) { return partToAssembly; }

    float3 pivot = float3(partToAssembly.row0.w, partToAssembly.row1.w, partToAssembly.row2.w);
    float angleZ = sin(windPhase + phaseOffset + pivot.x * 0.6 + pivot.z * 0.4) * amp;
    float angleX = cos(windPhase * 0.79 + phaseOffset * 1.3 + pivot.y * 0.5) * (amp * 0.65);

    float cz = cos(angleZ);
    float sz = sin(angleZ);
    float cx = cos(angleX);
    float sx = sin(angleX);

    // R = Rz(angleZ) * Rx(angleX) applied about the part's local origin before placement.
    StreamAssemblyAffine3x4 sway;
    sway.row0 = float4(cz, -sz * cx, sz * sx, 0.0);
    sway.row1 = float4(sz,  cz * cx, -cz * sx, 0.0);
    sway.row2 = float4(0.0, sx, cx, 0.0);
    return mulAssemblyAffine(partToAssembly, sway);
}

// Evaluates part-to-assembly transform including rigid skeletal skinning (single-bone fast path
// or multi-bone blend + Modified Gram-Schmidt orthogonalization) and optional wind sway.
public StreamAssemblyAffine3x4 evaluateStreamAssemblyPartTransform(
    StreamAssemblyPartPlacement part,
    StreamAssemblyInstance inst,
    uint skinBonesBufferHandle,
    uint skinBoneCount,
    uint boneInfluencesBufferHandle,
    uint boneInfluenceCount,
    bool usePrevious)
{
    StreamAssemblyAffine3x4 partToAssembly;
    partToAssembly.row0 = float4(part.localToAssemblyRow0[0], part.localToAssemblyRow0[1], part.localToAssemblyRow0[2], part.localToAssemblyRow0[3]);
    partToAssembly.row1 = float4(part.localToAssemblyRow1[0], part.localToAssemblyRow1[1], part.localToAssemblyRow1[2], part.localToAssemblyRow1[3]);
    partToAssembly.row2 = float4(part.localToAssemblyRow2[0], part.localToAssemblyRow2[1], part.localToAssemblyRow2[2], part.localToAssemblyRow2[3]);

    if ((inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND) != 0u &&
        (part.flags & METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND) != 0u) {
        float phase = usePrevious ? inst.prevWindPhase : inst.windPhase;
        partToAssembly = evaluateAssemblyWindSway(
            phase, inst.windStrength, part.windAmplitudeScale, part.windPhaseOffset, partToAssembly);
    }

    if ((inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED) != 0u &&
        part.boneInfluenceCount > 0u &&
        inst.boneCount > 0u &&
        skinBonesBufferHandle != 0xffffffffu &&
        skinBoneCount > 0u) {
        StructuredBuffer<StreamSkinningBone> bones =
            resolveUniform(ResourceHandle<StructuredBuffer<StreamSkinningBone>>(skinBonesBufferHandle));
        uint boneBase = usePrevious ? inst.prevBoneOffset : inst.currBoneOffset;
        uint maxLocalBone = inst.boneCount - 1u;

        StreamAssemblyAffine3x4 skinM;
        if (part.boneInfluenceCount == 1u) {
            // UE6 fast path: single bone influence stored inline in boneInfluenceOffset.
            uint bi = min(boneBase + min(part.boneInfluenceOffset, maxLocalBone), skinBoneCount - 1u);
            StreamSkinningBone b = bones[bi];
            skinM.row0 = b.row0;
            skinM.row1 = b.row1;
            skinM.row2 = b.row2;
        } else if (boneInfluencesBufferHandle != 0xffffffffu && boneInfluenceCount > 0u) {
            StructuredBuffer<StreamAssemblyBoneInfluence> influences =
                resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyBoneInfluence>>(boneInfluencesBufferHandle));
            skinM.row0 = float4(0.0);
            skinM.row1 = float4(0.0);
            skinM.row2 = float4(0.0);
            float wSum = 0.0;
            uint count = min(part.boneInfluenceCount, 4u);
            for (uint i = 0u; i < count; ++i) {
                uint infIdx = part.boneInfluenceOffset + i;
                if (infIdx >= boneInfluenceCount) { break; }
                StreamAssemblyBoneInfluence inf = influences[infIdx];
                if (inf.weight <= 0.0) { continue; }
                uint bi = min(boneBase + min(inf.boneIndex, maxLocalBone), skinBoneCount - 1u);
                StreamSkinningBone b = bones[bi];
                skinM.row0 += b.row0 * inf.weight;
                skinM.row1 += b.row1 * inf.weight;
                skinM.row2 += b.row2 * inf.weight;
                wSum += inf.weight;
            }
            if (wSum > 1e-6) {
                float invW = 1.0 / wSum;
                skinM.row0 *= invW;
                skinM.row1 *= invW;
                skinM.row2 *= invW;
            } else {
                skinM = makeIdentityAssemblyAffine();
            }
        } else {
            skinM = makeIdentityAssemblyAffine();
        }

        // Apply bone skinning in assembly space: world = instanceWorld * (skinM * partToAssembly).
        partToAssembly = mulAssemblyAffine(skinM, partToAssembly);
        if ((part.flags & METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE) != 0u) {
            partToAssembly = orthogonalizeAssemblyAffine(partToAssembly);
        }
    }

    return partToAssembly;
}

// Composes column-basis instance world matrix (world0..3) with row-major 3x4 partToAssembly
// into column-basis world0..3 ready for StreamActiveGroup / StreamAssemblyRuntimeTransform.
public void composeAssemblyWorldBasis(
    float4 instWorld0,
    float4 instWorld1,
    float4 instWorld2,
    float4 instWorld3,
    StreamAssemblyAffine3x4 partToAssembly,
    out float4 outWorld0,
    out float4 outWorld1,
    out float4 outWorld2,
    out float4 outWorld3)
{
    float3 c0 = float3(partToAssembly.row0.x, partToAssembly.row1.x, partToAssembly.row2.x);
    float3 c1 = float3(partToAssembly.row0.y, partToAssembly.row1.y, partToAssembly.row2.y);
    float3 c2 = float3(partToAssembly.row0.z, partToAssembly.row1.z, partToAssembly.row2.z);
    float3 t  = float3(partToAssembly.row0.w, partToAssembly.row1.w, partToAssembly.row2.w);

    outWorld0 = float4(instWorld0.xyz * c0.x + instWorld1.xyz * c0.y + instWorld2.xyz * c0.z, 0.0);
    outWorld1 = float4(instWorld0.xyz * c1.x + instWorld1.xyz * c1.y + instWorld2.xyz * c1.z, 0.0);
    outWorld2 = float4(instWorld0.xyz * c2.x + instWorld1.xyz * c2.y + instWorld2.xyz * c2.z, 0.0);
    outWorld3 = float4(instWorld0.xyz * t.x  + instWorld1.xyz * t.y  + instWorld2.xyz * t.z + instWorld3.xyz, 1.0);
}

} // namespace Metallic.GPUDriven
