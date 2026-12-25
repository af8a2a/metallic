#language slang 2026
module StreamAssemblyRayShadow;

import ShaderCore;
import GPUDriven;
import Features.GPUDriven.GPUDrivenStreamAsset;
using Metallic;
using Metallic.GPUDriven;

[[vk::push_constant]] ConstantBuffer<StreamAssemblyRayShadowPush> gPush;

// ============================================================================
// Phase 0: Unified GPU StreamInstance Table for VSM Shadows & Ray Tracing
// Phase 1: Shared-Static BLAS -> TLAS Instance Emitter for Nanite Assemblies
// ============================================================================
// Evaluates exact UE6-style part transforms (Modified Gram-Schmidt orthogonalize,
// single/multi-bone rigid skinning, procedural wind sway) without camera frustum
// culling so offscreen Assemblies still cast VSM shadows & RT reflections/GI.
// All shared Parts reference ONE immutable static fallback BLAS per primitive.

[shader("compute")]
[numthreads(64, 1, 1)]
void streamAssemblyRayShadowMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint idx = dispatchThreadID.x;

    if (gPush.phase == 0u) {
        uint totalCount = gPush.staticInstanceCount + gPush.slotCount;
        if (idx >= totalCount) { return; }

        let staticInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(gPush.staticInstancesBuffer));
        let expandedInstances = resolveUniform(ResourceHandle<RWStructuredBuffer<StreamInstance>>(gPush.expandedInstancesBuffer));

        if (idx < gPush.staticInstanceCount) {
            StreamInstance srcInst = staticInstances[idx];
            expandedInstances[idx].primitiveIndex = srcInst.primitiveIndex;
            expandedInstances[idx].materialIndex = srcInst.materialIndex;
            expandedInstances[idx].visible = srcInst.visible;
            expandedInstances[idx].gpuSceneInstanceIndex = srcInst.gpuSceneInstanceIndex;
            expandedInstances[idx].world0 = srcInst.world0;
            expandedInstances[idx].world1 = srcInst.world1;
            expandedInstances[idx].world2 = srcInst.world2;
            expandedInstances[idx].world3 = srcInst.world3;
            expandedInstances[idx].boundsCenterRadius = srcInst.boundsCenterRadius;
            return;
        }

        uint slotIdx = idx - gPush.staticInstanceCount;
        let slots = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstanceSlot>>(gPush.slotsBuffer));
        let assemblies = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyDescriptor>>(gPush.assembliesBuffer));
        let parts = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyPartPlacement>>(gPush.partsBuffer));
        let assemblyInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamAssemblyInstance>>(gPush.assemblyInstancesBuffer));
        let primitives = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenStreamAssetPrimitive>>(gPush.primitivesBuffer));

        StreamAssemblyInstanceSlot slot = slots[slotIdx];
        StreamInstance outInst = {};
        if (slot.assemblyInstanceIndex >= gPush.assemblyInstanceCount) {
            expandedInstances[idx] = outInst;
            return;
        }
        StreamAssemblyInstance inst = assemblyInstances[slot.assemblyInstanceIndex];
        if (inst.assemblyIndex >= gPush.assemblyCount) {
            expandedInstances[idx] = outInst;
            return;
        }
        StreamAssemblyDescriptor desc = assemblies[inst.assemblyIndex];

        float4 cw0 = float4(inst.currWorld0[0], inst.currWorld0[1], inst.currWorld0[2], inst.currWorld0[3]);
        float4 cw1 = float4(inst.currWorld1[0], inst.currWorld1[1], inst.currWorld1[2], inst.currWorld1[3]);
        float4 cw2 = float4(inst.currWorld2[0], inst.currWorld2[1], inst.currWorld2[2], inst.currWorld2[3]);
        float4 cw3 = float4(inst.currWorld3[0], inst.currWorld3[1], inst.currWorld3[2], inst.currWorld3[3]);

        uint primIdx = slot.primitiveIndex;
        uint matIdx = slot.materialIndex;
        float3 localCenter = float3(0.0, 0.0, 0.0);
        float localRadius = 0.0;

        float4 partW0 = cw0;
        float4 partW1 = cw1;
        float4 partW2 = cw2;
        float4 partW3 = cw3;

        if (slot.partIndex == kStreamAssemblyInvalidIndex) {
            primIdx = desc.basePrimitiveIndex;
            matIdx = desc.baseMaterialIndex;
            localCenter = float3(desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ);
            localRadius = desc.boundsRadius;
        } else if (slot.partIndex < gPush.partCount) {
            StreamAssemblyPartPlacement part = parts[slot.partIndex];
            primIdx = part.partPrimitiveIndex;
            matIdx = part.materialOverrideIndex;
            localCenter = float3(part.boundsCenterX, part.boundsCenterY, part.boundsCenterZ);
            localRadius = part.boundsRadius;

            StreamAssemblyAffine3x4 localToAsm = evaluateStreamAssemblyPartTransform(
                part,
                inst,
                gPush.skinBonesBuffer,
                gPush.skinBoneCount,
                gPush.boneInfluencesBuffer,
                gPush.boneInfluenceCount,
                false);
            composeAssemblyWorldBasis(cw0, cw1, cw2, cw3, localToAsm, partW0, partW1, partW2, partW3);
        }

        if (primIdx < gPush.primitiveCount && matIdx == kStreamAssemblyInvalidIndex) {
            matIdx = primitives[primIdx].materialIndex;
        }
        if (matIdx == kStreamAssemblyInvalidIndex) {
            matIdx = 0u;
        }

        float3 worldCenter = partW0.xyz * localCenter.x + partW1.xyz * localCenter.y +
            partW2.xyz * localCenter.z + partW3.xyz;
        float s0 = length(partW0.xyz);
        float s1 = length(partW1.xyz);
        float s2 = length(partW2.xyz);
        float worldRadius = max(localRadius, 0.001) * max(s0, max(s1, s2));

        bool isVisible = (inst.flags & kStreamAssemblyInstFlagVisible) != 0u && primIdx < gPush.primitiveCount;
        outInst.primitiveIndex = primIdx;
        outInst.materialIndex = matIdx;
        outInst.visible = isVisible ? (1u | kStreamInstanceFlagAssemblyPart) : 0u;
        outInst.gpuSceneInstanceIndex = inst.templateGpuSceneInstanceIndex;
        outInst.world0 = partW0;
        outInst.world1 = partW1;
        outInst.world2 = partW2;
        outInst.world3 = partW3;
        outInst.boundsCenterRadius = float4(worldCenter, worldRadius);
        expandedInstances[idx] = outInst;
        return;
    }

    // Phase 1: Emit shared-static BLAS -> TLAS instances for all Assembly Part slots.
    if (gPush.phase == 1u) {
        if (idx >= gPush.slotCount) { return; }
        uint dstIndex = gPush.staticInstanceCount + idx;

        let expandedInstances = resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(gPush.expandedInstancesBuffer));
        let fallbackBlasAddresses = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(gPush.fallbackBlasAddressesBuffer));
        let tlasInstances = resolveUniform(ResourceHandle<RWStructuredBuffer<GPUDrivenStreamAssetTLASInstance>>(gPush.tlasInstancesBuffer));

        StreamInstance partInst = expandedInstances[dstIndex];
        uint2 blasAddress = partInst.primitiveIndex < gPush.primitiveCount
            ? fallbackBlasAddresses[partInst.primitiveIndex]
            : uint2(0u, 0u);
        bool addressValid = blasAddress.x != 0u || blasAddress.y != 0u;

        uint visibilityMask = 0u;
        uint opacityFlags = 8u; // VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR
        if (partInst.visible != 0u && addressValid) {
            if (gPush.gpuSceneInstancesBuffer != 0xffffffffu &&
                partInst.gpuSceneInstanceIndex != kInvalidClusterIndex) {
                let gpuInstances = resolveUniform(ResourceHandle<StructuredBuffer<GPUDrivenPreviewInstance>>(gPush.gpuSceneInstancesBuffer));
                uint gpuInstCount, gpuInstStride;
                gpuInstances.GetDimensions(gpuInstCount, gpuInstStride);
                uint tmplIdx = partInst.gpuSceneInstanceIndex;
                GPUDrivenPreviewInstance tmplInst = tmplIdx < gpuInstCount
                    ? gpuInstances[tmplIdx]
                    : (GPUDrivenPreviewInstance)0;
                uint coverageFlags = tmplInst.identity.w;
                if (partInst.materialIndex != tmplInst.identity.y) {
                    // Assembly foliage parts often differ in material from the trunk template
                    // (e.g. doubleSided / alphaMode=MASK). Probe the local subtree slice in
                    // GPUScene to fetch exact part flags; fall back conservatively if not adjacent.
                    bool matched = false;
                    [unroll]
                    for (uint probe = 1u; probe <= 4u; ++probe) {
                        uint candIdx = tmplIdx + probe;
                        if (candIdx >= gpuInstCount) { break; }
                        GPUDrivenPreviewInstance cand = gpuInstances[candIdx];
                        if (cand.identity.y == partInst.materialIndex) {
                            coverageFlags = cand.identity.w;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        coverageFlags = kInstanceAlphaMasked | kInstanceDoubleSided;
                    }
                }
                bool isBlend = (coverageFlags & kInstanceAlphaBlend) != 0u;
                bool isMasked = (coverageFlags & kInstanceAlphaMasked) != 0u;
                if (isBlend) {
                    visibilityMask = 0x04u;
                } else if (isMasked) {
                    visibilityMask = 0x02u | 0x08u;
                } else {
                    opacityFlags = 4u; // VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
                    visibilityMask = 0x01u | 0x08u;
                }
                if ((coverageFlags & kInstanceDoubleSided) != 0u) {
                    visibilityMask |= 0x20u;
                }
            } else {
                visibilityMask = 0xffu;
            }
        }

        GPUDrivenStreamAssetTLASInstance output;
        output.transform0 = float4(partInst.world0.x, partInst.world1.x, partInst.world2.x, partInst.world3.x);
        output.transform1 = float4(partInst.world0.y, partInst.world1.y, partInst.world2.y, partInst.world3.y);
        output.transform2 = float4(partInst.world0.z, partInst.world1.z, partInst.world2.z, partInst.world3.z);
        output.customIndexMask = (dstIndex & 0x00ffffffu) | (visibilityMask << 24u);
        output.shaderBindingTableFlags = opacityFlags << 24u;
        output.accelerationStructureReferenceLow = blasAddress.x;
        output.accelerationStructureReferenceHigh = blasAddress.y;
        tlasInstances[dstIndex] = output;
    }
}
