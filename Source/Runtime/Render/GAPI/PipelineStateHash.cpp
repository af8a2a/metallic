#include "Runtime/Render/GAPI/PipelineStateHash.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/GAPI/Hash.h"

#include <cstring>

namespace metallic::render::detail {
namespace {

// Increment when an implicit RHI pipeline state changes without a desc change.
constexpr uint32_t kPipelineStateHashVersion = 6;
constexpr uint32_t kGraphicsPipelineTag = 0x4750534fu;
constexpr uint32_t kComputePipelineTag = 0x4350534fu;

uint64_t hashString(uint64_t hash, const char* value)
{
    const char* text = value != nullptr ? value : "main";
    const uint64_t length = std::strlen(text);
    hash = hashValue(hash, length);
    return hashBytes(hash, text, static_cast<size_t>(length));
}

uint8_t hashBool(bool value)
{
    return value ? 1u : 0u;
}

} // namespace

uint64_t shaderContentHash(const ShaderModuleDesc& desc)
{
    uint64_t hash = kFnvOffset;
    hash = hashValue(hash, desc.spirv.size_bytes());
    return desc.spirv.data() != nullptr && desc.spirv.size_bytes() > 0
        ? hashBytes(hash, desc.spirv.data(), static_cast<size_t>(desc.spirv.size_bytes()))
        : hash;
}

uint64_t graphicsPipelineStateHash(const GraphicsPipelineDesc& desc)
{
    uint64_t hash = kFnvOffset;
    hash = hashValue(hash, kPipelineStateHashVersion);
    hash = hashValue(hash, kGraphicsPipelineTag);
    const bool usesTaskShader = desc.taskShader.module != nullptr;
    const bool usesMeshShader = desc.meshShader.module != nullptr;
    hash = hashValue(hash, hashBool(usesTaskShader));
    hash = hashValue(hash, hashBool(usesMeshShader));
    if (usesTaskShader) {
        hash = hashValue(hash, desc.taskShader.module->contentHash());
        hash = hashString(hash, desc.taskShader.entryPoint);
        hash = hashValue(hash, desc.taskRequiredSubgroupSize);
        hash = hashValue(hash, hashBool(desc.taskRequireFullSubgroups));
    }
    if (usesMeshShader) {
        hash = hashValue(hash, desc.meshShader.module->contentHash());
        hash = hashString(hash, desc.meshShader.entryPoint);
    } else {
        hash = hashValue(hash, desc.vertexShader.module != nullptr ? desc.vertexShader.module->contentHash() : 0ull);
        hash = hashString(hash, desc.vertexShader.entryPoint);
    }
    hash = hashValue(hash, desc.fragmentShader.module != nullptr ? desc.fragmentShader.module->contentHash() : 0ull);
    hash = hashString(hash, desc.fragmentShader.entryPoint);
    hash = hashValue(hash, desc.colorAttachmentCount);
    for (uint32_t index = 0; index < desc.colorAttachmentCount && index < desc.colorFormats.size(); ++index) {
        hash = hashValue(hash, static_cast<uint32_t>(desc.colorFormats[index]));
    }
    hash = hashValue(hash, static_cast<uint32_t>(desc.depthStencilFormat));
    hash = hashValue(hash, static_cast<uint32_t>(desc.topology));
    hash = hashValue(hash, static_cast<uint32_t>(desc.rasterization.cullMode));
    hash = hashValue(hash, static_cast<uint32_t>(desc.rasterization.frontFace));
    hash = hashValue(hash, hashBool(desc.depthStencil.depthTestEnable));
    hash = hashValue(hash, hashBool(desc.depthStencil.depthWriteEnable));
    hash = hashValue(hash, static_cast<uint32_t>(desc.depthStencil.depthCompareOp));
    hash = hashValue(hash, hashBool(desc.usesBindlessHeap));
    hash = hashValue(hash, hashBool(desc.indirectBindable));
    // Preserve all existing default (non-blended RGBA) PSO identities while distinguishing blend state.
    bool hasCustomBlend = false;
    bool usesBlendConstants = false;
    const uint32_t blendCount = desc.colorAttachmentCount < desc.colorBlend.attachments.size()
        ? desc.colorAttachmentCount
        : static_cast<uint32_t>(desc.colorBlend.attachments.size());
    for (uint32_t index = 0; index < blendCount; ++index) {
        const auto& att = desc.colorBlend.attachments[index];
        if (att.blendEnable || att.colorWriteMask != ColorWriteMaskBits::All) {
            hasCustomBlend = true;
        }
        if (att.blendEnable) {
            const auto usesConst = [](BlendFactor f) {
                return f == BlendFactor::ConstantColor || f == BlendFactor::OneMinusConstantColor ||
                    f == BlendFactor::ConstantAlpha || f == BlendFactor::OneMinusConstantAlpha;
            };
            if (usesConst(att.srcColorBlendFactor) || usesConst(att.dstColorBlendFactor) ||
                usesConst(att.srcAlphaBlendFactor) || usesConst(att.dstAlphaBlendFactor)) {
                usesBlendConstants = true;
            }
        }
    }
    if (hasCustomBlend) {
        hash = hashValue(hash, uint32_t{0x424c4e44u});
        for (uint32_t index = 0; index < blendCount; ++index) {
            const auto& att = desc.colorBlend.attachments[index];
            hash = hashValue(hash, hashBool(att.blendEnable));
            hash = hashValue(hash, static_cast<uint8_t>(att.colorWriteMask));
            if (att.blendEnable) {
                hash = hashValue(hash, static_cast<uint8_t>(att.srcColorBlendFactor));
                hash = hashValue(hash, static_cast<uint8_t>(att.dstColorBlendFactor));
                hash = hashValue(hash, static_cast<uint8_t>(att.colorBlendOp));
                hash = hashValue(hash, static_cast<uint8_t>(att.srcAlphaBlendFactor));
                hash = hashValue(hash, static_cast<uint8_t>(att.dstAlphaBlendFactor));
                hash = hashValue(hash, static_cast<uint8_t>(att.alphaBlendOp));
            }
        }
        if (usesBlendConstants) {
            for (const float c : desc.colorBlend.blendConstants) {
                uint32_t bits = 0;
                std::memcpy(&bits, &c, sizeof(bits));
                hash = hashValue(hash, bits);
            }
        }
    }
    // Preserve all existing default PSO identities while distinguishing experiments.
    if (desc.disableOptimization) { hash = hashValue(hash, uint32_t{0x444f5054u}); }
    return hash;
}

uint64_t computePipelineStateHash(const ComputePipelineDesc& desc)
{
    uint64_t hash = kFnvOffset;
    hash = hashValue(hash, kPipelineStateHashVersion);
    hash = hashValue(hash, kComputePipelineTag);
    hash = hashValue(hash, desc.computeShader.module != nullptr ? desc.computeShader.module->contentHash() : 0ull);
    hash = hashString(hash, desc.computeShader.entryPoint);
    hash = hashValue(hash, hashBool(desc.usesBindlessHeap));
    hash = hashValue(hash, hashBool(desc.indirectBindable));
    hash = hashValue(hash, desc.bindlessUserPushDataSize);
    if (!desc.computeShader.specializationConstants.empty()) {
        const auto bytes = shaderSpecializationBytes(desc.computeShader.specializationConstants);
        hash = hashValue(hash, uint32_t{0x53504331u});
        hash = hashBytes(hash, bytes.data(), bytes.size());
    }
    // Preserve the existing default-pipeline cache identity (zero custom mappings).
    hash = hashValue(hash, uint32_t{0});
    if (desc.disableOptimization || desc.backend != ComputePipelineBackend::Pipeline) {
        hash = hashValue(hash, uint32_t{0x45585031u});
        hash = hashValue(hash, hashBool(desc.disableOptimization));
        hash = hashValue(hash, static_cast<uint8_t>(desc.backend));
    }
    return hash;
}

uint64_t rayTracingPipelineStateHash(const RayTracingPipelineDesc& desc)
{
    uint64_t hash = hashValue(kFnvOffset, uint32_t{1}); // Fixed three-group RT ABI.
    hash = hashValue(hash, uint32_t{0x5250534fu});
    for (const auto* stage : {&desc.rayGenerationShader, &desc.missShader, &desc.closestHitShader, &desc.anyHitShader}) {
        hash = hashValue(hash, stage->module ? stage->module->contentHash() : 0ull);
        hash = hashString(hash, stage->entryPoint);
        const auto bytes = shaderSpecializationBytes(stage->specializationConstants);
        hash = hashValue(hash, bytes.size());
        hash = hashBytes(hash, bytes.data(), bytes.size());
    }
    hash = hashValue(hash, hashBool(desc.usesBindlessHeap));
    hash = hashValue(hash, desc.bindlessUserPushDataSize);
    hash = hashValue(hash, desc.maxRecursionDepth);
    hash = hashValue(hash, hashBool(desc.clusterAccelerationStructure));
    hash = hashValue(hash, hashBool(desc.disableOptimization));
    // Keep existing non-SER recipe/cache identities stable.
    if (desc.enableInvocationReorder) { hash = hashValue(hash, uint32_t{0x53455231u}); }
    return hash;
}

} // namespace metallic::render::detail
