#include "RayMaterialQueue.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include <algorithm>
#include <cstddef>
#include <cstring>

namespace metallic::render {
RayMaterialProgramTable buildRayMaterialProgramTable(std::span<const MaterialProgramKey> keys)
{
    RayMaterialProgramTable result;
    for (const auto& key : keys) {
        const auto found = std::ranges::find(result.programs, key);
        const auto index = uint32_t(found - result.programs.begin());
        if (found == result.programs.end()) {
            result.programs.push_back(key);
        }
        result.materialPrograms.push_back(index);
    }
    return result;
}

Result<> validateRayMaterialQueueStatus(const RayMaterialQueueFrameStatus& status, uint64_t generation,
                                        std::string& diagnostic)
{
    if (status.overflow != 0) {
        diagnostic = "RayMaterialQueue frame overflow: dropped=" + std::to_string(status.overflow) +
                     " hits (capacity=" + std::to_string(status.capacity) +
                     ", maxAttempted=" + std::to_string(status.maxAttempted) +
                     ", accepted=" + std::to_string(status.totalAccepted) +
                     ", bounce=" + std::to_string(status.firstErrorBounce) +
                     ", generation=" + std::to_string(generation) + "); refusing partial frame";
        return makeError(Error::OutOfMemory);
    }
    if (status.stale != 0) {
        diagnostic = "RayMaterialQueue stale material generation: stale=" + std::to_string(status.stale) +
                     " hits (bounce=" + std::to_string(status.firstErrorBounce) +
                     ", generation=" + std::to_string(generation) + "); full-frame retry required";
        return makeError(Error::Failure);
    }
    if (status.invalid != 0) {
        diagnostic = "RayMaterialQueue invalid material/program mapping: invalid=" + std::to_string(status.invalid) +
                     " hits (bounce=" + std::to_string(status.firstErrorBounce) +
                     ", generation=" + std::to_string(generation) + "); refusing partial frame";
        return makeError(Error::InvalidArgument);
    }
    return {};
}

Result<> readAndValidateRayMaterialQueueStatus(Buffer& statusBuffer, RayMaterialQueueFrameStatus& outStatus,
                                               std::string& diagnostic, bool markValidated)
{
    outStatus = {};
    if (statusBuffer.desc().size < sizeof(RayMaterialQueueFrameStatus)) {
        diagnostic = "RayMaterialQueue status buffer too small";
        return makeError(Error::InvalidArgument);
    }
    statusBuffer.invalidate();
    void* mapped = statusBuffer.map();
    if (mapped == nullptr) {
        diagnostic = "RayMaterialQueue status buffer map failed";
        return makeError(Error::Failure);
    }
    std::memcpy(&outStatus, mapped, sizeof(outStatus));
    if (markValidated && outStatus.executed != 0u && outStatus.validatedByHost == 0u) {
        const uint32_t validated = 1u;
        std::memcpy(static_cast<std::byte*>(mapped) + offsetof(RayMaterialQueueFrameStatus, validatedByHost),
                    &validated, sizeof(validated));
        statusBuffer.flush();
    }
    statusBuffer.unmap();
    if (outStatus.executed == 0u) {
        return {};
    }
    const uint64_t generation = uint64_t(outStatus.generationLo) | (uint64_t(outStatus.generationHi) << 32u);
    return validateRayMaterialQueueStatus(outStatus, generation, diagnostic);
}

Result<> RayMaterialQueue::initialize(Device& device, std::string& log)
{
    const char* entries[]{"rayMaterialResetMain", "rayMaterialCountMain", "rayMaterialPrefixMain",
                          "rayMaterialScatterMain"};
    for (size_t i = 0; i < kernels_.size(); ++i) {
        auto result = ShaderRegistry::instance().getComputeKernel(
            device,
            {.moduleName = "Features/PathTracing/RayMaterialQueue",
             .entryPointName = entries[i],
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<RayMaterialQueueParameters>(kRayMaterialQueueABI), .debugName = entries[i]},
            kernels_[i], log);
        if (!result) {
            return result;
        }
    }
    return {};
}

bool RayMaterialQueue::valid() const
{
    return std::ranges::all_of(kernels_, [](const ComputeKernel& kernel) { return kernel.valid(); });
}

void RayMaterialQueue::clear()
{
    for (ComputeKernel& kernel : kernels_) {
        kernel.clear();
    }
}

Result<> RayMaterialQueue::classify(CommandBuffer& commands, ParameterWriter& writer, Buffer& hits,
                                    Buffer& materialPrograms, Buffer& bins, Buffer& indices, Buffer& cursors,
                                    Buffer& status, uint32_t hitCount, uint32_t materialCount, uint32_t programCount,
                                    uint32_t capacity, uint64_t generation)
{
    if (programCount == 0 || programCount > 4096 || hitCount > 65535u * 64 || capacity > 65535u * 64 ||
        hits.desc().size < uint64_t(hitCount) * 16 || materialPrograms.desc().size < uint64_t(materialCount) * 4 ||
        bins.desc().size < uint64_t(programCount) * 16 || cursors.desc().size < uint64_t(programCount) * 4 ||
        indices.desc().size < uint64_t(capacity) * 4 || status.desc().size < 16) {
        return makeError(Error::InvalidArgument);
    }
    RayMaterialQueueParameters params{writer.bufferSpan<RayMaterialHitKey>(&hits),
                                      writer.bufferSpan<uint32_t>(&materialPrograms),
                                      writer.bufferSpan<RayMaterialBin>(&bins),
                                      writer.bufferSpan<uint32_t>(&indices),
                                      writer.bufferSpan<uint32_t>(&cursors),
                                      writer.bufferSpan<uint32_t>(&status),
                                      hitCount,
                                      materialCount,
                                      programCount,
                                      capacity,
                                      uint32_t(generation),
                                      uint32_t(generation >> 32)};
    auto encoded = writer.encode(params, kRayMaterialQueueABI);
    if (!encoded) {
        return makeError(encoded.error());
    }
    const auto barrier = [&]() {
        std::array<BufferBarrierDesc, 4> barriers;
        std::array buffers{&bins, &indices, &cursors, &status};
        for (size_t i = 0; i < buffers.size(); ++i) {
            barriers[i] = {
                .buffer = buffers[i],
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
        }
        return commands.synchronize({.buffers = barriers});
    };
    const uint32_t groups[]{(std::max({programCount, capacity, 4u}) + 63) / 64, std::max(1u, (hitCount + 63) / 64), 1,
                            std::max(1u, (hitCount + 63) / 64)};
    for (size_t i = 0; i < kernels_.size(); ++i) {
        if (auto result = kernels_[i].dispatch(commands, *encoded, groups[i]); !result) {
            return result;
        }
        if (auto result = barrier(); !result) {
            return result;
        }
    }
    return {};
}
} // namespace metallic::render
