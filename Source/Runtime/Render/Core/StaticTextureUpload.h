#pragma once

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/GAPI/TextureFormat.h"

#include <algorithm>

namespace metallic::render {

// Publish an immutable upload to both queues before discarding its staging resources.
inline Result<> submitStaticComputeUpload(Device& device, Queue& queue, CommandBuffer& commands,
    Queue* computeConsumer = nullptr)
{
    auto fence = device.createFence(false);
    if (!fence) { return makeError(fence.error()); }
    CommandBuffer* command = &commands;
    if (!computeConsumer || computeConsumer->sameQueue(queue)) {
        auto result = queue.submit({.commandBuffers = {&command, 1}, .signalFence = fence->get()});
        return result ? (*fence)->wait() : result;
    }

    auto ready = device.createSemaphore();
    if (!ready) { return makeError(ready.error()); }
    auto consumerFence = device.createFence(false);
    if (!consumerFence) { return makeError(consumerFence.error()); }
    const SemaphoreSubmitDesc publication{.semaphore = ready->get(), .value = 1};
    auto result = queue.submit({.commandBuffers = {&command, 1}, .signalSemaphores = {&publication, 1},
        .signalFence = fence->get()});
    if (!result) { return result; }
    auto visibility = computeConsumer->submit({.waitSemaphores = {&publication, 1}, .signalFence = consumerFence->get()});
    auto uploaded = (*fence)->wait();
    if (!visibility) { return visibility; }
    auto published = (*consumerFence)->wait();
    return uploaded ? published : uploaded;
}

// Initialize a single-layer lookup texture from tightly packed mips, largest first.
inline Result<> uploadStaticComputeTexture(Device& device, Queue& queue, Texture& texture, Buffer& staging,
    Queue* computeConsumer = nullptr, PipelineStageBits shaderStages = PipelineStageBits::ComputeShader)
{
    auto pool = device.createCommandPool(queue);
    if (!pool) { return makeError(pool.error()); }
    auto commands = (*pool)->createCommandBuffer();
    if (!commands) { return makeError(commands.error()); }
    auto result = (*commands)->begin();
    if (!result) { return result; }

    const auto& desc = texture.desc();
    TextureBarrierDesc barrier{.texture = &texture, .oldLayout = TextureLayout::Undefined,
        .newLayout = TextureLayout::TransferDestination,
        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}, .range = {.mipCount = desc.mipCount}};
    result = (*commands)->synchronize({.textures = {&barrier, 1}});
    if (!result) { return result; }
    uint64_t offset = 0;
    for (uint32_t mip = 0; mip < desc.mipCount; ++mip) {
        const uint32_t width = std::max(1u, desc.width >> mip);
        const uint32_t height = std::max(1u, desc.height >> mip);
        const uint32_t depth = std::max(1u, desc.depth >> mip);
        const auto footprint = textureCopyFootprint(desc.format, width, height, depth);
        if (!footprint) { return makeError(footprint.error()); }
        auto source = staging.slice({offset, footprint->requiredBytes});
        if (!source) { return makeError(source.error()); }
        result = (*commands)->copyBufferToTexture({.texture = &texture, .buffer = *source,
            .width = width, .height = height, .depth = depth, .mipLevel = mip});
        if (!result) { return result; }
        offset += footprint->requiredBytes;
    }
    barrier.oldLayout = TextureLayout::TransferDestination;
    barrier.newLayout = TextureLayout::ShaderRead;
    barrier.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite};
    barrier.after = {shaderStages, AccessBits::ShaderRead};
    result = (*commands)->synchronize({.textures = {&barrier, 1}});
    if (!result) { return result; }
    result = (*commands)->end();
    if (!result) { return result; }
    return submitStaticComputeUpload(device, queue, **commands, computeConsumer);
}

} // namespace metallic::render
