#pragma once

#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace metallic::tests {

// Keep the graph and its streaming state alive. Start history at a fixed
// execution ID after the initial cut, independent of asynchronous page I/O.
inline nlohmann::json primeMaterialStreaming(render::RenderGraphPreviewRenderer& preview,
    render::RenderGraph& graph, const render::RenderGraphNode& node,
    uint32_t width, uint32_t height, uint32_t frames)
{
    const auto saved = node.runtimeProperties;
    if (!graph.setNodeRuntimeProperty(node.id, "accumulate", false)) {
        throw std::runtime_error("Cannot disable accumulation for streaming priming");
    }
    auto priming = nlohmann::json::array();
    for (uint32_t i = 0; i < frames; ++i) {
        if (auto rendered = preview.render(graph, width, height, node.name + ".color", false); !rendered) {
            throw std::runtime_error("Streaming prime failed at execution " + std::to_string(i) + " (" +
                render::resultToString(rendered) + "), last graph log: " + preview.lastLog());
        }
        auto completed = preview.collectCompletedGpuExecutionStats();
        if (!completed) { throw std::runtime_error(render::resultToString(completed)); }
        if (completed->size() != 1 || completed->front().executionId != i) {
            throw std::runtime_error("Missing streaming prime execution " + std::to_string(i));
        }
        const auto& streams = completed->front().streaming;
        const auto stream = std::ranges::find_if(streams, [&](const auto& s) { return s.passName == node.name; });
        if (stream == streams.end()) { throw std::runtime_error("No PT streaming statistics during priming"); }
        const auto& environment = preview.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
        if (environment.status != render::EnvironmentLightingStatus::Ready || !environment.mapAvailable) {
            throw std::runtime_error("Environment not ready during streaming prime execution " + std::to_string(i));
        }
        priming.push_back({{"executionId", i}, {"residentPages", stream->residentPages},
            {"totalPages", stream->totalPages}, {"geometryRevision", stream->geometryPublicationRevision},
            {"environmentRevision", environment.resourceRevision}, {"mapAvailable", environment.mapAvailable}});
    }
    if (!graph.setNodeRuntimeProperties(node.id, saved)) { throw std::runtime_error("Cannot restore accumulation"); }
    return priming;
}

// The stream cut can reset accumulation on the GPU after the CPU selected
// sampleFrame. accumulateStreamPathTrace writes the same frame count to every
// history texel, including misses. Read one counter on the final frame only.
class AccumulationCountReceipt final : public render::IRenderDebugObserver
{
public:
    explicit AccumulationCountReceipt(std::string pass) : history_(std::move(pass) + ".historyCurrent") {}
    // Temporal textures already have TransferSource usage. A debug recompile
    // here would discard the history that we need to inspect.
    bool requiresResourceReadback() const override { return false; }
    bool detailedSnapshots() const override { return false; }
    void compiled(debug::DebugValue) override {}
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override
    {
        using namespace render;
        auto buffer = device.createBuffer({.size = 16, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
        if (!buffer) { error_ = "History counter allocation failed: " + std::string(resultToString(buffer)); }
        else { buffer_ = std::move(*buffer); }
    }
    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t, std::string_view,
        std::span<const render::DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        using namespace render;
        if (checkpoint != "AfterPass" || !error_.empty()) { return; }
        for (const auto& binding : resources) {
            if (binding.id != history_) { continue; }
            if (copied_ || !binding.texture || binding.texture->desc().format != Format::RGBA32Sfloat ||
                binding.state != ResourceState::General) {
                error_ = "Invalid accumulation binding " + history_;
                return;
            }
            TextureBarrierDesc barrier{.texture = binding.texture,
                .oldLayout = textureLayoutForResourceState(binding.state), .newLayout = TextureLayout::TransferSource,
                .before = resourceSyncScope(binding.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
            auto result = commands.synchronize({.textures = {&barrier, 1}});
            if (result) {
                result = buffer_->slice().and_then([&](const auto& slice) {
                    return commands.copyTextureToBuffer({.texture = binding.texture, .buffer = slice,
                        .width = 1, .height = 1, .depth = 1});
                });
                std::swap(barrier.oldLayout, barrier.newLayout);
                std::swap(barrier.before, barrier.after);
                auto restored = commands.synchronize({.textures = {&barrier, 1}});
                if (result) { result = restored; }
            }
            if (!result) { error_ = "History counter readback failed: " + std::string(resultToString(result)); }
            copied_ = result.has_value();
        }
    }
    void endExecution(bool success) override { copied_ &= success; }
    float read() const
    {
        if (!error_.empty()) { throw std::runtime_error(error_); }
        if (!copied_) { throw std::runtime_error("Missing accumulation counter " + history_); }
        buffer_->invalidate();
        const auto* data = static_cast<const std::byte*>(buffer_->map());
        if (!data) { throw std::runtime_error("Cannot map history counter"); }
        float count;
        std::memcpy(&count, data + 12, sizeof(count));
        buffer_->unmap();
        return count;
    }
private:
    std::string history_;
    std::string error_;
    std::unique_ptr<render::Buffer> buffer_;
    bool copied_ = false;
};

} // namespace metallic::tests
