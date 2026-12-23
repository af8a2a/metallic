#pragma once

#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/StrandMeshRasterParameters.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Scene/GroomBuilder.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/USDGroomImporter.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string_view>


namespace metallic::tests::strand_rendering_detail {

using namespace render;

inline bool rhiBenchmarksEnabled()
{
    const char* enabled = std::getenv("METALLIC_RUN_BENCHMARKS");
    return enabled != nullptr && std::string_view(enabled) == "1";
}

class GroomCountersObserver final : public render::IRenderDebugObserver
{
public:
    explicit GroomCountersObserver(uint32_t width, uint32_t height)
        : tileTotal_(((width + kStrandTileSize - 1u) / kStrandTileSize) *
                     ((height + kStrandTileSize - 1u) / kStrandTileSize))
    {
    }
    bool requiresResourceReadback() const override { return true; }
    void compiled(debug::DebugValue) override {}
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override
    {
        device_ = &device;
        if (!readback_) {
            auto created = device.createBuffer(BufferDesc{
                .size = 96 + sizeof(StrandFrame),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            if (created && *created) {
                readback_ = std::move(*created);
            }
        }
        sawTileMeta_ = false;
        sawSortArgs_ = false;
        sawIndirectArgs_ = false;
        sawFrame_ = false;
        tileEntriesTotal = 0;
        activeSortTiles = 0;
        activeVisibilityTiles = 0;
        emptyVisibilityTiles = 0;
        activeLightingTiles = 0;
        shadowOnlyLightingTiles = 0;
        backgroundLightingTiles = 0;
        frame = {};
    }
    void boundary(render::CommandBuffer& cmd, std::string_view checkpoint, uint32_t, std::string_view,
                  std::span<const render::DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        if (!readback_ || checkpoint != "AfterPass") { return; }
        for (const auto& b : resources) {
            if (!sawTileMeta_ && b.buffer && b.id == "Strands.tileMeta") {
                const uint64_t off = uint64_t(tileTotal_) * 3ull * sizeof(uint32_t);
                if (b.buffer->desc().size >= off + sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({off, sizeof(uint32_t)});
                    auto dst = readback_->slice({0, sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawTileMeta_ = true;
                    }
                    const MemoryBarrierDesc post{
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                    (void)cmd.synchronize({.memory = {&post, 1}});
                }
            }
            if (!sawSortArgs_ && b.buffer && b.id == "Strands.sortIndirectArgs") {
                if (b.buffer->desc().size >= 9ull * sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({0, 9ull * sizeof(uint32_t)});
                    auto dst = readback_->slice({4, 9ull * sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawSortArgs_ = true;
                    }
                }
            }
            if (!sawFrame_ && b.buffer && b.id == "Strands.frame") {
                if (b.buffer->desc().size >= sizeof(StrandFrame)) {
                    auto src = b.buffer->slice({0, sizeof(StrandFrame)});
                    auto dst = readback_->slice({96, sizeof(StrandFrame)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawFrame_ = true;
                    }
                }
            }
            if (!sawIndirectArgs_ && b.buffer && b.id == "Fiber.lightingIndirectArgs") {
                if (b.buffer->desc().size >= 12ull * sizeof(uint32_t)) {
                    const MemoryBarrierDesc pre{
                        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    (void)cmd.synchronize({.memory = {&pre, 1}});
                    auto src = b.buffer->slice({0, 12ull * sizeof(uint32_t)});
                    auto dst = readback_->slice({40, 12ull * sizeof(uint32_t)});
                    if (src && dst && cmd.copyBuffer(*src, *dst)) {
                        sawIndirectArgs_ = true;
                    }
                }
            }
        }
    }
    void endExecution(bool) override {}
    void readCompletedCounters()
    {
        if (!readback_) { return; }
        void* mapped = readback_->map();
        if (!mapped) { return; }
        readback_->invalidate({0, 96 + sizeof(StrandFrame)});
        if (sawTileMeta_) {
            std::memcpy(&tileEntriesTotal, mapped, sizeof(uint32_t));
        }
        if (sawSortArgs_) {
            uint32_t visArgs[9]{};
            std::memcpy(visArgs, static_cast<const uint8_t*>(mapped) + 4, sizeof(visArgs));
            activeSortTiles = visArgs[0];
            activeVisibilityTiles = visArgs[3];
            emptyVisibilityTiles = visArgs[6];
        }
        if (sawIndirectArgs_) {
            uint32_t args[12]{};
            std::memcpy(args, static_cast<const uint8_t*>(mapped) + 40, sizeof(args));
            activeLightingTiles = args[0] + args[9];
            shadowOnlyLightingTiles = args[3];
            backgroundLightingTiles = args[6];
        }
        if (sawFrame_) {
            std::memcpy(&frame, static_cast<const uint8_t*>(mapped) + 96, sizeof(StrandFrame));
        }
        readback_->unmap();
    }

    uint32_t tileEntriesTotal = 0;
    uint32_t activeSortTiles = 0;
    uint32_t activeVisibilityTiles = 0;
    uint32_t emptyVisibilityTiles = 0;
    uint32_t activeLightingTiles = 0;
    uint32_t shadowOnlyLightingTiles = 0;
    uint32_t backgroundLightingTiles = 0;
    StrandFrame frame{};

private:
    uint32_t tileTotal_ = 0;
    render::Device* device_ = nullptr;
    std::unique_ptr<render::Buffer> readback_;
    bool sawTileMeta_ = false;
    bool sawSortArgs_ = false;
    bool sawIndirectArgs_ = false;
    bool sawFrame_ = false;
};

} // namespace metallic::tests::strand_rendering_detail
