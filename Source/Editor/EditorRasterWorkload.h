#pragma once

#include "Runtime/Render/Core/ResourceSynchronization.h"

#include "Runtime/Render/Debug/RenderDebug.h"
#include <array>
#include <cstring>
#include <stdexcept>

namespace metallic {

// Readbacks are retained until an explicit graph drain by the benchmark owner.
// A diagnostic execution is never included in the uninstrumented timing sample.
class RasterWorkloadObserver : public render::IRenderDebugObserver {
public:
    using Json = nlohmann::json;
    bool capture = false;
    bool captureCull = false;
    uint64_t editorFrame = 0;
    Json camera;
    void compiled(Json) override {}
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp, render::RenderSubsystemHost*) override { device_ = &device; }
    void endExecution(bool) override {}
    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t,
        std::string_view pass, std::span<const render::DebugResourceBinding> resources, const Json& values) override
    {
        const bool binHeader = checkpoint == "AfterStreamEarlyBins" || checkpoint == "AfterStreamLateBins";
        const bool cullHeader = captureCull && (checkpoint == "AfterStreamEarlyClusterCull" || checkpoint == "AfterStreamLateClusterCull");
        if (!capture || pass != "VBuffer" || (!binHeader && !cullHeader && checkpoint != "StreamEarlyWorkload" && checkpoint != "StreamLateWorkload")) { return; }
        for (const auto& resource : resources) {
            if (!((binHeader || cullHeader) ? resource.id.ends_with(".clusters") : resource.id.ends_with(".workload"))) { continue; }
            if (copies_.size() >= 4096) { throw std::runtime_error("SW workload snapshot limit exceeded"); }
            Copy copy;
            const uint64_t copyBytes = (binHeader || cullHeader) ? 128ull :
                std::min<uint64_t>(resource.buffer->desc().size, 64ull * sizeof(uint64_t));
            copy.bytes = copyBytes;
            copy.metadata = {{"frame", editorFrame}, {"phase", checkpoint}, {"camera", camera}, {"shader", values}, {"binHeader", binHeader}, {"cullHeader", cullHeader}, {"bufferBytes", resource.buffer->desc().size}};
            if (!device_->createBuffer({.size = copyBytes, .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { copy.buffer = std::move(rhiValue); })) { throw std::runtime_error("SW workload readback allocation failed"); }
            render::BufferBarrierDesc barrier{
                .buffer = resource.buffer,
                .before = metallic::render::resourceSyncScope(resource.state, metallic::render::PipelineStageBits::AllCommands),
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            };
            if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            {
                auto sourceSlice = resource.buffer->slice({0, copyBytes});
                if (!sourceSlice) { throw std::runtime_error(std::string("source slice failed: ") + metallic::render::resultToString(sourceSlice)); }
                auto destinationSlice = copy.buffer.get()->slice({0, copyBytes});
                if (!destinationSlice) { throw std::runtime_error(std::string("destination slice failed: ") + metallic::render::resultToString(destinationSlice)); }
                if (auto commandResult = commands.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { throw std::runtime_error(std::string("copyBuffer failed: ") + metallic::render::resultToString(commandResult)); }
            }
            std::swap(barrier.before, barrier.after);
            if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            copies_.push_back(std::move(copy));
        }
    }
    Json takeAfterDrain()
    {
        constexpr std::array<const char*, 64> names = {
            "clusters", "triangles", "uniqueVertices", "nonemptyTriangles", "bboxVisits",
            "coveredSamples", "atomicAttempts", "bboxRows", "emptyTriangles", "sumWaveMaxRows", "activeTriangleLanes",
            "launchedTriangleLanes", "bboxArea1To4", "bboxArea5To16", "maxBboxWidth", "invalidClusters",
            "rejectedZeroArea", "rejectedBackface", "rejectedEmptyBounds", "rejectedDegeneratePlane", "nonemptyZeroCovered",
            "bbox1x1Triangles", "bboxSmallRectTriangles", "bboxWideTriangles", "bboxWideVisits", "bboxWideCovered",
            "bboxWidth1", "bboxWidth2", "bboxWidth3To4", "bboxWidth5To8", "bboxWidth9To16", "bboxWidth17To32", "bboxWidth33To64", "bboxWidth65Plus",
            "bboxHeight1", "bboxHeight2", "bboxHeight3To4", "bboxHeight5To8", "bboxHeight9To16", "bboxHeight17To32", "bboxHeight33To64", "bboxHeight65Plus",
            "clusterTri0", "clusterTri1To16", "clusterTri17To32", "clusterTri33To48", "clusterTri49To64",
            "clusterTri65To80", "clusterTri81To96", "clusterTri97To112", "clusterTri113To128",
            "clusterVert0", "clusterVert1To16", "clusterVert17To32", "clusterVert33To48", "clusterVert49To64",
            "clusterVert65To80", "clusterVert81To96", "clusterVert97To112", "clusterVert113To128",
            "clustersVertexCapStarved", "clustersTriangleCapFull", "maxBboxHeight", "bbox1x1ZeroCovered",
        };
        Json samples = Json::array();
        for (auto& copy : copies_) {
            copy.buffer->invalidate();
            const void* data = copy.buffer->map();
            if (!data) { throw std::runtime_error("SW workload map failed"); }
            std::array<uint64_t, 64> counters{};
            const size_t availableBytes = std::min<size_t>(copy.bytes, sizeof(counters));
            std::memcpy(counters.data(), data, availableBytes);
            copy.buffer->unmap();
            auto row = std::move(copy.metadata);
            if (row["cullHeader"].get<bool>()) {
                std::array<uint32_t, 32> words{};
                std::memcpy(words.data(), counters.data(), sizeof(words));
                row["counts"] = {{"exactClusters", words[0]}, {"fastSoftware", words[1]},
                    {"fastHardware", words[2]}, {"candidateOverflow", words[14]}};
            } else if (row["binHeader"].get<bool>()) {
                std::array<uint32_t, 32> words{};
                std::memcpy(words.data(), counters.data(), sizeof(words));
                row["bins"] = {{"softwareClusters", words[4]}, {"hardwareClusters", uint64_t(words[0])+words[1]+words[2]+words[3]},
                    {"candidates", words[12]}, {"capacity", words[5]}, {"candidateOverflow", words[14]},
                    {"requestedCandidates", words[14] != 0u ? uint64_t(words[5]) + words[14] : words[12]},
                    {"hardwareFallback", words[14] != 0u}, {"hardwareCountIsRecordSlots", words[14] != 0u}};
            } else {
                const size_t counterCount = std::min<size_t>(names.size(), availableBytes / sizeof(uint64_t));
                for (size_t i = 0; i < counterCount; ++i) { row["counts"][names[i]] = counters[i]; }
            }
            samples.push_back(std::move(row));
        }
        copies_.clear();
        return samples;
    }
private:
    struct Copy { std::unique_ptr<render::Buffer> buffer; uint64_t bytes = 0; Json metadata; };
    render::Device* device_ = nullptr;
    std::vector<Copy> copies_;
};

} // namespace metallic
