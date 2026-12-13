#include "RHITest.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "SharedPreviewDevice.h"
#include "harness/ValidationRecorder.h"
#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/GAPI/TextureFormat.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Profiling/NsightGraphicsCapture.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLights.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMaps.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProjectionGrid.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace metallic::tests {
namespace {
namespace vsm_acceptance_tests {
using namespace render;
using Json = nlohmann::json;

struct CloudViewOutput {
    const char* name;
    Format format;
};

constexpr std::array<CloudViewOutput, 3> kCloudViewOutputs{{
    {"CloudView.scattering", Format::RGBA32Sfloat},
    {"CloudView.transmittance", Format::R32Sfloat},
    {"CloudView.cloudDepth", Format::R32Sfloat},
}};

void requireAcceptance(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

template<class T>
void requireAcceptance(const Result<T>& result, const std::string& message)
{
    requireAcceptance(bool(result), message + (result ? "" : ": " + std::string(resultToString(result))));
}

std::string hashBytes(const std::vector<std::byte>& bytes)
{
    return debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
}

Json hdrReceipt(Format format, uint32_t width, uint32_t height, std::span<const std::byte> bytes)
{
    requireAcceptance(format == Format::RGBA32Sfloat || format == Format::RGBA16Sfloat,
        "HDR comparison requires a linear floating-point output");
    const bool half = format == Format::RGBA16Sfloat;
    const uint32_t componentBytes = half ? 2 : 4;
    requireAcceptance(bytes.size() == uint64_t(width) * height * 4 * componentBytes,
        "HDR readback size differs from the actual output extent");
    uint64_t nonfinite = 0;
    for (size_t offset = 0; offset < bytes.size(); offset += componentBytes) {
        if (half) {
            uint16_t bits;
            std::memcpy(&bits, bytes.data() + offset, sizeof(bits));
            nonfinite += (bits & 0x7c00u) == 0x7c00u;
        } else {
            float value;
            std::memcpy(&value, bytes.data() + offset, sizeof(value));
            nonfinite += !std::isfinite(value);
        }
    }
    return {{"format", half ? "RGBA16Sfloat" : "RGBA32Sfloat"},
        {"width", width}, {"height", height},
        {"components", bytes.size() / componentBytes}, {"nonfiniteComponents", nonfinite}};
}

Json hdrReceipt(const RenderGraphPreviewRenderer& preview)
{
    return hdrReceipt(preview.readbackFormat(), preview.width(), preview.height(), preview.readbackBytes());
}

// Readbacks run only in diagnostic mode. Ordinary timings use the same production
// graph without an observer or image copies. Preview rendering waits for completion.
class VSMAcceptanceReceipt final : public IRenderDebugObserver {
public:
    bool captureImages = false;
    bool captureDepthAtlas = false;
    bool compareShadowPasses = false;
    bool compareSingleScanLOD = false;
    bool compareDirectBuildLOD = false;
    bool compareWorldError = false;
    bool captureHDR = false;
    bool captureCloudView = false;
    bool captureStreamingEvidence = false;
    bool captureReceiverCoverage = false;
    bool receiverCoverageRecords = false;
    std::string hdrOutput, hdrPass;
    bool collectGPUWork = false;
    bool captureCacheDiagnostics = false;
    bool completed = false;
    uint32_t actualRenderWidth = 0, actualRenderHeight = 0;
    std::string error;
    std::map<std::string, std::unique_ptr<Buffer>> buffers;
    std::map<std::string, uint64_t> captured;
    std::map<std::string, std::array<uint64_t, 3>> imageLayouts;

    void compiled(debug::DebugValue) override {}
    void beginExecution(Device& device, debug::DebugEvidenceStamp, RenderSubsystemHost*) override
    {
        device_ = &device;
        completed = false;
        actualRenderWidth = actualRenderHeight = 0;
        error.clear();
        captured.clear();
    }
    void endExecution(bool success) override { completed = success; }
    void boundary(CommandBuffer& commands, std::string_view checkpoint, uint32_t,
        std::string_view pass, std::span<const DebugResourceBinding> resources, const debug::DebugValue&) override
    {
        const bool capturePair = captureDepthAtlas && compareShadowPasses;
        const bool cloudPass = captureCloudView && pass == "CloudView";
        if (checkpoint != "AfterPass" || (pass != "VBuffer" && pass != "Shadows" &&
            !(capturePair && pass == "ShadowsReference") && !(captureHDR && pass == hdrPass) && !cloudPass) ||
            !error.empty()) { return; }
        for (const auto& binding : resources) {
            if (binding.id == "VBuffer.depth" && binding.texture) {
                actualRenderWidth = binding.texture->desc().width;
                actualRenderHeight = binding.texture->desc().height;
            }
            const bool stats = binding.id == "Shadows.statistics" || binding.id == "Shadows.lights" || binding.id == "Shadows.memory" ||
                binding.id == "Shadows.budgetDiagnostics" || binding.id == "Shadows.resolutionDiagnostics" ||
                binding.id == "Shadows.lodStatistics" || (capturePair &&
                    (binding.id.ends_with(".comparisonPages") || binding.id.ends_with(".comparisonLOD") ||
                     (compareDirectBuildLOD && (binding.id.ends_with(".comparisonFineWork") || binding.id.ends_with(".comparisonFineStats"))) ||
                     (compareSingleScanLOD && binding.id.ends_with(".comparisonLODChanges")) ||
                     ((compareSingleScanLOD || compareWorldError) && binding.id.ends_with(".comparisonLODStatistics")))) ||
                (captureCacheDiagnostics && binding.id == "Shadows.cacheDiagnostics") ||
                (collectGPUWork && (binding.id == "Shadows.workload" || binding.id == "Shadows.buildDiagnostics" ||
                    binding.id == "Shadows.projectionGridDiagnostics"));
            const auto cloudOutput = cloudPass
                ? std::ranges::find_if(kCloudViewOutputs, [&](const auto& output) { return binding.id == output.name; })
                : kCloudViewOutputs.end();
            const bool cloudImage = cloudOutput != kCloudViewOutputs.end();
            const bool image = (captureImages && (binding.id == "VBuffer.depth" ||
                binding.id == "VBuffer.visibility" || binding.id == "Shadows.shadows")) ||
                (captureDepthAtlas && binding.id == "Shadows.depthAtlas") ||
                (capturePair && (binding.id == "ShadowsReference.shadows" || binding.id == "ShadowsReference.depthAtlas")) ||
                (captureHDR && pass == hdrPass && binding.id == hdrOutput) || cloudImage;
            const bool coverage = captureReceiverCoverage &&
                (binding.id == "Shadows.receiverCoverageSettings" || binding.id == "Shadows.receiverCoverageProjections" ||
                 binding.id == "Shadows.receiverCoveragePages" || binding.id == "Shadows.receiverCoverageMask" ||
                 (receiverCoverageRecords && binding.id == "Shadows.receiverCoverage"));
            const bool streaming = captureStreamingEvidence &&
                (binding.id == "streaming.VBuffer.requestHeader" || binding.id == "streaming.VBuffer.loadRequests" ||
                 binding.id == "streaming.VBuffer.unloadRequests" || binding.id == "streaming.VBuffer.pageTable" ||
                 (captureImages && (binding.id == "streaming.VBuffer.activeHeader" || binding.id == "streaming.VBuffer.activeGroups" ||
                    binding.id == "streaming.VBuffer.visibleClusters")));
            if (!stats && !image && !coverage && !streaming && !(captureImages && binding.id.starts_with("Shadows.markPages_"))) { continue; }
            try {
                copy(commands, binding, image, cloudImage ? cloudOutput->format : Format::Unknown);
            } catch (const std::exception& exception) { error = exception.what(); return; }
        }
    }

    Json streamingEvidence()
    {
        const auto requestHeaders = readElements<StreamRequestBufferHeader>("streaming.VBuffer.requestHeader");
        requireAcceptance(requestHeaders.size() == 1, "Unexpected stream request header layout");
        const auto& header = requestHeaders.front();
        auto loadRequests = readElements<uint32_t>("streaming.VBuffer.loadRequests");
        auto unloadRequests = readElements<uint32_t>("streaming.VBuffer.unloadRequests");
        requireAcceptance(header.maxLoadRequests <= loadRequests.size() && header.maxUnloadRequests <= unloadRequests.size(),
            "Stream request capacities exceed the captured buffers");
        loadRequests.resize(std::min(header.loadCounter, header.maxLoadRequests));
        unloadRequests.resize(std::min(header.unloadCounter, header.maxUnloadRequests));
        std::ranges::sort(loadRequests);
        std::ranges::sort(unloadRequests);
        loadRequests.erase(std::unique(loadRequests.begin(), loadRequests.end()), loadRequests.end());
        unloadRequests.erase(std::unique(unloadRequests.begin(), unloadRequests.end()), unloadRequests.end());

        const auto pageTable = readElements<StreamPageTableEntry>("streaming.VBuffer.pageTable");
        std::vector<uint32_t> demand, prefetch, resident, lockedFallback, pendingUpload, pendingUnload;
        for (const auto encoded : loadRequests) {
            const uint32_t page = encoded & ~kStreamPrefetchPageTag;
            requireAcceptance(page < pageTable.size(), "Stream load request refers to a missing page");
            ((encoded & kStreamPrefetchPageTag) != 0 ? prefetch : demand).push_back(page);
        }
        for (const auto page : unloadRequests) {
            requireAcceptance(page < pageTable.size(), "Stream unload request refers to a missing page");
        }
        for (uint32_t page = 0; page < pageTable.size(); ++page) {
            switch (streamPageTableState(pageTable[page])) {
            case MeshletStreamPageResidencyState::Resident: resident.push_back(page); break;
            case MeshletStreamPageResidencyState::LockedFallback: lockedFallback.push_back(page); break;
            case MeshletStreamPageResidencyState::PendingUpload: pendingUpload.push_back(page); break;
            case MeshletStreamPageResidencyState::PendingUnload: pendingUnload.push_back(page); break;
            case MeshletStreamPageResidencyState::Unloaded: break;
            default: requireAcceptance(false, "Invalid GPU stream page state");
            }
        }
        Json evidence{{"gpuFrame", header.frameIndex}, {"demandedPages", demand}, {"prefetchPages", prefetch},
            {"unloadRequestedPages", unloadRequests}, {"residentPages", resident}, {"lockedFallbackPages", lockedFallback},
            {"pendingUploadPages", pendingUpload}, {"pendingUnloadPages", pendingUnload}};
        if (captureImages) {
            evidence["visiblePages"] = visibleStreamPages(header.frameIndex, pageTable);
        }
        return evidence;
    }
    std::vector<std::byte> read(const std::string& name)
    {
        requireAcceptance(completed && error.empty(), "Diagnostic readback failed: " + error);
        requireAcceptance(captured.contains(name), "Missing diagnostic resource: " + name);
        auto& buffer = buffers.at(name);
        buffer->invalidate();
        const void* mapped = buffer->map();
        requireAcceptance(mapped != nullptr, "Map diagnostic resource: " + name);
        std::vector<std::byte> bytes(static_cast<size_t>(captured.at(name)));
        if (const auto found = imageLayouts.find(name); found != imageLayouts.end()) {
            const auto [layerBytes, stride, layers] = found->second;
            for (uint64_t layer = 0; layer < layers; ++layer) {
                std::memcpy(bytes.data() + layer * layerBytes,
                    static_cast<const std::byte*>(mapped) + layer * stride, static_cast<size_t>(layerBytes));
            }
        } else { std::memcpy(bytes.data(), mapped, bytes.size()); }
        buffer->unmap();
        return bytes;
    }
    Json shadow()
    {
        const auto table = read("Shadows.lights");
        requireAcceptance(table.size() >= sizeof(VirtualShadowMapLightsHeader), "Truncated VSM light header");
        VirtualShadowMapLightsHeader header;
        std::memcpy(&header, table.data(), sizeof(header));
        requireAcceptance(header.version == kVirtualShadowMapLightsVersion && header.count <= header.capacity,
            "Invalid VSM light header");
        requireAcceptance(table.size() == sizeof(header) + uint64_t(header.capacity) * sizeof(VirtualShadowMapLightEntry),
            "Invalid VSM light entry array size");
        Json entries = Json::array();
        for (uint32_t index = 0; index < header.count; ++index) {
            VirtualShadowMapLightEntry entry;
            std::memcpy(&entry, table.data() + sizeof(header) + index * sizeof(entry), sizeof(entry));
            entries.push_back({{"index", index}, {"source", entry.source}, {"kind", entry.kind},
                {"baseLayer", entry.baseLayer}, {"faceCount", entry.faceCount}, {"stableId", entry.stableId},
                {"pageBudget", entry.pageBudget}, {"status", entry.status}, {"positionRange", entry.positionRange}});
        }
        const auto raw = read("Shadows.statistics");
        requireAcceptance(raw.size() % kVirtualShadowMapFaceStatisticsSize == 0, "Invalid VSM statistics size");
        Json faces = Json::array();
        std::array<uint64_t, 32> totals{};
        for (size_t offset = 0; offset < raw.size(); offset += kVirtualShadowMapFaceStatisticsSize) {
            std::array<uint32_t, 32> values;
            std::memcpy(values.data(), raw.data() + offset, sizeof(values));
            faces.push_back(values);
            for (size_t index = 0; index < values.size(); ++index) { totals[index] += values[index]; }
        }
        Json result{{"header", {{"version", header.version}, {"count", header.count}, {"capacity", header.capacity},
            {"totalFaces", header.totalFaces}, {"admittedCount", header.admittedCount},
            {"budgetDroppedCount", header.budgetDroppedCount}, {"disabledCount", header.disabledCount},
            {"physicalPageBudget", header.physicalPageBudget}, {"sceneIdentity", header.sceneIdentity}}},
            {"entries", std::move(entries)}, {"statistics", faces}, {"totals", totals}};
        const auto rawLOD = read("Shadows.lodStatistics");
        requireAcceptance(rawLOD.size() == 32 * sizeof(uint32_t), "Unexpected VSM LOD statistics layout");
        std::array<uint32_t, 32> lodStatistics;
        std::memcpy(lodStatistics.data(), rawLOD.data(), sizeof(lodStatistics));
        requireAcceptance(lodStatistics[0] == 3, "Unsupported VSM LOD statistics version");
        result["lodStatistics"] = lodStatistics;
        if (captureCacheDiagnostics) {
            const auto cache = read("Shadows.cacheDiagnostics");
            requireAcceptance(cache.size() == uint64_t(header.capacity) * 6 * kVirtualShadowMapCacheDiagnosticSize,
                "Unexpected VSM cache diagnostics layout");
            Json cacheFaces = Json::array();
            for (size_t layer = 0; layer < uint64_t(header.capacity) * 6; ++layer) {
                std::array<uint32_t, kVirtualShadowMapCacheDiagnosticCount> words;
                std::memcpy(words.data(), cache.data() + layer * sizeof(words), sizeof(words));
                Json counters = Json::object();
                for (size_t i = 0; i < words.size(); ++i) { counters[std::string(kVirtualShadowMapCacheDiagnosticNames[i])] = words[i]; }
                cacheFaces.push_back({{"lightIndex", layer / 6}, {"face", layer % 6}, {"counters", std::move(counters)}});
            }
            result["cacheDiagnostics"] = {{"faces", std::move(cacheFaces)}};
        }
        result["gpuWork"] = {{"version", 7}, {"enabled", collectGPUWork}};
        result["gpuBuildDiagnostics"] = {{"version", 7}, {"enabled", collectGPUWork}};
        if (collectGPUWork) {
            const auto rawWorkload = read("Shadows.workload");
            requireAcceptance(rawWorkload.size() == uint64_t(header.capacity) * 6 * kVirtualShadowMapWorkloadSize,
                "Unexpected VSM GPU workload layout");
            Json workFaces = Json::array(), workTotals = Json::object();
            std::array<uint64_t, kVirtualShadowMapWorkCounterCount> sums{};
            for (size_t offset = 0; offset < rawWorkload.size(); offset += kVirtualShadowMapWorkloadSize) {
                std::array<uint32_t, kVirtualShadowMapWorkCounterCount * 2> words;
                std::memcpy(words.data(), rawWorkload.data() + offset, sizeof(words));
                Json counters = Json::object();
                for (size_t index = 0; index < sums.size(); ++index) {
                    const uint64_t value = uint64_t(words[index * 2]) | (uint64_t(words[index * 2 + 1]) << 32);
                    counters[std::string(kVirtualShadowMapWorkCounterNames[index])] = value;
                    sums[index] += value;
                }
                const size_t layer = offset / kVirtualShadowMapWorkloadSize;
                workFaces.push_back({{"lightIndex", layer / 6}, {"face", layer % 6}, {"counters", std::move(counters)}});
            }
            for (size_t index = 0; index < sums.size(); ++index) {
                workTotals[std::string(kVirtualShadowMapWorkCounterNames[index])] = sums[index];
            }
            result["gpuWork"]["faces"] = std::move(workFaces);
            result["gpuWork"]["totals"] = std::move(workTotals);

            const auto rawBuild = read("Shadows.buildDiagnostics");
            requireAcceptance(rawBuild.size() == uint64_t(header.capacity) * 6 * kVirtualShadowMapBuildDiagnosticSize,
                "Unexpected VSM build diagnostic layout");
            Json buildFaces = Json::array(), buildTotals = Json::object();
            std::array<uint64_t, kVirtualShadowMapBuildDiagnosticCounterCount> buildSums{};
            for (size_t offset = 0; offset < rawBuild.size(); offset += kVirtualShadowMapBuildDiagnosticSize) {
                std::array<uint32_t, kVirtualShadowMapBuildDiagnosticCounterCount * 2> words;
                std::memcpy(words.data(), rawBuild.data() + offset, sizeof(words));
                Json counters = Json::object();
                for (size_t index = 0; index < buildSums.size(); ++index) {
                    const uint64_t value = uint64_t(words[index * 2]) | (uint64_t(words[index * 2 + 1]) << 32);
                    counters[std::string(kVirtualShadowMapBuildDiagnosticCounterNames[index])] = value;
                    buildSums[index] += value;
                }
                const size_t layer = offset / kVirtualShadowMapBuildDiagnosticSize;
                buildFaces.push_back({{"lightIndex", layer / 6}, {"face", layer % 6}, {"counters", std::move(counters)}});
            }
            for (size_t index = 0; index < buildSums.size(); ++index) {
                buildTotals[std::string(kVirtualShadowMapBuildDiagnosticCounterNames[index])] = buildSums[index];
            }
            result["gpuBuildDiagnostics"]["faces"] = std::move(buildFaces);
            result["gpuBuildDiagnostics"]["totals"] = std::move(buildTotals);
            const auto rawGrid = read("Shadows.projectionGridDiagnostics");
            requireAcceptance(rawGrid.size() == kVirtualShadowMapProjectionGridDiagnosticSize,
                "Unexpected VSM projection grid diagnostic layout");
            std::array<uint32_t, kVirtualShadowMapProjectionGridCounterCount * 2> gridWords;
            std::memcpy(gridWords.data(), rawGrid.data(), sizeof(gridWords));
            Json gridCounters = Json::object();
            for (size_t index = 0; index < kVirtualShadowMapProjectionGridCounterCount; ++index) {
                gridCounters[std::string(kVirtualShadowMapProjectionGridCounterNames[index])] =
                    uint64_t(gridWords[index * 2]) | (uint64_t(gridWords[index * 2 + 1]) << 32);
            }
            result["projectionGrid"] = std::move(gridCounters);
        }
        if (captured.contains("Shadows.memory")) {
            const auto rawMemory = read("Shadows.memory");
            requireAcceptance(rawMemory.size() == 64, "Unexpected VSM memory telemetry layout");
            std::array<uint64_t, 8> values;
            std::memcpy(values.data(), rawMemory.data(), sizeof(values));
            result["resourceMemory"] = values;
        }
        if (captured.contains("Shadows.budgetDiagnostics")) {
            const auto rawBudget = read("Shadows.budgetDiagnostics");
            requireAcceptance(rawBudget.size() == (8 + uint64_t(header.capacity) * 6 * 8) * sizeof(uint32_t),
                "Unexpected VSM budget diagnostic layout");
            std::array<uint32_t, 8> budgetHeader;
            std::memcpy(budgetHeader.data(), rawBudget.data(), sizeof(budgetHeader));
            requireAcceptance(budgetHeader[0] == 1 || budgetHeader[0] == 2, "Unsupported VSM budget diagnostic version");
            Json budgetFaces = Json::array();
            for (size_t offset = sizeof(budgetHeader); offset < rawBudget.size(); offset += 8 * sizeof(uint32_t)) {
                std::array<uint32_t, 8> values;
                std::memcpy(values.data(), rawBudget.data() + offset, sizeof(values));
                budgetFaces.push_back(values);
            }
            result["budgetDiagnostics"] = {{"header", budgetHeader}, {"faces", std::move(budgetFaces)}};
        }
        if (captured.contains("Shadows.resolutionDiagnostics")) {
            const auto bytes = read("Shadows.resolutionDiagnostics");
            std::array<uint32_t, 8> words;
            requireAcceptance(bytes.size() == sizeof(words), "Unexpected VSM resolution diagnostic layout");
            std::memcpy(words.data(), bytes.data(), sizeof(words));
            result["resolutionDiagnostics"] = words;
        }
        for (const auto& [name, size] : captured) {
            if (!name.starts_with("Shadows.markPages_")) { continue; }
            auto pages = read(name);
            std::vector<std::byte> requests(size / 16);
            for (size_t i = 0; i < requests.size(); ++i) { requests[i] = pages[16 * i + 4] & std::byte{1}; }
            result["markPageSets"][name] = {{"sha256", hashBytes(requests)},
                {"count", std::count(requests.begin(), requests.end(), std::byte{1})}};
        }
        return result;
    }

    Json compareBindings(const std::string& field)
    {
        const auto baseline = read("ShadowsReference." + field), candidate = read("Shadows." + field);
        requireAcceptance(baseline.size() == candidate.size() && !baseline.empty(), "Incompatible byte counts for " + field);
        uint64_t differences = 0;
        for (size_t i = 0; i < baseline.size(); ++i) { differences += baseline[i] != candidate[i]; }
        return {{"bytes", baseline.size()}, {"differingBytes", differences}, {"baselineSHA256", hashBytes(baseline)},
            {"candidateSHA256", hashBytes(candidate)}};
    }
    Json saveWorldErrorViews(const std::filesystem::path& directory, const std::string& stem)
    {
        Json result;
        for (const std::string pass : {"Shadows", "ShadowsReference"}) {
            const auto pages = read(pass + ".comparisonPages");
            const auto filename = stem + "-" + pass + "-pages.bin";
            std::ofstream file(directory / filename, std::ios::binary);
            file.write(reinterpret_cast<const char*>(pages.data()), std::streamsize(pages.size()));
            file.close();
            requireAcceptance(file.good(), "Write per-view LOD page table: " + filename);
            result[pass] = {{"pages", {{"file", filename}, {"rawSha256", hashBytes(pages)}, {"byteLength", pages.size()}}},
                {"lodStatistics", readElements<std::array<uint32_t, kVirtualShadowMapLODStatisticsWords>>(pass + ".comparisonLODStatistics")}};
        }
        return result;
    }
    Json compareFineWork()
    {
        using Ticket = std::array<uint32_t, 4>;
        Json result;
        const auto readTickets = [&](const std::string& pass, const char* arm) {
            auto tickets = readElements<Ticket>(pass + ".comparisonFineWork");
            const auto stats = readElements<uint32_t>(pass + ".comparisonFineStats");
            requireAcceptance(!tickets.empty() && stats.size() == 32, "Invalid fine work layout");
            const uint32_t count = tickets.front()[0];
            requireAcceptance(count < tickets.size() && stats[5] == 0, "Packed work exceeded the fine ticket budget");
            tickets.resize(size_t(count) + 1u);
            // GPU reservations can reorder tickets or split masks. Recombine by
            // aligned triangle base and virtual page, preserving every lane.
            std::sort(tickets.begin() + 1, tickets.end());
            size_t groups = 0;
            uint64_t pairs = 0;
            for (size_t i = 1; i < tickets.size(); ++i) {
                const auto ticket = tickets[i];
                requireAcceptance((ticket[0] & 63u) == 0 && (ticket[2] | ticket[3]) != 0, "Invalid fine ticket mask");
                pairs += std::popcount(ticket[2]) + std::popcount(ticket[3]);
                if (groups && tickets[groups - 1][0] == ticket[0] && tickets[groups - 1][1] == ticket[1]) {
                    auto& tail = tickets[groups - 1];
                    requireAcceptance(((tail[2] & ticket[2]) | (tail[3] & ticket[3])) == 0, "Duplicate fine triangle/page");
                    tail[2] |= ticket[2]; tail[3] |= ticket[3];
                } else {
                    tickets[groups++] = ticket;
                }
            }
            tickets.resize(groups);
            requireAcceptance(pairs == stats[3] && pairs == stats[4], "Fine ticket masks disagree with triangle/page counters");
            result[arm] = {{"tickets", count}, {"trianglePagePairs", pairs}, {"groups", groups}, {"dropped", stats[5]},
                {"dirtyFinePages", stats[16]}};
            return tickets;
        };
        const auto baseline = readTickets("ShadowsReference", "baseline");
        const auto candidate = readTickets("Shadows", "candidate");
        requireAcceptance(baseline == candidate && result["baseline"]["dirtyFinePages"] == result["candidate"]["dirtyFinePages"],
            "Direct Build changed fine triangle/page coverage or dirty pages");
        result["equal"] = true;
        return result;
    }

    Json hdr()
    {
        const auto bytes = read(hdrOutput);
        auto result = hdrReceipt(hdrFormat_, hdrWidth_, hdrHeight_, bytes);
        result["output"] = hdrOutput;
        result["rawSha256"] = hashBytes(bytes);
        return result;
    }
    Json saveReceiverCoverage(const std::filesystem::path& directory, const std::string& stem)
    {
        const auto raw = read("Shadows.receiverCoverageSettings");
        std::array<uint32_t, 16> header{};
        requireAcceptance(raw.size() == sizeof(header), "Invalid receiver coverage header size");
        std::memcpy(header.data(), raw.data(), sizeof(header));
        requireAcceptance(header[0] == 1 && header[12] == kVSMReceiverCoverageRecordWords &&
            header[1] == actualRenderWidth && header[2] == actualRenderHeight &&
            bool(header[11]) == receiverCoverageRecords, "Invalid receiver coverage protocol or extent");
        Json result{{"version", header[0]}, {"width", header[1]}, {"height", header[2]},
            {"pageSize", header[3]}, {"virtualPagesPerAxis", header[4]}, {"clipmapCount", header[5]},
            {"physicalPageCount", header[6]}, {"rayCount", header[7]}, {"samplesPerRay", header[8]},
            {"angularRadius", std::bit_cast<float>(header[9])}, {"lightIndex", header[10]},
            {"recordsEnabled", bool(header[11])}, {"recordWords", header[12]}};
        const auto saveBuffer = [&](const std::string& resource, const std::string& suffix, uint64_t expectedBytes, uint32_t stride) {
            const auto bytes = read(resource);
            requireAcceptance(bytes.size() == expectedBytes, "Invalid receiver coverage buffer size: " + resource);
            const std::string filename = stem + "-" + suffix + ".bin";
            std::ofstream file(directory / filename, std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            file.close();
            requireAcceptance(file.good(), "Write receiver coverage buffer: " + filename);
            return Json{{"file", filename}, {"byteLength", bytes.size()}, {"rawSha256", hashBytes(bytes)}, {"strideBytes", stride}};
        };
        result["projections"] = saveBuffer("Shadows.receiverCoverageProjections", "projections", header[13], 112);
        result["pages"] = saveBuffer("Shadows.receiverCoveragePages", "pages", header[14], 16);
        if (header[15]) {
            result["receiverMask"] = saveBuffer("Shadows.receiverCoverageMask", "receiverMask", header[15], 8);
        }
        if (receiverCoverageRecords) {
            result["records"] = saveBuffer("Shadows.receiverCoverage", "receivers",
                uint64_t(header[1]) * header[2] * header[12] * sizeof(uint32_t), header[12] * sizeof(uint32_t));
        }
        return result;
    }
    Json saveImage(const std::filesystem::path& directory, const std::string& resource, const std::string& stem)
    {
        // read() removes inter-layer transfer alignment. Files contain the same
        // diagnostic bytes already used by the hashes, without another GPU copy.
        const auto bytes = read(resource);
        const auto& image = imageDescriptions_.at(resource);
        const uint64_t rowBytes = uint64_t(image.width) * image.pixelBytes;
        const uint64_t layerBytes = rowBytes * image.height;
        const std::string filename = stem + ".bin";
        std::ofstream file(directory / filename, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        file.close();
        requireAcceptance(file.good(), "Write diagnostic image: " + filename);
        const char* format = image.format == Format::R8Unorm ? "R8Unorm" :
            image.format == Format::R32Uint ? "R32Uint" : image.format == Format::D32Sfloat ? "D32Sfloat" :
            image.format == Format::R32Sfloat ? "R32Sfloat" :
            image.format == Format::RGBA16Sfloat ? "RGBA16Sfloat" : "RGBA32Sfloat";
        Json result{{"file", filename}, {"format", format}, {"width", image.width}, {"height", image.height},
            {"layerCount", image.layers}, {"bytesPerPixel", image.pixelBytes}, {"byteLength", bytes.size()},
            {"rowStrideBytes", rowBytes}, {"layerStrideBytes", layerBytes},
            {"readbackLayerStrideBytes", imageLayouts.at(resource)[1]},
            {"texelOrder", "layer,y,x,component"},
            {"byteOrder", std::endian::native == std::endian::little ? "little" : "big"},
            {"rawSha256", hashBytes(bytes)}};
        if (image.format == Format::R8Unorm) {
            std::vector<uint8_t> pixels(size_t(image.width) * image.height * 4);
            result["previews"] = Json::array();
            for (uint32_t layer = 0; layer < image.layers; ++layer) {
                for (uint64_t pixel = 0; pixel < layerBytes; ++pixel) {
                    const auto value = std::to_integer<uint8_t>(bytes[layer * layerBytes + pixel]);
                    for (uint32_t component = 0; component < 3; ++component) { pixels[pixel * 4 + component] = value; }
                    pixels[pixel * 4 + 3] = 255;
                }
                const std::string preview = stem + "-layer" + std::to_string(layer) + ".png";
                std::string message;
                requireAcceptance(saveRgba8Png(directory / preview, pixels.data(), image.width, image.height, message),
                    "Write diagnostic shadow preview: " + message);
                result["previews"].push_back({{"layer", layer}, {"file", preview}});
            }
        }
        return result;
    }
private:
    template<typename T>
    std::vector<T> readElements(const std::string& name)
    {
        const auto bytes = read(name);
        requireAcceptance(bytes.size() % sizeof(T) == 0, "Unexpected element layout for " + name);
        std::vector<T> result(bytes.size() / sizeof(T));
        if (!bytes.empty()) { std::memcpy(result.data(), bytes.data(), bytes.size()); }
        return result;
    }

    Json visibleStreamPages(uint32_t frame, const std::vector<StreamPageTableEntry>& pageTable)
    {
        const auto headers = readElements<MeshletStreamGPUActiveHeader>("streaming.VBuffer.activeHeader");
        requireAcceptance(headers.size() == 1 && headers.front().frameIndex == frame,
            "Stream active-group header and request buffer refer to different frames");
        const auto groups = readElements<MeshletStreamGPUActiveGroup>("streaming.VBuffer.activeGroups");
        const auto records = readElements<CompactStreamVisibleRecord>("streaming.VBuffer.visibleClusters");
        const auto pixels = readElements<uint32_t>("VBuffer.visibility");
        const uint32_t groupCount = headers.front().activeGroupCount;
        requireAcceptance(groupCount <= groups.size(), "Stream active-group count exceeds the captured buffer");

        // VBuffer's stream record base is zero. Read only slots referenced by winning pixels.
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> pagePixels;
        for (const auto pixel : pixels) {
            if (pixel == 0) { continue; }
            const uint32_t recordIndex = (pixel >> kVisibilityTriangleBits) - 1u;
            if (recordIndex >= records.size()) {
                requireAcceptance(false, "Visibility pixel refers to a missing stream record");
            }
            const auto record = unpackStreamVisibleRecord(records[recordIndex]);
            if (record.dataIndex >= groupCount) {
                requireAcceptance(false, "Visibility stream record refers to a missing active group");
            }
            const auto& group = groups[record.dataIndex];
            if (group.pageIndex >= pageTable.size() || record.clusterIndex >= group.clusterCount) {
                requireAcceptance(false, "Visibility active group refers to a missing page or cluster");
            }
            const auto state = streamPageTableState(pageTable[group.pageIndex]);
            if (state != MeshletStreamPageResidencyState::Resident && state != MeshletStreamPageResidencyState::LockedFallback) {
                requireAcceptance(false, "Visibility pixel refers to a page that was not drawable");
            }
            ++pagePixels[{group.pageIndex, group.lodLevel}];
        }
        Json result = Json::array();
        for (const auto& [key, count] : pagePixels) {
            result.push_back({{"page", key.first}, {"lod", key.second}, {"pixels", count}});
        }
        return result;
    }

    struct ImageDescription {
        Format format;
        uint32_t width, height, layers, pixelBytes;
    };
    std::map<std::string, ImageDescription> imageDescriptions_;
    void copy(CommandBuffer& commands, const DebugResourceBinding& binding, bool image, Format cloudFormat)
    {
        const auto* texture = binding.texture;
        const bool hdr = image && binding.id == hdrOutput;
        if (binding.id.ends_with(".depthAtlas")) {
            requireAcceptance(texture && texture->desc().format == Format::D32Sfloat,
                "Diagnostic VSM atlas capture requires D32Sfloat");
        }
        uint32_t pixelBytes = binding.id.ends_with(".shadows") ? 1 : 4;
        if (cloudFormat != Format::Unknown) {
            requireAcceptance(texture && texture->desc().layerCount == 1 && texture->desc().format == cloudFormat,
                "Unexpected cloud image format: " + binding.id);
            pixelBytes = formatInfo(cloudFormat).bytesPerBlock;
        }
        if (hdr) {
            requireAcceptance(texture && texture->desc().layerCount == 1 &&
                (texture->desc().format == Format::RGBA16Sfloat || texture->desc().format == Format::RGBA32Sfloat),
                "Diagnostic HDR capture requires a single floating-point RGBA layer");
            hdrFormat_ = texture->desc().format; hdrWidth_ = texture->desc().width; hdrHeight_ = texture->desc().height;
            pixelBytes = hdrFormat_ == Format::RGBA16Sfloat ? 8 : 16;
        }
        uint64_t bytes = image ? uint64_t(texture->desc().width) * texture->desc().height *
            texture->desc().layerCount * pixelBytes :
            (binding.size ? binding.size : binding.buffer->desc().size - binding.offset);
        uint64_t allocationBytes = bytes;
        if (image) {
            const uint64_t layerBytes = bytes / texture->desc().layerCount;
            const uint64_t alignment = std::max(uint64_t(4), device_->capabilities().textureUploadBufferOffsetAlignment);
            const uint64_t stride = ((layerBytes + alignment - 1) / alignment) * alignment;
            imageLayouts[binding.id] = {layerBytes, stride, texture->desc().layerCount};
            allocationBytes = stride * texture->desc().layerCount;
        }
        auto& readback = buffers[binding.id];
        if (!readback || readback->desc().size != allocationBytes) {
            auto allocation = device_->createBuffer({.size = allocationBytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
            requireAcceptance(allocation, "Allocate diagnostic readback");
            readback = std::move(*allocation);
        }
        if (image) {
            const auto& desc = texture->desc();
            requireAcceptance(hdr || cloudFormat != Format::Unknown || desc.format == Format::R8Unorm || desc.format == Format::R32Uint ||
                desc.format == Format::D32Sfloat, "Unexpected diagnostic image format");
            imageDescriptions_[binding.id] = {desc.format, desc.width, desc.height, desc.layerCount, pixelBytes};
            TextureBarrierDesc barrier{.texture = binding.texture,
                .oldLayout = textureLayoutForResourceState(binding.state), .newLayout = TextureLayout::TransferSource,
                .before = resourceSyncScope(binding.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.layerCount = desc.layerCount}};
            requireAcceptance(commands.synchronize({.textures = {&barrier, 1}}), "Diagnostic image transition");
            const auto [layerBytes, stride, layers] = imageLayouts.at(binding.id);
            for (uint32_t layer = 0; layer < desc.layerCount; ++layer) {
                auto destination = readback->slice({stride * layer, layerBytes});
                requireAcceptance(destination, "Diagnostic image slice");
                requireAcceptance(commands.copyTextureToBuffer({.texture = binding.texture, .buffer = *destination,
                    .width = desc.width, .height = desc.height, .baseLayer = layer}), "Copy diagnostic image");
            }
            std::swap(barrier.before, barrier.after); std::swap(barrier.oldLayout, barrier.newLayout);
            requireAcceptance(commands.synchronize({.textures = {&barrier, 1}}), "Restore diagnostic image");
        } else {
            BufferBarrierDesc barrier{.buffer = binding.buffer,
                .before = resourceSyncScope(binding.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.offset = binding.offset, .size = bytes}};
            requireAcceptance(commands.synchronize({.buffers = {&barrier, 1}}), "Diagnostic buffer transition");
            auto source = binding.buffer->slice({binding.offset, bytes});
            auto destination = readback->slice();
            requireAcceptance(source, "Diagnostic source slice");
            requireAcceptance(destination, "Diagnostic destination slice");
            requireAcceptance(commands.copyBuffer(*source, *destination), "Copy diagnostic buffer");
            std::swap(barrier.before, barrier.after);
            requireAcceptance(commands.synchronize({.buffers = {&barrier, 1}}), "Restore diagnostic buffer");
        }
        const MemoryBarrierDesc host{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead}};
        requireAcceptance(commands.synchronize({.memory = {&host, 1}}), "Diagnostic host visibility");
        captured[binding.id] = bytes;
    }
    Device* device_ = nullptr;
    Format hdrFormat_{};
    uint32_t hdrWidth_ = 0, hdrHeight_ = 0;
};

Json memorySnapshot(const Device& device)
{
    const auto budget = device.memoryBudget();
    constexpr std::array names{"Other", "Geometry", "CLAS", "CLASScratch", "RayTracing", "MaterialTextures", "FrameResources", "Upload"};
    Json result{{"domains", Json::object()}, {"heaps", Json::array()}, {"driverBudget", budget.driverBudget},
        {"reservedBytes", budget.reservedBytes}, {"deniedAllocations", budget.deniedAllocations}};
    uint64_t liveBytes = 0, liveCount = 0;
    for (size_t index = 0; index < budget.domains.size(); ++index) {
        const auto& domain = budget.domains[index];
        liveBytes += domain.allocationBytes; liveCount += domain.allocationCount;
        result["domains"][names[index]] = {{"allocationBytes", domain.allocationBytes},
            {"allocationCount", domain.allocationCount}, {"deviceLocalBytes", domain.deviceLocalBytes},
            {"peakAllocationBytes", domain.peakAllocationBytes}};
    }
    for (const auto& heap : budget.heaps) {
        result["heaps"].push_back({{"deviceLocal", heap.deviceLocal}, {"sizeBytes", heap.sizeBytes},
            {"budgetBytes", heap.budgetBytes}, {"usageBytes", heap.usageBytes}, {"blockBytes", heap.blockBytes},
            {"allocationBytes", heap.allocationBytes}, {"allocationCount", heap.allocationCount}, {"blockCount", heap.blockCount}});
    }
    result["liveAllocationBytes"] = liveBytes; result["liveAllocationCount"] = liveCount;
    result["rayTracingAllocationBytes"] = budget.domains[size_t(MemoryBudgetDomain::RayTracing)].allocationBytes;
    result["clasAllocationBytes"] = budget.domains[size_t(MemoryBudgetDomain::CLAS)].allocationBytes;
    return result;
}

Json frameStatistics(RenderGraphPreviewRenderer& preview)
{
    auto completed = preview.collectCompletedGpuExecutionStats();
    requireAcceptance(completed, "Read GPU timestamps");
    requireAcceptance(completed->size() == 1 && completed->front().gpuTimingAvailable &&
        !completed->front().profilingOverflow, "Missing, ambiguous or overflowed GPU timestamp frame");
    const auto& stats = completed->front();
    requireAcceptance(std::isfinite(stats.gpuMilliseconds) && stats.gpuMilliseconds > 0, "Invalid graph GPU duration");
    const auto serializeSection = [](const RenderGraphProfileSection& section) {
        Json work = Json::array();
        for (const auto& counter : section.cpuWork) {
            work.push_back({{"name", counter.name}, {"value", counter.value}});
        }
        return Json{{"name", section.name}, {"parent", section.parent},
            {"cpuMs", section.cpuMilliseconds}, {"cpuOnly", section.cpuOnly},
            {"cpuWork", std::move(work)},
            {"cpuThreadProfile", section.cpuThreadProfile ? Json(*section.cpuThreadProfile) : Json(nullptr)},
            {"gpuMs", section.gpuTimingAvailable ? Json(section.gpuMilliseconds) : Json(nullptr)}};
    };
    Json result{{"executionId", stats.executionId}, {"graphMs", stats.gpuMilliseconds}, {"cpuMs", stats.cpuMilliseconds},
        {"preparation", Json::array()}, {"nodes", Json::array()}, {"streaming", Json::array()}};
    for (const auto& section : stats.preparation) {
        result["preparation"].push_back(serializeSection(section));
    }
    for (const auto& node : stats.nodes) {
        Json entry{{"name", node.name}, {"type", node.type},
            {"gpuMs", node.gpuTimingAvailable ? Json(node.gpuMilliseconds) : Json(nullptr)},
            {"cpuMs", node.cpuMilliseconds}, {"sections", Json::array()}};
        for (const auto& section : node.sections) {
            entry["sections"].push_back(serializeSection(section));
        }
        result["nodes"].push_back(std::move(entry));
    }
    for (const auto& stream : stats.streaming) {
        result["streaming"].push_back({{"passName", stream.passName}, {"assetPath", stream.assetPath},
            {"generation", stream.generation}, {"diagnosticSourceIdentity", stream.diagnosticSourceIdentity},
            {"textureSemanticIdentitySha256", stream.diagnosticTextureSemanticIdentity.empty() ? std::string{} :
                debug::debugSha256(stream.diagnosticTextureSemanticIdentity)},
            {"textureSemanticIdentityBytes", stream.diagnosticTextureSemanticIdentity.size()},
            {"originalTopologyHash", stream.originalTopologyHash}, {"primitiveMetadataHash", stream.primitiveMetadataHash},
            {"frameIndex", stream.frameIndex},
            {"feedbackFrame", stream.feedbackFrame == UINT64_MAX ? Json(nullptr) : Json(stream.feedbackFrame)},
            {"totalPages", stream.totalPages}, {"maxResidentPages", stream.maxResidentPages}, {"activePages", stream.activePages},
            {"residentPages", stream.residentPages}, {"pendingPages", stream.pendingPages},
            {"gpuLoadRequests", stream.gpuLoadRequests}, {"requests", stream.requests},
            {"ioQueued", stream.ioQueued}, {"ioActive", stream.ioActive}, {"uploadQueued", stream.uploadQueued},
            {"uploads", stream.uploads}, {"evictions", stream.evictions}, {"geometryPublicationRevision", stream.geometryPublicationRevision},
            {"geometryUsedBytes", stream.geometryUsedBytes}, {"geometryBudgetBytes", stream.geometryBudgetBytes},
            {"clasUsedBytes", stream.clasUsedBytes}, {"textureResidentBytes", stream.textureResidentBytes},
            {"loadFailures", stream.loadFailures}, {"allocationFailures", stream.allocationFailures},
            {"allocationBudgetDeferrals", stream.allocationBudgetDeferrals},
            {"requestOverflows", stream.requestOverflows}});
        if (!stream.wantedRegions.empty() || !stream.publishedRegions.empty() || stream.regionPublicationRevision != 0) {
            result["streaming"].back()["regionSelection"] = {
                {"wantedRegions", stream.wantedRegions}, {"publishedRegions", stream.publishedRegions},
                {"pinnedTerminalPages", stream.pinnedTerminalPages}, {"pinnedTerminalBytes", stream.pinnedTerminalBytes},
                {"committedTerminalPages", stream.committedTerminalPages}, {"committedTerminalBytes", stream.committedTerminalBytes},
                {"publicationRevision", stream.regionPublicationRevision}};
        }
    }
    return result;
}

Json comparisonIdentity(const Json& stats)
{
    Json identity = Json::array();
    for (const auto& stream : stats.at("streaming")) {
        identity.push_back({{"assetPath", stream.at("assetPath")}, {"generation", stream.at("generation")},
            {"source", stream.at("diagnosticSourceIdentity")}, {"textures", stream.at("textureSemanticIdentitySha256")},
            {"topology", stream.at("originalTopologyHash")}, {"primitives", stream.at("primitiveMetadataHash")}});
    }
    return identity;
}

class VirtualShadowMapAcceptanceTest final : public RHITest {
public:
    VirtualShadowMapAcceptanceTest() { name = "virtual_shadow_map_acceptance"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        const char* requested = std::getenv("METALLIC_VSM_ACCEPTANCE_CASES");
        if (!requested || !*requested) { return RHITestResult::skip("Set METALLIC_VSM_ACCEPTANCE_CASES to an explicit acceptance manifest"); }
        const auto directory = std::filesystem::absolute(context.outputDirectory);
        std::filesystem::create_directories(directory);
        Json report{{"protocol", "virtual-shadow-map-acceptance-v2"}, {"status", "running"},
            {"validation", context.enableValidation}, {"cases", Json::array()}};
        const auto save = [&]() { std::ofstream(directory / "VirtualShadowMapAcceptance.json") << report.dump(2) << '\n'; };
        bench::ValidationRecorder validation;
        struct ShaderDebugScope
        {
            std::optional<SlangShaderDebugMode> previous;
            ~ShaderDebugScope() { if (previous) { setSlangShaderDebugMode(*previous); } }
        } shaderDebug;
        try {
            const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
            const auto manifestPath = std::filesystem::absolute(requested);
            std::ifstream manifestFile(manifestPath);
            const Json manifest = Json::parse(manifestFile);
            report["manifest"] = manifest;
            requireAcceptance(manifest.at("version").get<uint32_t>() == 1, "Unsupported manifest version");
            const std::string mode = manifest.at("mode");
            requireAcceptance(mode == "diagnostic" || mode == "timing", "Mode must be diagnostic or timing");
            std::optional<uint32_t> nsightTraceFrame;
            if (manifest.contains("nsightTraceFrame")) {
                const auto& frame = manifest.at("nsightTraceFrame");
                requireAcceptance(mode == "diagnostic" && !context.enableValidation &&
                    frame.is_number_unsigned() && frame.get<uint64_t>() > 0 && frame.get<uint64_t>() < 16384,
                    "Nsight trace requires diagnostic mode, validation disabled and a positive frame index");
                nsightTraceFrame = frame.get<uint32_t>();
                shaderDebug.previous = slangShaderDebugMode();
                setSlangShaderDebugMode(SlangShaderDebugMode::CaptureSymbols);
                requireAcceptance(slangShaderOptimizationLevel(SlangShaderDesc{}) == SlangShaderOptimizationLevel::O1,
                    "Nsight trace requires optimized O1 capture symbols");
                report["shaderDebugMode"] = "capture";
                report["shaderOptimization"] = "O1";
                report["diagnostic"] = true;
            }
            // SDK traces retain ordinary frame commands without diagnostic GPU readbacks.
            const bool diagnostic = mode == "diagnostic" && !nsightTraceFrame;
            requireAcceptance(diagnostic || !context.enableValidation, "Ordinary timings must disable validation");
            report["mode"] = mode; report["performanceEligible"] = !diagnostic && !nsightTraceFrame && !context.enableValidation;
            report["timingScope"] = "Completed production graph GPU timestamps; preview serializes each submitted frame";
            report["memoryScope"] = "Device live allocations after submission completion; driver heap usage includes other processes";
            report["extentMeasurement"] = "Diagnostic reads each VBuffer depth descriptor; timing reads every frame's CPU execution snapshot. Snapshots add CPU collection work without changing GPU commands, scheduling or resource lifetimes; no post-warmup GPU samples are excluded.";
            report["statisticalUnit"] = "Independent process/run; frames describe this run and are not independent A/B samples";
            requireAcceptance(manifest.at("cases").is_array() && manifest.at("cases").size() == 1,
                "Acceptance requires one scene/device per process; run each named case manifest separately");
            std::map<std::string, bool> caseIds;
            for (const auto& spec : manifest.at("cases")) {
                const std::string id = spec.at("id");
                requireAcceptance(caseIds.emplace(id, true).second, "Duplicate acceptance case id: " + id);
                requireAcceptance(!id.empty() && std::filesystem::path(id).filename() == std::filesystem::path(id) &&
                    id != "." && id != "..", "Case id must be one filename component");
                const uint32_t frames = spec.value("frames", manifest.value("frames", 512u));
                const uint32_t warmup = spec.value("warmupFrames", manifest.value("warmupFrames", 16u));
                requireAcceptance(frames > warmup && frames <= 16384, "Invalid frame budget");
                const auto start = spec.find("shadowStartFrame");
                requireAcceptance(start == spec.end() || (start->is_number_unsigned() && start->get<uint64_t>() < warmup),
                    "Shadow start must leave at least one shadow warmup frame");
                const auto shadowStart = spec.value("shadowStartFrame", 0u);
                const auto comparisons = spec.value("comparisonFrames", std::vector<uint32_t>{});
                const auto captures = spec.value("captureFrames", std::vector<uint32_t>{});
                const bool captureCloudView = spec.value("captureCloudView", false);
                const auto fixedEnvironmentStep = spec.find("environmentFixedStepSeconds");
                if (fixedEnvironmentStep != spec.end()) {
                    requireAcceptance(fixedEnvironmentStep->is_number(), "environmentFixedStepSeconds must be numeric");
                    const double seconds = fixedEnvironmentStep->get<double>();
                    requireAcceptance(std::isfinite(seconds) && seconds > 0.0 && seconds <= 1e12 / frames,
                        "environmentFixedStepSeconds must be positive and keep elapsed time in range");
                }
                const bool captureDepthAtlas = spec.value("captureDepthAtlas", false);
                const bool compareCoarseInteriorClip = spec.value("compareCoarseInteriorClip", false);
                const bool fineWorldLODError = spec.contains("compareShadowLODFineWorldErrorTexels");
                const bool worldLODError = fineWorldLODError || spec.contains("compareShadowLODWorldErrorTexels");
                const char* lodErrorField = fineWorldLODError ? "compareShadowLODFineWorldErrorTexels" :
                    worldLODError ? "compareShadowLODWorldErrorTexels" : "compareShadowLODErrorTexels";
                const bool compareLODError = spec.contains(lodErrorField);
                requireAcceptance(!compareLODError || (!compareCoarseInteriorClip && !spec.contains("compareShadowProperty") &&
                    !(worldLODError && spec.contains("compareShadowLODErrorTexels")) &&
                    !(fineWorldLODError && spec.contains("compareShadowLODWorldErrorTexels")) && spec.at(lodErrorField).is_number()),
                    "Select a single numeric shadow LOD error comparison");
                const std::string comparisonProperty = spec.value("compareShadowProperty",
                    std::string(fineWorldLODError ? "shadowLODFineWorldErrorTexels" : worldLODError ? "shadowLODWorldErrorTexels" :
                        compareLODError ? "shadowLODErrorTexels" : compareCoarseInteriorClip ? "benchmarkCoarseInteriorClip" : ""));
                const char* pairField = compareCoarseInteriorClip ? "coarseInteriorClipPair" : "shadowPropertyPair";
                requireAcceptance(!spec.contains("compareShadowProperty") || (!compareCoarseInteriorClip && !comparisonProperty.empty()),
                    "Select one nonempty Shadows comparison property");
                const auto receiverCoverageFrames = spec.value("receiverCoverageFrames", std::vector<uint32_t>{});
                const auto streamingEvidenceFrames = spec.value("streamingEvidenceFrames", std::vector<uint32_t>{});
                const bool enableStreamline = spec.value("enableStreamline", false);
                const bool requireNoRayCapabilities = spec.value("requireNoRayCapabilities", !enableStreamline);
                const bool synchronizationValidation = spec.value("synchronizationValidation",
                    manifest.value("synchronizationValidation", context.enableValidation));
                requireAcceptance(!synchronizationValidation || context.enableValidation,
                    "Synchronization validation requires validation to be enabled");
                requireAcceptance(diagnostic || (comparisons.empty() && captures.empty()), "Timing mode forbids diagnostic captures");
                requireAcceptance(!captureCloudView || (diagnostic && !captures.empty()),
                    "CloudView readback requires diagnostic mode and explicit captureFrames");
                requireAcceptance(!captureDepthAtlas || (diagnostic && !captures.empty()),
                    "Depth atlas readback requires diagnostic mode and explicit captureFrames");
                requireAcceptance(comparisonProperty.empty() || (captureDepthAtlas && comparisons.empty()),
                    "Same-frame Shadows comparison requires diagnostic atlas captures without extra replay frames");
                requireAcceptance(streamingEvidenceFrames.empty() || (diagnostic && std::is_sorted(streamingEvidenceFrames.begin(), streamingEvidenceFrames.end()) &&
                    std::adjacent_find(streamingEvidenceFrames.begin(), streamingEvidenceFrames.end()) == streamingEvidenceFrames.end() &&
                    streamingEvidenceFrames.back() < frames), "Streaming evidence requires diagnostic mode and unique, ordered, in-range frames");
                requireAcceptance(!nsightTraceFrame || (*nsightTraceFrame >= warmup && *nsightTraceFrame < frames),
                    "Nsight trace frame must follow warmup and be within the run");
                for (const auto frame : comparisons) { requireAcceptance(frame >= warmup && frame < frames, "Comparison frame outside post-warmup range"); }
                for (const auto frame : captures) { requireAcceptance(frame < frames, "Capture frame outside run"); }
                report["cases"].push_back({{"id", id}, {"status", "running"}, {"spec", spec},
                    {"frames", Json::array()}, {"comparisons", Json::array()}, {"captures", Json::array()}});
                auto& output = report["cases"].back();
                if (nsightTraceFrame) {
                    output["sdkTrace"] = {{"frame", *nsightTraceFrame}, {"frames", 1},
                        {"complete", false}, {"artifactVerified", false}};
                }
                output["synchronizationValidation"] = synchronizationValidation;
                output["requireNoRayCapabilities"] = requireNoRayCapabilities;
                output["enableStreamline"] = enableStreamline;
                output["rayCapabilityContract"] = requireNoRayCapabilities ? "RayQuery and RTAS capabilities must be disabled" :
                    "Capabilities are reported; Streamline can require RayQuery/RTAS. RHI RayTracing and CLAS allocations must remain zero.";
                save();
                RenderGraph graph;
                std::string log;
                const auto graphPath = manifestPath.parent_path() / spec.at("graph").get<std::string>();
                std::filesystem::path scenePath;
                if (const auto sampleId = spec.find("builtInSample"); sampleId != spec.end()) {
                    RenderSampleLoadResult sample;
                    requireAcceptance(loadBuiltInRenderSample(sampleId->get<std::string>(), sample, log), log);
                    requireAcceptance(std::filesystem::equivalent(graphPath, sample.graphFilePath),
                        "Acceptance graph path must match the built-in sample's registered graph");
                    graph = std::move(sample.graph);
                    scenePath = root / sample.desc.scenePath;
                    output["builtInSample"] = sample.desc.id;
                } else {
                    requireAcceptance(loadRenderGraphFromFile(graphPath, graph, log), log);
                }
                if (!spec.at("scene").is_null()) { scenePath = root / spec.at("scene").get<std::string>(); }
                output["resolvedScene"] = scenePath.generic_string();
                if (const auto debugView = spec.find("deferredDebugView"); debugView != spec.end()) {
                    const auto* deferred = graph.findNode("Deferred");
                    requireAcceptance(diagnostic && deferred && deferred->type == "VisibilityBufferDeferredPass",
                        "Deferred debug override requires a diagnostic visibility-buffer case");
                    auto properties = deferred->properties;
                    properties["debugView"] = debugView->get<std::string>();
                    graph.setNodeProperties(deferred->id, std::move(properties));
                }
                auto* shadows = graph.findNode("Shadows");
                requireAcceptance(shadows && shadows->type == "VirtualShadowMapLightsPass", "Acceptance requires a production VSM Lights pass named Shadows");
                if (const auto packedCoarse = spec.find("packedCoarseRaster"); packedCoarse != spec.end()) {
                    requireAcceptance(packedCoarse->is_boolean(), "packedCoarseRaster must be a boolean");
                    graph.setNodeRuntimeProperty(shadows->id, "packedCoarseRaster", packedCoarse->get<bool>());
                }
                if (const auto timing = spec.find("benchmarkCoarseRasterTiming"); timing != spec.end()) {
                    requireAcceptance(timing->is_boolean(), "benchmarkCoarseRasterTiming must be a boolean");
                    graph.setNodeRuntimeProperty(shadows->id, "benchmarkCoarseRasterTiming", timing->get<bool>());
                }
                output["coarseRasterTiming"] = shadows->runtimeProperties.value("benchmarkCoarseRasterTiming",
                    shadows->properties.value("benchmarkCoarseRasterTiming", false));
                // Explicit scalar Shadows overrides keep built-in sample graphs for timing arms.
                if (const auto overrides = spec.find("shadowProperties"); overrides != spec.end()) {
                    requireAcceptance(overrides->is_object(), "shadowProperties must be an object");
                    auto properties = shadows->properties;
                    for (const auto& [key, value] : overrides->items()) {
                        requireAcceptance(value.is_boolean() || value.is_number(), "shadowProperties values must be scalar: " + key);
                        properties[key] = value;
                    }
                    graph.setNodeProperties(shadows->id, std::move(properties));
                    shadows = graph.findNode("Shadows");
                    output["shadowPropertyOverrides"] = *overrides;
                }
                if (spec.value("shadowWorkDiagnostics", false)) {
                    requireAcceptance(diagnostic, "Shadow work counters require diagnostic mode");
                    auto properties = shadows->properties;
                    properties["benchmarkGPUWork"] = true;
                    graph.setNodeProperties(shadows->id, std::move(properties));
                }
                const bool cpuProfileDiagnostics = shadows->properties.value("benchmarkCPUProfile", false);
                const bool gpuProfileDiagnostics = shadows->properties.value("benchmarkGPUProfile", false);
                const bool buildSubstageDiagnostics = shadows->properties.value("benchmarkBuildSubstages", false);
                const bool gpuWorkDiagnostics = shadows->properties.value("benchmarkGPUWork", false);
                const bool receiverCoverage = shadows->properties.value("benchmarkReceiverCoverage", false);
                const bool receiverCoverageRecords = shadows->properties.value("benchmarkReceiverCoverageRecords", false);
                requireAcceptance(!receiverCoverageRecords || (receiverCoverage && gpuWorkDiagnostics),
                    "Receiver coverage records require export and GPU work diagnostics");
                requireAcceptance(!receiverCoverage || (diagnostic && !receiverCoverageFrames.empty()),
                    "Receiver coverage export requires diagnostic mode and explicit receiverCoverageFrames");
                requireAcceptance(receiverCoverage || receiverCoverageFrames.empty(), "Receiver coverage frames require export");
                requireAcceptance(std::is_sorted(receiverCoverageFrames.begin(), receiverCoverageFrames.end()) &&
                    std::adjacent_find(receiverCoverageFrames.begin(), receiverCoverageFrames.end()) == receiverCoverageFrames.end() &&
                    (receiverCoverageFrames.empty() || receiverCoverageFrames.back() < frames), "Invalid receiver coverage frame list");
                if (receiverCoverage) {
                    output["receiverCoverageCaptures"] = Json::array();
                    output["receiverCoverageRecords"] = receiverCoverageRecords;
                    report["performanceEligible"] = false;
                    report["receiverCoverageScope"] = "Diagnostic per-pixel writes run every frame when records are enabled; binary readback occurs only on declared frames. No ordinary timing claim.";
                }
                requireAcceptance(!buildSubstageDiagnostics || gpuProfileDiagnostics,
                    "Build substage attribution requires detailed GPU profiling");
                requireAcceptance(!cpuProfileDiagnostics || diagnostic, "CPU profile attribution requires diagnostic mode");
                requireAcceptance(!gpuWorkDiagnostics || diagnostic, "Timing mode forbids GPU workload counters");
                requireAcceptance(!cpuProfileDiagnostics || !gpuProfileDiagnostics,
                    "CPU attribution and detailed GPU profiling must run separately");
                output["cpuProfileDiagnostics"] = cpuProfileDiagnostics;
                report["cpuProfileDiagnostics"] = cpuProfileDiagnostics;
                output["gpuProfileDiagnostics"] = gpuProfileDiagnostics;
                report["gpuProfileDiagnostics"] = gpuProfileDiagnostics;
                output["buildSubstageDiagnostics"] = buildSubstageDiagnostics;
                report["buildSubstageDiagnostics"] = buildSubstageDiagnostics;
                if (buildSubstageDiagnostics) {
                    report["buildSubstageScope"] = "Optional nested timestamps attribute build cost and can perturb scheduling; they must not enter ordinary optimization A/B acceptance. Finalize includes its trailing read/draw barriers.";
                }
                output["gpuWorkDiagnostics"] = gpuWorkDiagnostics;
                report["gpuWorkDiagnostics"] = gpuWorkDiagnostics;
                output["gpuBuildDiagnostics"] = gpuWorkDiagnostics;
                report["gpuBuildDiagnostics"] = gpuWorkDiagnostics;
                if (gpuWorkDiagnostics) {
                    report["performanceEligible"] = false;
                    report["gpuWorkScope"] = "Optional GPU diagnostic counters include shader atomic overhead; timings from this run are not ordinary performance evidence.";
                    report["gpuBuildDiagnosticScope"] = "Build precheck counters and scan-length histograms are diagnostic-only sidecars; they do not change the public statistics or workload layouts and are not ordinary timing evidence.";
                }
                if (cpuProfileDiagnostics) {
                    report["performanceEligible"] = false;
                    report["cpuProfileScope"] = "CPU attribution includes diagnostic clocks and counters; nested sections are inclusive and must not be summed with their children. This is not ordinary performance acceptance.";
                }
                const uint32_t shadowId = shadows->id;
                output["shadowLODSettings"] = {
                    {"enabled", shadows->properties.value("shadowLOD", false)},
                    {"hierarchy", true},
                    {"depthGuard", true},
                    {"smartBias", shadows->properties.value("shadowLODSmartBias", false)},
                    {"smartBiasRefine", true},
                    {"screenRayLength", shadows->properties.value("shadowLODScreenRayLength", 0.015f)},
                    {"errorTexels", shadows->properties.value("shadowLODErrorTexels", 1.0f)},
                    {"worldErrorTexels", shadows->properties.value("shadowLODWorldErrorTexels", VirtualShadowMapSettings{}.shadowLODWorldErrorTexels)},
                    {"fineWorldErrorTexels", shadows->properties.value("shadowLODFineWorldErrorTexels", VirtualShadowMapSettings{}.shadowLODFineWorldErrorTexels)}};
                auto* raster = graph.findNode("VBuffer");
                requireAcceptance(raster && raster->type == "VisibilityBufferPass", "Acceptance requires production VBuffer");
                const uint32_t rasterId = raster->id;
                const bool allowBudgetDeferral = spec.value("allowResidentBudgetDeferral", false);
                const bool requireBudgetDeferral = spec.value("requireResidentBudgetDeferral", allowBudgetDeferral);
                const uint32_t residentPageLimit = allowBudgetDeferral ? raster->properties.value("maxResidentPages", 0u) : 0u;
                const uint64_t residentByteLimit = allowBudgetDeferral ? raster->properties.value("maxResidentBytes", uint64_t(0)) : 0;
                requireAcceptance(!allowBudgetDeferral || residentPageLimit != 0,
                    "Resident budget deferrals require an explicit VBuffer page limit");
                requireAcceptance(!requireBudgetDeferral || allowBudgetDeferral,
                    "Cannot require resident budget deferrals when they are disabled");
                bool observedBudgetDeferral = false;
                const bool worldBinding = raster->properties.value("sceneBinding", std::string("world")) == "world";
                if (diagnostic) { graph.setNodeRuntimeProperty(rasterId, "benchmarkCaptureSemanticSource", true); }
                for (const auto& event : spec.value("events", Json::array())) {
                    requireAcceptance(!event.value("reloadScene", false) || (worldBinding && !scenePath.empty()),
                        "reloadScene requires world scene binding and an explicit scene; asset graph reload is not scene handoff");
                    requireAcceptance(!event.contains("casterTranslations") || (worldBinding && !scenePath.empty() &&
                        event.at("casterTranslations").is_array() && event.at("frame").get<uint32_t>() < frames),
                        "casterTranslations requires a bound world scene, an event array and an in-range frame");
                    requireAcceptance(!event.contains("sunDirection") || ((spec.contains("lighting") || !scenePath.empty()) &&
                        event.at("frame").get<uint32_t>() < frames), "sunDirection requires a world sun and an in-range frame");
                }
                requireAcceptance(!shadows->properties.value("forceRedraw", false), "Acceptance begins with ordinary caching");
                const std::string displayOutput = spec.value("output", std::string("FinalBlit.color"));
                const std::string comparisonOutput = spec.value("comparisonOutput", std::string("Deferred.color"));
                graph.markOutput(displayOutput);
                if (!comparisons.empty() || (diagnostic && !captures.empty())) { graph.markOutput(comparisonOutput); }
                const auto cloudFarShadow = spec.find("cloudFarShadowVoxelCache");
                const auto cloudAmortizedUpdates = spec.find("cloudFarShadowAmortizedUpdates");
                const auto cloudVoxelTraceMode = spec.find("cloudVoxelTraceMode");
                const auto cloudTemporal = spec.find("cloudTemporalReconstruction");
                const auto cloudSplitIntegration = spec.find("cloudSplitNearFarIntegration");
                const auto cloudDisableHistory = spec.find("cloudDisableHistory");
                const bool configureCloudView = cloudFarShadow != spec.end() || cloudAmortizedUpdates != spec.end() ||
                    cloudVoxelTraceMode != spec.end() || cloudTemporal != spec.end() || cloudDisableHistory != spec.end() ||
                    cloudSplitIntegration != spec.end();
                if (captureCloudView || configureCloudView) {
                    const auto* clouds = graph.findNode("CloudView");
                    requireAcceptance(clouds && clouds->type == "VolumetricCloudViewPass", "Missing CloudView pass");
                    auto properties = clouds->properties;
                    if (cloudFarShadow != spec.end()) {
                        requireAcceptance(cloudFarShadow->is_boolean(), "cloudFarShadowVoxelCache must be boolean");
                        properties["farShadowVoxelCache"] = *cloudFarShadow;
                    }
                    if (cloudAmortizedUpdates != spec.end()) {
                        requireAcceptance(cloudAmortizedUpdates->is_boolean(), "cloudFarShadowAmortizedUpdates must be boolean");
                        properties["farShadowAmortizedUpdates"] = *cloudAmortizedUpdates;
                    }
                    if (cloudVoxelTraceMode != spec.end()) {
                        requireAcceptance(cloudVoxelTraceMode->is_string(), "cloudVoxelTraceMode must be a string");
                        properties["voxelTraceMode"] = *cloudVoxelTraceMode;
                    }
                    if (cloudTemporal != spec.end()) {
                        requireAcceptance(cloudTemporal->is_boolean(), "cloudTemporalReconstruction must be boolean");
                        properties["temporalReconstruction"] = *cloudTemporal;
                    }
                    if (cloudSplitIntegration != spec.end()) {
                        requireAcceptance(cloudSplitIntegration->is_boolean(), "cloudSplitNearFarIntegration must be boolean");
                        properties["splitNearFarIntegration"] = *cloudSplitIntegration;
                    }
                    if (cloudDisableHistory != spec.end()) {
                        requireAcceptance(cloudDisableHistory->is_boolean(), "cloudDisableHistory must be boolean");
                        properties["benchmarkDisableHistory"] = *cloudDisableHistory;
                    }
                    if (configureCloudView) {
                        requireAcceptance(graph.setNodeProperties(clouds->id, std::move(properties)),
                            "Failed to configure CloudView options");
                    }
                    if (captureCloudView) {
                        for (const auto& image : kCloudViewOutputs) {
                            requireAcceptance(graph.markOutput(image.name), "Failed to retain CloudView image");
                        }
                    }
                }
                std::optional<uint32_t> referenceId;
                if (!comparisonProperty.empty()) {
                    // Both passes consume the very same VBuffer and streaming publication on every frame.
                    // Separate VSM caches retain the complete history, including stale physical atlas slots.
                    auto runtimeProperties = shadows->runtimeProperties;
                    requireAcceptance(!compareCoarseInteriorClip || runtimeProperties.value("packedCoarseRaster", shadows->properties.value("packedCoarseRaster", false)),
                        "Coarse clip comparison requires packed directional coarse raster");
                    auto armProperties = shadows->properties;
                    const bool useDefaultGroupLOD = comparisonProperty == "benchmarkDirectBuildGroupLOD" &&
                        !armProperties.contains(comparisonProperty) && VirtualShadowMapSettings{}.directBuildGroupLOD;
                    Json baseline = false, candidate = true;
                    if (compareLODError) {
                        const auto defaults = VirtualShadowMapSettings{};
                        const float defaultError = fineWorldLODError ? defaults.shadowLODFineWorldErrorTexels :
                            worldLODError ? defaults.shadowLODWorldErrorTexels : defaults.shadowLODErrorTexels;
                        const float a = runtimeProperties.value(comparisonProperty, armProperties.value(comparisonProperty, defaultError));
                        const float b = spec.at(lodErrorField).get<float>();
                        requireAcceptance(runtimeProperties.value("shadowLOD", armProperties.value("shadowLOD", false)) &&
                            std::isfinite(a) && std::isfinite(b) && a >= 0.f && b >= 0.f && a != b,
                            "Shadow LOD quality comparison requires enabled shadow LOD and distinct finite nonnegative errors");
                        baseline = a;
                        candidate = b;
                        output["shadowLODComparison"] = {{"baseline", a}, {"candidate", b}};
                        output["shadowLODSettings"][fineWorldLODError ? "fineWorldErrorTexels" :
                            worldLODError ? "worldErrorTexels" : "errorTexels"] = b;
                    } else {
                        requireAcceptance(compareCoarseInteriorClip || useDefaultGroupLOD ||
                            (armProperties.contains(comparisonProperty) && armProperties.at(comparisonProperty).is_boolean()),
                            "Declare the boolean Shadows comparison property in the input graph: " + comparisonProperty);
                    }
                    runtimeProperties.erase(comparisonProperty);
                    graph.setNodeRuntimeProperties(shadowId, runtimeProperties);
                    if (!useDefaultGroupLOD) { armProperties[comparisonProperty] = candidate; }
                    graph.setNodeProperties(shadowId, armProperties);
                    armProperties[comparisonProperty] = baseline;
                    auto* reference = graph.addNode(shadows->type, "ShadowsReference", std::move(armProperties));
                    requireAcceptance(reference != nullptr, "Create reference VSM pass");
                    referenceId = reference->id;
                    graph.setNodeRuntimeProperties(*referenceId, std::move(runtimeProperties));
                    const auto edges = graph.edges();
                    for (const auto& edge : edges) {
                        if (edge.dstPass == "Shadows") {
                            requireAcceptance(graph.addEdge(makeRenderGraphFieldName(edge.srcPass, edge.srcField),
                                makeRenderGraphFieldName("ShadowsReference", edge.dstField)) != nullptr, "Connect reference VSM input");
                        }
                    }
                    requireAcceptance(graph.markOutput("ShadowsReference.shadows"), "Keep reference VSM output");
                }
                output["resolvedGraph"] = Json::parse(serializeRenderGraphToString(graph));
                std::vector<std::unique_ptr<scene::SceneDocument>> documents;
                RenderView view;
                RenderGraphPreviewRenderer preview;
                VSMAcceptanceReceipt receipt;
                receipt.compareShadowPasses = referenceId.has_value();
                receipt.compareSingleScanLOD = comparisonProperty == "benchmarkSingleScanStreamLOD";
                receipt.compareDirectBuildLOD = comparisonProperty == "benchmarkDirectBuildGroupLOD";
                receipt.compareWorldError = comparisonProperty == "shadowLODWorldErrorTexels" ||
                    comparisonProperty == "shadowLODFineWorldErrorTexels";
                receipt.collectGPUWork = gpuWorkDiagnostics;
                receipt.captureCacheDiagnostics = spec.value("captureCacheDiagnostics", false);
                requireAcceptance(!receipt.captureCacheDiagnostics || diagnostic, "Cache readback requires diagnostic mode");
                receipt.receiverCoverageRecords = receiverCoverageRecords;
                receipt.hdrOutput = comparisonOutput;
                receipt.hdrPass = comparisonOutput.substr(0, comparisonOutput.rfind('.'));
                struct ReceiptLifetimeScope
                {
                    RenderGraphPreviewRenderer& preview;
                    ~ReceiptLifetimeScope()
                    {
                        preview.setDebugObserver(nullptr);
                        // A failed render can leave an accepted submission prefix.
                        // Receipt buffers must retire while the preview device lives.
                        if (auto* device = preview.subsystemHost()->device()) { (void)device->waitIdle(); }
                    }
                } receiptLifetime{preview};
                requireAcceptance(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                    {.initialDecodeTimeoutMilliseconds = 10000}, log), log);
                uint32_t width = spec.at("width"), height = spec.at("height");
                uint32_t renderWidth = spec.value("renderWidth", width), renderHeight = spec.value("renderHeight", height);
                requireAcceptance(view.setRenderResolution(renderWidth, renderHeight), "Invalid render dimensions");
                Json camera = spec.contains("camera") ? spec.at("camera") : graph.viewProperties().at("camera");
                requireAcceptance(view.setCameraProperties(camera), "Invalid camera");
                const bool temporalJitter = spec.value("temporalJitter", graph.viewProperties().value("temporalJitter", false));
                requireAcceptance(comparisons.empty() || !temporalJitter,
                    "Exact cache comparisons require an explicitly unjittered diagnostic workload");
                view.setTemporalJitter(temporalJitter);
                output["temporalJitter"] = temporalJitter;
                preview.bindRenderView(&view);
                environment::WorldEnvironment world;
                const auto loadScene = [&]() {
                    if (scenePath.empty()) { preview.bindRuntimeScene(nullptr); return; }
                    auto document = std::make_unique<scene::SceneDocument>();
                    requireAcceptance(spec.value("metadataOnly", false) ? document->loadStreamMetadata(scenePath) : document->load(scenePath),
                        "Acceptance scene load: " + scenePath.string());
                    requireAcceptance(document->documentWarning().empty(), document->documentWarning());
                    world = document->worldEnvironment();
                    preview.bindRuntimeScene(document.get());
                    preview.setEnvironment(document->environment());
                    auto lighting = document->lighting(); lighting.autoExposure.enabled = false;
                    lighting.exposureEV100 = spec.value("exposureEV100", 0.0f);
                    requireAcceptance(preview.setLighting(lighting), "Invalid scene lighting");
                    documents.push_back(std::move(document));
                };
                const auto setLighting = [&]() {
                    if (spec.contains("environment")) {
                        const auto& env = spec.at("environment");
                        preview.setEnvironment({.enabled = env.value("enabled", true),
                            .path = root / env.value("path", std::string{}), .intensity = env.value("intensity", 1.0f),
                            .rotationDegrees = env.value("rotationDegrees", 0.0f), .visible = env.value("visible", false)});
                    }
                    if (spec.contains("lighting")) {
                        const auto& sun = spec.at("lighting").at("sun");
                        const auto direction = sun.at("direction").get<std::array<float, 3>>();
                        const auto color = sun.value("color", std::array<float, 3>{1, 1, 1});
                        world = {};
                        world.sun.enabled = true; world.sun.direction = {direction[0], direction[1], direction[2]};
                        world.sun.color = {color[0], color[1], color[2]}; world.sun.illuminance = sun.at("illuminance");
                        world.sun.angularRadius = sun.value("angularRadius", 0.00465f);
                        requireAcceptance(preview.setWorldEnvironment(world), "Invalid acceptance sun");
                    }
                };
                loadScene(); setLighting();
                requireAcceptance(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false, synchronizationValidation,
                    validation.sink(), enableStreamline), "Initialize acceptance preview");
                if (fixedEnvironmentStep != spec.end()) {
                    preview.subsystemHost()->setFixedEnvironmentStepSeconds(fixedEnvironmentStep->get<double>());
                }
                if (diagnostic) { preview.setDebugObserver(&receipt); }
                preview.setRawReadbackEnabled(true);
                Json previousSceneIdentity;
                uint32_t actualRenderWidth = 0, actualRenderHeight = 0;
                bool noRayCapabilities = true, noRayTracingAllocations = true;
                for (uint32_t frame = 0; frame < frames; ++frame) {
                    bool sceneHandoff = false;
                    Json movedCasters;
                    for (const auto& event : spec.value("events", Json::array())) {
                        if (event.at("frame").get<uint32_t>() != frame) { continue; }
                        if (event.contains("width") || event.contains("height")) {
                            width = event.value("width", width); height = event.value("height", height);
                            renderWidth = event.value("renderWidth", width); renderHeight = event.value("renderHeight", height);
                            requireAcceptance(view.setRenderResolution(renderWidth, renderHeight), "Invalid resize dimensions");
                        }
                        if (event.contains("camera")) { camera = event.at("camera"); }
                        if (event.value("cameraCut", false)) { view.cameraCut(); }
                        if (event.contains("packedCoarseRaster")) {
                            const bool packedCoarse = event.at("packedCoarseRaster").get<bool>();
                            requireAcceptance(comparisonProperty != "packedCoarseRaster", "Route overrides the paired packedCoarseRaster property");
                            requireAcceptance(!compareCoarseInteriorClip || packedCoarse,
                                "Coarse clip comparison requires packed coarse raster throughout the route");
                            graph.setNodeRuntimeProperty(shadowId, "packedCoarseRaster", packedCoarse);
                            if (referenceId) { graph.setNodeRuntimeProperty(*referenceId, "packedCoarseRaster", packedCoarse); }
                        }
                        if (event.contains("forceShadowRedraw")) {
                            requireAcceptance(comparisonProperty != "forceRedraw", "Route overrides the paired forceRedraw property");
                            graph.setNodeRuntimeProperty(shadowId, "forceRedraw", event.at("forceShadowRedraw").get<bool>());
                            if (referenceId) { graph.setNodeRuntimeProperty(*referenceId, "forceRedraw", event.at("forceShadowRedraw").get<bool>()); }
                        }
                        if (event.value("reloadScene", false)) { loadScene(); setLighting(); graph.markDirty(); sceneHandoff = true; }
                        if (event.contains("sunDirection")) {
                            const auto direction = event.at("sunDirection").get<std::array<float, 3>>();
                            const float3 target{direction[0], direction[1], direction[2]};
                            if (world.sun.direction.x != target.x || world.sun.direction.y != target.y || world.sun.direction.z != target.z) {
                                world.sun.direction = target;
                                requireAcceptance(preview.setWorldEnvironment(world), "Invalid acceptance sun direction");
                            }
                        }
                        if (event.contains("casterTranslations")) {
                            auto& doc = *documents.back();
                            for (const auto& edit : event.at("casterTranslations")) {
                                const auto name = edit.at("name").get<std::string>();
                                const auto& nodes = doc.nodes();
                                const auto matches = [&](const auto& node) { return node.meshIndex >= 0 && node.name == name; };
                                const auto it = std::find_if(nodes.begin(), nodes.end(), matches);
                                requireAcceptance(it != nodes.end() && std::none_of(it + 1, nodes.end(), matches),
                                    "Expected one mesh node named " + name);
                                const int32_t nodeIndex = static_cast<int32_t>(it - nodes.begin());
                                const auto target = edit.at("translation").get<std::array<float, 3>>();
                                auto local = it->localMatrix;
                                local.SetTranslation(float3(target[0], target[1], target[2]));
                                requireAcceptance(doc.setNodeLocalMatrix(nodeIndex, local), "Move acceptance caster " + name);
                                const auto& world = doc.nodes()[nodeIndex].worldMatrix;
                                movedCasters.push_back({{"name", name}, {"nodeIndex", nodeIndex}, {"translation", target},
                                    {"worldTranslation", {world.a[12], world.a[13], world.a[14]}}});
                            }
                        }
                    }
                    Json currentCamera = camera;
                    if (spec.contains("cameraMotion")) {
                        const auto& motion = spec.at("cameraMotion");
                        const uint32_t axis = motion.value("axis", 0u);
                        const double period = motion.value("period", 128.0);
                        requireAcceptance(axis < 3 && period > 0, "Invalid camera motion");
                        const double delta = motion.at("amplitude").get<double>() * std::sin(2 * std::numbers::pi * frame / period);
                        currentCamera["eye"][axis] = camera.at("eye").at(axis).get<double>() + delta;
                        currentCamera["center"][axis] = camera.at("center").at(axis).get<double>() + delta;
                    }
                    requireAcceptance(view.setCameraProperties(currentCamera), "Invalid frame camera");
                    // Let streaming refine the visible geometry before seeding SMRT history and page feedback.
                    if (shadowStart && (frame == 0 || frame == shadowStart)) {
                        requireAcceptance(!referenceId && !receiverCoverage &&
                            graph.setNodeRuntimeProperty(shadowId, "debugDisableShadows", frame < shadowStart),
                            "Delayed shadow start requires a single Shadows pass without coverage export");
                    }
                    if (spec.contains("freezeStreamingFrame") && frame == spec.at("freezeStreamingFrame").get<uint32_t>()) {
                        graph.setNodeRuntimeProperty(rasterId, "benchmarkFreezeStreaming", true);
                    }
                    validation.phase(id + "/" + std::to_string(frame));
                    const bool capture = std::find(captures.begin(), captures.end(), frame) != captures.end();
                    receipt.captureImages = diagnostic && capture;
                    receipt.captureDepthAtlas = captureDepthAtlas && capture;
                    if (receipt.captureDepthAtlas) {
                        requireAcceptance(graph.setNodeRuntimeProperty(shadowId, "benchmarkDepthAtlas", true),
                            "Enable VSM depth atlas readback");
                        if (referenceId) {
                            graph.setNodeRuntimeProperty(*referenceId, "benchmarkDepthAtlas", true);
                            graph.setNodeRuntimeProperty(*referenceId, "benchmarkCoarseClipInputs", true);
                            graph.setNodeRuntimeProperty(shadowId, "benchmarkCoarseClipInputs", true);
                            if (receipt.compareDirectBuildLOD) {
                                graph.setNodeRuntimeProperty(*referenceId, "benchmarkFineWorkInputs", true);
                                graph.setNodeRuntimeProperty(shadowId, "benchmarkFineWorkInputs", true);
                            }
                        }
                    }
                    receipt.captureStreamingEvidence = std::binary_search(streamingEvidenceFrames.begin(), streamingEvidenceFrames.end(), frame);
                    receipt.captureReceiverCoverage = receiverCoverage &&
                        std::binary_search(receiverCoverageFrames.begin(), receiverCoverageFrames.end(), frame);
                    receipt.captureHDR = diagnostic && capture;
                    receipt.captureCloudView = captureCloudView && capture;
                    const bool extentSnapshot = !diagnostic;
                    preview.setExecutionCaptureEnabled(extentSnapshot);
                    const auto begin = std::chrono::steady_clock::now();
                    {
                        struct TraceScope
                        {
                            RenderGraphPreviewRenderer& preview;
                            Json& output;
                            bool active = false;
                            ~TraceScope()
                            {
                                if (!active) { return; }
                                try {
                                    // A failed render can leave a submitted prefix; drain before stopping.
                                    if (!preview.subsystemHost()->device()->waitIdle()) {
                                        output["sdkTrace"]["cleanupDrainFailed"] = true;
                                    }
                                    std::string error;
                                    if (!profiling::endExternalNsightGpuTrace(error)) {
                                        output["sdkTrace"]["cleanupError"] = error;
                                    }
                                } catch (...) { /* Preserve the original test failure. */ }
                            }
                        } trace{preview, output};
                        if (nsightTraceFrame && frame == *nsightTraceFrame) {
                            // The previous preview.render drained all submissions before returning.
                            std::string error;
                            requireAcceptance(profiling::beginExternalNsightGpuTrace(error), error);
                            trace.active = true;
                        }
                        requireAcceptance(preview.render(graph, width, height, displayOutput, capture), preview.lastLog());
                        if (trace.active) {
                            // Successful preview.render also drains the captured frame.
                            std::string error;
                            requireAcceptance(profiling::endExternalNsightGpuTrace(error), error);
                            trace.active = false;
                            output["sdkTrace"]["complete"] = true;
                        }
                    }
                    auto row = frameStatistics(preview);
                    if (!movedCasters.is_null()) { row["casterTranslations"] = std::move(movedCasters); }
                    row["frame"] = frame; row["warmup"] = frame < warmup; row["width"] = width; row["height"] = height;
                    if (fixedEnvironmentStep != spec.end()) {
                        row["environmentElapsedSeconds"] = preview.subsystemHost()->world()->environmentElapsedSeconds();
                    }
                    row["requestedRenderWidth"] = renderWidth; row["requestedRenderHeight"] = renderHeight;
                    row["extentSnapshot"] = extentSnapshot;
                    row["timingEligible"] = !nsightTraceFrame && frame >= warmup;
                    if (diagnostic) {
                        actualRenderWidth = receipt.actualRenderWidth;
                        actualRenderHeight = receipt.actualRenderHeight;
                    } else if (extentSnapshot) {
                        const auto snapshot = preview.executionSnapshot();
                        requireAcceptance(snapshot && snapshot->success, "Missing successful execution extent snapshot");
                        const auto depth = std::find_if(snapshot->resources.begin(), snapshot->resources.end(), [](const auto& resource) {
                            return resource.name == "VBuffer.depth" ||
                                std::find(resource.aliases.begin(), resource.aliases.end(), "VBuffer.depth") != resource.aliases.end();
                        });
                        requireAcceptance(depth != snapshot->resources.end() && depth->type == RenderGraphResourceType::Texture2D,
                            "Execution snapshot has no VBuffer depth texture");
                        actualRenderWidth = depth->textureDesc.width;
                        actualRenderHeight = depth->textureDesc.height;
                    }
                    requireAcceptance(actualRenderWidth != 0 && actualRenderHeight != 0, "Missing actual raster extent");
                    row["actualRenderWidth"] = actualRenderWidth; row["actualRenderHeight"] = actualRenderHeight;
                    row["extentObservedThisFrame"] = diagnostic || extentSnapshot;
                    row["wallMs"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                    const auto* device = preview.subsystemHost()->device();
                    const auto& caps = device->capabilities();
                    row["rtCaps"] = {{"rayQuery", caps.rayQuery},
                        {"rayTracingAccelerationStructure", caps.rayTracingAccelerationStructure},
                        {"rayTracingPipeline", caps.rayTracingPipeline},
                        {"clusterAccelerationStructure", caps.clusterAccelerationStructure}};
                    noRayCapabilities &= !caps.rayQuery && !caps.rayTracingAccelerationStructure;
                    row["memory"] = memorySnapshot(*device);
                    if (auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>()) {
                        const auto ready = streamer->sceneReadiness();
                        row["readiness"] = {{"ready", ready.ready}, {"requiredPages", ready.requiredPages}, {"completedPages", ready.completedPages}};
                        requireAcceptance(frame < warmup || ready.ready, "Required scene pages were not ready after warmup");
                    }
                    for (const auto& stream : row["streaming"]) {
                        const bool cappedVBuffer = allowBudgetDeferral && stream["passName"] == "VBuffer";
                        const auto failures = stream["allocationFailures"].get<uint32_t>();
                        const auto deferrals = stream["allocationBudgetDeferrals"].get<uint32_t>();
                        const bool budgetValid = !cappedVBuffer || (stream["maxResidentPages"] == residentPageLimit &&
                            stream["activePages"].get<uint32_t>() <= residentPageLimit &&
                            (residentByteLimit == 0 || (stream["geometryBudgetBytes"] == residentByteLimit &&
                                stream["geometryUsedBytes"].get<uint64_t>() <= residentByteLimit)));
                        if (stream["loadFailures"] != 0 || stream["requestOverflows"] != 0 || !budgetValid ||
                            failures != (cappedVBuffer ? deferrals : 0u)) {
                            output["frames"].push_back(row);
                            requireAcceptance(false, "Streaming failed or overflowed at frame " + std::to_string(frame) +
                                ": " + stream.dump());
                        }
                        observedBudgetDeferral |= cappedVBuffer && deferrals != 0;
                    }
                    if (diagnostic) {
                        row["shadow"] = receipt.shadow();
                        const auto identity = row["shadow"]["header"]["sceneIdentity"];
                        row["sceneHandoff"] = sceneHandoff;
                        requireAcceptance(!sceneHandoff || (!previousSceneIdentity.is_null() && identity != previousSceneIdentity),
                            "Scene handoff did not change the published VSM scene identity");
                        previousSceneIdentity = identity;
                    }
                    if (receipt.captureReceiverCoverage) {
                        auto coverage = receipt.saveReceiverCoverage(directory, id + "-" + std::to_string(frame));
                        coverage["frame"] = frame;
                        output["receiverCoverageCaptures"].push_back(std::move(coverage));
                    }
                    if (receipt.captureStreamingEvidence) { row["streamingEvidence"] = receipt.streamingEvidence(); }
                    output["frames"].push_back(row);
                    noRayTracingAllocations &= row["memory"]["domains"]["RayTracing"]["peakAllocationBytes"] == 0 &&
                        row["memory"]["domains"]["CLAS"]["peakAllocationBytes"] == 0;
                    output["noRayQueryOrRTAS"] = noRayCapabilities;
                    output["noRayTracingAllocations"] = noRayTracingAllocations;
                    requireAcceptance(!requireNoRayCapabilities || noRayCapabilities,
                        "Strict acceptance device unexpectedly enabled RayQuery/RTAS capabilities");
                    requireAcceptance(noRayTracingAllocations, "VSM graph allocated RHI ray tracing or CLAS memory");
                    if (diagnostic) {
                        const auto admitted = row["shadow"]["header"]["admittedCount"].get<uint32_t>();
                        if (frame < shadowStart) {
                            requireAcceptance(admitted == 0, "Light admitted during streaming warmup");
                        } else {
                            requireAcceptance(!spec.value("requireShadow", true) || admitted > 0, "No source admitted for shadows");
                        }
                        requireAcceptance(frame < warmup || !spec.value("requireShadow", true) ||
                            row["shadow"]["totals"][6].get<uint64_t>() > 0, "No visible receiver after warmup");
                        requireAcceptance(row["shadow"]["header"]["budgetDroppedCount"] == 0, "VSM light budget overflow");
                        requireAcceptance(row["shadow"]["totals"][5] == 0 && row["shadow"]["totals"][9] == 0,
                            "VSM work overflow or invalid coarse fallback");
                    }
                    if (capture) {
                        const auto filename = id + "-" + std::to_string(frame) + ".png";
                        requireAcceptance(preview.width() == width && preview.height() == height &&
                            preview.pixels().size() == uint64_t(width) * height,
                            "Presentation capture dimensions differ from the requested output");
                        requireAcceptance(saveRgba8Png(directory / filename, reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                            width, height, log), log);
                        output["captures"].push_back({{"frame", frame}, {"file", filename}, {"rawSha256", hashBytes(preview.readbackBytes())}});
                        if (diagnostic) {
                            auto& captureReceipt = output["captures"].back();
                            captureReceipt["linearHDR"] = receipt.hdr();
                            captureReceipt["depthSha256"] = hashBytes(receipt.read("VBuffer.depth"));
                            captureReceipt["shadowSha256"] = hashBytes(receipt.read("Shadows.shadows"));
                            requireAcceptance(captureReceipt["linearHDR"]["nonfiniteComponents"] == 0, "Nonfinite diagnostic HDR capture");
                            const auto stem = id + "-" + std::to_string(frame);
                            auto& images = captureReceipt["rawImages"];
                            images["Shadows.shadows"] = receipt.saveImage(directory, "Shadows.shadows", stem + "-shadow");
                            images["VBuffer.depth"] = receipt.saveImage(directory, "VBuffer.depth", stem + "-depth");
                            images["VBuffer.visibility"] = receipt.saveImage(directory, "VBuffer.visibility", stem + "-visibility");
                            images[comparisonOutput] = receipt.saveImage(directory, comparisonOutput, stem + "-hdr");
                            if (receipt.captureCloudView) {
                                captureReceipt["executionId"] = row.at("executionId");
                                for (const auto& image : kCloudViewOutputs) {
                                    if (!images.contains(image.name)) {
                                        images[image.name] = receipt.saveImage(directory, image.name, stem + "-" + image.name);
                                    }
                                }
                            }
                            if (receipt.captureDepthAtlas) {
                                images["Shadows.depthAtlas"] = receipt.saveImage(directory, "Shadows.depthAtlas", stem + "-atlas");
                                if (referenceId) {
                                    auto& pair = captureReceipt[pairField];
                                    for (const auto* field : {"depthAtlas", "shadows", "comparisonPages", "comparisonLOD"}) {
                                        pair[field] = receipt.compareBindings(field);
                                    }
                                    if (receipt.compareSingleScanLOD) {
                                        for (const auto* field : {"comparisonLODChanges", "comparisonLODStatistics"}) {
                                            pair[field] = receipt.compareBindings(field);
                                        }
                                    }
                                    if (receipt.compareDirectBuildLOD) { captureReceipt["fineWork"] = receipt.compareFineWork(); }
                                    if (receipt.compareWorldError) { captureReceipt["worldErrorViews"] = receipt.saveWorldErrorViews(directory, stem); }
                                    images["ShadowsReference.depthAtlas"] = receipt.saveImage(directory, "ShadowsReference.depthAtlas", stem + "-reference-atlas");
                                    images["ShadowsReference.shadows"] = receipt.saveImage(directory, "ShadowsReference.shadows", stem + "-reference-shadow");
                                    graph.setNodeRuntimeProperty(*referenceId, "benchmarkDepthAtlas", false);
                                    graph.setNodeRuntimeProperty(*referenceId, "benchmarkCoarseClipInputs", false);
                                    graph.setNodeRuntimeProperty(shadowId, "benchmarkCoarseClipInputs", false);
                                }
                                requireAcceptance(graph.setNodeRuntimeProperty(shadowId, "benchmarkDepthAtlas", false),
                                    "Disable VSM depth atlas readback");
                                receipt.captureDepthAtlas = false;
                            }
                        }
                    }
                    if (std::find(comparisons.begin(), comparisons.end(), frame) != comparisons.end()) {
                        receipt.captureStreamingEvidence = false;
                        receipt.captureImages = true;
                        requireAcceptance(preview.render(graph, width, height, comparisonOutput, true), preview.lastLog());
                        const auto cachedHDR = preview.readbackBytes();
                        const auto cachedHDRReceipt = hdrReceipt(preview);
                        const auto cachedStats = frameStatistics(preview);
                        const auto cachedDepth = receipt.read("VBuffer.depth"), cachedVisibility = receipt.read("VBuffer.visibility");
                        const auto cachedShadows = receipt.read("Shadows.shadows");
                        const auto cachedShadowTotals = receipt.shadow().at("totals");
                        graph.setNodeRuntimeProperty(shadowId, "forceRedraw", true);
                        requireAcceptance(preview.render(graph, width, height, comparisonOutput, true), preview.lastLog());
                        const auto redrawnHDRReceipt = hdrReceipt(preview);
                        const auto redrawnStats = frameStatistics(preview);
                        const auto redrawnDepth = receipt.read("VBuffer.depth"), redrawnVisibility = receipt.read("VBuffer.visibility");
                        const auto redrawnShadows = receipt.read("Shadows.shadows");
                        const auto redrawnShadowTotals = receipt.shadow().at("totals");
                        const bool stable = cachedDepth == redrawnDepth && cachedVisibility == redrawnVisibility &&
                            comparisonIdentity(cachedStats) == comparisonIdentity(redrawnStats);
                        uint64_t changed = 0;
                        if (cachedShadows.size() == redrawnShadows.size()) {
                            for (size_t index = 0; index < cachedShadows.size(); ++index) { changed += cachedShadows[index] != redrawnShadows[index]; }
                        } else { changed = std::max(cachedShadows.size(), redrawnShadows.size()); }
                        output["comparisons"].push_back({{"frame", frame}, {"geometryIdentityStable", stable},
                            {"status", stable ? (changed ? "failed" : "passed") : "incomparable"},
                            {"changedShadowBytes", changed}, {"byteEqual", changed == 0},
                            {"hdrByteEqual", cachedHDR == preview.readbackBytes()},
                            {"cachedHDR", cachedHDRReceipt}, {"redrawnHDR", redrawnHDRReceipt},
                            {"cachedShadowSha256", hashBytes(cachedShadows)}, {"redrawnShadowSha256", hashBytes(redrawnShadows)},
                            {"cachedShadowTotals", cachedShadowTotals}, {"redrawnShadowTotals", redrawnShadowTotals},
                            {"cachedDepthSha256", hashBytes(cachedDepth)}, {"redrawnDepthSha256", hashBytes(redrawnDepth)},
                            {"cachedStreaming", cachedStats["streaming"]}, {"redrawnStreaming", redrawnStats["streaming"]}});
                        graph.setNodeRuntimeProperty(shadowId, "forceRedraw", false);
                        receipt.captureImages = false;
                        requireAcceptance(cachedHDRReceipt["nonfiniteComponents"] == 0 &&
                            redrawnHDRReceipt["nonfiniteComponents"] == 0, "Nonfinite HDR comparison output");
                        requireAcceptance(cachedShadowTotals[5] == 0 && redrawnShadowTotals[5] == 0 &&
                            cachedShadowTotals[9] == 0 && redrawnShadowTotals[9] == 0,
                            "VSM work overflow or invalid coarse fallback during cache comparison");
                        requireAcceptance(!stable || changed == 0, "Cached/forced shadow mismatch with stable geometry inputs");
                    }
                    if (frame % 16 == 0 || frame + 1 == frames) {
                        std::printf("[VSM acceptance] %s %u/%u GPU=%.3fms live=%.1fMiB\n", id.c_str(), frame + 1, frames,
                            row["graphMs"].get<double>(), row["memory"]["liveAllocationBytes"].get<uint64_t>() / 1048576.0);
                        std::fflush(stdout); save();
                    }
                }
                output["noRayQueryOrRTAS"] = noRayCapabilities;
                output["noRayTracingAllocations"] = noRayTracingAllocations;
                output["status"] = "passed";
                if (!comparisons.empty()) {
                    const bool verified = std::any_of(output["comparisons"].begin(), output["comparisons"].end(),
                        [](const Json& value) { return value.at("status") == "passed"; });
                    requireAcceptance(verified, "All cache comparisons were incomparable; no cache equivalence evidence");
                }
                if (referenceId && !compareLODError) {
                    for (const auto& captureReceipt : output.at("captures")) {
                        for (const auto& comparison : captureReceipt.at(pairField)) {
                            requireAcceptance(comparison.at("differingBytes") == 0u, "Same-frame Shadows A/B mismatch for " + comparisonProperty);
                        }
                    }
                }
                requireAcceptance(!requireBudgetDeferral || observedBudgetDeferral,
                    "VBuffer did not exercise resident budget deferral");
                requireAcceptance(!validation.failed(), "Vulkan validation failed");
                save();
            }
            requireAcceptance(!validation.failed(), "Vulkan validation failed during preview cleanup");
            report["status"] = "passed";
            report["validationMessages"] = validation.snapshot();
            save();
            return RHITestResult::pass("Production VSM acceptance completed without RHI ray tracing allocations; see per-case capability contract");
        } catch (const std::exception& exception) {
            report["status"] = "failed"; report["error"] = exception.what();
            if (!report["cases"].empty()) { report["cases"].back()["status"] = "failed"; }
            report["validationMessages"] = validation.snapshot(); save();
            return RHITestResult::fail(exception.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(VirtualShadowMapAcceptanceTest);
} // namespace vsm_acceptance_tests
} // namespace
} // namespace metallic::tests
