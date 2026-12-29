#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/MeshletStreamReferenceCodec.h"
#include "Runtime/Scene/GeometryAttributes.h"
#include "Runtime/Task/TaskSystem.h"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <Windows.h>
#include <psapi.h>
#endif

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace metallic::scene;

struct MemorySample {
    uint64_t privateBytes = 0;
    uint64_t workingSetBytes = 0;
    uint64_t peakPrivateBytes = 0;
    uint64_t peakWorkingSetBytes = 0;
};

MemorySample sampleMemory()
{
    MemorySample sample;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        sample = {counters.PrivateUsage, counters.WorkingSetSize,
            counters.PeakPagefileUsage, counters.PeakWorkingSetSize};
    }
#endif
    return sample;
}

struct MemoryBudget {
#ifdef _WIN32
    HANDLE job = nullptr;
    ~MemoryBudget() { if (job) { CloseHandle(job); } }
#endif
    void apply(uint64_t bytes)
    {
        if (bytes == 0) { return; }
#ifdef _WIN32
        job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limits.ProcessMemoryLimit = static_cast<SIZE_T>(bytes);
        if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                &limits, sizeof(limits)) || !AssignProcessToJobObject(job, GetCurrentProcess())) {
            throw std::runtime_error("Cannot install process commit budget: Windows error " +
                std::to_string(GetLastError()));
        }
#else
        throw std::runtime_error("--memory-mib currently requires Windows Job Objects");
#endif
    }
};

uint64_t parseNumber(std::string_view text)
{
    uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::runtime_error("Invalid non-negative integer: " + std::string(text));
    }
    return value;
}

uint64_t alignedPageBytes(uint64_t bytes)
{
    return (bytes + 255u) & ~uint64_t(255u);
}

// Uses the runtime-validated topology and device payload policy. Terminal roots
// can occur at every LOD; highest-level pages alone are not a complete cut.
Json auditRootCut(const MeshletStreamAsset& asset)
{
    std::vector<uint32_t> instances(asset.primitiveCount(), 0);
    for (const auto& instance : asset.instances()) { ++instances[instance.primitiveIndex]; }
    Json primitives = Json::array(), levels = Json::object();
    uint64_t totalBytes = 0, totalPages = 0, totalClusters = 0, totalTriangles = 0;
    uint64_t lowerLevelBytes = 0, lod0Bytes = 0, instanceGroups = 0, instanceClusters = 0;
    for (uint32_t index = 0; index < asset.primitiveCount(); ++index) {
        if (instances[index] == 0) { continue; }
        const auto& primitive = asset.primitives()[index];
        uint32_t maxLod = 0;
        uint64_t baseTriangles = 0;
        for (uint32_t p = primitive.pageOffset; p < primitive.pageOffset + primitive.pageCount; ++p) {
            const auto& page = asset.pages()[p];
            maxLod = std::max(maxLod, page.lodLevel);
            if (page.lodLevel == 0) { baseTriangles += page.triangleIndexCount / 3u; }
        }
        uint64_t bytes = 0, triangles = 0, clusters = 0, vertices = 0, lowerBytes = 0;
        uint64_t multiClusterPages = 0;
        uint32_t attributes = 0;
        Json rootLevels = Json::object();
        const auto roots = asset.primitiveTerminalGroups(index);
        for (uint32_t id : roots) {
            const auto& group = asset.groups()[id];
            const auto& page = asset.pages()[group.pageIndex];
            const uint64_t size = alignedPageBytes(meshletStreamDevicePayloadSize(page));
            bytes += size;
            triangles += page.triangleIndexCount / 3u;
            vertices += page.vertexCount;
            clusters += group.clusterCount;
            attributes |= page.attributeFlags;
            multiClusterPages += group.clusterCount > 1;
            if (group.lodLevel < maxLod) { lowerBytes += size; }
            if (group.lodLevel == 0) { lod0Bytes += size; }
            for (Json* histogram : {&levels, &rootLevels}) {
                Json& level = (*histogram)[std::to_string(group.lodLevel)];
                if (level.is_null()) { level = Json::object(); }
                for (const auto& [key, value] : std::initializer_list<std::pair<const char*, uint64_t>>{
                        {"pages", 1}, {"bytes", size}, {"clusters", group.clusterCount},
                        {"triangles", page.triangleIndexCount / 3u}}) {
                    level[key] = level.value(key, uint64_t(0)) + value;
                }
            }
        }
        totalBytes += bytes; totalPages += roots.size(); totalClusters += clusters; totalTriangles += triangles;
        lowerLevelBytes += lowerBytes;
        instanceGroups += roots.size() * instances[index];
        instanceClusters += clusters * instances[index];
        primitives.push_back({{"primitive", index}, {"sourcePrimitive", primitive.renderPrimitiveIndex},
            {"material", primitive.materialIndex}, {"instances", instances[index]}, {"maxLod", maxLod},
            {"rootPages", roots.size()}, {"rootBytes", bytes}, {"rootClusters", clusters},
            {"rootTriangles", triangles}, {"rootVertices", vertices}, {"lod0Triangles", baseTriangles},
            {"rootTriangleFraction", baseTriangles ? double(triangles) / baseTriangles : 0.0},
            {"belowMaxLodRootBytes", lowerBytes}, {"multiClusterTerminalPages", multiClusterPages},
            {"attributeFlags", attributes}, {"rootLevels", rootLevels}});
    }
    std::sort(primitives.begin(), primitives.end(), [](const Json& a, const Json& b) {
        if (a["rootBytes"] != b["rootBytes"]) { return a["rootBytes"] > b["rootBytes"]; }
        return a["primitive"] < b["primitive"];
    });
    return {{"scope", "all instantiated primitives, independent of camera and instance visibility"},
        {"topologyValidation", "runtime open validated refinement ownership, ordering and terminal flags"},
        {"byteAccounting", "device payload plus 256-byte allocation alignment; not measured VRAM"},
        {"rootPages", totalPages}, {"rootBytes", totalBytes}, {"rootClusters", totalClusters},
        {"rootTriangles", totalTriangles}, {"rootInstanceGroups", instanceGroups},
        {"rootInstanceClusters", instanceClusters}, {"lod0RootBytes", lod0Bytes},
        {"belowMaxLodRootBytes", lowerLevelBytes}, {"levels", levels}, {"primitivesByRootBytes", primitives},
        {"stopReason", "not serialized in V9; multi-cluster terminals and lower-level roots are probe candidates, not seam/error attribution"}};
}

Json inspectAsset(const MeshletStreamAsset& asset, bool validatePayloads)
{
    Json levels = Json::object();
    uint64_t storedBytes = 0, deviceBytes = 0, clusters = 0, triangles = 0;
    std::vector<uint8_t> scratch;
    for (uint32_t index = 0; index < asset.pageCount(); ++index) {
        const auto& page = asset.pages()[index];
        storedBytes += page.payloadSize;
        deviceBytes += alignedPageBytes(meshletStreamDevicePayloadSize(page));
        clusters += page.clusterCount;
        triangles += page.triangleIndexCount / 3u;
        Json& level = levels[std::to_string(page.lodLevel)];
        if (level.is_null()) { level = Json::object(); }
        for (const auto& [key, value] : std::initializer_list<std::pair<const char*, uint64_t>>{
                {"pages", 1}, {"clusters", page.clusterCount},
                {"triangles", page.triangleIndexCount / 3u},
                {"storedBytes", page.payloadSize}, {"deviceBytes", alignedPageBytes(meshletStreamDevicePayloadSize(page))}}) {
            level[key] = level.value(key, uint64_t(0)) + value;
        }
        if (validatePayloads) {
            std::span<const uint8_t> payload;
            std::string reason;
            if (!decodeMeshletStreamPayloadForDevice(page, asset.pagePayload(index), scratch, payload, reason)) {
                throw std::runtime_error("Payload " + std::to_string(index) + ": " + reason);
            }
            if ((index + 1u) % 16384u == 0u || index + 1u == asset.pageCount()) {
                std::printf("Validated payloads %u/%u\n", index + 1u, asset.pageCount());
                std::fflush(stdout);
            }
        }
    }
    Json terminalPages = Json::array();
    uint64_t terminalBytes = 0;
    for (uint32_t group : asset.terminalGroups()) {
        const auto pageId = asset.groups()[group].pageIndex;
        terminalPages.push_back(pageId);
        terminalBytes += alignedPageBytes(meshletStreamDevicePayloadSize(asset.pages()[pageId]));
    }
    uint64_t terminalInstanceGroups = 0, terminalInstanceClusters = 0, stateBytes = 0;
    Json geometries = Json::array();
    std::vector<uint32_t> instanceCounts(asset.primitiveCount(), 0);
    std::vector<Json> instanceMaterials(asset.primitiveCount(), Json::object());
    for (const auto& instance : asset.instances()) {
        ++instanceCounts[instance.primitiveIndex];
        auto& histogram = instanceMaterials[instance.primitiveIndex];
        const auto material = std::to_string(instance.materialIndex);
        histogram[material] = histogram.value(material, uint64_t(0)) + 1;
        const auto roots = asset.primitiveTerminalGroups(instance.primitiveIndex);
        terminalInstanceGroups += roots.size();
        for (uint32_t root : roots) { terminalInstanceClusters += asset.groups()[root].clusterCount; }
        stateBytes += 32u + uint64_t(asset.primitives()[instance.primitiveIndex].groupCount) * 12u;
    }
    for (uint32_t index = 0; index < asset.primitiveCount(); ++index) {
        const auto& primitive = asset.primitives()[index];
        geometries.push_back({{"primitive", index}, {"sourcePrimitive", primitive.renderPrimitiveIndex},
            {"instances", instanceCounts[index]}, {"instanceMaterials", instanceMaterials[index]}, {"groups", primitive.groupCount},
            {"levels", primitive.lodLevelCount}, {"terminalGroups", asset.primitiveTerminalGroups(index).size()}});
    }
    const uint64_t directoryBytes = asset.primitives().size_bytes() + asset.instances().size_bytes() +
        asset.geometries().size_bytes() + asset.lodLevels().size_bytes() + asset.groups().size_bytes() +
        asset.refinedGroups().size_bytes() + asset.nodes().size_bytes() + asset.pages().size_bytes() +
        asset.pagePayloadOffsets().size_bytes() + asset.assemblies().size_bytes() +
        asset.assemblyParts().size_bytes() + asset.assemblyBoneInfluences().size_bytes() +
        asset.assemblyInstances().size_bytes() + asset.voxelClusters().size_bytes() +
        asset.voxelBricks().size_bytes() + asset.voxelAttributes().size_bytes() +
        asset.voxelInstances().size_bytes();
    return {{"status", "complete"}, {"formatVersion", 9}, {"asset", std::filesystem::absolute(asset.path()).string()},
        {"fileBytes", std::filesystem::file_size(asset.path())}, {"primitives", asset.primitiveCount()},
        {"instances", asset.instanceCount()}, {"groups", asset.groupCount()}, {"pages", asset.pageCount()},
        {"assemblies", asset.assemblyCount()}, {"assemblyParts", asset.assemblyPartCount()},
        {"assemblyBoneInfluences", asset.assemblyBoneInfluenceCount()},
        {"assemblyInstances", asset.assemblyInstanceCount()},
        {"voxelClusters", asset.voxelClusterCount()}, {"voxelBricks", asset.voxelBrickCount()},
        {"voxelAttributes", asset.voxelAttributeCount()}, {"voxelInstances", asset.voxelInstanceCount()},
        {"clustersAllLods", clusters}, {"trianglesAllLods", triangles}, {"levels", levels},
        {"storedPayloadBytes", storedBytes}, {"allPagesDeviceBytesAligned256", deviceBytes},
        {"maxPagePayloadBytes", asset.maxPagePayloadBytes()}, {"directoryBytes", directoryBytes},
        {"runtimeFrontierStateBytes", stateBytes}, {"terminalPages", terminalPages},
        {"terminalPageCount", terminalPages.size()}, {"terminalPageBytesAligned256", terminalBytes},
        {"minimumResidentBytesIncludingOneStreamPage", terminalBytes +
            (terminalPages.size() < asset.pageCount() ? alignedPageBytes(asset.maxPagePayloadBytes()) : 0)},
        {"terminalInstanceGroups", terminalInstanceGroups}, {"terminalInstanceClusters", terminalInstanceClusters},
        {"rootCutAudit", auditRootCut(asset)},
        {"payloadValidation", validatePayloads ? "all-pages" : "not-requested"}, {"geometries", geometries}};
}

Json inspectLodStats(const MeshletLODBuildStats& stats)
{
    const auto differences = [](const MeshletLODAttributeDifferenceStats& value) {
        return Json{{"differentVertices", value.differentVertexCount},
            {"nonFiniteDifferences", value.nonFiniteDifferenceVertexCount},
            {"maxComponentAbsoluteDifference", value.maxComponentAbsoluteDifference},
            {"thresholds", MeshletLODAttributeDifferenceStats::kThresholds},
            {"nonzeroDifferencesAtOrBelowThreshold", value.atOrBelowThresholdCounts}};
    };
    Json depths = Json::array();
    for (const auto& depth : stats.depths) {
        depths.push_back({{"depth", depth.depth}, {"inputGroups", depth.inputGroupCount},
            {"inputClusters", depth.inputClusterCount}, {"inputTriangles", depth.inputTriangleCount},
            {"simplificationAttempts", depth.simplificationAttemptCount},
            {"targetTriangles", depth.targetTriangleCount}, {"simplifiedTriangles", depth.simplifiedTriangleCount},
            {"terminalGroups", depth.terminalGroupCount}, {"terminalClusters", depth.terminalClusterCount},
            {"terminalTriangles", depth.terminalTriangleCount},
            {"emptyResultGroups", depth.emptyResultGroupCount}, {"noReductionGroups", depth.noReductionGroupCount}});
    }
    return {{"comparison", "source vertex versus canonical vertex at exactly equal position; cumulative nonzero difference buckets"},
        {"normalSeamNormalizedComponentTolerance", kMeshletLODNormalSeamTolerance},
        {"sourceVertices", stats.sourceVertexCount}, {"sourceTriangles", stats.sourceTriangleCount},
        {"referencedSourceVertices", stats.referencedSourceVertexCount},
        {"uniqueAttributeVertices", stats.uniqueAttributeVertexCount},
        {"uniquePositions", stats.uniquePositionCount}, {"remappedVertices", stats.remappedVertexCount},
        {"protectedVertices", stats.protectedVertexCount}, {"normalDifferences", differences(stats.normalDifferences)},
        {"uvDifferences", differences(stats.uvDifferences)},
        {"tangentSignDifferentVertices", stats.tangentSignDifferentVertexCount}, {"depths", std::move(depths)}};
}

// Keep the inspection file read-only, including the cook manifest and events.
// The Python position tools send ordered page IDs and validate the shape,
// identity and complete contents of each decoded page before measuring it.
void decodeReferencePages(const std::filesystem::path& path, const std::filesystem::path& output)
{
    MeshletStreamAsset asset;
    std::string reason;
    if (!asset.open(path, reason)) { throw std::runtime_error(reason); }
    std::vector<uint32_t> pages;
    std::string line;
    while (std::getline(std::cin, line)) {
        const uint64_t index = parseNumber(line);
        if (index >= asset.pageCount() || (!pages.empty() && index <= pages.back())) {
            throw std::runtime_error("Expected strictly increasing page IDs within the asset");
        }
        if (asset.pages()[index].compressionMode != uint32_t(MeshletStreamPayloadCompression::Reference)) {
            throw std::runtime_error("Page " + line + " does not use Reference compression");
        }
        pages.push_back(static_cast<uint32_t>(index));
    }
    if (std::cin.bad() || !std::cin.eof() || pages.empty()) {
        throw std::runtime_error("Cannot read the Reference page selection from stdin");
    }
    std::ofstream decoded(output, std::ios::binary | std::ios::noreplace);
    if (!decoded) { throw std::runtime_error("Cannot create " + output.string()); }
    std::vector<uint8_t> bytes;
    decoded.write("POS8REF1", 8);
    const auto count = static_cast<uint32_t>(pages.size());
    decoded.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (uint32_t index : pages) {
        if (!decodeMeshletStreamReferencePage(asset.pagePayload(index), bytes, reason)) {
            throw std::runtime_error("Reference page " + std::to_string(index) + " failed to decode: " + reason);
        }
        if (bytes.size() != asset.pages()[index].uncompressedSize) {
            throw std::runtime_error("Reference page size disagrees with the directory");
        }
        const auto size = static_cast<uint32_t>(bytes.size());
        decoded.write(reinterpret_cast<const char*>(&index), sizeof(index));
        decoded.write(reinterpret_cast<const char*>(&size), sizeof(size));
        decoded.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (!decoded) { throw std::runtime_error("Cannot write Reference page " + std::to_string(index)); }
    }
    decoded.close();
    if (!decoded) { throw std::runtime_error("Cannot finish " + output.string()); }
}

int run(int argc, char** argv)
{
    if (argc >= 2 && std::string_view(argv[1]) == "--decode-reference-pages") {
        if (argc != 4) { throw std::runtime_error("Expected --decode-reference-pages <asset> <new-file>"); }
        decodeReferencePages(argv[2], argv[3]);
        return 0;
    }
    MeshletStreamAssetOfflineBuildDesc desc;
    desc.compressionMode = MeshletStreamPayloadCompression::Reference;
    std::filesystem::path manifestPath;
    uint64_t memoryMiB = 0;
    bool inspectOnly = false, validatePayloads = false, validateAttributes = false;
    bool compactShading = false;
    bool lodDiagnostics = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--inspect") { inspectOnly = true; continue; }
        if (option == "--compact-shading") { compactShading = true; continue; }
        if (option == "--lod-diagnostics") { lodDiagnostics = true; continue; }
        if (option == "--extract-assemblies") { desc.assemblyOptions.autoExtract = true; continue; }
        if (option == "--bake-voxels") { desc.voxelOptions.autoBakeForAssemblies = true; continue; }
        if (option == "--bake-standalone-voxels") { desc.voxelOptions.autoBakeStandalonePrimitives = true; continue; }
        if (option == "--validate-payloads") { validatePayloads = true; continue; }
        if (option == "--validate-attributes") { validateAttributes = true; validatePayloads = true; continue; }
        if (option == "--help") {
            std::puts("MetallicMeshletCook --source file.gltf --output file.meshstream.bin\n"
                "  --report file.json --workers N --memory-mib N\n"
                "  --max-geometries N --checkpoint-interval N --compression reference|none|byte-rle (default: reference)\n"
                "  --extract-assemblies [--assembly-min-instances N] [--assembly-min-parts N] [--assembly-coarse-error F]\n"
                "  --bake-voxels [--bake-standalone-voxels] [--voxel-resolution N] [--voxel-part-resolution N] [--voxel-ultra-far-resolution N] [--voxel-coarse-error F]\n"
                "  --inspect (skip cooking) --validate-payloads (check every page)\n"
                "  --compact-shading (inspect runtime packed normal/tangent sizes; requires --inspect)\n"
                "  --validate-attributes (requires --source; LOD0 topology and all-LOD source attributes; reference precision when compressed)\n"
                "  --lod-diagnostics (record simplification stops and source attribute discontinuities)\n"
                "MetallicMeshletCook --decode-reference-pages <asset> <new-file>\n"
                "  Read strictly increasing decimal page IDs from stdin, one per line. Write a POS8REF1 sample.\n"
                "Exit 2 means a recoverable geometry-budget pause. Zero budgets preserve library defaults.");
            return 0;
        }
        if (++i >= argc) { throw std::runtime_error("Missing value for " + std::string(option)); }
        const std::string_view value(argv[i]);
        if (option == "--source") { desc.sourcePath = argv[i]; }
        else if (option == "--output") { desc.outputPath = argv[i]; }
        else if (option == "--report") { manifestPath = argv[i]; }
        else if (option == "--compression") {
            if (value == "none") { desc.compressionMode = MeshletStreamPayloadCompression::None; }
            else if (value == "byte-rle") { desc.compressionMode = MeshletStreamPayloadCompression::ByteRle; }
            else if (value == "reference") { desc.compressionMode = MeshletStreamPayloadCompression::Reference; }
            else { throw std::runtime_error("Unknown compression"); }
        } else if (option == "--memory-mib") { memoryMiB = parseNumber(value); }
        else if (option == "--workers" || option == "--max-geometries" || option == "--checkpoint-interval") {
            const uint64_t number = parseNumber(value);
            if (number > UINT32_MAX) { throw std::runtime_error("Option exceeds uint32 range"); }
            if (option == "--workers") { desc.meshletOptions.maxWorkers = static_cast<uint32_t>(number); }
            else if (option == "--max-geometries") { desc.maxNewGeometriesPerInvocation = static_cast<uint32_t>(number); }
            else { desc.partialCheckpointGeometryInterval = static_cast<uint32_t>(number); }
        } else if (option == "--assembly-min-instances" || option == "--assembly-min-parts") {
            const uint64_t number = parseNumber(value);
            if (number > UINT32_MAX) { throw std::runtime_error("Option exceeds uint32 range"); }
            desc.assemblyOptions.autoExtract = true;
            if (option == "--assembly-min-instances") { desc.assemblyOptions.minAssemblyInstances = static_cast<uint32_t>(number); }
            else { desc.assemblyOptions.minPartsPerAssembly = static_cast<uint32_t>(number); }
        } else if (option == "--assembly-coarse-error") {
            desc.assemblyOptions.autoExtract = true;
            desc.assemblyOptions.defaultCoarseSwitchError = std::stof(std::string(value));
        } else if (option == "--voxel-resolution") {
            const uint64_t number = parseNumber(value);
            if (number == 0 || number > 160) { throw std::runtime_error("--voxel-resolution must be in [1, 160]"); }
            desc.voxelOptions.autoBakeForAssemblies = true;
            desc.voxelOptions.targetResolution = static_cast<uint32_t>(number);
        } else if (option == "--voxel-part-resolution") {
            const uint64_t number = parseNumber(value);
            if (number > 160) { throw std::runtime_error("--voxel-part-resolution must be in [0, 160]"); }
            desc.voxelOptions.autoBakeForAssemblies = true;
            desc.voxelOptions.autoBakeAssemblyParts = number >= 8;
            desc.voxelOptions.partTargetResolution = static_cast<uint32_t>(number);
        } else if (option == "--voxel-ultra-far-resolution") {
            const uint64_t number = parseNumber(value);
            if (number > 160) { throw std::runtime_error("--voxel-ultra-far-resolution must be in [0, 160]"); }
            desc.voxelOptions.autoBakeForAssemblies = true;
            desc.voxelOptions.ultraFarTargetResolution = static_cast<uint32_t>(number);
        } else if (option == "--voxel-coarse-error") {
            desc.voxelOptions.autoBakeForAssemblies = true;
            desc.voxelOptions.defaultCoarseSwitchError = std::stof(std::string(value));
        } else { throw std::runtime_error("Unknown option " + std::string(option)); }
    }
    if (desc.outputPath.empty() || (!inspectOnly && desc.sourcePath.empty())) {
        throw std::runtime_error("--output and (for cooking) --source are required");
    }
    if (compactShading && (!inspectOnly || validateAttributes)) {
        throw std::runtime_error("--compact-shading requires --inspect and cannot use exact raw attribute validation");
    }
    if (lodDiagnostics && inspectOnly) { throw std::runtime_error("--lod-diagnostics requires cooking"); }
    if (memoryMiB > UINT64_MAX / (1024u * 1024u)) { throw std::runtime_error("Memory budget overflow"); }
    MemoryBudget budget;
    budget.apply(memoryMiB * 1024u * 1024u);
    struct TaskSystemShutdown {
        bool owns = false;
        ~TaskSystemShutdown() { if (owns) { metallic::task::shutdownTaskSystem(); } }
    } taskSystemShutdown;
    if (!inspectOnly) {
        const auto hardwareThreads = std::max(1u, std::thread::hardware_concurrency());
        const auto workers = desc.meshletOptions.maxWorkers != 0 ?
            std::min(desc.meshletOptions.maxWorkers, hardwareThreads) : std::max(1u, hardwareThreads / 2u);
        const auto initialized = metallic::task::initializeTaskSystem({.workerCount = workers});
        if (!initialized) { throw std::runtime_error(initialized.error().message); }
        taskSystemShutdown.owns = true;
    }
    if (manifestPath.empty()) { manifestPath = desc.outputPath.string() + ".json"; }
    if (manifestPath.has_parent_path()) { std::filesystem::create_directories(manifestPath.parent_path()); }
    std::ofstream events(manifestPath.string() + ".events.jsonl", std::ios::app);
    if (!events) { throw std::runtime_error("Cannot open cook events"); }
    const auto started = Clock::now();
    MeshletLODBuildStats lodStats;
    Json lodReports = Json::array();
    if (lodDiagnostics) { desc.meshletOptions.lodStats = &lodStats; }
    desc.progress = [&](const MeshletStreamCookProgress& progress) {
        const auto memory = sampleMemory();
        Json event = {{"phase", progress.phase}, {"sourcePrimitive", progress.sourcePrimitiveIndex},
            {"mesh", progress.meshIndex}, {"primitive", progress.primitiveIndex},
            {"completedGeometries", progress.completedGeometries}, {"vertices", progress.vertices},
            {"triangles", progress.triangles}, {"clusters", progress.clusters}, {"groups", progress.groups},
            {"payloadBytes", progress.payloadBytes}, {"decodeSeconds", progress.decodeSeconds},
            {"buildSeconds", progress.buildSeconds}, {"encodeAndCheckpointSeconds", progress.encodeSeconds},
            {"elapsedSeconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"privateBytes", memory.privateBytes}, {"peakPrivateBytes", memory.peakPrivateBytes},
            {"peakWorkingSetBytes", memory.peakWorkingSetBytes}};
        if (lodDiagnostics && std::string_view(progress.phase) == "complete") {
            event["lodDiagnostics"] = inspectLodStats(lodStats);
            lodReports.push_back({{"sourcePrimitive", progress.sourcePrimitiveIndex},
                {"mesh", progress.meshIndex}, {"primitive", progress.primitiveIndex},
                {"statistics", event["lodDiagnostics"]}});
        }
        events << event.dump() << '\n';
        events.flush();
        std::printf("[%s] geometry=%u mesh=%u triangles=%llu elapsed=%.2fs peakCommit=%.1f MiB\n",
            progress.phase, progress.sourcePrimitiveIndex, progress.meshIndex,
            static_cast<unsigned long long>(progress.triangles),
            std::chrono::duration<double>(Clock::now() - started).count(), memory.peakPrivateBytes / 1048576.0);
        std::fflush(stdout);
    };
    MeshletStreamAssetOfflineBuildStats stats;
    desc.stats = &stats;
    std::string reason;
    if (!inspectOnly && !buildMeshletStreamAssetOffline(desc, reason)) {
        std::fprintf(stderr, "%s\n", reason.c_str());
        return reason.find("paused after geometry budget") != std::string::npos ? 2 : 1;
    }
    MeshletStreamAsset asset;
    if (!asset.open(desc.outputPath, reason)) { throw std::runtime_error(reason); }
    if (!desc.sourcePath.empty() && !asset.isCurrentForSource(desc.sourcePath)) {
        throw std::runtime_error("Cooked asset does not match source dependencies");
    }
    if (compactShading && !asset.compactShadingForDevice(reason)) { throw std::runtime_error(reason); }
    Json report = inspectAsset(asset, validatePayloads);
    report["compactShadingAttributes"] = compactShading;
    report["cookRevision"] = asset.cookRevision();
    if (validateAttributes) {
        if (desc.sourcePath.empty()) { throw std::runtime_error("--validate-attributes requires --source"); }
        std::vector<MeshletStreamAttributeValidation> validation;
        if (!validateMeshletStreamAttributes(asset, desc.sourcePath, validation, reason)) { throw std::runtime_error(reason); }
        const bool referencePrecision = std::any_of(asset.pages().begin(), asset.pages().end(),
            [](const auto& page) { return page.compressionMode == uint32_t(MeshletStreamPayloadCompression::Reference); });
        report["attributeValidation"] = {{"status", referencePrecision ?
            "reference-quantized-source-match" : "exact-source-match"}, {"primitives", Json::array()}};
        for (const auto& p : validation) {
            report["attributeValidation"]["primitives"].push_back({{"sourcePrimitive", p.sourcePrimitive},
                {"sourceVertices", p.sourceVertices}, {"preparedVertices", p.preparedVertices},
                {"lod0Triangles", p.lod0Triangles}, {"verticesAllLods", p.verticesAllLods},
                {"positionBytes", p.positionBytes}, {"normalBytes", p.normalBytes}, {"uvBytes", p.uvBytes},
                {"tangentBytes", p.tangentBytes}, {"triangleBytes", p.triangleBytes}, {"clusterBytes", p.clusterBytes},
                {"negativeTangentVertices", p.negativeTangentVertices}});
        }
    }
    const auto memory = sampleMemory();
    report["source"] = desc.sourcePath.string();
    report["elapsedSecondsThisInvocation"] = std::chrono::duration<double>(Clock::now() - started).count();
    report["processMemoryBudgetBytes"] = memoryMiB * 1024u * 1024u;
    report["peakProcessCommitBytes"] = memory.peakPrivateBytes;
    report["peakWorkingSetBytes"] = memory.peakWorkingSetBytes;
    report["maxWorkers"] = desc.meshletOptions.maxWorkers;
    if (lodDiagnostics) { report["lodDiagnosticsThisInvocation"] = std::move(lodReports); }
    report["sourceRangeReadBytesThisInvocation"] = stats.accessorRangeReadBytes;
    report["maxSourceRangeReadBytesThisInvocation"] = stats.maxAccessorRangeReadBytes;
    report["checkpointsThisInvocation"] = stats.partialCheckpointCount;
    const auto temporary = manifestPath.string() + ".tmp";
    std::ofstream output(temporary);
    output << report.dump(2) << '\n';
    output.close();
    if (!output) { throw std::runtime_error("Cannot write manifest"); }
#ifdef _WIN32
    if (!MoveFileExW(std::filesystem::path(temporary).c_str(), manifestPath.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        throw std::runtime_error("Cannot publish manifest");
    }
#else
    std::filesystem::rename(temporary, manifestPath);
#endif
    std::printf("Completed: geometries=%u instances=%u pages=%u; manifest=%s\n",
        asset.geometryCount(), asset.instanceCount(), asset.pageCount(), manifestPath.string().c_str());
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    try { return run(argc, argv); }
    catch (const std::exception& exception) {
        std::fprintf(stderr, "Cook failed: %s. A published partial checkpoint can be resumed.\n", exception.what());
        return 1;
    }
}
