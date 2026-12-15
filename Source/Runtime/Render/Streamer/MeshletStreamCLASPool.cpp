#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Streamer/MeshletStreamCLAS.h"
#include "Runtime/Render/Streamer/MeshletStreamCompactCLASPool.h"
#include "Runtime/Render/Streamer/MeshletStreamGPUCLASPool.h"

#include "Runtime/Render/Streamer/MeshletStreamResidency.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic::render {
namespace {

uint64_t alignPoolUp(uint64_t value, uint64_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return ((value + alignment - 1u) / alignment) * alignment;
}

Result<> createClasBuffer(
    Device& device,
    uint64_t size,
    BufferUsageBits usage,
    MemoryLocation location,
    std::unique_ptr<Buffer>& outBuffer,
    const char* label,
    std::string& log)
{
    Result<> result = device.createBuffer(BufferDesc{
            .size = size,
            .usage = usage,
            .memoryLocation = location,
            .memoryDomain = MemoryBudgetDomain::CLASScratch,
        }).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
    if (!result || outBuffer == nullptr) {
        log = std::string(label) + " returned " + resultToString(result);
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

} // namespace

struct MeshletStreamCLASPool::Impl {
    enum class PageState : uint8_t {
        Empty,
        Built,
        Retiring,
    };

    struct PageEntry {
        MeshletStreamStorageAllocation allocation;
        uint32_t addressOffset = UINT32_MAX;
        uint32_t clusterCount = 0;
        uint32_t generation = 0;
        PageState state = PageState::Empty;
        std::shared_ptr<SubmissionTransaction> buildSubmission;
    };

    struct RetiredPage {
        uint32_t pageIndex = UINT32_MAX;
        uint32_t generation = 0;
        uint64_t completionFrame = 0;
    };

    struct FrameResources {
        std::unique_ptr<Buffer> buildInfoBuffer;
        std::unique_ptr<Buffer> destinationAddressBuffer;
    };

    Device* device = nullptr;
    const scene::MeshletStreamAsset* asset = nullptr;
    MeshletStreamStorage storage;
    std::unique_ptr<Buffer> storageBuffer;
    std::unique_ptr<Buffer> scratchBuffer;
    std::unique_ptr<Buffer> addressBuffer;
    std::unique_ptr<Buffer> pageTableBuffer;
    std::vector<FrameResources> frames;
    std::unordered_map<uint32_t, PageEntry> pages;
    std::vector<uint32_t> pendingBuildPages;
    std::vector<RetiredPage> retiredPages;
    MeshletStreamCLASPoolStats stats;
    uint64_t frameIndex = 0;
    uint64_t scratchOffset = 0;
    uint64_t clusterStride = 0;
    uint32_t pageCount = 0;
    uint32_t clusterIdStride = 0;
    uint32_t maxBuildClusters = 0;
    uint32_t queuedFrameCount = 0;
    struct Publication {
        uint64_t revision = 0;
        MeshletStreamCLASPageEntry entry;
        uint32_t addressOffset = 0;
        std::vector<uint64_t> addresses;
    };
    using Publications = std::unordered_map<uint32_t, Publication>;
    struct PublicationJournal {
        Publications pending;
        std::unordered_map<uint32_t, uint64_t> latestRevision;
    };
    // Cancellation callbacks own only this journal, never the pool or Impl.
    std::shared_ptr<PublicationJournal> publications = std::make_shared<PublicationJournal>();

    void writePageEntry(uint32_t pageIndex)
    {
        ++stats.publicationRevision;
        if (pageTableBuffer == nullptr || pageIndex >= pageCount) {
            return;
        }
        Publication update;
        update.revision = stats.publicationRevision;
        auto& entry = update.entry;
        entry.publicationGeneration = static_cast<uint32_t>(stats.publicationRevision);
        auto pageIter = pages.find(pageIndex);
        if (pageIter != pages.end()) {
            const PageEntry& page = pageIter->second;
            if (page.state != PageState::Empty) {
                entry.addressOffsetAndState = packMeshletStreamClasPageEntry(
                    page.addressOffset,
                    page.state == PageState::Built
                        ? MeshletStreamCLASPageState::Active
                        : MeshletStreamCLASPageState::Retiring);
                update.addressOffset = page.addressOffset;
                for (uint32_t cluster = 0; cluster < page.clusterCount; ++cluster) {
                    update.addresses.push_back(storageBuffer->deviceAddress() + page.allocation.offset +
                        uint64_t(cluster) * clusterStride);
                }
            }
        }

        publications->latestRevision[pageIndex] = update.revision;
        publications->pending[pageIndex] = std::move(update);
    }

    Result<> flushPublications(CommandBuffer& commands, std::string& log)
    {
        if (publications->pending.empty()) { return {}; }
        auto updates = std::make_shared<Publications>(publications->pending);
        uint64_t bytes = 0;
        for (const auto& [id, update] : *updates) { bytes += update.addresses.size() * 8u + sizeof(update.entry); }
        std::unique_ptr<Buffer> staging;
        auto result = device->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload, .memoryDomain = MemoryBudgetDomain::Upload})
            .transform([&](auto value) { staging = std::move(value); });
        if (!result) { log = "CLAS publication upload allocation failed: " + std::string(resultToString(result)); return result; }
        auto upload = std::shared_ptr<Buffer>(std::move(staging));
        auto* mapped = static_cast<uint8_t*>(upload->map());
        if (!mapped) { return makeError(Error::Failure); }
        uint64_t offset = 0;
        for (const auto& [id, update] : *updates) {
            const uint64_t size = update.addresses.size() * 8u;
            if (size) { std::memcpy(mapped + offset, update.addresses.data(), size); }
            std::memcpy(mapped + offset + size, &update.entry, sizeof(update.entry));
            offset += size + sizeof(update.entry);
        }
        upload->flush();
        upload->unmap();
        result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
            [journal = publications, updates] {
                for (const auto& [id, update] : *updates) {
                    const auto latest = journal->latestRevision.find(id);
                    if (latest == journal->latestRevision.end() || latest->second != update.revision) { continue; }
                    auto it = journal->pending.find(id);
                    if (it == journal->pending.end() || it->second.revision < update.revision) {
                        journal->pending[id] = update;
                    }
                }
            }));
        if (!result) { return result; }
        if (!(result = commands.retainResource(upload))) { return result; }
        const auto barrier = [&](Buffer& buffer, ResourceState before, ResourceState after) {
            const BufferBarrierDesc value{.buffer = &buffer,
                .before = resourceSyncScope(before, PipelineStageBits::AllCommands),
                .after = resourceSyncScope(after, PipelineStageBits::AllCommands)};
            return commands.synchronize({.buffers = {&value, 1}});
        };
        for (Buffer* target : {addressBuffer.get(), pageTableBuffer.get()}) {
            if (!(result = commands.retainResource(target->retainAllocation()))) { return result; }
            if (!(result = barrier(*target, ResourceState::General, ResourceState::TransferDestination))) { return result; }
        }
        if (!(result = barrier(*upload, ResourceState::Undefined, ResourceState::TransferSource))) { return result; }
        offset = 0;
        for (const auto& [id, update] : *updates) {
            const uint64_t size = update.addresses.size() * 8u;
            if (size) {
                auto source = upload->slice({offset, size});
                auto destination = addressBuffer->slice({uint64_t(update.addressOffset) * 8u, size});
                if (!source || !destination) { return makeError(Error::InvalidArgument); }
                if (!(result = commands.copyBuffer(*source, *destination))) { return result; }
            }
            auto source = upload->slice({offset + size, sizeof(update.entry)});
            auto destination = pageTableBuffer->slice({uint64_t(id) * sizeof(update.entry), sizeof(update.entry)});
            if (!source || !destination) { return makeError(Error::InvalidArgument); }
            if (!(result = commands.copyBuffer(*source, *destination))) { return result; }
            offset += size + sizeof(update.entry);
        }
        for (Buffer* target : {addressBuffer.get(), pageTableBuffer.get()}) {
            if (!(result = barrier(*target, ResourceState::TransferDestination, ResourceState::General))) { return result; }
        }
        publications->pending.clear();
        return {};
    }

    void collectCancelledBuilds()
    {
        std::vector<uint32_t> cancelled;
        for (auto pending = pendingBuildPages.begin(); pending != pendingBuildPages.end();) {
            auto it = pages.find(*pending);
            if (it == pages.end()) { pending = pendingBuildPages.erase(pending); continue; }
            auto& page = it->second;
            if (page.buildSubmission && page.buildSubmission->cancelled()) {
                cancelled.push_back(it->first);
                if (page.state == PageState::Built) { --stats.builtPageCount; stats.builtClusterCount -= page.clusterCount; }
                else if (page.state == PageState::Retiring) { --stats.retiringPageCount; stats.retiringClusterCount -= page.clusterCount; }
                releasePage(page);
                writePageEntry(it->first);
                pages.erase(it);
                pending = pendingBuildPages.erase(pending);
            } else {
                if (!page.buildSubmission || page.buildSubmission->resolved()) {
                    page.buildSubmission.reset();
                    pending = pendingBuildPages.erase(pending);
                } else { ++pending; }
            }
        }
        if (!cancelled.empty()) {
            std::erase_if(retiredPages, [&](const auto& retired) {
                return std::find(cancelled.begin(), cancelled.end(), retired.pageIndex) != cancelled.end();
            });
        }
    }

    void releasePage(PageEntry& page)
    {
        const uint32_t generation = page.generation;
        if (!page.allocation.valid()) {
            page = {};
            page.generation = generation;
            return;
        }
        // The invalid page-table publication hides stale addresses. Reusing
        // their slots writes fresh addresses in GPU order, never from the CPU.
        storage.release(page.allocation);
        page = {};
        page.generation = generation;
    }
};

MeshletStreamCLASPool::MeshletStreamCLASPool()
    : impl_(std::make_unique<Impl>())
{
}

MeshletStreamCLASPool::~MeshletStreamCLASPool() = default;
MeshletStreamCLASPool::MeshletStreamCLASPool(MeshletStreamCLASPool&&) noexcept = default;
MeshletStreamCLASPool& MeshletStreamCLASPool::operator=(MeshletStreamCLASPool&&) noexcept = default;

Result<> MeshletStreamCLASPool::initialize(
    Device& device,
    const MeshletStreamCLASPoolDesc& desc,
    std::string& log)
{
    clear();
    if (desc.gpuAllocation) {
        gpu_ = std::make_unique<MeshletStreamGPUCLASPool>();
        return gpu_->initialize(device, desc, log);
    }
    if (desc.compactStorage) {
        compact_ = std::make_unique<MeshletStreamCompactCLASPool>();
        return compact_->initialize(device, desc, log);
    }
    log.clear();
    if (desc.asset == nullptr ||
        !desc.asset->valid() ||
        desc.maxStorageBytes == 0 ||
        desc.maxBuildClusters == 0 ||
        desc.queuedFrameCount == 0) {
        log = "MeshletStreamCLASPool requires a valid asset and non-zero bounded capacities";
        return makeError(Error::InvalidArgument);
    }
    if (!device.capabilities().clusterAccelerationStructure) {
        log = "MeshletStreamCLASPool requires cluster acceleration structure support";
        return makeError(Error::Unsupported);
    }

    ClusterAccelerationStructureProperties properties;
    Result<> result = device.queryClusterAccelerationStructureProperties().transform([&](auto rhiValue) { properties = std::move(rhiValue); });
    if (!result ||
        properties.clusterStorageAlignment == 0 ||
        properties.scratchAlignment == 0 ||
        properties.triangleBuildInfoSize == 0) {
        log = std::string("queryClusterAccelerationStructureProperties returned ") +
            resultToString(result);
        return result ? makeError(Error::Failure) : result;
    }

    const uint32_t maxClusterVertices = desc.asset->maxClusterVertices();
    const uint32_t maxClusterTriangles = desc.asset->maxClusterTriangles();
    if (maxClusterVertices == 0 ||
        maxClusterTriangles == 0 ||
        desc.maxBuildClusters > std::numeric_limits<uint32_t>::max() / maxClusterVertices ||
        desc.maxBuildClusters > std::numeric_limits<uint32_t>::max() / maxClusterTriangles) {
        log = "MeshletStreamCLASPool CLAS build bounds overflowed";
        return makeError(Error::InvalidArgument);
    }

    ClusterAccelerationStructureBuildSizes singleClusterSizes;
    result = device.queryClusterAccelerationStructureTriangleBuildSizes(ClusterAccelerationStructureTriangleBuildSizesDesc{
            .maxClusterTriangleCount = maxClusterTriangles,
            .maxClusterVertexCount = maxClusterVertices,
            .maxClusterUniqueGeometryCount = 1,
            .maxGeometryIndexValue = 0,
            .minPositionTruncateBitCount = 0,
            .maxTotalTriangleCount = maxClusterTriangles,
            .maxTotalVertexCount = maxClusterVertices,
            .vertexFormat = Format::RGB32Sfloat,
            .maxAccelerationStructureCount = 1,
        }).transform([&](auto rhiValue) { singleClusterSizes = std::move(rhiValue); });
    if (!result || singleClusterSizes.accelerationStructureSize == 0) {
        log = std::string("queryClusterAccelerationStructureTriangleBuildSizes(single CLAS) returned ") +
            resultToString(result);
        return result ? makeError(Error::Failure) : result;
    }

    ClusterAccelerationStructureBuildSizes batchSizes;
    result = device.queryClusterAccelerationStructureTriangleBuildSizes(ClusterAccelerationStructureTriangleBuildSizesDesc{
            .maxClusterTriangleCount = maxClusterTriangles,
            .maxClusterVertexCount = maxClusterVertices,
            .maxClusterUniqueGeometryCount = 1,
            .maxGeometryIndexValue = 0,
            .minPositionTruncateBitCount = 0,
            .maxTotalTriangleCount = desc.maxBuildClusters * maxClusterTriangles,
            .maxTotalVertexCount = desc.maxBuildClusters * maxClusterVertices,
            .vertexFormat = Format::RGB32Sfloat,
            .maxAccelerationStructureCount = desc.maxBuildClusters,
        }).transform([&](auto rhiValue) { batchSizes = std::move(rhiValue); });
    if (!result || batchSizes.buildScratchSize == 0) {
        log = std::string("queryClusterAccelerationStructureTriangleBuildSizes(batch CLAS) returned ") +
            resultToString(result);
        return result ? makeError(Error::Failure) : result;
    }

    const uint64_t clusterStride = alignPoolUp(
        singleClusterSizes.accelerationStructureSize,
        properties.clusterStorageAlignment);
    const uint64_t storageBytes = (desc.maxStorageBytes / clusterStride) * clusterStride;
    if (clusterStride == 0 || storageBytes < clusterStride) {
        log = "MeshletStreamCLASPool storage budget cannot hold one maximum-size CLAS";
        return makeError(Error::OutOfMemory);
    }

    std::string reason;
    if (!impl_->storage.initialize(
            storageBytes,
            clusterStride,
            reason,
            std::numeric_limits<uint64_t>::max())) {
        log = "MeshletStreamCLASPool storage allocator initialization failed: " + reason;
        return makeError(Error::InvalidArgument);
    }
    result = createClasBuffer(
        device,
        storageBytes,
        BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::ShaderDeviceAddress,
        MemoryLocation::Device,
        impl_->storageBuffer,
        "createBuffer(stream CLAS storage)",
        log);
    if (!result) {
        clear();
        return result;
    }

    const uint64_t scratchBytes = batchSizes.buildScratchSize + properties.scratchAlignment - 1u;
    result = createClasBuffer(
        device,
        scratchBytes,
        BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
        MemoryLocation::Device,
        impl_->scratchBuffer,
        "createBuffer(stream CLAS scratch)",
        log);
    if (!result) {
        clear();
        return result;
    }

    const uint64_t clusterSlotCapacity = storageBytes / clusterStride;
    if (clusterSlotCapacity >
        static_cast<uint64_t>(kMeshletStreamCLASPageAddressOffsetMask) + 1u) {
        log = "MeshletStreamCLASPool cluster slot capacity exceeds packed page addressing";
        clear();
        return makeError(Error::InvalidArgument);
    }
    result = createClasBuffer(
        device,
        clusterSlotCapacity * sizeof(uint64_t),
        BufferUsageBits::Storage |
            BufferUsageBits::TransferDestination |
            BufferUsageBits::AccelerationStructureBuildInput |
            BufferUsageBits::ShaderDeviceAddress,
        MemoryLocation::HostUpload,
        impl_->addressBuffer,
        "createBuffer(stream CLAS addresses)",
        log);
    if (!result) {
        clear();
        return result;
    }
    if (void* mapped = impl_->addressBuffer->map(); mapped != nullptr) {
        std::memset(mapped, 0, static_cast<size_t>(impl_->addressBuffer->desc().size));
        impl_->addressBuffer->flush();
        impl_->addressBuffer->unmap();
    } else {
        log = "MeshletStreamCLASPool address buffer did not map";
        clear();
        return makeError(Error::Failure);
    }

    result = createClasBuffer(
        device,
        static_cast<uint64_t>(desc.asset->pageCount()) * sizeof(MeshletStreamCLASPageEntry),
        BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
        MemoryLocation::HostUpload,
        impl_->pageTableBuffer,
        "createBuffer(stream CLAS page table)",
        log);
    if (!result) {
        clear();
        return result;
    }
    if (void* mapped = impl_->pageTableBuffer->map(); mapped != nullptr) {
        std::fill_n(
            static_cast<MeshletStreamCLASPageEntry*>(mapped),
            desc.asset->pageCount(),
            MeshletStreamCLASPageEntry{});
        impl_->pageTableBuffer->flush();
        impl_->pageTableBuffer->unmap();
    } else {
        log = "MeshletStreamCLASPool page table buffer did not map";
        clear();
        return makeError(Error::Failure);
    }

    if (desc.maxBuildClusters >
        std::numeric_limits<uint64_t>::max() / properties.triangleBuildInfoSize) {
        log = "MeshletStreamCLASPool build-info capacity overflowed";
        clear();
        return makeError(Error::InvalidArgument);
    }
    impl_->frames.resize(desc.queuedFrameCount);
    for (Impl::FrameResources& frame : impl_->frames) {
        result = createClasBuffer(
            device,
            static_cast<uint64_t>(desc.maxBuildClusters) * properties.triangleBuildInfoSize,
            BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            MemoryLocation::HostUpload,
            frame.buildInfoBuffer,
            "createBuffer(stream CLAS build infos)",
            log);
        if (!result) {
            clear();
            return result;
        }
        result = createClasBuffer(
            device,
            static_cast<uint64_t>(desc.maxBuildClusters) * sizeof(uint64_t),
            BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureStorage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            MemoryLocation::HostUpload,
            frame.destinationAddressBuffer,
            "createBuffer(stream CLAS destination addresses)",
            log);
        if (!result) {
            clear();
            return result;
        }
    }

    const uint64_t storageAddress = impl_->storageBuffer->deviceAddress();
    const uint64_t scratchAddress = impl_->scratchBuffer->deviceAddress();
    if (storageAddress == 0 || scratchAddress == 0) {
        log = "MeshletStreamCLASPool storage or scratch buffer has no device address";
        clear();
        return makeError(Error::Failure);
    }
    const uint64_t alignedScratchAddress = alignPoolUp(scratchAddress, properties.scratchAlignment);
    const uint64_t scratchOffset = alignedScratchAddress - scratchAddress;
    if (scratchOffset > scratchBytes || batchSizes.buildScratchSize > scratchBytes - scratchOffset) {
        log = "MeshletStreamCLASPool aligned scratch range exceeded its buffer";
        clear();
        return makeError(Error::Failure);
    }

    const uint32_t clusterIdStride = desc.asset->maxPageClusters();
    const uint64_t clusterIdCapacity =
        static_cast<uint64_t>(desc.asset->pageCount()) * clusterIdStride;
    if (clusterIdStride == 0 || clusterIdStride > 32) {
        log = "MeshletStreamCLASPool page cluster count exceeds the traversal mask capacity";
        clear();
        return makeError(Error::InvalidArgument);
    }
    if (clusterIdCapacity > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1ull) {
        log = "MeshletStreamCLASPool page-strided cluster IDs exceed the 32-bit limit";
        clear();
        return makeError(Error::InvalidArgument);
    }

    impl_->device = &device;
    impl_->asset = desc.asset;
    impl_->pages.reserve(std::min(desc.maxBuildClusters, desc.asset->pageCount()));
    impl_->scratchOffset = scratchOffset;
    impl_->clusterStride = clusterStride;
    impl_->pageCount = desc.asset->pageCount();
    impl_->clusterIdStride = clusterIdStride;
    impl_->maxBuildClusters = desc.maxBuildClusters;
    impl_->queuedFrameCount = desc.queuedFrameCount;
    impl_->stats.pageCapacity = desc.asset->pageCount();
    impl_->stats.clusterSlotCapacity = static_cast<uint32_t>(clusterSlotCapacity);
    impl_->stats.storageBytes = storageBytes;
    impl_->stats.storageBudgetBytes = storageBytes;
    impl_->stats.storageChunkCount = 1;
    impl_->stats.clusterStrideBytes = clusterStride;
    impl_->stats.scratchBytes = scratchBytes;
    return {};
}

void MeshletStreamCLASPool::clear()
{
    if (invalidationObserver_) { invalidationObserver_({}); }
    gpu_.reset();
    compact_.reset();
    impl_ = std::make_unique<Impl>();
}

void MeshletStreamCLASPool::beginFrame(CPUProfileRecorder* profiler)
{
    if (gpu_) { gpu_->beginFrame(profiler); return; }
    if (compact_) { compact_->beginFrame(profiler); return; }
    if (!ready()) {
        return;
    }
    ++impl_->frameIndex;
    // A cancelled build never produced a usable root reference. Its fallback
    // BLAS recording is cancelled too; do not report a destructive root edit.
    impl_->collectCancelledBuilds();
    impl_->stats.frameBuiltPageCount = 0;
    impl_->stats.frameBuiltClusterCount = 0;
    impl_->stats.frameRejectedPageCount = 0;

    for (auto iter = impl_->retiredPages.begin(); iter != impl_->retiredPages.end();) {
        if (iter->completionFrame > impl_->frameIndex) {
            ++iter;
            continue;
        }
        auto pageIter = impl_->pages.find(iter->pageIndex);
        if (pageIter != impl_->pages.end()) {
            Impl::PageEntry& page = pageIter->second;
            if (page.state == Impl::PageState::Retiring && page.generation == iter->generation) {
                impl_->stats.retiringPageCount -= 1u;
                impl_->stats.retiringClusterCount -= page.clusterCount;
                impl_->releasePage(page);
                impl_->writePageEntry(iter->pageIndex);
                impl_->pages.erase(pageIter);
            }
        }
        iter = impl_->retiredPages.erase(iter);
    }
}

Result<> MeshletStreamCLASPool::cmdBuildPages(
    CommandBuffer& commandBuffer,
    Buffer& pageBuffer,
    std::span<const MeshletStreamCLASPageBuild> pages,
    std::string& log,
    Buffer* sizeOutput,
    const std::function<void(std::string_view)>& checkpoint)
{
    if (gpu_) { return gpu_->cmdBuildPages(commandBuffer, pageBuffer, pages, log, checkpoint); }
    if (compact_) { return compact_->cmdBuildPages(commandBuffer, pageBuffer, pages, log, checkpoint); }
    log.clear();
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    impl_->collectCancelledBuilds();
    if (!hasFlag(pageBuffer.desc().usage, BufferUsageBits::ShaderDeviceAddress) ||
        !hasFlag(pageBuffer.desc().usage, BufferUsageBits::AccelerationStructureBuildInput) ||
        pageBuffer.deviceAddress() == 0) {
        log = "MeshletStreamCLASPool page buffer lacks AS build-input device-address usage";
        return makeError(Error::InvalidArgument);
    }

    struct PendingPage {
        uint32_t pageIndex = UINT32_MAX;
        uint32_t addressOffset = UINT32_MAX;
        MeshletStreamStorageAllocation allocation;
        size_t firstBuildInfo = 0;
        uint32_t clusterCount = 0;
    };
    std::vector<PendingPage> pendingPages;
    std::vector<ClusterAccelerationStructureTriangleBuildInfo> buildInfos;
    pendingPages.reserve(pages.size());
    buildInfos.reserve(impl_->maxBuildClusters);

    auto rollback = [this, &pendingPages]() {
        for (PendingPage& pending : pendingPages) {
            impl_->storage.release(pending.allocation);
        }
    };

    for (const MeshletStreamCLASPageBuild& request : pages) {
        if (request.pageIndex >= impl_->pageCount || request.deviceOffsetBytes == UINT64_MAX) {
            rollback();
            log = "MeshletStreamCLASPool page build request is invalid";
            return makeError(Error::InvalidArgument);
        }
        auto existingIter = impl_->pages.find(request.pageIndex);
        if (existingIter != impl_->pages.end()) {
            Impl::PageEntry& existing = existingIter->second;
            if (existing.state == Impl::PageState::Built) {
                continue;
            }
            existing.state = Impl::PageState::Built;
            ++existing.generation;
            --impl_->stats.retiringPageCount;
            impl_->stats.retiringClusterCount -= existing.clusterCount;
            ++impl_->stats.builtPageCount;
            impl_->stats.builtClusterCount += existing.clusterCount;
            impl_->writePageEntry(request.pageIndex);
            continue;
        }
        if (std::find_if(
                pendingPages.begin(),
                pendingPages.end(),
                [request](const PendingPage& pending) {
                    return pending.pageIndex == request.pageIndex;
                }) != pendingPages.end()) {
            continue;
        }

        const scene::MeshletStreamPageInfo& assetPage = impl_->asset->pages()[request.pageIndex];
        if (request.deviceOffsetBytes > pageBuffer.desc().size ||
            scene::meshletStreamDevicePayloadSize(assetPage) > pageBuffer.desc().size - request.deviceOffsetBytes) {
            rollback();
            log = "MeshletStreamCLASPool page-buffer range exceeded its bound";
            return makeError(Error::InvalidArgument);
        }
        if (assetPage.clusterCount > impl_->maxBuildClusters - buildInfos.size()) {
            ++impl_->stats.frameRejectedPageCount;
            ++impl_->stats.totalRejectedPageCount;
            continue;
        }

        const uint64_t allocationBytes =
            static_cast<uint64_t>(assetPage.clusterCount) * impl_->clusterStride;
        const MeshletStreamStorageAllocation allocation = impl_->storage.allocate(allocationBytes);
        if (!allocation.valid()) {
            ++impl_->stats.frameRejectedPageCount;
            ++impl_->stats.totalRejectedPageCount;
            continue;
        }

        MeshletStreamCLASPagePlan decodedPlan;
        const MeshletStreamCLASPagePlan* pagePlan = request.plan;
        std::string reason;
        if (!pagePlan) {
            if (!buildMeshletStreamClasPagePlan(*impl_->asset, request.pageIndex,
                    request.pageIndex * impl_->clusterIdStride, decodedPlan, reason)) {
                impl_->storage.release(allocation);
                rollback();
                log = "MeshletStreamCLASPool page plan failed: " + reason;
                return makeError(Error::InvalidArgument);
            }
            pagePlan = &decodedPlan;
        }
        const auto& plan = *pagePlan;
        if (plan.pageIndex != request.pageIndex || plan.clusters.size() != assetPage.clusterCount ||
            plan.firstClusterId != request.pageIndex * impl_->clusterIdStride ||
            plan.payloadByteSize != scene::meshletStreamDevicePayloadSize(assetPage)) {
            impl_->storage.release(allocation);
            rollback();
            log = "MeshletStreamCLASPool supplied plan does not match its page";
            return makeError(Error::InvalidArgument);
        }

        PendingPage pending;
        pending.pageIndex = request.pageIndex;
        pending.addressOffset = static_cast<uint32_t>(allocation.offset / impl_->clusterStride);
        pending.allocation = allocation;
        pending.firstBuildInfo = buildInfos.size();
        pending.clusterCount = static_cast<uint32_t>(plan.clusters.size());

        for (uint32_t clusterIndex = 0; clusterIndex < plan.clusters.size(); ++clusterIndex) {
            const MeshletStreamCLASClusterInput& cluster = plan.clusters[clusterIndex];
            const uint64_t destinationOffset = allocation.offset +
                static_cast<uint64_t>(clusterIndex) * impl_->clusterStride;
            auto indices = pageBuffer.slice({request.deviceOffsetBytes + cluster.triangleOffsetBytes, uint64_t(cluster.triangleCount) * 3});
            auto vertices = pageBuffer.slice({request.deviceOffsetBytes + cluster.vertexOffsetBytes,
                uint64_t(cluster.vertexCount) * cluster.vertexStrideBytes});
            auto destination = impl_->storageBuffer->slice({destinationOffset, impl_->clusterStride});
            if (!indices || !vertices || !destination) {
                impl_->storage.release(allocation);
                rollback();
                log = "MeshletStreamCLASPool geometry range is invalid";
                return makeError(Error::InvalidArgument);
            }
            buildInfos.push_back(ClusterAccelerationStructureTriangleBuildInfo{
                .clusterId = cluster.clusterId,
                .triangleCount = cluster.triangleCount,
                .vertexCount = cluster.vertexCount,
                .positionTruncateBitCount = 0,
                .geometryIndex = 0,
                .indexFormat = ClusterAccelerationStructureIndexFormat::Uint8,
                .indexBufferStride = 1,
                .vertexBufferStride = static_cast<uint16_t>(cluster.vertexStrideBytes),
                .indexBuffer = *indices,
                .vertexBuffer = *vertices,
                .destinationBuffer = *destination,
                .opaque = true,
            });
        }
        pendingPages.push_back(std::move(pending));
    }

    if (buildInfos.empty()) {
        return impl_->flushPublications(commandBuffer, log);
    }

    Impl::FrameResources& frame = impl_->frames[impl_->frameIndex % impl_->frames.size()];
    auto buildSubmission = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    auto result = commandBuffer.addSubmissionTransaction(buildSubmission);
    if (!result) { rollback(); return result; }
    for (Buffer* buffer : {impl_->storageBuffer.get(), impl_->scratchBuffer.get(),
             frame.buildInfoBuffer.get(), frame.destinationAddressBuffer.get(), &pageBuffer}) {
        if (!(result = commandBuffer.retainResource(buffer->retainAllocation()))) { rollback(); return result; }
    }
    auto scratch = impl_->scratchBuffer->slice({impl_->scratchOffset});
    auto infos = frame.buildInfoBuffer->slice();
    auto addresses = frame.destinationAddressBuffer->slice();
    Result<BufferSlice> sizes = sizeOutput ? sizeOutput->slice() : Result<BufferSlice>{BufferSlice{}};
    if (!scratch || !infos || !addresses || !sizes) {
        rollback();
        log = "MeshletStreamCLASPool build buffer range is invalid";
        return makeError(Error::InvalidArgument);
    }
    result = commandBuffer.buildClusterAccelerationStructureTriangles(
        ClusterAccelerationStructureTriangleBuildDesc{
            .clusters = buildInfos,
            .maxClusterTriangleCount = impl_->asset->maxClusterTriangles(),
            .maxClusterVertexCount = impl_->asset->maxClusterVertices(),
            .maxClusterUniqueGeometryCount = 1,
            .maxGeometryIndexValue = 0,
            .minPositionTruncateBitCount = 0,
            .vertexFormat = Format::RGB32Sfloat,
            .scratchBuffer = *scratch,
            .buildInfoBuffer = *infos,
            .destinationAddressBuffer = *addresses,
            .destinationSizeBuffer = *sizes,
        });
    if (!result) {
        rollback();
        log = std::string("buildClusterAccelerationStructureTriangles returned ") +
            resultToString(result);
        return result;
    }

    for (PendingPage& pending : pendingPages) {
        Impl::PageEntry& page = impl_->pages.try_emplace(pending.pageIndex).first->second;
        page.allocation = pending.allocation;
        page.addressOffset = pending.addressOffset;
        page.clusterCount = pending.clusterCount;
        ++page.generation;
        page.state = Impl::PageState::Built;
        page.buildSubmission = buildSubmission;
        impl_->pendingBuildPages.push_back(pending.pageIndex);
        impl_->writePageEntry(pending.pageIndex);
        ++impl_->stats.builtPageCount;
        impl_->stats.builtClusterCount += page.clusterCount;
        ++impl_->stats.frameBuiltPageCount;
        impl_->stats.frameBuiltClusterCount += page.clusterCount;
        ++impl_->stats.totalBuiltPageCount;
        impl_->stats.totalBuiltClusterCount += page.clusterCount;
    }
    return impl_->flushPublications(commandBuffer, log);
}

Result<> MeshletStreamCLASPool::cmdRebuildDynamicPages(
    CommandBuffer& commandBuffer,
    Buffer& pageBuffer,
    std::span<const MeshletStreamCLASPageBuild> pages,
    std::string& log)
{
    if (gpu_) { return gpu_->cmdRebuildDynamicPages(commandBuffer, pageBuffer, pages, log); }
    if (compact_ || !ready() || pages.empty()) { return {}; }
    log.clear();
    std::vector<ClusterAccelerationStructureTriangleBuildInfo> buildInfos;
    std::vector<uint32_t> rebuiltPages;
    for (const auto& request : pages) {
        if (!request.plan) { continue; }
        auto it = impl_->pages.find(request.pageIndex);
        if (it == impl_->pages.end() || it->second.state != Impl::PageState::Built) { continue; }
        const auto& plan = *request.plan;
        if (plan.clusters.size() != it->second.clusterCount) { continue; }
        if (buildInfos.size() + plan.clusters.size() > impl_->maxBuildClusters) { break; }
        for (uint32_t ci = 0; ci < plan.clusters.size(); ++ci) {
            const MeshletStreamCLASClusterInput& cl = plan.clusters[ci];
            const uint64_t dstOff = it->second.allocation.offset + uint64_t(ci) * impl_->clusterStride;
            auto indices = pageBuffer.slice({request.deviceOffsetBytes + cl.triangleOffsetBytes, uint64_t(cl.triangleCount) * 3u});
            auto vertices = pageBuffer.slice({request.deviceOffsetBytes + cl.vertexOffsetBytes, uint64_t(cl.vertexCount) * cl.vertexStrideBytes});
            auto destination = impl_->storageBuffer->slice({dstOff, impl_->clusterStride});
            if (!indices || !vertices || !destination) { return makeError(Error::InvalidArgument); }
            buildInfos.push_back(ClusterAccelerationStructureTriangleBuildInfo{
                .clusterId = cl.clusterId,
                .triangleCount = cl.triangleCount,
                .vertexCount = cl.vertexCount,
                .positionTruncateBitCount = 0,
                .geometryIndex = 0,
                .indexFormat = ClusterAccelerationStructureIndexFormat::Uint8,
                .indexBufferStride = 1,
                .vertexBufferStride = static_cast<uint16_t>(cl.vertexStrideBytes),
                .indexBuffer = *indices,
                .vertexBuffer = *vertices,
                .destinationBuffer = *destination,
                .opaque = true,
            });
        }
        rebuiltPages.push_back(request.pageIndex);
    }
    if (buildInfos.empty()) { return {}; }
    Impl::FrameResources& frame = impl_->frames[impl_->frameIndex % impl_->frames.size()];
    for (Buffer* buffer : {impl_->storageBuffer.get(), impl_->scratchBuffer.get(),
             frame.buildInfoBuffer.get(), frame.destinationAddressBuffer.get(), &pageBuffer}) {
        if (auto r = commandBuffer.retainResource(buffer->retainAllocation()); !r) { return r; }
    }
    auto scratch = impl_->scratchBuffer->slice({impl_->scratchOffset});
    auto infos = frame.buildInfoBuffer->slice();
    auto addresses = frame.destinationAddressBuffer->slice();
    if (!scratch || !infos || !addresses) { return makeError(Error::InvalidArgument); }
    auto result = commandBuffer.buildClusterAccelerationStructureTriangles(ClusterAccelerationStructureTriangleBuildDesc{
        .clusters = buildInfos,
        .maxClusterTriangleCount = impl_->asset->maxClusterTriangles(),
        .maxClusterVertexCount = impl_->asset->maxClusterVertices(),
        .maxClusterUniqueGeometryCount = 1,
        .maxGeometryIndexValue = 0,
        .minPositionTruncateBitCount = 0,
        .vertexFormat = Format::RGB32Sfloat,
        .scratchBuffer = *scratch,
        .buildInfoBuffer = *infos,
        .destinationAddressBuffer = *addresses,
    });
    if (!result) { log = std::string("Dynamic CLAS rebuild failed: ") + resultToString(result); return result; }
    for (uint32_t pageIndex : rebuiltPages) {
        ++impl_->pages[pageIndex].generation;
        impl_->writePageEntry(pageIndex);
    }
    return impl_->flushPublications(commandBuffer, log);
}

void MeshletStreamCLASPool::retirePages(std::span<const uint32_t> pageIndices)
{
    if (!pageIndices.empty() && invalidationObserver_) { invalidationObserver_(pageIndices); }
    if (gpu_) { gpu_->retirePages(pageIndices); return; }
    if (compact_) { compact_->retirePages(pageIndices); return; }
    if (!ready()) {
        return;
    }
    for (uint32_t pageIndex : pageIndices) {
        if (pageIndex >= impl_->pageCount) {
            continue;
        }
        auto pageIter = impl_->pages.find(pageIndex);
        if (pageIter == impl_->pages.end()) {
            continue;
        }
        Impl::PageEntry& page = pageIter->second;
        if (page.state != Impl::PageState::Built) {
            continue;
        }
        page.state = Impl::PageState::Retiring;
        ++page.generation;
        --impl_->stats.builtPageCount;
        impl_->stats.builtClusterCount -= page.clusterCount;
        ++impl_->stats.retiringPageCount;
        impl_->stats.retiringClusterCount += page.clusterCount;
        impl_->retiredPages.push_back(Impl::RetiredPage{
            .pageIndex = pageIndex,
            .generation = page.generation,
            .completionFrame = impl_->frameIndex + impl_->queuedFrameCount,
        });
        impl_->writePageEntry(pageIndex);
    }
}

bool MeshletStreamCLASPool::ready() const
{
    if (gpu_) { return gpu_->ready(); }
    if (compact_) { return compact_->ready(); }
    return impl_ != nullptr &&
        impl_->asset != nullptr &&
        impl_->storageBuffer != nullptr &&
        impl_->scratchBuffer != nullptr &&
        impl_->addressBuffer != nullptr &&
        impl_->pageTableBuffer != nullptr &&
        !impl_->frames.empty();
}

bool MeshletStreamCLASPool::pageHasClas(uint32_t pageIndex) const
{
    if (gpu_) { return gpu_->pageHasClas(pageIndex); }
    if (compact_) { return compact_->pageHasClas(pageIndex); }
    if (!ready() || pageIndex >= impl_->pageCount) {
        return false;
    }
    const auto pageIter = impl_->pages.find(pageIndex);
    return pageIter != impl_->pages.end() && pageIter->second.state != Impl::PageState::Empty &&
        (!pageIter->second.buildSubmission || !pageIter->second.buildSubmission->cancelled());
}

uint32_t MeshletStreamCLASPool::pageClasAddressOffset(uint32_t pageIndex) const
{
    if (gpu_) { return gpu_->pageClasAddressOffset(pageIndex); }
    if (compact_) { return compact_->pageClasAddressOffset(pageIndex); }
    if (!pageHasClas(pageIndex)) {
        return UINT32_MAX;
    }
    return impl_->pages.find(pageIndex)->second.addressOffset;
}

uint64_t MeshletStreamCLASPool::clusterAddress(uint32_t pageIndex, uint32_t clusterIndex) const
{
    if (gpu_) { return gpu_->clusterAddress(pageIndex, clusterIndex); }
    if (compact_) { return compact_->clusterAddress(pageIndex, clusterIndex); }
    if (!pageHasClas(pageIndex)) {
        return 0;
    }
    const Impl::PageEntry& page = impl_->pages.find(pageIndex)->second;
    if (clusterIndex >= page.clusterCount) {
        return 0;
    }
    return impl_->storageBuffer->deviceAddress() + page.allocation.offset +
        static_cast<uint64_t>(clusterIndex) * impl_->clusterStride;
}

bool MeshletStreamCLASPool::pageBuildPending(uint32_t pageIndex) const
{
    if (gpu_) { return gpu_->pageBuildPending(pageIndex); }
    if (compact_) { return compact_->pageBuildPending(pageIndex); }
    const auto page = impl_->pages.find(pageIndex);
    return page != impl_->pages.end() && page->second.buildSubmission &&
        !page->second.buildSubmission->resolved();
}
uint64_t MeshletStreamCLASPool::pageStorageBytes(uint32_t pageIndex) const
{
    if (gpu_) { return gpu_->pageStorageBytes(pageIndex); }
    if (compact_) { return compact_->pageStorageBytes(pageIndex); }
    const auto it = impl_->pages.find(pageIndex);
    return it == impl_->pages.end() ? 0 : it->second.allocation.allocatedSize;
}
Buffer* MeshletStreamCLASPool::storageBuffer() const
{
    if (gpu_) { return nullptr; }
    if (compact_) { return nullptr; }
    return impl_->storageBuffer.get();
}

Buffer* MeshletStreamCLASPool::pageStorageBuffer(uint32_t pageIndex) const
{
    if (gpu_) { return gpu_->pageStorageBuffer(pageIndex); }
    if (compact_) { return compact_->pageStorageBuffer(pageIndex); }
    return pageHasClas(pageIndex) ? impl_->storageBuffer.get() : nullptr;
}

Buffer* MeshletStreamCLASPool::clusterAddressBuffer() const
{
    if (gpu_) { return gpu_->clusterAddressBuffer(); }
    if (compact_) { return compact_->clusterAddressBuffer(); }
    return ready() ? impl_->addressBuffer.get() : nullptr;
}

Buffer* MeshletStreamCLASPool::pageTableBuffer() const
{
    if (gpu_) { return gpu_->pageTableBuffer(); }
    if (compact_) { return compact_->pageTableBuffer(); }
    return ready() ? impl_->pageTableBuffer.get() : nullptr;
}

uint64_t MeshletStreamCLASPool::publicationRevision() const
{
    if (gpu_) { return gpu_->publicationRevision(); }
    if (compact_) { return compact_->publicationRevision(); }
    return impl_->stats.publicationRevision;
}

MeshletStreamCLASPoolStats MeshletStreamCLASPool::stats() const
{
    if (gpu_) { return gpu_->stats(); }
    if (compact_) { return compact_->stats(); }
    if (!ready()) {
        return {};
    }
    MeshletStreamCLASPoolStats result = impl_->stats;
    result.trackedPageCount = static_cast<uint32_t>(impl_->pages.size());
    result.usedStorageBytes = impl_->storage.usedBytes();
    return result;
}

} // namespace metallic::render
