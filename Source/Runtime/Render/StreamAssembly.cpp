#include "Runtime/Render/StreamAssembly.h"
#include "Runtime/Render/Core/StaticTextureUpload.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace metallic::render {

static_assert(sizeof(scene::MeshletStreamAssemblyDescriptor) == sizeof(StreamAssemblyDescriptor));
static_assert(sizeof(scene::MeshletStreamAssemblyPartPlacement) == sizeof(StreamAssemblyPartPlacement));
static_assert(sizeof(scene::MeshletStreamAssemblyBoneInfluence) == sizeof(StreamAssemblyBoneInfluence));
static_assert(sizeof(scene::MeshletStreamAssemblyInstance) == sizeof(StreamAssemblyInstance));
static_assert(offsetof(scene::MeshletStreamAssemblyDescriptor, coarseSwitchError) == offsetof(StreamAssemblyDescriptor, coarseSwitchError));
static_assert(offsetof(scene::MeshletStreamAssemblyPartPlacement, localToAssemblyRow0) == offsetof(StreamAssemblyPartPlacement, localToAssemblyRow0));
static_assert(offsetof(scene::MeshletStreamAssemblyPartPlacement, boundsRadius) == offsetof(StreamAssemblyPartPlacement, boundsRadius));
static_assert(offsetof(scene::MeshletStreamAssemblyPartPlacement, voxelClusterIndex) == offsetof(StreamAssemblyPartPlacement, voxelClusterIndex));
static_assert(offsetof(scene::MeshletStreamAssemblyInstance, currWorld0) == offsetof(StreamAssemblyInstance, currWorld0));
static_assert(offsetof(scene::MeshletStreamAssemblyInstance, prevWorld0) == offsetof(StreamAssemblyInstance, prevWorld0));
namespace {

Result<> writeAssemblyHostBuffer(Buffer& buffer, const void* data, uint64_t byteSize, std::string& log)
{
    if (byteSize == 0u) { return {}; }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        log = "StreamAssemblyRuntime: failed to map host-upload buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, data, static_cast<size_t>(byteSize));
    buffer.flush({.offset = 0u, .size = byteSize});
    buffer.unmap();
    return {};
}

} // namespace

void makeStreamAssemblyPartTransform(
    float tx, float ty, float tz,
    float axisX, float axisY, float axisZ,
    float angleRadians,
    float scale,
    float (&outRow0)[4],
    float (&outRow1)[4],
    float (&outRow2)[4])
{
    const float len = std::sqrt(axisX * axisX + axisY * axisY + axisZ * axisZ);
    const float ux = len > 1e-8f ? axisX / len : 0.0f;
    const float uy = len > 1e-8f ? axisY / len : 1.0f;
    const float uz = len > 1e-8f ? axisZ / len : 0.0f;
    const float c = std::cos(angleRadians);
    const float s = std::sin(angleRadians);
    const float omc = 1.0f - c;

    outRow0[0] = (c + ux * ux * omc) * scale;
    outRow0[1] = (ux * uy * omc - uz * s) * scale;
    outRow0[2] = (ux * uz * omc + uy * s) * scale;
    outRow0[3] = tx;

    outRow1[0] = (uy * ux * omc + uz * s) * scale;
    outRow1[1] = (c + uy * uy * omc) * scale;
    outRow1[2] = (uy * uz * omc - ux * s) * scale;
    outRow1[3] = ty;

    outRow2[0] = (uz * ux * omc - uy * s) * scale;
    outRow2[1] = (uz * uy * omc + ux * s) * scale;
    outRow2[2] = (c + uz * uz * omc) * scale;
    outRow2[3] = tz;
}

Result<> StreamAssemblyRuntime::setDefinitions(
    Device& device,
    std::span<const StreamAssemblyDescriptor> assemblies,
    std::span<const StreamAssemblyPartPlacement> parts,
    std::span<const StreamAssemblyBoneInfluence> boneInfluences,
    std::string& log)
{
    if (assemblies.empty() || parts.empty()) {
        log = "StreamAssemblyRuntime::setDefinitions requires non-empty assemblies and parts";
        return makeError(Error::InvalidArgument);
    }

    struct StaticUploadChunk {
        const void* data = nullptr;
        uint64_t bytes = 0u;
        uint32_t stride = 0u;
        const char* label = "";
        uint64_t stagingOffset = 0u;
        std::unique_ptr<Buffer> dst;
    };
    auto alignUp256 = [](uint64_t value) -> uint64_t {
        return (value + 255ull) & ~255ull;
    };

    Queue* uploadQueue = device.getQueue(QueueType::Graphics);
    Queue* computeQueue = device.getQueue(QueueType::Compute);
    if (uploadQueue == nullptr) { uploadQueue = computeQueue; }
    if (uploadQueue == nullptr) {
        log = "StreamAssemblyRuntime: device has no graphics or compute queue for static upload";
        return makeError(Error::Unsupported);
    }

    std::vector<StaticUploadChunk> chunks;
    chunks.reserve(3u);
    chunks.push_back({
        assemblies.data(),
        static_cast<uint64_t>(assemblies.size()) * sizeof(StreamAssemblyDescriptor),
        sizeof(StreamAssemblyDescriptor),
        "assemblies buffer",
    });
    chunks.push_back({
        parts.data(),
        static_cast<uint64_t>(parts.size()) * sizeof(StreamAssemblyPartPlacement),
        sizeof(StreamAssemblyPartPlacement),
        "parts buffer",
    });
    if (!boneInfluences.empty()) {
        chunks.push_back({
            boneInfluences.data(),
            static_cast<uint64_t>(boneInfluences.size()) * sizeof(StreamAssemblyBoneInfluence),
            sizeof(StreamAssemblyBoneInfluence),
            "bone influences buffer",
        });
    }

    uint64_t totalStagingBytes = 0u;
    for (StaticUploadChunk& chunk : chunks) {
        chunk.stagingOffset = alignUp256(totalStagingBytes);
        totalStagingBytes = chunk.stagingOffset + chunk.bytes;
    }
    auto staging = device.createBuffer({
        .size = std::max<uint64_t>(totalStagingBytes, 16u),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!staging) {
        log = "StreamAssemblyRuntime: failed to allocate static staging buffer";
        return makeError(staging.error());
    }
    void* mapped = (*staging)->map();
    if (mapped == nullptr) {
        log = "StreamAssemblyRuntime: failed to map static staging buffer";
        return makeError(Error::Failure);
    }
    auto* dstBytes = static_cast<uint8_t*>(mapped);
    for (const StaticUploadChunk& chunk : chunks) {
        std::memcpy(dstBytes + chunk.stagingOffset, chunk.data, static_cast<size_t>(chunk.bytes));
    }
    (*staging)->flush({.offset = 0u, .size = totalStagingBytes});
    (*staging)->unmap();

    for (StaticUploadChunk& chunk : chunks) {
        auto created = device.createBuffer({
            .size = chunk.bytes,
            .structureStride = chunk.stride,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!created) {
            log = std::string("StreamAssemblyRuntime: failed to allocate device ") + chunk.label;
            return makeError(created.error());
        }
        chunk.dst = std::move(*created);
    }

    auto pool = device.createCommandPool(*uploadQueue);
    if (!pool) {
        log = "StreamAssemblyRuntime: failed to create static upload command pool";
        return makeError(pool.error());
    }
    auto commands = (*pool)->createCommandBuffer();
    if (!commands) {
        log = "StreamAssemblyRuntime: failed to create static upload command buffer";
        return makeError(commands.error());
    }
    if (auto r = (*commands)->begin(); !r) { return r; }
    std::vector<BufferBarrierDesc> barriers;
    barriers.reserve(chunks.size());
    for (const StaticUploadChunk& chunk : chunks) {
        auto srcSlice = (*staging)->slice({chunk.stagingOffset, chunk.bytes});
        if (!srcSlice) { return makeError(srcSlice.error()); }
        auto dstSlice = chunk.dst->slice({0u, chunk.bytes});
        if (!dstSlice) { return makeError(dstSlice.error()); }
        if (auto r = (*commands)->copyBuffer(*srcSlice, *dstSlice); !r) { return r; }
        barriers.push_back(BufferBarrierDesc{
            .buffer = chunk.dst.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {.offset = 0u, .size = chunk.bytes},
        });
    }
    if (auto r = (*commands)->synchronize(BarrierDesc{.buffers = barriers}); !r) { return r; }
    if (auto r = (*commands)->end(); !r) { return r; }
    if (auto r = submitStaticComputeUpload(device, *uploadQueue, **commands, computeQueue); !r) {
        log = "StreamAssemblyRuntime: failed to submit static device upload";
        return r;
    }

    device_ = &device;
    assembliesBuffer_ = std::move(chunks[0].dst);
    partsBuffer_ = std::move(chunks[1].dst);
    boneInfluencesBuffer_ = chunks.size() > 2u ? std::move(chunks[2].dst) : nullptr;
    cpuAssemblies_.assign(assemblies.begin(), assemblies.end());
    cpuParts_.assign(parts.begin(), parts.end());
    assemblyCount_ = static_cast<uint32_t>(assemblies.size());
    partCount_ = static_cast<uint32_t>(parts.size());
    boneInfluenceCount_ = static_cast<uint32_t>(boneInfluences.size());
    ++uploadRevision_;
    ++topologyRevision_;
    return {};
}

Result<> StreamAssemblyRuntime::initializeInstances(
    Device& device,
    uint32_t maxInstances,
    std::string& log)
{
    if (maxInstances == 0u) {
        log = "StreamAssemblyRuntime::initializeInstances requires maxInstances > 0";
        return makeError(Error::InvalidArgument);
    }

    const uint64_t bytes = static_cast<uint64_t>(maxInstances) * sizeof(StreamAssemblyInstance);
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        auto buf = device.createBuffer({
            .size = bytes,
            .structureStride = sizeof(StreamAssemblyInstance),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!buf) {
            log = "StreamAssemblyRuntime: failed to allocate assembly instances ring buffer";
            return makeError(buf.error());
        }
        instancesRing_[slot] = std::move(*buf);
    }

    device_ = &device;
    maxInstances_ = maxInstances;
    activeInstanceCount_ = 0u;
    ringSlot_ = kRingSlots - 1u;
    hasPreviousFrame_ = false;
    cpuInstances_.assign(maxInstances, StreamAssemblyInstance{});
    hadPreviousMask_.assign(maxInstances, 0u);
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        if (auto r = writeAssemblyHostBuffer(*instancesRing_[slot], cpuInstances_.data(), bytes, log); !r) {
            return r;
        }
    }
    return {};
}

void StreamAssemblyRuntime::beginFrame(bool resetHistory)
{
    if (maxInstances_ == 0u) { return; }
    ringSlot_ = hasPreviousFrame_ ? ((ringSlot_ + 1u) % kRingSlots) : 0u;
    if (hasPreviousFrame_ && !resetHistory) {
        for (uint32_t i = 0u; i < maxInstances_; ++i) {
            auto& inst = cpuInstances_[i];
            std::memcpy(inst.prevWorld0, inst.currWorld0, sizeof(inst.prevWorld0));
            std::memcpy(inst.prevWorld1, inst.currWorld1, sizeof(inst.prevWorld1));
            std::memcpy(inst.prevWorld2, inst.currWorld2, sizeof(inst.prevWorld2));
            std::memcpy(inst.prevWorld3, inst.currWorld3, sizeof(inst.prevWorld3));
            inst.prevBoneOffset = inst.currBoneOffset;
            inst.prevWindPhase = inst.windPhase;
            hadPreviousMask_[i] = (inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE) != 0u ? 1u : 0u;
        }
    } else {
        std::fill(hadPreviousMask_.begin(), hadPreviousMask_.end(), 0u);
    }
    hasPreviousFrame_ = true;
}

Result<> StreamAssemblyRuntime::setInstance(
    uint32_t slot,
    uint32_t assemblyIndex,
    uint32_t templateInstanceIndex,
    uint32_t templateGpuSceneInstanceIndex,
    const float (&world0)[4],
    const float (&world1)[4],
    const float (&world2)[4],
    const float (&world3)[4],
    bool visible)
{
    if (slot >= maxInstances_ || assemblyIndex >= assemblyCount_) {
        return makeError(Error::InvalidArgument);
    }
    auto& inst = cpuInstances_[slot];
    inst.assemblyIndex = assemblyIndex;
    inst.templateInstanceIndex = templateInstanceIndex;
    inst.templateGpuSceneInstanceIndex = templateGpuSceneInstanceIndex;
    if (visible) {
        inst.flags |= METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE;
    } else {
        inst.flags &= ~METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE;
    }
    std::memcpy(inst.currWorld0, world0, sizeof(inst.currWorld0));
    std::memcpy(inst.currWorld1, world1, sizeof(inst.currWorld1));
    std::memcpy(inst.currWorld2, world2, sizeof(inst.currWorld2));
    std::memcpy(inst.currWorld3, world3, sizeof(inst.currWorld3));
    if (hadPreviousMask_[slot] == 0u) {
        std::memcpy(inst.prevWorld0, world0, sizeof(inst.prevWorld0));
        std::memcpy(inst.prevWorld1, world1, sizeof(inst.prevWorld1));
        std::memcpy(inst.prevWorld2, world2, sizeof(inst.prevWorld2));
        std::memcpy(inst.prevWorld3, world3, sizeof(inst.prevWorld3));
    }
    activeInstanceCount_ = std::max(activeInstanceCount_, slot + 1u);
    return {};
}

Result<> StreamAssemblyRuntime::setInstanceSkinning(
    uint32_t slot,
    uint32_t boneCount,
    uint32_t currBoneOffset,
    uint32_t prevBoneOffset)
{
    if (slot >= maxInstances_) { return makeError(Error::InvalidArgument); }
    auto& inst = cpuInstances_[slot];
    if (boneCount > 0u) {
        inst.flags |= METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED;
    } else {
        inst.flags &= ~METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED;
    }
    inst.boneCount = boneCount;
    inst.currBoneOffset = currBoneOffset;
    inst.prevBoneOffset = hadPreviousMask_[slot] != 0u ? prevBoneOffset : currBoneOffset;
    return {};
}

Result<> StreamAssemblyRuntime::setInstanceWind(
    uint32_t slot,
    float windPhase,
    float prevWindPhase,
    float windStrength)
{
    if (slot >= maxInstances_) { return makeError(Error::InvalidArgument); }
    auto& inst = cpuInstances_[slot];
    if (std::abs(windStrength) > 1e-6f) {
        inst.flags |= METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND;
    } else {
        inst.flags &= ~METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND;
    }
    inst.windPhase = windPhase;
    inst.prevWindPhase = hadPreviousMask_[slot] != 0u ? prevWindPhase : windPhase;
    inst.windStrength = windStrength;
    return {};
}

void StreamAssemblyRuntime::setSkinBonesBuffer(Buffer* bonesBuffer, uint32_t boneCount)
{
    skinBonesBuffer_ = bonesBuffer;
    skinBoneCount_ = bonesBuffer != nullptr ? boneCount : 0u;
}

Result<> StreamAssemblyRuntime::rebuildSlotTable(std::string& log)
{
    std::vector<StreamAssemblyInstanceSlot> nextSlots;
    std::vector<StreamAssemblyShadowSlot> nextShadowSlots;
    nextSlots.reserve(static_cast<size_t>(activeInstanceCount_) * 4u);
    nextShadowSlots.reserve(static_cast<size_t>(activeInstanceCount_) * 4u);

    auto transformWorldSphereAabb = [](
        const float (&w0)[4], const float (&w1)[4], const float (&w2)[4], const float (&w3)[4],
        float lx, float ly, float lz, float lr, float extraPad,
        float (&outMin)[3], float (&outMax)[3]) {
        const float cx = w0[0] * lx + w1[0] * ly + w2[0] * lz + w3[0];
        const float cy = w0[1] * lx + w1[1] * ly + w2[1] * lz + w3[1];
        const float cz = w0[2] * lx + w1[2] * ly + w2[2] * lz + w3[2];
        const float sx = std::sqrt(w0[0] * w0[0] + w0[1] * w0[1] + w0[2] * w0[2]);
        const float sy = std::sqrt(w1[0] * w1[0] + w1[1] * w1[1] + w1[2] * w1[2]);
        const float sz = std::sqrt(w2[0] * w2[0] + w2[1] * w2[1] + w2[2] * w2[2]);
        const float r = std::max(lr, 0.0f) * std::max({sx, sy, sz, 1.0f}) + extraPad;
        outMin[0] = cx - r; outMin[1] = cy - r; outMin[2] = cz - r;
        outMax[0] = cx + r; outMax[1] = cy + r; outMax[2] = cz + r;
    };

    for (uint32_t instIdx = 0u; instIdx < activeInstanceCount_; ++instIdx) {
        const StreamAssemblyInstance& inst = cpuInstances_[instIdx];
        if (inst.assemblyIndex >= cpuAssemblies_.size()) { continue; }
        const StreamAssemblyDescriptor& desc = cpuAssemblies_[inst.assemblyIndex];
        const bool visible = (inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_VISIBLE) != 0u;
        const bool instDynamic =
            (inst.flags & (METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED | METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND)) != 0u ||
            std::memcmp(inst.currWorld0, inst.prevWorld0, sizeof(inst.currWorld0)) != 0 ||
            std::memcmp(inst.currWorld1, inst.prevWorld1, sizeof(inst.currWorld1)) != 0 ||
            std::memcmp(inst.currWorld2, inst.prevWorld2, sizeof(inst.currWorld2)) != 0 ||
            std::memcmp(inst.currWorld3, inst.prevWorld3, sizeof(inst.currWorld3)) != 0;

        const bool hasVoxelProxy =
            desc.voxelClusterIndex != METALLIC_STREAM_ASSEMBLY_INVALID_INDEX ||
            desc.ultraFarVoxelClusterIndex != METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
        const bool keepBase = desc.basePrimitiveIndex != METALLIC_STREAM_ASSEMBLY_INVALID_INDEX &&
            ((desc.flags & METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED) != 0u || desc.partCount == 0u);
        if (keepBase) {
            const uint32_t slotIdx = static_cast<uint32_t>(nextSlots.size());
            nextSlots.push_back(StreamAssemblyInstanceSlot{
                .assemblyInstanceIndex = instIdx,
                .partIndex = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX,
                .primitiveIndex = desc.basePrimitiveIndex,
                .materialIndex = desc.baseMaterialIndex,
            });
            StreamAssemblyShadowSlot sh{};
            sh.slotIndex = slotIdx;
            sh.assemblyInstanceIndex = instIdx;
            sh.partIndex = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
            sh.primitiveIndex = desc.basePrimitiveIndex;
            sh.materialIndex = desc.baseMaterialIndex;
            sh.templateInstanceIndex = inst.templateInstanceIndex;
            sh.visible = visible;
            sh.dynamic = instDynamic;
            sh.hasVoxelProxy = hasVoxelProxy;
            transformWorldSphereAabb(
                inst.currWorld0, inst.currWorld1, inst.currWorld2, inst.currWorld3,
                desc.boundsCenterX, desc.boundsCenterY, desc.boundsCenterZ, desc.boundsRadius,
                0.05f, sh.boundsMin, sh.boundsMax);
            nextShadowSlots.push_back(sh);
        }

        for (uint32_t p = 0u; p < desc.partCount; ++p) {
            const uint32_t partIdx = desc.partOffset + p;
            if (partIdx >= cpuParts_.size()) { break; }
            const StreamAssemblyPartPlacement& part = cpuParts_[partIdx];
            const uint32_t slotIdx = static_cast<uint32_t>(nextSlots.size());
            nextSlots.push_back(StreamAssemblyInstanceSlot{
                .assemblyInstanceIndex = instIdx,
                .partIndex = partIdx,
                .primitiveIndex = part.partPrimitiveIndex,
                .materialIndex = part.materialOverrideIndex,
            });
            // Transform part local sphere through localToAssembly into Assembly space, then into world space.
            const float ax = part.localToAssemblyRow0[0] * part.boundsCenterX +
                part.localToAssemblyRow0[1] * part.boundsCenterY +
                part.localToAssemblyRow0[2] * part.boundsCenterZ + part.localToAssemblyRow0[3];
            const float ay = part.localToAssemblyRow1[0] * part.boundsCenterX +
                part.localToAssemblyRow1[1] * part.boundsCenterY +
                part.localToAssemblyRow1[2] * part.boundsCenterZ + part.localToAssemblyRow1[3];
            const float az = part.localToAssemblyRow2[0] * part.boundsCenterX +
                part.localToAssemblyRow2[1] * part.boundsCenterY +
                part.localToAssemblyRow2[2] * part.boundsCenterZ + part.localToAssemblyRow2[3];
            const float ps0 = std::sqrt(
                part.localToAssemblyRow0[0] * part.localToAssemblyRow0[0] +
                part.localToAssemblyRow1[0] * part.localToAssemblyRow1[0] +
                part.localToAssemblyRow2[0] * part.localToAssemblyRow2[0]);
            const float ps1 = std::sqrt(
                part.localToAssemblyRow0[1] * part.localToAssemblyRow0[1] +
                part.localToAssemblyRow1[1] * part.localToAssemblyRow1[1] +
                part.localToAssemblyRow2[1] * part.localToAssemblyRow2[1]);
            const float ps2 = std::sqrt(
                part.localToAssemblyRow0[2] * part.localToAssemblyRow0[2] +
                part.localToAssemblyRow1[2] * part.localToAssemblyRow1[2] +
                part.localToAssemblyRow2[2] * part.localToAssemblyRow2[2]);
            const float partAsmRadius = std::max(part.boundsRadius, 0.05f) * std::max({ps0, ps1, ps2, 1.0f});
            const bool partSkinned = (inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_SKINNED) != 0u &&
                part.boneInfluenceCount > 0u;
            const bool partWind = (inst.flags & METALLIC_STREAM_ASSEMBLY_INST_FLAG_WIND) != 0u &&
                (part.flags & METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND) != 0u;
            // Conservative padding for rigid skeletal articulation & wind sway in shadow bounds.
            const float extraPad = (partSkinned ? std::max(desc.boundsRadius, 1.0f) : 0.0f) +
                (partWind ? std::abs(inst.windStrength) * std::max(std::abs(part.windAmplitudeScale), 0.5f) + 0.25f : 0.0f) +
                0.05f;
            StreamAssemblyShadowSlot sh{};
            sh.slotIndex = slotIdx;
            sh.assemblyInstanceIndex = instIdx;
            sh.partIndex = partIdx;
            sh.primitiveIndex = part.partPrimitiveIndex;
            sh.materialIndex = part.materialOverrideIndex;
            sh.templateInstanceIndex = inst.templateInstanceIndex;
            sh.visible = visible;
            sh.dynamic = instDynamic || partSkinned || partWind;
            sh.hasVoxelProxy = hasVoxelProxy;
            transformWorldSphereAabb(
                inst.currWorld0, inst.currWorld1, inst.currWorld2, inst.currWorld3,
                ax, ay, az, partAsmRadius, extraPad, sh.boundsMin, sh.boundsMax);
            nextShadowSlots.push_back(sh);
        }
    }

    const bool slotsChanged = nextSlots.size() != cpuSlots_.size() ||
        (!nextSlots.empty() && std::memcmp(nextSlots.data(), cpuSlots_.data(),
            nextSlots.size() * sizeof(StreamAssemblyInstanceSlot)) != 0);
    cpuShadowSlots_ = std::move(nextShadowSlots);

    if (slotsChanged || (slotsBuffer_ == nullptr && !nextSlots.empty())) {
        cpuSlots_ = std::move(nextSlots);
        slotCount_ = static_cast<uint32_t>(cpuSlots_.size());
        ++topologyRevision_;
        if (slotCount_ > 0u && device_ != nullptr) {
            if (slotsBuffer_ == nullptr || slotCount_ > slotCapacity_) {
                uint32_t nextCap = std::max(slotCapacity_, 256u);
                while (nextCap < slotCount_) { nextCap *= 2u; }
                auto created = device_->createBuffer({
                    .size = static_cast<uint64_t>(nextCap) * sizeof(StreamAssemblyInstanceSlot),
                    .structureStride = sizeof(StreamAssemblyInstanceSlot),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::HostUpload,
                });
                if (!created) {
                    log = "StreamAssemblyRuntime: failed to allocate slot table buffer";
                    return makeError(created.error());
                }
                slotsBuffer_ = std::move(*created);
                slotCapacity_ = nextCap;
            }
            const uint64_t slotBytes = static_cast<uint64_t>(slotCount_) * sizeof(StreamAssemblyInstanceSlot);
            if (auto r = writeAssemblyHostBuffer(*slotsBuffer_, cpuSlots_.data(), slotBytes, log); !r) {
                return r;
            }
        }
    }
    return {};
}

Result<> StreamAssemblyRuntime::upload(std::string& log)
{
    if (maxInstances_ == 0u || instancesRing_[ringSlot_] == nullptr) {
        log = "StreamAssemblyRuntime: instances not initialized";
        return makeError(Error::InvalidArgument);
    }
    if (auto r = rebuildSlotTable(log); !r) {
        return r;
    }
    const uint32_t count = std::max(activeInstanceCount_, 1u);
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(StreamAssemblyInstance);
    if (auto r = writeAssemblyHostBuffer(*instancesRing_[ringSlot_], cpuInstances_.data(), bytes, log); !r) {
        return r;
    }
    ++uploadRevision_;
    return {};
}

Result<> StreamAssemblyRuntime::loadFromAsset(
    Device& device,
    const scene::MeshletStreamAsset& asset,
    std::span<const uint32_t> gpuSceneInstanceMapping,
    std::string& log)
{
    if (!asset.hasAssemblies()) {
        clear();
        return {};
    }
    const auto srcAssemblies = asset.assemblies();
    const auto srcParts = asset.assemblyParts();
    const auto srcInfluences = asset.assemblyBoneInfluences();
    const auto srcInstances = asset.assemblyInstances();

    std::vector<StreamAssemblyDescriptor> dstAssemblies(srcAssemblies.size());
    std::memcpy(dstAssemblies.data(), srcAssemblies.data(), srcAssemblies.size_bytes());
    std::vector<StreamAssemblyPartPlacement> dstParts(srcParts.size());
    if (!srcParts.empty()) {
        std::memcpy(dstParts.data(), srcParts.data(), srcParts.size_bytes());
    }
    std::vector<StreamAssemblyBoneInfluence> dstInfluences(srcInfluences.size());
    if (!srcInfluences.empty()) {
        std::memcpy(dstInfluences.data(), srcInfluences.data(), srcInfluences.size_bytes());
    }

    if (auto r = setDefinitions(device, dstAssemblies, dstParts, dstInfluences, log); !r) {
        return r;
    }
    const uint32_t instanceCount = static_cast<uint32_t>(srcInstances.size());
    if (instanceCount == 0u) {
        activeInstanceCount_ = 0u;
        return {};
    }
    if (auto r = initializeInstances(device, instanceCount, log); !r) {
        return r;
    }
    beginFrame(true);
    std::memcpy(cpuInstances_.data(), srcInstances.data(), srcInstances.size_bytes());
    for (uint32_t i = 0u; i < instanceCount; ++i) {
        StreamAssemblyInstance& inst = cpuInstances_[i];
        if (inst.templateInstanceIndex < gpuSceneInstanceMapping.size() &&
            gpuSceneInstanceMapping[inst.templateInstanceIndex] != UINT32_MAX) {
            inst.templateGpuSceneInstanceIndex = gpuSceneInstanceMapping[inst.templateInstanceIndex];
        } else {
            inst.templateGpuSceneInstanceIndex = 0u;
        }
        hadPreviousMask_[i] = 1u;
    }
    activeInstanceCount_ = instanceCount;
    return upload(log);
}

Result<> StreamAssemblyRuntime::updateTemplateGpuSceneMapping(
    std::span<const uint32_t> gpuSceneInstanceMapping,
    std::string& log)
{
    if (activeInstanceCount_ == 0u || instancesRing_[ringSlot_] == nullptr) {
        return {};
    }
    bool changed = false;
    for (uint32_t i = 0u; i < activeInstanceCount_; ++i) {
        StreamAssemblyInstance& inst = cpuInstances_[i];
        const uint32_t mapped =
            (inst.templateInstanceIndex < gpuSceneInstanceMapping.size() &&
             gpuSceneInstanceMapping[inst.templateInstanceIndex] != UINT32_MAX)
                ? gpuSceneInstanceMapping[inst.templateInstanceIndex]
                : 0u;
        if (inst.templateGpuSceneInstanceIndex != mapped) {
            inst.templateGpuSceneInstanceIndex = mapped;
            changed = true;
        }
    }
    if (!changed) {
        return {};
    }
    return upload(log);
}

StreamAssemblyBindingView StreamAssemblyRuntime::bindingView() const
{
    if (!initialized() || activeInstanceCount_ == 0u) { return {}; }
    return StreamAssemblyBindingView{
        .assemblies = assembliesBuffer_.get(),
        .parts = partsBuffer_.get(),
        .boneInfluences = boneInfluencesBuffer_.get(),
        .instances = instancesRing_[ringSlot_].get(),
        .skinBones = skinBonesBuffer_,
        .slots = slotsBuffer_.get(),
        .assemblyCount = assemblyCount_,
        .partCount = partCount_,
        .boneInfluenceCount = boneInfluenceCount_,
        .instanceCount = activeInstanceCount_,
        .skinBoneCount = skinBoneCount_,
        .slotCount = slotCount_,
        .revision = uploadRevision_,
        .topologyRevision = topologyRevision_,
        .cpuShadowSlots = cpuShadowSlots_,
    };
}

void StreamAssemblyRuntime::clear()
{
    device_ = nullptr;
    assembliesBuffer_.reset();
    partsBuffer_.reset();
    boneInfluencesBuffer_.reset();
    slotsBuffer_.reset();
    for (auto& buf : instancesRing_) { buf.reset(); }
    skinBonesBuffer_ = nullptr;
    skinBoneCount_ = 0u;
    assemblyCount_ = 0u;
    partCount_ = 0u;
    boneInfluenceCount_ = 0u;
    maxInstances_ = 0u;
    activeInstanceCount_ = 0u;
    slotCount_ = 0u;
    slotCapacity_ = 0u;
    ringSlot_ = 0u;
    hasPreviousFrame_ = false;
    uploadRevision_ = 0u;
    topologyRevision_ = 0u;
    cpuAssemblies_.clear();
    cpuParts_.clear();
    cpuInstances_.clear();
    cpuSlots_.clear();
    cpuShadowSlots_.clear();
    hadPreviousMask_.clear();
}

} // namespace metallic::render
