#include "Runtime/Render/Streamer/StreamVoxelRayTracing.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace metallic::render {
namespace {

constexpr uint32_t kSidecarRingSlots = 3u;
constexpr uint32_t kAabbStrideBytes = 24u; // sizeof(VkAabbPositionsKHR)

Result<> uploadHostBytes(Buffer& buffer, const void* data, uint64_t bytes)
{
    if (bytes == 0u) { return {}; }
    void* mapped = buffer.map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(mapped, data, bytes);
    buffer.flush({0u, bytes});
    buffer.unmap();
    return {};
}

struct CachedClusterBLASSet {
    Buffer* sourceClusters = nullptr;
    Buffer* sourceBricks = nullptr;
    uint32_t clusterCount = 0u;
    uint32_t brickCount = 0u;
    uint64_t definitionsRevision = 0u;
    std::unique_ptr<Buffer> aabbsBuffer;
    std::unique_ptr<Buffer> scratchBuffer;
    std::unique_ptr<Buffer> clusterBlasAddresses;
    ResourceLease aabbsLease;
    ResourceLease clusterBlasAddressesLease;
    std::vector<std::unique_ptr<RayTracingAccelerationStructure>> clusterBlases;
};

} // namespace

struct StreamVoxelRayTracing::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;

    std::array<std::unique_ptr<Buffer>, kSidecarRingSlots> sidecarRing{};
    uint32_t sidecarSlot = 0u;

    std::shared_ptr<CachedClusterBLASSet> blasSet;
    uint64_t totalBlasBuilds = 0u;
    uint64_t lastPublishedRevision = UINT64_MAX;
    bool lastPublishedEnabled = false;
};

StreamVoxelRayTracing::StreamVoxelRayTracing() : impl_(std::make_unique<Impl>()) {}
StreamVoxelRayTracing::~StreamVoxelRayTracing() = default;

Result<> StreamVoxelRayTracing::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);

    for (uint32_t i = 0u; i < kSidecarRingSlots; ++i) {
        auto buf = device.createBuffer({
            .size = sizeof(StreamVoxelRayGeometry),
            .structureStride = sizeof(StreamVoxelRayGeometry),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!buf) {
            log = "StreamVoxelRayTracing: failed to allocate sidecar ring buffer";
            return makeError(buf.error());
        }
        p.sidecarRing[i] = std::move(*buf);
    }

    ShaderCompileResult compiled;
    auto result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamVoxelRayTracing",
        .entryPointName = "streamVoxelRayBuildMain",
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }

    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = "StreamVoxelRayTracing.streamVoxelRayBuildMain",
    }).transform([&](auto value) { p.shader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.shader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamVoxelRayBuildPush),
        }).transform([&](auto value) { p.pipeline = std::move(value); });
    }
    if (!result) {
        log = "StreamVoxelRayTracing: failed to create compute pipeline";
    }
    return result;
}

Result<> StreamVoxelRayTracing::recordBuildAndPublish(
    CommandBuffer& commands,
    const StreamVoxelRayTracingInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.pipeline == nullptr) {
        log = "StreamVoxelRayTracing: not initialized";
        return makeError(Error::InvalidArgument);
    }

    const bool hasVoxelInstances = inputs.voxel.valid() ||
        (inputs.voxel.hasDefinitions() && inputs.dynamicInstances != nullptr &&
         inputs.voxelStats != nullptr && inputs.tlasDynamicSlotCount > 0u);

    auto* recording = RenderFrameContext::from(commands);

    // Clear sidecar when voxels are inactive or removed.
    if (!hasVoxelInstances) {
        if (inputs.blasHeader != nullptr && inputs.blasHeaderHandle != UINT32_MAX) {
            const bool changed = p.lastPublishedEnabled || p.lastPublishedRevision != inputs.streamVoxelRevision;
            if (auto r = p.registry->bind(commands, {}); !r) { return r; }

            StreamVoxelRayBuildPush push{};
            push.sidecarAddress = 0ull;
            push.clustersBuffer = UINT32_MAX;
            push.bricksBuffer = UINT32_MAX;
            push.instancesBuffer = UINT32_MAX;
            push.dynamicInstancesBuffer = UINT32_MAX;
            push.voxelStatsBuffer = UINT32_MAX;
            push.clusterBlasAddressesBuffer = UINT32_MAX;
            push.aabbsOutBuffer = UINT32_MAX;
            push.tlasInstancesBuffer = UINT32_MAX;
            push.blasHeaderBuffer = inputs.blasHeaderHandle;
            push.phase = 3u;
            push.enabled = 0u;
            push.bumpSemanticChange = changed ? 1u : 0u;
            if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }

            p.lastPublishedEnabled = false;
            p.lastPublishedRevision = inputs.streamVoxelRevision;
        }
        return {};
    }

    if (inputs.voxel.cpuClusters == nullptr) {
        log = "StreamVoxelRayTracing: StreamVoxelBindingView missing cpuClusters metadata";
        return makeError(Error::InvalidArgument);
    }

    // Transient bindless leases for voxel source buffers (kept alive via frame context).
    auto clustersLease = p.registry->storageBuffer(*inputs.voxel.clusters);
    auto bricksLease = p.registry->storageBuffer(*inputs.voxel.bricks);
    if (!clustersLease || !bricksLease) {
        log = "StreamVoxelRayTracing: failed to register voxel clusters/bricks leases";
        return makeError(!clustersLease ? clustersLease.error() : bricksLease.error());
    }
    ResourceLease instancesLease;
    if (inputs.voxel.instances != nullptr && inputs.voxel.instanceCount > 0u) {
        auto leased = p.registry->storageBuffer(*inputs.voxel.instances);
        if (!leased) {
            log = "StreamVoxelRayTracing: failed to register voxel instances lease";
            return makeError(leased.error());
        }
        instancesLease = std::move(*leased);
    }
    ResourceLease dynLease, statsLease;
    if (inputs.dynamicInstances != nullptr && inputs.voxelStats != nullptr && inputs.tlasDynamicSlotCount > 0u) {
        auto d = p.registry->storageBuffer(*inputs.dynamicInstances);
        auto s = p.registry->storageBuffer(*inputs.voxelStats);
        if (!d || !s) {
            log = "StreamVoxelRayTracing: failed to register dynamic voxel proxy leases";
            return makeError(!d ? d.error() : s.error());
        }
        dynLease = std::move(*d);
        statsLease = std::move(*s);
    }

    // Retain transient leases until command completion.
    struct LeaseHolder {
        ResourceLease a, b, c, d, e;
    };
    auto leaseHolder = std::make_shared<LeaseHolder>(LeaseHolder{
        std::move(*clustersLease),
        std::move(*bricksLease),
        std::move(instancesLease),
        std::move(dynLease),
        std::move(statsLease),
    });
    if (recording != nullptr) { recording->retain(leaseHolder); }

    const bool needBlasRebuild =
        !p.blasSet ||
        p.blasSet->sourceClusters != inputs.voxel.clusters ||
        p.blasSet->sourceBricks != inputs.voxel.bricks ||
        p.blasSet->clusterCount != inputs.voxel.clusterCount ||
        p.blasSet->brickCount != inputs.voxel.brickCount ||
        p.blasSet->definitionsRevision != inputs.voxel.definitionsRevision;

    if (needBlasRebuild) {
        auto nextSet = std::make_shared<CachedClusterBLASSet>();
        nextSet->sourceClusters = inputs.voxel.clusters;
        nextSet->sourceBricks = inputs.voxel.bricks;
        nextSet->clusterCount = inputs.voxel.clusterCount;
        nextSet->brickCount = inputs.voxel.brickCount;
        nextSet->definitionsRevision = inputs.voxel.definitionsRevision;

        const uint64_t aabbsBytes = std::max<uint64_t>(uint64_t(inputs.voxel.brickCount) * kAabbStrideBytes, kAabbStrideBytes);
        auto aabbsBuf = p.device->createBuffer({
            .size = aabbsBytes,
            .structureStride = sizeof(float),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!aabbsBuf) {
            log = "StreamVoxelRayTracing: failed to allocate AABB input buffer";
            return makeError(aabbsBuf.error());
        }
        nextSet->aabbsBuffer = std::move(*aabbsBuf);

        auto aabbsLease = p.registry->storageBuffer(*nextSet->aabbsBuffer);
        if (!aabbsLease) {
            log = "StreamVoxelRayTracing: failed to register AABB input buffer lease";
            return makeError(aabbsLease.error());
        }
        nextSet->aabbsLease = std::move(*aabbsLease);

        RayTracingAccelerationStructureProperties rtasProps{};
        if (auto r = p.device->queryRayTracingAccelerationStructureProperties()
                .transform([&](auto v) { rtasProps = std::move(v); });
            !r) {
            log = "StreamVoxelRayTracing: failed to query RTAS properties";
            return r;
        }

        uint64_t maxScratchSize = 256ull;
        nextSet->clusterBlases.resize(inputs.voxel.clusterCount);
        std::vector<uint64_t> blasAddresses(inputs.voxel.clusterCount, 0ull);
        for (uint32_t c = 0u; c < inputs.voxel.clusterCount; ++c) {
            const StreamVoxelCluster& cluster = inputs.voxel.cpuClusters[c];
            if (cluster.brickCount == 0u ||
                cluster.brickOffset + cluster.brickCount > inputs.voxel.brickCount) {
                continue;
            }
            const RayTracingAccelerationStructureBuildInputs blasInputs{
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Aabbs,
                .primitiveCount = cluster.brickCount,
            };
            RayTracingAccelerationStructureBuildSizes blasSizes{};
            if (auto r = p.device->queryRayTracingAccelerationStructureBuildSizes(blasInputs)
                    .transform([&](auto v) { blasSizes = std::move(v); });
                !r) {
                log = "StreamVoxelRayTracing: failed to query AABB BLAS build sizes";
                return r;
            }
            maxScratchSize = std::max(maxScratchSize, blasSizes.buildScratchSize);
            auto blas = p.device->createRayTracingAccelerationStructure({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .size = blasSizes.accelerationStructureSize,
            });
            if (!blas) {
                log = "StreamVoxelRayTracing: failed to create cluster AABB BLAS";
                return makeError(blas.error());
            }
            blasAddresses[c] = (*blas)->deviceAddress();
            nextSet->clusterBlases[c] = std::move(*blas);
        }

        auto scratchBuf = p.device->createBuffer({
            .size = maxScratchSize + rtasProps.scratchAlignment,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!scratchBuf) {
            log = "StreamVoxelRayTracing: failed to allocate AABB BLAS scratch buffer";
            return makeError(scratchBuf.error());
        }
        nextSet->scratchBuffer = std::move(*scratchBuf);

        const uint64_t addrBytes = std::max<uint64_t>(uint64_t(inputs.voxel.clusterCount) * sizeof(uint64_t), sizeof(uint64_t));
        auto addrBuf = p.device->createBuffer({
            .size = addrBytes,
            .structureStride = sizeof(uint64_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!addrBuf) {
            log = "StreamVoxelRayTracing: failed to allocate cluster BLAS addresses buffer";
            return makeError(addrBuf.error());
        }
        if (auto r = uploadHostBytes(**addrBuf, blasAddresses.data(), uint64_t(blasAddresses.size()) * sizeof(uint64_t)); !r) {
            log = "StreamVoxelRayTracing: failed to upload cluster BLAS addresses";
            return r;
        }
        nextSet->clusterBlasAddresses = std::move(*addrBuf);

        auto addrLease = p.registry->storageBuffer(*nextSet->clusterBlasAddresses);
        if (!addrLease) {
            log = "StreamVoxelRayTracing: failed to register cluster BLAS addresses lease";
            return makeError(addrLease.error());
        }
        nextSet->clusterBlasAddressesLease = std::move(*addrLease);

        // Phase 0: Generate cluster-local VkAabbPositionsKHR on GPU.
        commands.hostWriteBarrier();
        std::vector<ResourceLease> phase0Leases{leaseHolder->a, leaseHolder->b, nextSet->aabbsLease};
        if (auto r = p.registry->bind(commands, phase0Leases); !r) { return r; }

        StreamVoxelRayBuildPush aabbPush{};
        aabbPush.clustersBuffer = leaseHolder->a.shaderIndex();
        aabbPush.bricksBuffer = leaseHolder->b.shaderIndex();
        aabbPush.aabbsOutBuffer = nextSet->aabbsLease.shaderIndex();
        aabbPush.clusterCount = inputs.voxel.clusterCount;
        aabbPush.brickCount = inputs.voxel.brickCount;
        aabbPush.phase = 0u;
        aabbPush.enabled = 1u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &aabbPush, sizeof(aabbPush)); !r) { return r; }
        if (auto r = commands.dispatch(inputs.voxel.clusterCount, 1u, 1u); !r) { return r; }

        const MemoryBarrierDesc aabbToBlas{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::AccelerationStructureBuild,
                      AccessBits::ShaderRead | AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
        };
        if (auto r = commands.synchronize({.memory = {&aabbToBlas, 1}}); !r) { return r; }

        auto scratchSlice = nextSet->scratchBuffer->slice();
        if (!scratchSlice) { return makeError(Error::InvalidArgument); }

        bool builtAny = false;
        for (uint32_t c = 0u; c < inputs.voxel.clusterCount; ++c) {
            if (!nextSet->clusterBlases[c]) { continue; }
            const StreamVoxelCluster& cluster = inputs.voxel.cpuClusters[c];
            if (builtAny) {
                // Scratch buffer is reused across cluster BLASes; serialize scratch writes cleanly.
                const MemoryBarrierDesc scratchReuse{
                    .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                    .after = {PipelineStageBits::AccelerationStructureBuild,
                              AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
                };
                if (auto r = commands.synchronize({.memory = {&scratchReuse, 1}}); !r) { return r; }
            }
            const uint64_t offset = uint64_t(cluster.brickOffset) * kAabbStrideBytes;
            const uint64_t size = uint64_t(cluster.brickCount) * kAabbStrideBytes;
            auto aabbSlice = nextSet->aabbsBuffer->slice({offset, size});
            if (!aabbSlice) { return makeError(Error::InvalidArgument); }

            if (auto r = commands.buildRayTracingAccelerationStructure({
                    .destination = nextSet->clusterBlases[c].get(),
                    .mode = RayTracingAccelerationStructureBuildMode::Build,
                    .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Aabbs,
                    .primitiveCount = cluster.brickCount,
                    .aabbBuffer = *aabbSlice,
                    .aabbStride = kAabbStrideBytes,
                    .geometryOpaque = false,
                    .scratchBuffer = *scratchSlice,
                    .graphManagedSynchronization = true,
                });
                !r) {
                log = "StreamVoxelRayTracing: failed to build cluster AABB BLAS";
                return r;
            }
            builtAny = true;
        }

        if (builtAny) {
            const MemoryBarrierDesc blasDone{
                .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                .after = {PipelineStageBits::AccelerationStructureBuild | PipelineStageBits::ComputeShader,
                          AccessBits::AccelerationStructureRead | AccessBits::ShaderRead},
            };
            if (auto r = commands.synchronize({.memory = {&blasDone, 1}}); !r) { return r; }
        }

        if (p.blasSet && recording != nullptr) {
            recording->retain(p.blasSet);
        }
        p.blasSet = std::move(nextSet);
        ++p.totalBlasBuilds;
    }

    if (recording != nullptr && p.blasSet) {
        recording->retain(p.blasSet);
    }

    // Upload StreamVoxelRayGeometry BDA sidecar into the next ring slot.
    const uint32_t slot = p.sidecarSlot++ % kSidecarRingSlots;
    StreamVoxelRayGeometry sidecar{};
    sidecar.clusters = inputs.voxel.clusters->deviceAddress();
    sidecar.bricks = inputs.voxel.bricks->deviceAddress();
    sidecar.attributes = inputs.voxel.attributes->deviceAddress();
    sidecar.staticInstances = (inputs.voxel.instances != nullptr && inputs.voxel.instanceCount > 0u)
        ? inputs.voxel.instances->deviceAddress()
        : 0ull;
    sidecar.dynamicInstances = (inputs.dynamicInstances != nullptr && inputs.tlasDynamicSlotCount > 0u)
        ? inputs.dynamicInstances->deviceAddress()
        : 0ull;
    sidecar.voxelStats = (inputs.voxelStats != nullptr && inputs.tlasDynamicSlotCount > 0u)
        ? inputs.voxelStats->deviceAddress()
        : 0ull;
    sidecar.clusterCount = inputs.voxel.clusterCount;
    sidecar.brickCount = inputs.voxel.brickCount;
    sidecar.attributeCount = inputs.voxel.attributeCount;
    sidecar.staticInstanceCount = inputs.voxel.instanceCount;
    sidecar.dynamicInstanceCapacity = inputs.dynamicInstanceCapacity;
    sidecar.revisionLow = static_cast<uint32_t>(inputs.streamVoxelRevision & 0xffffffffull);
    sidecar.revisionHigh = static_cast<uint32_t>(inputs.streamVoxelRevision >> 32u);
    sidecar.flags = 1u;

    if (auto r = uploadHostBytes(*p.sidecarRing[slot], &sidecar, sizeof(sidecar)); !r) {
        log = "StreamVoxelRayTracing: failed to upload StreamVoxelRayGeometry sidecar";
        return r;
    }

    commands.hostWriteBarrier();
    std::vector<ResourceLease> emitLeases{
        leaseHolder->a, leaseHolder->b,
        p.blasSet->clusterBlasAddressesLease, p.blasSet->aabbsLease};
    if (leaseHolder->c.valid()) { emitLeases.push_back(leaseHolder->c); }
    if (leaseHolder->d.valid()) { emitLeases.push_back(leaseHolder->d); }
    if (leaseHolder->e.valid()) { emitLeases.push_back(leaseHolder->e); }
    for (Buffer* buf : {inputs.voxel.clusters, inputs.voxel.bricks, inputs.voxel.attributes,
            inputs.voxel.instances, inputs.dynamicInstances, inputs.voxelStats, p.sidecarRing[slot].get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (recording != nullptr) { recording->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, emitLeases); !r) { return r; }

    StreamVoxelRayBuildPush push{};
    push.sidecarAddress = p.sidecarRing[slot]->deviceAddress();
    push.clustersBuffer = leaseHolder->a.shaderIndex();
    push.bricksBuffer = leaseHolder->b.shaderIndex();
    push.instancesBuffer = leaseHolder->c.valid() ? leaseHolder->c.shaderIndex() : UINT32_MAX;
    push.dynamicInstancesBuffer = leaseHolder->d.valid() ? leaseHolder->d.shaderIndex() : UINT32_MAX;
    push.voxelStatsBuffer = leaseHolder->e.valid() ? leaseHolder->e.shaderIndex() : UINT32_MAX;
    push.clusterBlasAddressesBuffer = p.blasSet->clusterBlasAddressesLease.shaderIndex();
    push.aabbsOutBuffer = p.blasSet->aabbsLease.shaderIndex();
    push.tlasInstancesBuffer = inputs.tlasInstancesHandle;
    push.blasHeaderBuffer = inputs.blasHeaderHandle;
    push.clusterCount = inputs.voxel.clusterCount;
    push.brickCount = inputs.voxel.brickCount;
    push.staticInstanceCount = inputs.voxel.instanceCount;
    push.dynamicInstanceCapacity = inputs.dynamicInstanceCapacity;
    push.tlasStaticBaseOffset = inputs.tlasStaticBaseOffset;
    push.tlasDynamicBaseOffset = inputs.tlasDynamicBaseOffset;
    push.tlasDynamicSlotCount = inputs.tlasDynamicSlotCount;
    push.tlasInstanceMask = inputs.tlasInstanceMask;
    push.enabled = 1u;

    // Phase 1: Emit static Voxel TLAS instances.
    if (inputs.voxel.instanceCount > 0u && leaseHolder->c.valid() && inputs.tlasInstancesHandle != UINT32_MAX) {
        push.phase = 1u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        const uint32_t groups = (inputs.voxel.instanceCount + 63u) / 64u;
        if (auto r = commands.dispatch(groups, 1u, 1u); !r) { return r; }
    }

    // Phase 2: Emit dynamic Assembly voxel proxy TLAS instances (when enabled).
    if (inputs.tlasDynamicSlotCount > 0u && inputs.tlasInstancesHandle != UINT32_MAX) {
        push.phase = 2u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        const uint32_t groups = (inputs.tlasDynamicSlotCount + 63u) / 64u;
        if (auto r = commands.dispatch(groups, 1u, 1u); !r) { return r; }
    }

    // Phase 3: Publish StreamVoxelRayGeometry BDA sidecar into blasHeader[40..43].
    if (inputs.blasHeader != nullptr && inputs.blasHeaderHandle != UINT32_MAX) {
        const bool revisionChanged = !p.lastPublishedEnabled ||
            p.lastPublishedRevision != inputs.streamVoxelRevision;
        push.phase = 3u;
        push.bumpSemanticChange = revisionChanged ? 1u : 0u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
        p.lastPublishedEnabled = true;
        p.lastPublishedRevision = inputs.streamVoxelRevision;
    }

    return {};
}

uint32_t StreamVoxelRayTracing::builtClusterBlasCount() const
{
    return impl_->blasSet ? impl_->blasSet->clusterCount : 0u;
}

uint64_t StreamVoxelRayTracing::blasBuildCount() const
{
    return impl_->totalBlasBuilds;
}

} // namespace metallic::render
