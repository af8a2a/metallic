#include "Runtime/Render/StreamVoxel.h"
#include "Runtime/Render/Core/StaticTextureUpload.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

namespace metallic::render {

static_assert(sizeof(scene::MeshletStreamVoxelBrick) == sizeof(StreamVoxelBrick));
static_assert(sizeof(scene::MeshletStreamVoxelCluster) == sizeof(StreamVoxelCluster));
static_assert(sizeof(scene::MeshletStreamVoxelAttribute) == sizeof(StreamVoxelAttribute));
static_assert(sizeof(scene::MeshletStreamVoxelInstance) == sizeof(StreamVoxelInstance));
static_assert(offsetof(scene::MeshletStreamVoxelCluster, voxelSize) == offsetof(StreamVoxelCluster, voxelSize));
static_assert(offsetof(scene::MeshletStreamVoxelInstance, currWorld0) == offsetof(StreamVoxelInstance, currWorld0));
static_assert(offsetof(scene::MeshletStreamVoxelInstance, prevWorld0) == offsetof(StreamVoxelInstance, prevWorld0));
namespace {

Result<> writeVoxelHostBuffer(Buffer& buffer, const void* data, uint64_t byteSize, std::string& log)
{
    if (byteSize == 0u) { return {}; }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        log = "StreamVoxelRuntime: failed to map host-upload buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, data, static_cast<size_t>(byteSize));
    buffer.flush({.offset = 0u, .size = byteSize});
    buffer.unmap();
    return {};
}

uint16_t floatToHalfBits(float value)
{
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t exp = int32_t((bits >> 23u) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) { return static_cast<uint16_t>(sign); }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10u) | (mant >> 13u));
}

int32_t floorDiv4(int32_t v)
{
    return v >= 0 ? (v / 4) : -(((-v) + 3) / 4);
}

} // namespace

uint32_t packStreamVoxelNormal(float nx, float ny, float nz)
{
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
        nx /= len; ny /= len; nz /= len;
    } else {
        nx = 0.0f; ny = 1.0f; nz = 0.0f;
    }
    const float invL1 = 1.0f / (std::abs(nx) + std::abs(ny) + std::abs(nz) + 1e-12f);
    float ox = nx * invL1;
    float oy = ny * invL1;
    if (nz < 0.0f) {
        const float oldX = ox, oldY = oy;
        ox = (1.0f - std::abs(oldY)) * (oldX >= 0.0f ? 1.0f : -1.0f);
        oy = (1.0f - std::abs(oldX)) * (oldY >= 0.0f ? 1.0f : -1.0f);
    }
    const int16_t qx = static_cast<int16_t>(std::clamp(std::lround(ox * 32767.0f), -32767l, 32767l));
    const int16_t qy = static_cast<int16_t>(std::clamp(std::lround(oy * 32767.0f), -32767l, 32767l));
    return (static_cast<uint32_t>(static_cast<uint16_t>(qx))) |
        (static_cast<uint32_t>(static_cast<uint16_t>(qy)) << 16u);
}

uint32_t packStreamVoxelUV(float u, float v)
{
    return static_cast<uint32_t>(floatToHalfBits(u)) |
        (static_cast<uint32_t>(floatToHalfBits(v)) << 16u);
}

uint64_t reverseBits64(uint64_t forwardOccupancyMask)
{
    uint64_t rev = 0ull;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (((forwardOccupancyMask >> i) & 1ull) != 0ull) {
            rev |= (1ull << (63u - i));
        }
    }
    return rev;
}

uint32_t cpuStreamVoxelPrefixSum64(uint64_t reverseOccupancyMask, uint32_t voxelLocalIndex)
{
    const uint64_t fwd = reverseBits64(reverseOccupancyMask);
    if (voxelLocalIndex == 0u) { return 0u; }
    const uint64_t mask = voxelLocalIndex >= 64u ? ~0ull : ((1ull << voxelLocalIndex) - 1ull);
    return static_cast<uint32_t>(std::popcount(fwd & mask));
}

StreamVoxelBrick packStreamVoxelBrick(
    uint64_t forwardOccupancyMask,
    int32_t startX, int32_t startY, int32_t startZ,
    uint32_t maxX, uint32_t maxY, uint32_t maxZ,
    uint32_t vertOffset,
    uint32_t boneIndex)
{
    const uint64_t rev = reverseBits64(forwardOccupancyMask);
    const uint32_t bx = std::clamp(maxX, 1u, 4u) - 1u;
    const uint32_t by = std::clamp(maxY, 1u, 4u) - 1u;
    const uint32_t bz = std::clamp(maxZ, 1u, 4u) - 1u;
    const uint32_t sx = static_cast<uint32_t>(startX) & 0x7ffffu;
    const uint32_t sy = static_cast<uint32_t>(startY) & 0x7ffffu;
    const uint32_t sz = static_cast<uint32_t>(startZ) & 0x7ffffu;

    StreamVoxelBrick out{};
    out.reverseBrickBitsLo = static_cast<uint32_t>(rev & 0xffffffffull);
    out.reverseBrickBitsHi = static_cast<uint32_t>(rev >> 32u);
    out.packedBrickMaxStartPos0 =
        (bx << 0u) | (by << 2u) | (bz << 4u) | (sx << 6u) | ((sy & 0x7fu) << 25u);
    out.packedStartPos1 =
        ((sy >> 7u) & 0xfffu) | (sz << 12u);
    out.packedVertOffsetBone =
        (vertOffset & 0xffffu) | ((boneIndex & 0xffffu) << 16u);
    return out;
}

StreamVoxelCluster buildStreamVoxelClusterFromSamples(
    std::span<const StreamVoxelSample> samples,
    float voxelSize,
    uint32_t defaultMaterialIndex,
    std::vector<StreamVoxelBrick>& ioBricks,
    std::vector<StreamVoxelAttribute>& ioAttributes)
{
    StreamVoxelCluster cluster{};
    cluster.brickOffset = static_cast<uint32_t>(ioBricks.size());
    cluster.attrBaseOffset = static_cast<uint32_t>(ioAttributes.size());
    cluster.materialIndex = defaultMaterialIndex;
    cluster.voxelSize = std::max(voxelSize, 1e-4f);
    if (samples.empty()) { return cluster; }

    using BrickCoord = std::tuple<int32_t, int32_t, int32_t>;
    struct PendingBrick {
        uint64_t occupancy = 0ull;
        std::array<StreamVoxelAttribute, 64> attrs{};
        uint32_t maxX = 1u, maxY = 1u, maxZ = 1u;
    };
    std::map<BrickCoord, PendingBrick> brickMap;

    int32_t minX = samples[0].gx, minY = samples[0].gy, minZ = samples[0].gz;
    int32_t maxX = samples[0].gx, maxY = samples[0].gy, maxZ = samples[0].gz;

    for (const StreamVoxelSample& s : samples) {
        minX = std::min(minX, s.gx); minY = std::min(minY, s.gy); minZ = std::min(minZ, s.gz);
        maxX = std::max(maxX, s.gx); maxY = std::max(maxY, s.gy); maxZ = std::max(maxZ, s.gz);

        const int32_t bx = floorDiv4(s.gx);
        const int32_t by = floorDiv4(s.gy);
        const int32_t bz = floorDiv4(s.gz);
        const uint32_t lx = static_cast<uint32_t>(s.gx - bx * 4);
        const uint32_t ly = static_cast<uint32_t>(s.gy - by * 4);
        const uint32_t lz = static_cast<uint32_t>(s.gz - bz * 4);
        const uint32_t bitIdx = lx + ly * 4u + lz * 16u;

        PendingBrick& pb = brickMap[{bx, by, bz}];
        pb.occupancy |= (1ull << bitIdx);
        pb.maxX = std::max(pb.maxX, lx + 1u);
        pb.maxY = std::max(pb.maxY, ly + 1u);
        pb.maxZ = std::max(pb.maxZ, lz + 1u);
        pb.attrs[bitIdx] = StreamVoxelAttribute{
            .packedNormal = packStreamVoxelNormal(s.nx, s.ny, s.nz),
            .packedUV = packStreamVoxelUV(s.u, s.v),
            .materialIndex = s.materialIndex,
            .packedMeta = 0xffffu,
        };
    }

    uint32_t totalOccupied = 0u;
    for (const auto& [coord, pb] : brickMap) {
        const auto [bx, by, bz] = coord;
        const uint32_t localAttrOffset = static_cast<uint32_t>(ioAttributes.size() - cluster.attrBaseOffset);
        ioBricks.push_back(packStreamVoxelBrick(
            pb.occupancy, bx * 4, by * 4, bz * 4, pb.maxX, pb.maxY, pb.maxZ, localAttrOffset));
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if (((pb.occupancy >> bit) & 1ull) != 0ull) {
                ioAttributes.push_back(pb.attrs[bit]);
                ++totalOccupied;
            }
        }
    }

    cluster.brickCount = static_cast<uint32_t>(ioBricks.size()) - cluster.brickOffset;
    const float fMinX = float(minX) * cluster.voxelSize;
    const float fMinY = float(minY) * cluster.voxelSize;
    const float fMinZ = float(minZ) * cluster.voxelSize;
    const float fMaxX = float(maxX + 1) * cluster.voxelSize;
    const float fMaxY = float(maxY + 1) * cluster.voxelSize;
    const float fMaxZ = float(maxZ + 1) * cluster.voxelSize;
    cluster.boundsCenterX = 0.5f * (fMinX + fMaxX);
    cluster.boundsCenterY = 0.5f * (fMinY + fMaxY);
    cluster.boundsCenterZ = 0.5f * (fMinZ + fMaxZ);
    const float ex = 0.5f * (fMaxX - fMinX);
    const float ey = 0.5f * (fMaxY - fMinY);
    const float ez = 0.5f * (fMaxZ - fMinZ);
    cluster.boundsRadius = std::sqrt(ex * ex + ey * ey + ez * ez);
    const double gridVolume = double(maxX - minX + 1) * double(maxY - minY + 1) * double(maxZ - minZ + 1);
    cluster.occupancy = gridVolume > 0.0 ? std::clamp(float(double(totalOccupied) / gridVolume), 0.01f, 1.0f) : 1.0f;
    return cluster;
}

Result<> StreamVoxelRuntime::setDefinitions(
    Device& device,
    std::span<const StreamVoxelCluster> clusters,
    std::span<const StreamVoxelBrick> bricks,
    std::span<const StreamVoxelAttribute> attributes,
    std::string& log)
{
    if (clusters.empty() || bricks.empty() || attributes.empty()) {
        log = "StreamVoxelRuntime::setDefinitions requires non-empty clusters, bricks, and attributes";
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
    auto uploadStaticDeviceBuffers = [&](std::span<StaticUploadChunk> chunks) -> Result<> {
        Queue* uploadQueue = device.getQueue(QueueType::Graphics);
        Queue* computeQueue = device.getQueue(QueueType::Compute);
        if (uploadQueue == nullptr) { uploadQueue = computeQueue; }
        if (uploadQueue == nullptr) {
            log = "StreamVoxelRuntime: device has no graphics or compute queue for static upload";
            return makeError(Error::Unsupported);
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
            log = "StreamVoxelRuntime: failed to allocate static staging buffer";
            return makeError(staging.error());
        }
        void* mapped = (*staging)->map();
        if (mapped == nullptr) {
            log = "StreamVoxelRuntime: failed to map static staging buffer";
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
                log = std::string("StreamVoxelRuntime: failed to allocate device ") + chunk.label;
                return makeError(created.error());
            }
            chunk.dst = std::move(*created);
        }

        auto pool = device.createCommandPool(*uploadQueue);
        if (!pool) {
            log = "StreamVoxelRuntime: failed to create static upload command pool";
            return makeError(pool.error());
        }
        auto commands = (*pool)->createCommandBuffer();
        if (!commands) {
            log = "StreamVoxelRuntime: failed to create static upload command buffer";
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
            log = "StreamVoxelRuntime: failed to submit static device upload";
            return r;
        }
        return {};
    };

    // Precompute per-brick material-override bit (packedStartPos1 bit 31) so Pass 1 skips
    // 16.5 MB attributes[] global reads on ~70% of bricks that inherit cluster.materialIndex,
    // and pack 1-bit-per-brick porous mask trailer after u8 coverage so 100%-opaque bricks
    // take the zero-fetch Pass 2a/2b opaque DDA fast path.
    std::vector<StreamVoxelCluster> preparedClusters(clusters.begin(), clusters.end());
    std::vector<StreamVoxelBrick> preparedBricks(bricks.begin(), bricks.end());
    const size_t coverageWords = (attributes.size() + 3u) / 4u;
    const size_t brickPorousWords = (preparedBricks.size() + 31u) / 32u;
    std::vector<uint32_t> packedCoverage(coverageWords + brickPorousWords, 0u);
    std::fill_n(packedCoverage.begin(), coverageWords, 0xffffffffu);
    for (size_t i = 0u; i < attributes.size(); ++i) {
        const uint32_t covU16 = attributes[i].packedMeta & 0xffffu;
        uint32_t covU8 = 255u;
        if (covU16 < 65000u) {
            covU8 = std::clamp((covU16 + 128u) >> 8u, 0u, 254u);
        }
        const size_t wordIdx = i >> 2u;
        const uint32_t shift = static_cast<uint32_t>((i & 3u) << 3u);
        packedCoverage[wordIdx] = (packedCoverage[wordIdx] & ~(0xffu << shift)) | (covU8 << shift);
    }
    for (StreamVoxelCluster& cluster : preparedClusters) {
        cluster.flags |= METALLIC_STREAM_VOXEL_CLUSTER_FLAG_BRICK_MAT_OVERRIDE;
        const uint32_t brickEnd = std::min(cluster.brickOffset + cluster.brickCount, static_cast<uint32_t>(preparedBricks.size()));
        for (uint32_t bi = cluster.brickOffset; bi < brickEnd; ++bi) {
            StreamVoxelBrick& brick = preparedBricks[bi];
            brick.packedStartPos1 &= ~METALLIC_STREAM_VOXEL_BRICK_FLAG_MAT_OVERRIDE;
            const uint32_t firstAttrIdx = cluster.attrBaseOffset + (brick.packedVertOffsetBone & 0xffffu);
            if (firstAttrIdx < attributes.size()) {
                const uint32_t attrMat = attributes[firstAttrIdx].materialIndex;
                if (attrMat != METALLIC_STREAM_VOXEL_INVALID_INDEX && attrMat != cluster.materialIndex) {
                    brick.packedStartPos1 |= METALLIC_STREAM_VOXEL_BRICK_FLAG_MAT_OVERRIDE;
                }
                const uint64_t revBits = static_cast<uint64_t>(brick.reverseBrickBitsLo) |
                    (static_cast<uint64_t>(brick.reverseBrickBitsHi) << 32ull);
                const uint32_t occCount = static_cast<uint32_t>(std::popcount(revBits));
                const size_t attrEnd = std::min(static_cast<size_t>(firstAttrIdx) + occCount, attributes.size());
                for (size_t ai = firstAttrIdx; ai < attrEnd; ++ai) {
                    if ((attributes[ai].packedMeta & 0xffffu) < 65000u) {
                        packedCoverage[coverageWords + (bi >> 5u)] |= (1u << (bi & 31u));
                        break;
                    }
                }
            }
        }
    }

    std::array<StaticUploadChunk, 4> chunks{{
        {preparedClusters.data(), preparedClusters.size() * sizeof(StreamVoxelCluster), sizeof(StreamVoxelCluster), "clusters"},
        {preparedBricks.data(), preparedBricks.size() * sizeof(StreamVoxelBrick), sizeof(StreamVoxelBrick), "bricks"},
        {attributes.data(), attributes.size_bytes(), sizeof(StreamVoxelAttribute), "attributes"},
        {packedCoverage.data(), packedCoverage.size() * sizeof(uint32_t), sizeof(uint32_t), "coverage"},
    }};
    if (auto r = uploadStaticDeviceBuffers(chunks); !r) { return r; }

    clustersBuffer_ = std::move(chunks[0].dst);
    bricksBuffer_ = std::move(chunks[1].dst);
    attributesBuffer_ = std::move(chunks[2].dst);
    coverageBuffer_ = std::move(chunks[3].dst);
    cpuClusters_ = std::move(preparedClusters);
    clusterCount_ = static_cast<uint32_t>(clusters.size());
    brickCount_ = static_cast<uint32_t>(bricks.size());
    attributeCount_ = static_cast<uint32_t>(attributes.size());
    ++definitionsRevision_;
    ++uploadRevision_;
    return {};
}

Result<> StreamVoxelRuntime::initializeInstances(
    Device& device,
    uint32_t maxInstances,
    std::string& log)
{
    if (maxInstances == 0u) {
        log = "StreamVoxelRuntime::initializeInstances requires maxInstances > 0";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t bytes = static_cast<uint64_t>(maxInstances) * sizeof(StreamVoxelInstance);
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        auto buf = device.createBuffer({
            .size = bytes,
            .structureStride = sizeof(StreamVoxelInstance),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!buf) {
            log = "StreamVoxelRuntime: failed to allocate voxel instances ring buffer";
            return makeError(buf.error());
        }
        instancesRing_[slot] = std::move(*buf);
    }
    maxInstances_ = maxInstances;
    activeInstanceCount_ = 0u;
    ringSlot_ = kRingSlots - 1u;
    hasPreviousFrame_ = false;
    cpuInstances_.assign(maxInstances, StreamVoxelInstance{});
    hadPreviousMask_.assign(maxInstances, 0u);
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        if (auto r = writeVoxelHostBuffer(*instancesRing_[slot], cpuInstances_.data(), bytes, log); !r) {
            return r;
        }
    }
    return {};
}

void StreamVoxelRuntime::beginFrame(bool resetHistory)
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
            hadPreviousMask_[i] = (inst.flags & METALLIC_STREAM_VOXEL_INST_FLAG_VISIBLE) != 0u ? 1u : 0u;
        }
    } else {
        std::fill(hadPreviousMask_.begin(), hadPreviousMask_.end(), 0u);
    }
    hasPreviousFrame_ = true;
}

Result<> StreamVoxelRuntime::setInstance(
    uint32_t slot,
    uint32_t clusterIndex,
    uint32_t materialOverrideIndex,
    const float (&world0)[4],
    const float (&world1)[4],
    const float (&world2)[4],
    const float (&world3)[4],
    bool visible)
{
    if (slot >= maxInstances_ || clusterIndex >= clusterCount_) {
        return makeError(Error::InvalidArgument);
    }
    auto& inst = cpuInstances_[slot];
    inst.clusterIndex = clusterIndex;
    inst.materialOverrideIndex = materialOverrideIndex;
    inst.flags = visible ? METALLIC_STREAM_VOXEL_INST_FLAG_VISIBLE : 0u;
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

Result<> StreamVoxelRuntime::upload(std::string& log)
{
    if (maxInstances_ == 0u || instancesRing_[ringSlot_] == nullptr) {
        log = "StreamVoxelRuntime: instances not initialized";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t count = std::max(activeInstanceCount_, 1u);
    const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(StreamVoxelInstance);
    if (auto r = writeVoxelHostBuffer(*instancesRing_[ringSlot_], cpuInstances_.data(), bytes, log); !r) {
        return r;
    }
    boundsValid_ = false;
    float mn[3]{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float mx[3]{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
    for (uint32_t i = 0u; i < activeInstanceCount_; ++i) {
        const StreamVoxelInstance& inst = cpuInstances_[i];
        if ((inst.flags & METALLIC_STREAM_VOXEL_INST_FLAG_VISIBLE) == 0u ||
            inst.clusterIndex >= cpuClusters_.size()) {
            continue;
        }
        const StreamVoxelCluster& c = cpuClusters_[inst.clusterIndex];
        const float cx = inst.currWorld0[0] * c.boundsCenterX + inst.currWorld1[0] * c.boundsCenterY +
            inst.currWorld2[0] * c.boundsCenterZ + inst.currWorld3[0];
        const float cy = inst.currWorld0[1] * c.boundsCenterX + inst.currWorld1[1] * c.boundsCenterY +
            inst.currWorld2[1] * c.boundsCenterZ + inst.currWorld3[1];
        const float cz = inst.currWorld0[2] * c.boundsCenterX + inst.currWorld1[2] * c.boundsCenterY +
            inst.currWorld2[2] * c.boundsCenterZ + inst.currWorld3[2];
        const float s0 = std::sqrt(inst.currWorld0[0] * inst.currWorld0[0] + inst.currWorld0[1] * inst.currWorld0[1] + inst.currWorld0[2] * inst.currWorld0[2]);
        const float s1 = std::sqrt(inst.currWorld1[0] * inst.currWorld1[0] + inst.currWorld1[1] * inst.currWorld1[1] + inst.currWorld1[2] * inst.currWorld1[2]);
        const float s2 = std::sqrt(inst.currWorld2[0] * inst.currWorld2[0] + inst.currWorld2[1] * inst.currWorld2[1] + inst.currWorld2[2] * inst.currWorld2[2]);
        const float r = std::max(c.boundsRadius, c.voxelSize) * std::max({s0, s1, s2, 1.0f});
        mn[0] = std::min(mn[0], cx - r); mx[0] = std::max(mx[0], cx + r);
        mn[1] = std::min(mn[1], cy - r); mx[1] = std::max(mx[1], cy + r);
        mn[2] = std::min(mn[2], cz - r); mx[2] = std::max(mx[2], cz + r);
        boundsValid_ = true;
    }
    if (boundsValid_) {
        std::memcpy(boundsMin_, mn, sizeof(mn));
        std::memcpy(boundsMax_, mx, sizeof(mx));
    }
    ++uploadRevision_;
    return {};
}

Result<> StreamVoxelRuntime::loadFromAsset(
    Device& device,
    const scene::MeshletStreamAsset& asset,
    std::string& log)
{
    if (!asset.hasVoxels()) {
        log = "StreamVoxelRuntime::loadFromAsset: asset contains no baked Nanite Voxels";
        return makeError(Error::InvalidArgument);
    }

    const auto srcClusters = asset.voxelClusters();
    const auto srcBricks = asset.voxelBricks();
    const auto srcAttrs = asset.voxelAttributes();
    const auto srcInsts = asset.voxelInstances();

    std::vector<StreamVoxelCluster> clusters(srcClusters.size());
    std::memcpy(clusters.data(), srcClusters.data(), srcClusters.size_bytes());
    std::vector<StreamVoxelBrick> bricks(srcBricks.size());
    std::memcpy(bricks.data(), srcBricks.data(), srcBricks.size_bytes());
    std::vector<StreamVoxelAttribute> attrs(srcAttrs.size());
    std::memcpy(attrs.data(), srcAttrs.data(), srcAttrs.size_bytes());

    if (auto r = setDefinitions(device, clusters, bricks, attrs, log); !r) {
        return r;
    }

    if (!srcInsts.empty()) {
        if (auto r = initializeInstances(device, static_cast<uint32_t>(srcInsts.size()), log); !r) {
            return r;
        }
        beginFrame(true);
        std::memcpy(cpuInstances_.data(), srcInsts.data(), srcInsts.size_bytes());
        activeInstanceCount_ = static_cast<uint32_t>(srcInsts.size());
        if (auto r = upload(log); !r) {
            return r;
        }
    }
    return {};
}

StreamVoxelBindingView StreamVoxelRuntime::bindingView() const
{
    if (!hasDefinitions()) { return {}; }
    return StreamVoxelBindingView{
        .clusters = clustersBuffer_.get(),
        .bricks = bricksBuffer_.get(),
        .attributes = attributesBuffer_.get(),
        .coverage = coverageBuffer_.get(),
        .instances = (maxInstances_ > 0u && activeInstanceCount_ > 0u) ? instancesRing_[ringSlot_].get() : nullptr,
        .clusterCount = clusterCount_,
        .brickCount = brickCount_,
        .attributeCount = attributeCount_,
        .instanceCount = activeInstanceCount_,
        .revision = uploadRevision_,
        .definitionsRevision = definitionsRevision_,
        .cpuClusters = cpuClusters_.empty() ? nullptr : cpuClusters_.data(),
        .boundsMin = {boundsMin_[0], boundsMin_[1], boundsMin_[2]},
        .boundsMax = {boundsMax_[0], boundsMax_[1], boundsMax_[2]},
        .boundsValid = boundsValid_,
    };
}

void StreamVoxelRuntime::clear()
{
    clustersBuffer_.reset();
    bricksBuffer_.reset();
    attributesBuffer_.reset();
    coverageBuffer_.reset();
    for (auto& buf : instancesRing_) { buf.reset(); }
    clusterCount_ = 0u;
    brickCount_ = 0u;
    attributeCount_ = 0u;
    maxInstances_ = 0u;
    activeInstanceCount_ = 0u;
    ringSlot_ = 0u;
    hasPreviousFrame_ = false;
    uploadRevision_ = 0u;
    definitionsRevision_ = 0u;
    cpuClusters_.clear();
    cpuInstances_.clear();
    hadPreviousMask_.clear();
    boundsValid_ = false;
}

} // namespace metallic::render
