#include "Runtime/Render/StreamSkinning.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace metallic::render {
namespace {

Result<> writeHostBuffer(Buffer& buffer, uint64_t offsetBytes, const void* data, uint64_t byteSize, std::string& log)
{
    if (byteSize == 0u) { return {}; }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        log = "StreamSkinningRuntime: failed to map host-upload buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(static_cast<std::byte*>(mapped) + offsetBytes, data, static_cast<size_t>(byteSize));
    buffer.flush({.offset = offsetBytes, .size = byteSize});
    buffer.unmap();
    return {};
}

void matrixToQuaternion(const float (&r0)[4], const float (&r1)[4], const float (&r2)[4], float (&q)[4])
{
    // Orthonormalize columns via Gram-Schmidt so mild scale/numerical drift still produces a unit quaternion.
    auto norm3 = [](float& x, float& y, float& z) {
        const float lenSq = x * x + y * y + z * z;
        if (lenSq > 1e-12f) {
            const float inv = 1.0f / std::sqrt(lenSq);
            x *= inv; y *= inv; z *= inv;
        }
    };
    float c0x = r0[0], c0y = r1[0], c0z = r2[0];
    float c1x = r0[1], c1y = r1[1], c1z = r2[1];
    norm3(c0x, c0y, c0z);
    const float d01 = c0x * c1x + c0y * c1y + c0z * c1z;
    c1x -= c0x * d01; c1y -= c0y * d01; c1z -= c0z * d01;
    norm3(c1x, c1y, c1z);
    float c2x = c0y * c1z - c0z * c1y;
    float c2y = c0z * c1x - c0x * c1z;
    float c2z = c0x * c1y - c0y * c1x;
    norm3(c2x, c2y, c2z);

    const float m00 = c0x, m01 = c1x, m02 = c2x;
    const float m10 = c0y, m11 = c1y, m12 = c2y;
    const float m20 = c0z, m21 = c1z, m22 = c2z;
    const float trace = m00 + m11 + m22;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q[3] = 0.25f * s;
        q[0] = (m21 - m12) / s;
        q[1] = (m02 - m20) / s;
        q[2] = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(std::max(1.0f + m00 - m11 - m22, 1e-12f)) * 2.0f;
        q[3] = (m21 - m12) / s;
        q[0] = 0.25f * s;
        q[1] = (m01 + m10) / s;
        q[2] = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(std::max(1.0f + m11 - m00 - m22, 1e-12f)) * 2.0f;
        q[3] = (m02 - m20) / s;
        q[0] = (m01 + m10) / s;
        q[1] = 0.25f * s;
        q[2] = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(std::max(1.0f + m22 - m00 - m11, 1e-12f)) * 2.0f;
        q[3] = (m10 - m01) / s;
        q[0] = (m02 + m20) / s;
        q[1] = (m12 + m21) / s;
        q[2] = 0.25f * s;
    }
    const float qLen = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qLen > 1e-12f) {
        const float inv = (q[3] < 0.0f ? -1.0f : 1.0f) / qLen;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}

} // namespace

StreamSkinningBone packStreamSkinningBone(
    const float (&row0)[4],
    const float (&row1)[4],
    const float (&row2)[4])
{
    StreamSkinningBone bone{};
    std::memcpy(bone.row0, row0, sizeof(bone.row0));
    std::memcpy(bone.row1, row1, sizeof(bone.row1));
    std::memcpy(bone.row2, row2, sizeof(bone.row2));
    matrixToQuaternion(row0, row1, row2, bone.dqReal);
    // Dual part: dqDual = 0.5 * (t_pure * dqReal), where t_pure = (tx, ty, tz, 0)
    const float tx = row0[3], ty = row1[3], tz = row2[3];
    const float qx = bone.dqReal[0], qy = bone.dqReal[1], qz = bone.dqReal[2], qw = bone.dqReal[3];
    bone.dqDual[0] =  0.5f * ( tx * qw + ty * qz - tz * qy);
    bone.dqDual[1] =  0.5f * (-tx * qz + ty * qw + tz * qx);
    bone.dqDual[2] =  0.5f * ( tx * qy - ty * qx + tz * qw);
    bone.dqDual[3] = -0.5f * ( tx * qx + ty * qy + tz * qz);
    return bone;
}

StreamSkinningBone makeIdentityStreamSkinningBone()
{
    return StreamSkinningBone{};
}

StreamSkinningBone makeAxisAngleStreamSkinningBone(
    float tx, float ty, float tz,
    float axisX, float axisY, float axisZ,
    float angleRadians)
{
    const float len = std::sqrt(axisX * axisX + axisY * axisY + axisZ * axisZ);
    const float ux = len > 1e-8f ? axisX / len : 0.0f;
    const float uy = len > 1e-8f ? axisY / len : 1.0f;
    const float uz = len > 1e-8f ? axisZ / len : 0.0f;
    const float c = std::cos(angleRadians);
    const float s = std::sin(angleRadians);
    const float t = 1.0f - c;
    const float r0[4] = {t * ux * ux + c,      t * ux * uy - s * uz, t * ux * uz + s * uy, tx};
    const float r1[4] = {t * ux * uy + s * uz, t * uy * uy + c,      t * uy * uz - s * ux, ty};
    const float r2[4] = {t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c,      tz};
    return packStreamSkinningBone(r0, r1, r2);
}

StreamSkinningVertexWeight packStreamSkinningWeight(
    const uint16_t (&joints)[4],
    const float (&weights)[4])
{
    float w[4] = {
        std::max(0.0f, weights[0]),
        std::max(0.0f, weights[1]),
        std::max(0.0f, weights[2]),
        std::max(0.0f, weights[3]),
    };
    const float sum = w[0] + w[1] + w[2] + w[3];
    uint32_t q[4] = {65535u, 0u, 0u, 0u};
    if (sum > 1e-8f) {
        uint32_t qSum = 0u;
        uint32_t maxIdx = 0u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (w[i] > w[maxIdx]) { maxIdx = i; }
            q[i] = std::min(65535u, static_cast<uint32_t>(std::lround((w[i] / sum) * 65535.0f)));
            qSum += q[i];
        }
        if (qSum != 65535u) {
            const int32_t delta = 65535 - static_cast<int32_t>(qSum);
            q[maxIdx] = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(q[maxIdx]) + delta, 0, 65535));
        }
    }
    StreamSkinningVertexWeight out{};
    out.joints01 = static_cast<uint32_t>(joints[0]) | (static_cast<uint32_t>(joints[1]) << 16u);
    out.joints23 = static_cast<uint32_t>(joints[2]) | (static_cast<uint32_t>(joints[3]) << 16u);
    out.weights01 = (q[0] & 0xffffu) | ((q[1] & 0xffffu) << 16u);
    out.weights23 = (q[2] & 0xffffu) | ((q[3] & 0xffffu) << 16u);
    return out;
}

Result<> StreamSkinningRuntime::initialize(
    Device& device, uint32_t maxInstances, uint32_t maxBonesPerFrame, std::string& log)
{
    clear();
    if (maxInstances == 0u) {
        log = "StreamSkinningRuntime: maxInstances must be > 0";
        return makeError(Error::InvalidArgument);
    }

    const uint64_t instanceBufferBytes = static_cast<uint64_t>(maxInstances) * sizeof(StreamSkinningInstanceHeader);
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        auto buf = device.createBuffer({
            .size = instanceBufferBytes,
            .structureStride = sizeof(StreamSkinningInstanceHeader),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!buf) {
            clear();
            log = "StreamSkinningRuntime: failed to allocate instance header buffer";
            return makeError(buf.error());
        }
        instancesRing_[slot] = std::move(*buf);
    }

    bonesPerSlot_ = maxBonesPerFrame;
    if (maxBonesPerFrame > 0u) {
        // Align each bone ring slot to a conservative 256 B non-coherent atom
        // boundary (lcm(256, 80) = 1280 B = 16 bones) so flushing one ring slot
        // never shares a flush atom with an in-flight previous-frame slot.
        constexpr uint32_t kBoneSlotAlignmentCount = 16u;
        bonesPerSlot_ = ((maxBonesPerFrame + kBoneSlotAlignmentCount - 1u) / kBoneSlotAlignmentCount) * kBoneSlotAlignmentCount;
        const uint64_t boneBufferBytes =
            static_cast<uint64_t>(kRingSlots) * bonesPerSlot_ * sizeof(StreamSkinningBone);
        auto boneBuf = device.createBuffer({
            .size = boneBufferBytes,
            .structureStride = sizeof(StreamSkinningBone),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!boneBuf) {
            clear();
            log = "StreamSkinningRuntime: failed to allocate bone palette ring buffer";
            return makeError(boneBuf.error());
        }
        bonesBuffer_ = std::move(*boneBuf);
        cpuBones_.assign(bonesPerSlot_, makeIdentityStreamSkinningBone());
    }

    maxInstances_ = maxInstances;
    maxBonesPerFrame_ = maxBonesPerFrame;
    cpuInstances_.assign(maxInstances, StreamSkinningInstanceHeader{});
    prevActiveMask_.assign(maxInstances, 0u);
    currActiveMask_.assign(maxInstances, 0u);
    prevBoneOffsets_.assign(maxInstances, 0u);
    ringSlot_ = kRingSlots - 1u;
    prevRingSlot_ = 0u;
    hasPreviousFrame_ = false;
    bonesDirty_ = false;
    hasRecomputeTangents_ = false;
    maxBoundsPadding_ = 0.0f;
    uploadRevision_ = 0u;

    // Initialize all ring slots with rigid zero headers so unused slots are clean.
    for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
        if (auto r = writeHostBuffer(*instancesRing_[slot], 0u, cpuInstances_.data(), instanceBufferBytes, log); !r) {
            clear();
            return r;
        }
    }
    if (bonesBuffer_ != nullptr && !cpuBones_.empty()) {
        const uint64_t sliceBytes = static_cast<uint64_t>(bonesPerSlot_) * sizeof(StreamSkinningBone);
        for (uint32_t slot = 0u; slot < kRingSlots; ++slot) {
            if (auto r = writeHostBuffer(*bonesBuffer_, slot * sliceBytes, cpuBones_.data(), sliceBytes, log); !r) {
                clear();
                return r;
            }
        }
    }
    return {};
}

Result<> StreamSkinningRuntime::setPageWeights(
    Device& device,
    uint32_t pageCount,
    std::span<const uint32_t> pageTable,
    std::span<const StreamSkinningVertexWeight> weights,
    std::string& log)
{
    if (pageCount == 0u || pageTable.size() != pageCount || weights.empty()) {
        log = "StreamSkinningRuntime::setPageWeights: invalid page table or empty weights";
        return makeError(Error::InvalidArgument);
    }

    const uint64_t tableBytes = static_cast<uint64_t>(pageCount) * sizeof(uint32_t);
    auto tableBuf = device.createBuffer({
        .size = tableBytes,
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!tableBuf) {
        log = "StreamSkinningRuntime: failed to create skin page table buffer";
        return makeError(tableBuf.error());
    }
    if (auto r = writeHostBuffer(**tableBuf, 0u, pageTable.data(), tableBytes, log); !r) { return r; }

    const uint64_t weightBytes = static_cast<uint64_t>(weights.size()) * sizeof(StreamSkinningVertexWeight);
    auto weightBuf = device.createBuffer({
        .size = weightBytes,
        .structureStride = sizeof(StreamSkinningVertexWeight),
        .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!weightBuf) {
        log = "StreamSkinningRuntime: failed to create skin vertex weights buffer";
        return makeError(weightBuf.error());
    }
    if (auto r = writeHostBuffer(**weightBuf, 0u, weights.data(), weightBytes, log); !r) { return r; }

    pageTableBuffer_ = std::move(*tableBuf);
    weightsBuffer_ = std::move(*weightBuf);
    return {};
}

void StreamSkinningRuntime::beginFrame(bool resetHistory)
{
    if (maxInstances_ == 0u) { return; }
    if (hasPreviousFrame_ && !resetHistory) {
        prevRingSlot_ = ringSlot_;
        prevActiveMask_ = currActiveMask_;
        for (uint32_t i = 0u; i < maxInstances_; ++i) {
            prevBoneOffsets_[i] = cpuInstances_[i].currBoneOffset;
        }
        ringSlot_ = (ringSlot_ + 1u) % kRingSlots;
    } else {
        ringSlot_ = hasPreviousFrame_ ? ((ringSlot_ + 1u) % kRingSlots) : 0u;
        prevRingSlot_ = ringSlot_;
        std::fill(prevActiveMask_.begin(), prevActiveMask_.end(), 0u);
        std::fill(prevBoneOffsets_.begin(), prevBoneOffsets_.end(), 0u);
    }
    std::fill(currActiveMask_.begin(), currActiveMask_.end(), 0u);
    maxBoundsPadding_ = 0.0f;
    bonesDirty_ = false;
    hasPreviousFrame_ = true;
}

Result<> StreamSkinningRuntime::setInstanceBones(
    uint32_t gpuSceneInstanceIndex,
    uint32_t boneOffset,
    std::span<const StreamSkinningBone> bones,
    bool useDualQuaternion,
    float boundsPadding)
{
    if (gpuSceneInstanceIndex >= maxInstances_ ||
        bones.empty() ||
        boneOffset > maxBonesPerFrame_ ||
        bones.size() > maxBonesPerFrame_ - boneOffset) {
        return makeError(Error::InvalidArgument);
    }
    std::memcpy(cpuBones_.data() + boneOffset, bones.data(), bones.size() * sizeof(StreamSkinningBone));
    bonesDirty_ = true;

    const uint32_t currGlobalOffset = ringSlot_ * bonesPerSlot_ + boneOffset;
    const bool hadPrev = prevActiveMask_[gpuSceneInstanceIndex] != 0u;
    const uint32_t prevGlobalOffset = hadPrev ? prevBoneOffsets_[gpuSceneInstanceIndex] : currGlobalOffset;

    auto& h = cpuInstances_[gpuSceneInstanceIndex];
    h.flags = (h.flags & kStreamSkinFlagProceduralWind) |
        kStreamSkinFlagEnabled |
        (useDualQuaternion ? kStreamSkinFlagDualQuaternion : 0u);
    h.boneCount = static_cast<uint32_t>(bones.size());
    h.currBoneOffset = currGlobalOffset;
    h.prevBoneOffset = prevGlobalOffset;
    const float safePad = std::isfinite(boundsPadding) ? std::max(0.0f, boundsPadding) : 0.0f;
    h.boundsPadding = std::max(h.boundsPadding, safePad);
    maxBoundsPadding_ = std::max(maxBoundsPadding_, h.boundsPadding);
    currActiveMask_[gpuSceneInstanceIndex] = 1u;
    return {};
}

Result<> StreamSkinningRuntime::setInstanceProceduralWind(
    uint32_t gpuSceneInstanceIndex,
    float windPhase,
    float prevWindPhase,
    float windStrength,
    float boundsPadding)
{
    if (gpuSceneInstanceIndex >= maxInstances_) {
        return makeError(Error::InvalidArgument);
    }
    auto& h = cpuInstances_[gpuSceneInstanceIndex];
    h.flags |= kStreamSkinFlagEnabled | kStreamSkinFlagProceduralWind;
    h.windPhase = windPhase;
    h.prevWindPhase = prevWindPhase;
    h.windStrength = windStrength;
    const float safePad = std::isfinite(boundsPadding) ? std::max(0.0f, boundsPadding) : 0.0f;
    h.boundsPadding = std::max(h.boundsPadding, safePad);
    maxBoundsPadding_ = std::max(maxBoundsPadding_, h.boundsPadding);
    return {};
}

Result<> StreamSkinningRuntime::clearInstance(uint32_t gpuSceneInstanceIndex)
{
    if (gpuSceneInstanceIndex >= maxInstances_) {
        return makeError(Error::InvalidArgument);
    }
    cpuInstances_[gpuSceneInstanceIndex] = StreamSkinningInstanceHeader{};
    currActiveMask_[gpuSceneInstanceIndex] = 0u;
    return {};
}

Result<> StreamSkinningRuntime::setInstanceRecomputeTangents(
    uint32_t gpuSceneInstanceIndex,
    bool enable,
    bool absoluteMode)
{
    if (gpuSceneInstanceIndex >= maxInstances_) {
        return makeError(Error::InvalidArgument);
    }
    auto& h = cpuInstances_[gpuSceneInstanceIndex];
    if (enable) {
        h.flags |= kStreamSkinFlagRecomputeTangents;
        if (absoluteMode) {
            h.flags |= kStreamSkinFlagRecomputeAbsolute;
        } else {
            h.flags &= ~kStreamSkinFlagRecomputeAbsolute;
        }
    } else {
        h.flags &= ~(kStreamSkinFlagRecomputeTangents | kStreamSkinFlagRecomputeAbsolute);
    }
    return {};
}

Result<> StreamSkinningRuntime::upload(std::string& log)
{
    if (maxInstances_ == 0u || instancesRing_[ringSlot_] == nullptr) {
        log = "StreamSkinningRuntime: not initialized";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t instanceBytes = static_cast<uint64_t>(maxInstances_) * sizeof(StreamSkinningInstanceHeader);
    if (auto r = writeHostBuffer(*instancesRing_[ringSlot_], 0u, cpuInstances_.data(), instanceBytes, log); !r) {
        return r;
    }
    if (bonesDirty_ && bonesBuffer_ != nullptr && bonesPerSlot_ > 0u) {
        const uint64_t sliceBytes = static_cast<uint64_t>(bonesPerSlot_) * sizeof(StreamSkinningBone);
        if (auto r = writeHostBuffer(*bonesBuffer_, ringSlot_ * sliceBytes, cpuBones_.data(), sliceBytes, log); !r) {
            return r;
        }
    }
    hasRecomputeTangents_ = false;
    for (const auto& h : cpuInstances_) {
        if ((h.flags & (kStreamSkinFlagEnabled | kStreamSkinFlagRecomputeTangents)) ==
            (kStreamSkinFlagEnabled | kStreamSkinFlagRecomputeTangents)) {
            hasRecomputeTangents_ = true;
            break;
        }
    }
    ++uploadRevision_;
    return {};
}

StreamSkinningBindingView StreamSkinningRuntime::bindingView() const
{
    if (maxInstances_ == 0u) { return {}; }
    return StreamSkinningBindingView{
        .instances = instancesRing_[ringSlot_].get(),
        .bones = bonesBuffer_.get(),
        .weights = weightsBuffer_.get(),
        .pageTable = pageTableBuffer_.get(),
        .instanceCount = maxInstances_,
        .boneCount = bonesBuffer_ ? (kRingSlots * bonesPerSlot_) : 0u,
        .weightCount = weightsBuffer_ ? static_cast<uint32_t>(weightsBuffer_->desc().size / sizeof(StreamSkinningVertexWeight)) : 0u,
        .pageCount = pageTableBuffer_ ? static_cast<uint32_t>(pageTableBuffer_->desc().size / sizeof(uint32_t)) : 0u,
        .maxBoundsPadding = maxBoundsPadding_,
        .revision = uploadRevision_,
        .hasRecomputeTangents = hasRecomputeTangents_,
    };
}

void StreamSkinningRuntime::clear()
{
    for (auto& buf : instancesRing_) { buf.reset(); }
    bonesBuffer_.reset();
    weightsBuffer_.reset();
    pageTableBuffer_.reset();
    cpuInstances_.clear();
    prevActiveMask_.clear();
    currActiveMask_.clear();
    prevBoneOffsets_.clear();
    cpuBones_.clear();
    maxInstances_ = 0u;
    maxBonesPerFrame_ = 0u;
    bonesPerSlot_ = 0u;
    ringSlot_ = 0u;
    prevRingSlot_ = 0u;
    hasPreviousFrame_ = false;
    bonesDirty_ = false;
    hasRecomputeTangents_ = false;
    maxBoundsPadding_ = 0.0f;
    uploadRevision_ = 0u;
}

} // namespace metallic::render
