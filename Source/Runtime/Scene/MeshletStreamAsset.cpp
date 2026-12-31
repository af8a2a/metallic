#include "Runtime/Scene/MeshletStreamAsset.h"
#include <spdlog/spdlog.h>
#include "Runtime/Scene/GeometryAttributes.h"
#include "Runtime/Scene/GeometryEncoding.h"
#include "Runtime/Scene/glTFGPUInstancing.h"
#include "Runtime/Scene/MeshletStreamGPUCodec.h"
#include "Runtime/Scene/MeshletStreamReferenceCodec.h"
#include "../../../Shaders/Interop/MeshletStreamBLAS.h"

#include "json.hpp"
#include "meshoptimizer.h"
#include "tiny_gltf.h"
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <future>
#include <deque>
#include <thread>
#include <functional>
#include <limits>
#include <memory>
#include <map>
#include <queue>
#include <set>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace metallic::scene {
namespace {

constexpr std::array<char, 8> kMeshletStreamMagic{'M', 'T', 'L', 'M', 'S', 'T', 'R', 'M'};
constexpr std::array<char, 8> kMeshletStreamPartialMagic{'M', 'T', 'L', 'M', 'S', 'P', 'R', 'T'};
constexpr std::array<char, 8> kMeshoptDecodeCacheMagic{'M', 'T', 'L', 'M', 'O', 'P', 'T', 'C'};
constexpr std::array<char, 8> kMeshletStreamAssemblyFooterMagic{'M', 'T', 'L', 'A', 'S', 'M', '0', '1'};
constexpr uint32_t kMeshletStreamAssemblyFooterVersion = 1;
constexpr uint32_t kMeshletStreamAssemblyFooterEndMagic = 0x314d5341u; // "ASM1"
constexpr std::array<char, 8> kMeshletStreamVoxelFooterMagic{'M', 'T', 'L', 'V', 'O', 'X', '0', '1'};
constexpr uint32_t kMeshletStreamVoxelFooterVersion = 1;
constexpr uint32_t kMeshletStreamVoxelFooterEndMagic = 0x31584f56u; // "VOX1"
constexpr uint32_t kMeshletStreamVersion = 9;
constexpr uint32_t kMeshletStreamLegacyVersion = 8;
constexpr uint32_t kMeshletStreamPartialVersion = 10;
constexpr uint32_t kMeshoptDecodeCacheVersion = 1;
constexpr uint32_t kMeshletStreamEndian = 0x01020304;
constexpr uint32_t kPayloadMagic = 0x4d535047u; // "GSPM"
constexpr uint32_t kPayloadVersion = 4;
constexpr uint64_t kFileAlignment = 16;
constexpr uint64_t kPageSlotAlignment = 256;
constexpr uint32_t kMeshletClusterMaxVertices = 128;
constexpr uint32_t kMeshletClusterMinTriangles = 32;
constexpr uint32_t kMeshletClusterMaxTriangles = 128;
constexpr uint32_t kMeshletLODGroupSize = METALLIC_STREAM_CLAS_CLUSTER_STRIDE;
constexpr uint32_t kMeshletStreamNodeWidth = 8;
constexpr float kMeshletClusterFillWeight = 0.5f;
constexpr float kMeshletLODErrorMergePrevious = 1.5f;
constexpr float kMeshletLODErrorMergeAdditive = 0.0f;
constexpr const char* kExtensionNodeVisibility = "KHR_node_visibility";

struct MeshletStreamFileHeader {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t endian = 0;
    uint64_t fileSize = 0;
    uint64_t sourceFileSize = 0;
    int64_t sourceWriteTime = 0;
    uint64_t sourceDependencyFingerprint = 0;
    uint32_t sourceDependencyCount = 0;
    uint32_t sourceDependencyPathByteCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t instanceCount = 0;
    uint32_t geometryCount = 0;
    uint32_t reserved0 = 0;
    uint32_t lodLevelCount = 0;
    uint32_t groupCount = 0;
    uint32_t reservedClusterRefCount = 0; // V9: number of resident cluster refinement indices.
    uint32_t nodeCount = 0;
    uint32_t pageCount = 0;
    uint32_t maxPagePayloadBytes = 0;
    uint32_t pagePayloadAlignment = 0;
    uint32_t maxVertices = 0;
    uint32_t minTriangles = 0;
    uint32_t maxTriangles = 0;
    uint32_t lodGroupSize = 0;
    uint32_t reserved = 0;
    uint64_t primitiveOffset = 0;
    uint64_t instanceOffset = 0;
    uint64_t geometryOffset = 0;
    uint64_t lodLevelOffset = 0;
    uint64_t groupInfoOffset = 0;
    uint64_t reservedClusterRefOffset = 0; // V9: resident uint32_t refinement table.
    uint64_t nodeInfoOffset = 0;
    uint64_t pageInfoOffset = 0;
    uint64_t pageOffsetTableOffset = 0;
    uint64_t sourceDependencyPathOffset = 0;
    float fillWeight = 0.0f;
    float lodErrorMergePrevious = 0.0f;
    float lodErrorMergeAdditive = 0.0f;
    uint32_t reserved1 = 0;
};

struct MeshletStreamPartialFileHeader {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t endian = 0;
    uint64_t sourceFileSize = 0;
    int64_t sourceWriteTime = 0;
    uint64_t sourceDependencyFingerprint = 0;
    uint64_t payloadWriteOffset = 0;
    uint32_t compressionMode = 0;
    uint32_t nextRenderPrimitiveIndex = 0;
    uint32_t primitiveCount = 0;
    uint32_t geometryCount = 0;
    uint32_t lodLevelCount = 0;
    uint32_t groupCount = 0;
    uint32_t reservedClusterRefCount = 0;
    uint32_t nodeCount = 0;
    uint32_t pageCount = 0;
    uint32_t pageOffsetCount = 0;
    uint32_t geometryEntryCount = 0;
    uint32_t maxPagePayloadBytes = 0;
    uint32_t pagePayloadAlignment = 0;
    uint32_t maxVertices = 0;
    uint32_t minTriangles = 0;
    uint32_t maxTriangles = 0;
    uint32_t lodGroupSize = 0;
    uint32_t reserved = 0;
    float fillWeight = 0.0f;
    float lodErrorMergePrevious = 0.0f;
    float lodErrorMergeAdditive = 0.0f;
    uint32_t reserved1 = 0;
};

struct MeshletStreamPartialGeometryEntry {
    int32_t meshIndex = 0;
    int32_t primitiveIndex = 0;
    uint32_t renderPrimitiveIndex = 0;
    uint32_t streamPrimitiveIndex = 0;
};

struct MeshoptDecodeCacheHeader {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t endian = 0;
    uint64_t sourceDependencyFingerprint = 0;
    uint64_t bufferViewCount = 0;
};

// Optional fixed-size trailing footer appended after sourceDependencyPaths only
// when baked Nanite Assemblies exist; preserves bit-exact V9/V10 files otherwise.
struct MeshletStreamAssemblyDirectoryFooter {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t reserved0 = 0;
    uint64_t sectionStartOffset = 0;
    uint64_t assemblyOffset = 0;
    uint32_t assemblyCount = 0;
    uint32_t partCount = 0;
    uint64_t partOffset = 0;
    uint64_t boneInfluenceOffset = 0;
    uint32_t boneInfluenceCount = 0;
    uint32_t instanceCount = 0;
    uint64_t instanceOffset = 0;
    uint32_t reserved1 = 0;
    uint32_t endMagic = 0;
};
static_assert(std::is_trivially_copyable_v<MeshletStreamAssemblyDirectoryFooter>);
static_assert(sizeof(MeshletStreamAssemblyDirectoryFooter) == 80);
static_assert(std::is_trivially_copyable_v<MeshletStreamAssemblyDescriptor>);
static_assert(std::is_trivially_copyable_v<MeshletStreamAssemblyPartPlacement>);
static_assert(std::is_trivially_copyable_v<MeshletStreamAssemblyBoneInfluence>);
static_assert(std::is_trivially_copyable_v<MeshletStreamAssemblyInstance>);

// Optional fixed-size trailing footer appended after sourceDependencyPaths (or
// after MeshletStreamAssemblyDirectoryFooter when Assemblies are also present)
// only when baked Nanite Voxels exist; preserves bit-exact V9/V10 files otherwise.
struct MeshletStreamVoxelDirectoryFooter {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t reserved0 = 0;
    uint64_t sectionStartOffset = 0;
    uint64_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    uint32_t brickCount = 0;
    uint64_t brickOffset = 0;
    uint64_t attributeOffset = 0;
    uint32_t attributeCount = 0;
    uint32_t instanceCount = 0;
    uint64_t instanceOffset = 0;
    uint32_t reserved1 = 0;
    uint32_t endMagic = 0;
};
static_assert(std::is_trivially_copyable_v<MeshletStreamVoxelDirectoryFooter>);
static_assert(sizeof(MeshletStreamVoxelDirectoryFooter) == 80);
static_assert(std::is_trivially_copyable_v<MeshletStreamVoxelBrick>);
static_assert(std::is_trivially_copyable_v<MeshletStreamVoxelCluster>);
static_assert(std::is_trivially_copyable_v<MeshletStreamVoxelAttribute>);
static_assert(std::is_trivially_copyable_v<MeshletStreamVoxelInstance>);

static_assert(std::is_trivially_copyable_v<MeshletStreamFileHeader>);
static_assert(sizeof(MeshletStreamFileHeader) == 216);
static_assert(offsetof(MeshletStreamFileHeader, groupInfoOffset) == 152);
static_assert(offsetof(MeshletStreamFileHeader, reservedClusterRefOffset) == 160);
static_assert(std::is_trivially_copyable_v<MeshletStreamPartialFileHeader>);
static_assert(std::is_trivially_copyable_v<MeshletStreamPartialGeometryEntry>);
static_assert(std::is_trivially_copyable_v<MeshoptDecodeCacheHeader>);
static_assert(std::is_trivially_copyable_v<MeshletStreamPrimitiveInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamInstanceInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamGeometryInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamLODLevelInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamGroupInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamNodeInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamPageInfo>);
static_assert(std::is_trivially_copyable_v<MeshletStreamPayloadHeader>);
static_assert(std::is_trivially_copyable_v<MeshletStreamPayloadCluster>);
static_assert(sizeof(MeshletStreamPayloadHeader) == 112);
static_assert(offsetof(MeshletStreamPayloadHeader, clusterOffsetBytes) == 36);
static_assert(offsetof(MeshletStreamPayloadHeader, positionOffsetBytes) == 40);
static_assert(offsetof(MeshletStreamPayloadHeader, triangleOffsetBytes) == 44);
static_assert(offsetof(MeshletStreamPayloadHeader, normalOffsetBytes) == 64);
static_assert(offsetof(MeshletStreamPayloadHeader, texcoord0OffsetBytes) == 68);
static_assert(offsetof(MeshletStreamPayloadHeader, tangentOffsetBytes) == 96);
static_assert(offsetof(MeshletStreamPayloadHeader, tangentFormat) == 100);
static_assert(sizeof(MeshletStreamPayloadCluster) == 96);
static_assert(offsetof(MeshletStreamPayloadCluster, refinedGroupIndex) == 32);
static_assert(offsetof(MeshletStreamPayloadCluster, boundingSphere) == 48);
static_assert(offsetof(MeshletStreamPayloadCluster, coneApexCutoff) == 64);
static_assert(offsetof(MeshletStreamPayloadCluster, coneAxisLodError) == 80);
static_assert(offsetof(MeshletStreamGroupInfo, clusterRefinedOffset) == 36);
static_assert(sizeof(MeshletStreamGroupInfo) == 44);
struct MeshletStreamLegacyGroupInfo {
    uint32_t words[9];
};
static_assert(sizeof(MeshletStreamLegacyGroupInfo) == 36);
static_assert(sizeof(MeshletStreamNodeInfo) == 48);

bool meshletStreamBuildParamsMatch(const MeshletStreamFileHeader& header)
{
    return header.pagePayloadAlignment == kPageSlotAlignment &&
        header.maxVertices == kMeshletClusterMaxVertices &&
        header.minTriangles == kMeshletClusterMinTriangles &&
        header.maxTriangles == kMeshletClusterMaxTriangles &&
        header.lodGroupSize == kMeshletLODGroupSize &&
        header.fillWeight == kMeshletClusterFillWeight &&
        header.lodErrorMergePrevious == kMeshletLODErrorMergePrevious &&
        header.lodErrorMergeAdditive == kMeshletLODErrorMergeAdditive;
}

bool meshletStreamPartialBuildParamsMatch(const MeshletStreamPartialFileHeader& header)
{
    return header.reserved1 == kGeometryCookRevision &&
        header.pagePayloadAlignment == kPageSlotAlignment &&
        header.maxVertices == kMeshletClusterMaxVertices &&
        header.minTriangles == kMeshletClusterMinTriangles &&
        header.maxTriangles == kMeshletClusterMaxTriangles &&
        header.lodGroupSize == kMeshletLODGroupSize &&
        header.fillWeight == kMeshletClusterFillWeight &&
        header.lodErrorMergePrevious == kMeshletLODErrorMergePrevious &&
        header.lodErrorMergeAdditive == kMeshletLODErrorMergeAdditive;
}

uint64_t alignUp(uint64_t value, uint64_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

uint64_t sourceFileSizeFor(const std::filesystem::path& path)
{
    std::error_code error;
    const uint64_t size = std::filesystem::file_size(path, error);
    return error ? 0 : size;
}

int64_t sourceWriteTimeFor(const std::filesystem::path& path)
{
    std::error_code error;
    const auto writeTime = std::filesystem::last_write_time(path, error);
    if (error) {
        return 0;
    }
    return static_cast<int64_t>(writeTime.time_since_epoch().count());
}

MeshletStreamBounds makeStreamBounds(const Bounds& bounds)
{
    MeshletStreamBounds result;
    if (bounds.valid) {
        result.min[0] = bounds.min.x;
        result.min[1] = bounds.min.y;
        result.min[2] = bounds.min.z;
        result.max[0] = bounds.max.x;
        result.max[1] = bounds.max.y;
        result.max[2] = bounds.max.z;
        result.valid = 1;
    }
    return result;
}

Bounds makeBounds(const MeshletStreamBounds& bounds)
{
    Bounds result;
    if (bounds.valid != 0) {
        result.min = float3(bounds.min[0], bounds.min[1], bounds.min[2]);
        result.max = float3(bounds.max[0], bounds.max[1], bounds.max[2]);
        result.valid = true;
    }
    return result;
}

template <typename T>
bool rangeWithin(uint64_t fileSize, uint64_t offset, uint64_t count)
{
    if (count == 0) {
        return true;
    }
    if (offset > fileSize) {
        return false;
    }
    const uint64_t byteSize = count * sizeof(T);
    if (count != 0 && byteSize / sizeof(T) != count) {
        return false;
    }
    return byteSize <= fileSize - offset;
}

template <typename T>
std::span<const T> makeSpan(const uint8_t* base, uint64_t offset, uint64_t count)
{
    if (count == 0) {
        return {};
    }
    return std::span<const T>(reinterpret_cast<const T*>(base + offset), static_cast<size_t>(count));
}

bool publishFileReplacingDestination(
    const std::filesystem::path& tempPath,
    const std::filesystem::path& destinationPath,
    std::error_code& error)
{
#ifdef _WIN32
    constexpr uint32_t kPublishAttemptCount = 101;
    constexpr DWORD kPublishRetryDelayMilliseconds = 100;
    DWORD lastError = ERROR_SUCCESS;
    for (uint32_t attempt = 0; attempt < kPublishAttemptCount; ++attempt) {
        if (MoveFileExW(
                tempPath.c_str(),
                destinationPath.c_str(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE) {
            error.clear();
            return true;
        }

        lastError = GetLastError();
        const bool retryable =
            lastError == ERROR_ACCESS_DENIED ||
            lastError == ERROR_SHARING_VIOLATION ||
            lastError == ERROR_LOCK_VIOLATION;
        if (!retryable || attempt + 1 == kPublishAttemptCount) {
            break;
        }
        Sleep(kPublishRetryDelayMilliseconds);
    }
    error = std::error_code(static_cast<int>(lastError), std::system_category());
    return false;
#else
    std::filesystem::rename(tempPath, destinationPath, error);
    return !error;
#endif
}

bool byteRangeWithin(uint64_t byteSize, uint64_t offset, uint64_t rangeSize)
{
    return offset <= byteSize && rangeSize <= byteSize - offset;
}

bool meshletStreamCompressionSupported(uint32_t compressionMode)
{
    return compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::None) ||
        compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::ByteRle) ||
        compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::GPUTiles) ||
        compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::Reference);
}

bool encodeByteRle(std::span<const uint8_t> source, std::vector<uint8_t>& outBytes)
{
    outBytes.clear();
    outBytes.reserve(source.size());

    size_t offset = 0;
    while (offset < source.size()) {
        size_t runLength = 1;
        while (offset + runLength < source.size() &&
            source[offset + runLength] == source[offset] &&
            runLength < 128) {
            ++runLength;
        }

        if (runLength >= 3) {
            outBytes.push_back(static_cast<uint8_t>(0x80u | (runLength - 1u)));
            outBytes.push_back(source[offset]);
            offset += runLength;
            continue;
        }

        const size_t literalStart = offset;
        size_t literalEnd = offset;
        while (literalEnd < source.size() && literalEnd - literalStart < 128) {
            runLength = 1;
            while (literalEnd + runLength < source.size() &&
                source[literalEnd + runLength] == source[literalEnd] &&
                runLength < 128) {
                ++runLength;
            }
            if (runLength >= 3) {
                break;
            }
            ++literalEnd;
        }

        const size_t literalLength = literalEnd - literalStart;
        if (literalLength == 0 || literalLength > 128) {
            return false;
        }
        outBytes.push_back(static_cast<uint8_t>(literalLength - 1u));
        outBytes.insert(
            outBytes.end(),
            source.data() + literalStart,
            source.data() + literalStart + literalLength);
        offset = literalEnd;
    }
    return true;
}

bool decodeByteRle(std::span<const uint8_t> source, std::span<uint8_t> destination)
{
    size_t sourceOffset = 0;
    size_t destinationOffset = 0;
    while (sourceOffset < source.size()) {
        const uint8_t command = source[sourceOffset++];
        const size_t count = static_cast<size_t>(command & 0x7fu) + 1u;
        if ((command & 0x80u) != 0u) {
            if (sourceOffset >= source.size() || count > destination.size() - destinationOffset) {
                return false;
            }
            std::memset(destination.data() + destinationOffset, source[sourceOffset++], count);
            destinationOffset += count;
            continue;
        }

        if (count > source.size() - sourceOffset || count > destination.size() - destinationOffset) {
            return false;
        }
        std::memcpy(destination.data() + destinationOffset, source.data() + sourceOffset, count);
        sourceOffset += count;
        destinationOffset += count;
    }
    return destinationOffset == destination.size();
}

bool encodePayloadForStorage(
    const std::vector<uint8_t>& devicePayload,
    MeshletStreamPayloadCompression compressionMode,
    std::vector<uint8_t>& outStoredPayload,
    MeshletStreamPageInfo& pageInfo,
    std::string& reason)
{
    if (devicePayload.size() < sizeof(MeshletStreamPayloadHeader) ||
        devicePayload.size() > std::numeric_limits<uint32_t>::max()) {
        reason = "meshlet page payload is too small or too large for storage";
        return false;
    }

    if (compressionMode == MeshletStreamPayloadCompression::None) {
        outStoredPayload = devicePayload;
    } else if (compressionMode == MeshletStreamPayloadCompression::ByteRle) {
        std::vector<uint8_t> encodedBody;
        const std::span<const uint8_t> body(
            devicePayload.data() + sizeof(MeshletStreamPayloadHeader),
            devicePayload.size() - sizeof(MeshletStreamPayloadHeader));
        if (!encodeByteRle(body, encodedBody)) {
            reason = "meshlet page ByteRle compression failed";
            return false;
        }

        outStoredPayload.assign(
            devicePayload.begin(),
            devicePayload.begin() + static_cast<std::ptrdiff_t>(sizeof(MeshletStreamPayloadHeader)));
        outStoredPayload.insert(outStoredPayload.end(), encodedBody.begin(), encodedBody.end());
    } else if (compressionMode == MeshletStreamPayloadCompression::Reference) {
        if (!encodeMeshletStreamReferencePage(devicePayload, outStoredPayload, reason)) {
            return false;
        }
    } else {
        reason = "meshlet page compression mode is unsupported";
        return false;
    }

    if (outStoredPayload.size() > std::numeric_limits<uint32_t>::max()) {
        reason = "meshlet page stored payload exceeds 32-bit shader offsets";
        return false;
    }

    auto* storedHeader = reinterpret_cast<MeshletStreamPayloadHeader*>(outStoredPayload.data());
    storedHeader->payloadByteSize = static_cast<uint32_t>(outStoredPayload.size());
    storedHeader->uncompressedPayloadByteSize = static_cast<uint32_t>(devicePayload.size());
    storedHeader->compressionMode = static_cast<uint32_t>(compressionMode);

    pageInfo.payloadSize = outStoredPayload.size();
    pageInfo.uncompressedSize = devicePayload.size();
    pageInfo.compressionMode = static_cast<uint32_t>(compressionMode);
    return true;
}

bool validatePayloadHeader(
    const uint8_t* base,
    uint64_t fileSize,
    const MeshletStreamPageInfo& page,
    uint32_t pageIndex,
    std::string& reason)
{
    if (page.payloadOffset % kFileAlignment != 0 ||
        page.payloadSize == 0 ||
        page.payloadSize > std::numeric_limits<uint32_t>::max() ||
        !byteRangeWithin(fileSize, page.payloadOffset, page.payloadSize) ||
        page.payloadSize < sizeof(MeshletStreamPayloadHeader)) {
        reason = "streamasset page payload metadata is invalid";
        return false;
    }

    MeshletStreamPayloadHeader payloadHeader;
    std::memcpy(&payloadHeader, base + page.payloadOffset, sizeof(payloadHeader));
    if (payloadHeader.magic != kPayloadMagic ||
        payloadHeader.version != kPayloadVersion ||
        payloadHeader.clusterCount != page.clusterCount ||
        payloadHeader.vertexCount != page.vertexCount ||
        payloadHeader.triangleIndexCount != page.triangleIndexCount ||
        payloadHeader.primitiveIndex != page.primitiveIndex ||
        payloadHeader.materialIndex != page.materialIndex ||
        payloadHeader.lodLevel != page.lodLevel ||
        payloadHeader.lodGroupIndex != page.lodGroupIndex ||
        payloadHeader.payloadByteSize != page.payloadSize ||
        payloadHeader.uncompressedPayloadByteSize != page.uncompressedSize ||
        payloadHeader.attributeFlags != page.attributeFlags ||
        payloadHeader.compressionMode != page.compressionMode) {
        reason = "streamasset page payload header does not match page directory";
        return false;
    }
    if (!meshletStreamCompressionSupported(page.compressionMode)) {
        reason = "streamasset page compression mode is unsupported by the runtime reader";
        return false;
    }
    if (page.compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::None) &&
        page.payloadSize != page.uncompressedSize) {
        reason = "streamasset uncompressed page has mismatched stored and device sizes";
        return false;
    }
    if (page.compressionMode != static_cast<uint32_t>(MeshletStreamPayloadCompression::None) &&
        page.uncompressedSize < sizeof(MeshletStreamPayloadHeader)) {
        reason = "streamasset compressed page device payload metadata is invalid";
        return false;
    }

    const uint64_t payloadSize = page.uncompressedSize;
    const uint64_t clusterBytes =
        static_cast<uint64_t>(payloadHeader.clusterCount) * sizeof(MeshletStreamPayloadCluster);
    const uint32_t positionStride = meshletStreamPositionStride(payloadHeader.positionFormat);
    const uint64_t positionBytes = static_cast<uint64_t>(payloadHeader.vertexCount) * positionStride;
    const uint64_t normalBytes =
        (payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeNormal) != 0u
            ? static_cast<uint64_t>(payloadHeader.vertexCount) *
                (payloadHeader.normalFormat == uint32_t(MeshletStreamPayloadFormat::OctahedralNormal) ? 4u : 16u)
            : 0u;
    const uint64_t tangentBytes =
        (payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTangent) != 0u
            ? static_cast<uint64_t>(payloadHeader.vertexCount) *
                (payloadHeader.tangentFormat == uint32_t(MeshletStreamPayloadFormat::OctahedralTangent) ? 4u : 16u)
            : 0u;
    const uint64_t texcoord0Bytes =
        (payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) != 0u
            ? static_cast<uint64_t>(payloadHeader.vertexCount) * sizeof(float) * 2u
            : 0u;
    const uint64_t materialBytes =
        (payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeMaterial) != 0u
            ? static_cast<uint64_t>(payloadHeader.materialCount) * sizeof(uint32_t)
            : 0u;
    const uint64_t triangleBytes = payloadHeader.triangleIndexCount;
    if (payloadHeader.clusterOffsetBytes % 16u != 0 ||
        payloadHeader.positionOffsetBytes % 16u != 0 ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeNormal) != 0u &&
            payloadHeader.normalOffsetBytes % 16u != 0) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTangent) != 0u &&
            payloadHeader.tangentOffsetBytes % 16u != 0) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) != 0u &&
            payloadHeader.texcoord0OffsetBytes % 8u != 0) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeMaterial) != 0u &&
            payloadHeader.materialOffsetBytes % 4u != 0) ||
        payloadHeader.triangleOffsetBytes % 4u != 0 ||
        !byteRangeWithin(payloadSize, payloadHeader.clusterOffsetBytes, clusterBytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.positionOffsetBytes, positionBytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.normalOffsetBytes, normalBytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.tangentOffsetBytes, tangentBytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.texcoord0OffsetBytes, texcoord0Bytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.materialOffsetBytes, materialBytes) ||
        !byteRangeWithin(payloadSize, payloadHeader.triangleOffsetBytes, triangleBytes)) {
        reason = "streamasset page payload section ranges are invalid";
        return false;
    }

    if (payloadHeader.clusterCount == 0 ||
        payloadHeader.vertexCount == 0 ||
        payloadHeader.triangleIndexCount == 0 ||
        payloadHeader.triangleIndexCount % 3u != 0) {
        reason = "streamasset page payload counts are invalid";
        return false;
    }
    if ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributePosition) == 0u ||
        positionStride == 0u ||
        ((page.payloadFlags & kMeshletStreamPayloadCompactPositions) != 0u) != (positionStride == 12u) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeNormal) != 0u &&
            payloadHeader.normalFormat != static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x4) &&
            (!(page.payloadFlags & kMeshletStreamPayloadCompactShading) ||
             payloadHeader.normalFormat != uint32_t(MeshletStreamPayloadFormat::OctahedralNormal))) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTangent) != 0u &&
            payloadHeader.tangentFormat != static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x4) &&
            (!(page.payloadFlags & kMeshletStreamPayloadCompactShading) ||
             payloadHeader.tangentFormat != uint32_t(MeshletStreamPayloadFormat::OctahedralTangent))) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) != 0u &&
            payloadHeader.texcoord0Format != static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x2)) ||
        ((payloadHeader.attributeFlags & kMeshletStreamPayloadAttributeMaterial) != 0u &&
            (payloadHeader.materialFormat != static_cast<uint32_t>(MeshletStreamPayloadFormat::Uint32) ||
                payloadHeader.materialCount != payloadHeader.clusterCount))) {
        reason = "streamasset page payload attribute metadata is invalid";
        return false;
    }

    (void)pageIndex;
    return true;
}

bool validateDevicePayloadClusters(
    std::span<const uint8_t> devicePayload,
    const MeshletStreamPageInfo& page,
    std::string& reason)
{
    if (devicePayload.size() < sizeof(MeshletStreamPayloadHeader)) {
        reason = "streamasset device payload header is truncated";
        return false;
    }
    MeshletStreamPayloadHeader header;
    std::memcpy(&header, devicePayload.data(), sizeof(header));
    const uint64_t clusterBytes =
        static_cast<uint64_t>(header.clusterCount) * sizeof(MeshletStreamPayloadCluster);
    if (!byteRangeWithin(devicePayload.size(), header.clusterOffsetBytes, clusterBytes)) {
        reason = "streamasset device payload cluster directory is truncated";
        return false;
    }
    if (!byteRangeWithin(
            devicePayload.size(),
            header.triangleOffsetBytes,
            header.triangleIndexCount)) {
        reason = "streamasset device payload triangle data is truncated";
        return false;
    }
    for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
        MeshletStreamPayloadCluster cluster;
        std::memcpy(
            &cluster,
            devicePayload.data() + header.clusterOffsetBytes +
                static_cast<uint64_t>(clusterIndex) * sizeof(cluster),
            sizeof(cluster));
        const bool validClusterBounds =
            std::isfinite(cluster.boundingSphere[0]) &&
            std::isfinite(cluster.boundingSphere[1]) &&
            std::isfinite(cluster.boundingSphere[2]) &&
            std::isfinite(cluster.boundingSphere[3]) &&
            cluster.boundingSphere[3] >= 0.0f;
        bool validClusterCone = std::isfinite(cluster.coneApexCutoff[3]) &&
            std::isfinite(cluster.coneAxisLodError[3]) &&
            cluster.coneAxisLodError[3] >= 0.0f;
        for (uint32_t component = 0; component < 3u; ++component) {
            validClusterCone = validClusterCone &&
                std::isfinite(cluster.coneApexCutoff[component]) &&
                std::isfinite(cluster.coneAxisLodError[component]);
        }
        if (cluster.vertexCount == 0 ||
            cluster.vertexCount > kMeshletClusterMaxVertices ||
            cluster.vertexOffset > header.vertexCount ||
            cluster.vertexCount > header.vertexCount - cluster.vertexOffset ||
            cluster.triangleCount == 0 ||
            cluster.triangleCount > kMeshletClusterMaxTriangles ||
            cluster.triangleOffset > header.triangleIndexCount ||
            static_cast<uint64_t>(cluster.triangleCount) * 3u >
                header.triangleIndexCount - cluster.triangleOffset ||
            cluster.primitiveIndex != page.primitiveIndex ||
            cluster.materialIndex != page.materialIndex ||
            cluster.lodLevel != page.lodLevel ||
            cluster.lodGroupIndex != page.lodGroupIndex ||
            !validClusterBounds ||
            !validClusterCone ||
            (cluster.refinedGroupIndex != kMeshletStreamInvalidGroupIndex &&
                (cluster.refinedGroupIndex < page.primitiveGroupOffset ||
                    cluster.refinedGroupIndex >= page.lodGroupIndex))) {
            reason = "streamasset device payload cluster metadata is invalid";
            return false;
        }
        const uint64_t triangleBegin =
            static_cast<uint64_t>(header.triangleOffsetBytes) + cluster.triangleOffset;
        const uint64_t triangleIndexCount =
            static_cast<uint64_t>(cluster.triangleCount) * 3u;
        for (uint64_t index = 0; index < triangleIndexCount; ++index) {
            if (devicePayload[triangleBegin + index] >= cluster.vertexCount) {
                reason = "streamasset device payload triangle index is outside its cluster vertex range";
                return false;
            }
        }
    }
    return true;
}

bool writeZeros(std::ostream& stream, uint64_t byteCount)
{
    static constexpr std::array<char, 16> kZeros{};
    while (byteCount > 0) {
        const uint64_t chunk = std::min<uint64_t>(byteCount, kZeros.size());
        stream.write(kZeros.data(), static_cast<std::streamsize>(chunk));
        if (!stream) {
            return false;
        }
        byteCount -= chunk;
    }
    return true;
}

bool alignStream(std::ostream& stream, uint64_t alignment)
{
    const std::streampos pos = stream.tellp();
    if (pos == std::streampos(-1)) {
        return false;
    }
    const uint64_t offset = static_cast<uint64_t>(pos);
    const uint64_t aligned = alignUp(offset, alignment);
    return writeZeros(stream, aligned - offset);
}

template <typename T>
bool writePod(std::ostream& stream, const T& value)
{
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return stream.good();
}

template <typename T>
bool writeArray(std::ostream& stream, const std::vector<T>& values)
{
    if (values.empty()) {
        return true;
    }
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(T)));
    return stream.good();
}

template <typename T>
bool readPod(std::istream& stream, T& value)
{
    stream.read(reinterpret_cast<char*>(&value), sizeof(T));
    return stream.good();
}

template <typename T>
bool readArray(std::istream& stream, uint32_t count, std::vector<T>& values)
{
    values.resize(count);
    if (values.empty()) {
        return true;
    }
    stream.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(T)));
    return stream.good();
}

void appendBytes(std::vector<uint8_t>& bytes, const void* data, size_t byteSize)
{
    const uint8_t* first = static_cast<const uint8_t*>(data);
    bytes.insert(bytes.end(), first, first + byteSize);
}

void appendPadding(std::vector<uint8_t>& bytes, uint64_t alignment)
{
    const uint64_t aligned = alignUp(bytes.size(), alignment);
    bytes.resize(static_cast<size_t>(aligned));
}

struct PayloadPosition {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct PayloadNormal {
    float x = 0.0f;
    float y = 0.0f;
    float z = 1.0f;
    float w = 0.0f;
};

struct PayloadTangent {
    float x = 1.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};

struct PayloadTexcoord {
    float x = 0.0f;
    float y = 0.0f;
};

struct PagePayloadBuildInput {
    const RenderPrimitive* primitive = nullptr;
    const std::vector<MeshletCluster>* clusters = nullptr;
    const std::vector<uint32_t>* vertices = nullptr;
    const std::vector<uint8_t>* triangles = nullptr;
    uint32_t firstCluster = 0;
    uint32_t clusterCount = 0;
    uint32_t primitiveIndex = 0;
    uint32_t lodLevel = 0;
    uint32_t lodGroupIndex = 0;
    uint32_t groupIndexOffset = 0;
    uint32_t materialIndex = 0;
    Bounds bounds;
    float maxQuadricError = 0.0f;
};

bool buildPagePayload(
    const PagePayloadBuildInput& input,
    std::vector<uint8_t>& outPayload,
    MeshletStreamPageInfo& outPageInfo,
    std::string& reason)
{
    outPayload.clear();
    outPageInfo = {};
    if (input.primitive == nullptr ||
        input.clusters == nullptr ||
        input.vertices == nullptr ||
        input.triangles == nullptr ||
        input.clusterCount == 0 ||
        input.firstCluster > input.clusters->size() ||
        input.clusterCount > input.clusters->size() - input.firstCluster) {
        reason = "invalid meshlet page build input";
        return false;
    }

    std::vector<MeshletStreamPayloadCluster> payloadClusters;
    std::vector<PayloadPosition> payloadPositions;
    std::vector<PayloadNormal> payloadNormals;
    std::vector<PayloadTangent> payloadTangents;
    std::vector<PayloadTexcoord> payloadTexcoords0;
    std::vector<uint32_t> payloadMaterials;
    std::vector<uint8_t> payloadTriangles;
    payloadClusters.reserve(input.clusterCount);
    const bool hasNormals = input.primitive->normals.size() == input.primitive->positions.size();
    const bool hasTangents = input.primitive->tangents.size() == input.primitive->positions.size();
    const bool hasTexcoords0 = input.primitive->texcoords0.size() == input.primitive->positions.size();
    if (hasNormals) {
        payloadNormals.reserve(input.clusterCount * kMeshletClusterMaxVertices);
    }
    if (hasTangents) {
        payloadTangents.reserve(input.clusterCount * kMeshletClusterMaxVertices);
    }
    if (hasTexcoords0) {
        payloadTexcoords0.reserve(input.clusterCount * kMeshletClusterMaxVertices);
    }
    payloadMaterials.reserve(input.clusterCount);

    Bounds pageBounds;
    for (uint32_t localCluster = 0; localCluster < input.clusterCount; ++localCluster) {
        const MeshletCluster& cluster =
            (*input.clusters)[static_cast<size_t>(input.firstCluster) + localCluster];
        if (cluster.vertexCount == 0 ||
            cluster.vertexCount > kMeshletClusterMaxVertices ||
            cluster.triangleCount == 0 ||
            cluster.triangleCount > kMeshletClusterMaxTriangles ||
            cluster.vertexOffset > input.vertices->size() ||
            cluster.vertexCount > input.vertices->size() - cluster.vertexOffset ||
            cluster.triangleOffset > input.triangles->size() ||
            cluster.triangleCount * 3u > input.triangles->size() - cluster.triangleOffset) {
            reason = "meshlet page contains invalid cluster ranges";
            return false;
        }

        const uint32_t vertexOffset = static_cast<uint32_t>(payloadPositions.size());
        const uint32_t triangleOffset = static_cast<uint32_t>(payloadTriangles.size());

        for (uint32_t vertex = 0; vertex < cluster.vertexCount; ++vertex) {
            const uint32_t sourceVertex =
                (*input.vertices)[static_cast<size_t>(cluster.vertexOffset) + vertex];
            if (sourceVertex >= input.primitive->positions.size()) {
                reason = "meshlet page contains an out-of-range vertex reference";
                return false;
            }
            const float3& position = input.primitive->positions[sourceVertex];
            payloadPositions.push_back(PayloadPosition{position.x, position.y, position.z});
            if (hasNormals) {
                const float3& normal = input.primitive->normals[sourceVertex];
                payloadNormals.push_back(PayloadNormal{normal.x, normal.y, normal.z, 0.0f});
            }
            if (hasTangents) {
                const float4& tangent = input.primitive->tangents[sourceVertex];
                payloadTangents.push_back(PayloadTangent{
                    tangent.x,
                    tangent.y,
                    tangent.z,
                    tangent.w,
                });
            }
            if (hasTexcoords0) {
                const float2& texcoord = input.primitive->texcoords0[sourceVertex];
                payloadTexcoords0.push_back(PayloadTexcoord{texcoord.x, texcoord.y});
            }
            pageBounds.include(position);
        }

        for (uint32_t index = 0; index < cluster.triangleCount * 3u; ++index) {
            const uint8_t localVertex =
                (*input.triangles)[static_cast<size_t>(cluster.triangleOffset) + index];
            if (localVertex >= cluster.vertexCount) {
                reason = "meshlet page contains an out-of-range local triangle index";
                return false;
            }
            payloadTriangles.push_back(localVertex);
        }

        payloadClusters.push_back(MeshletStreamPayloadCluster{
            .vertexOffset = vertexOffset,
            .vertexCount = cluster.vertexCount,
            .triangleOffset = triangleOffset,
            .triangleCount = cluster.triangleCount,
            .primitiveIndex = input.primitiveIndex,
            .materialIndex = input.materialIndex,
            .lodLevel = input.lodLevel,
            .lodGroupIndex = input.lodGroupIndex,
            .refinedGroupIndex = cluster.refinedGroupIndex < 0
                ? kMeshletStreamInvalidGroupIndex
                : input.groupIndexOffset + static_cast<uint32_t>(cluster.refinedGroupIndex),
            .boundingSphere = {
                cluster.boundingSphereCenter.x,
                cluster.boundingSphereCenter.y,
                cluster.boundingSphereCenter.z,
                std::max(cluster.boundingSphereRadius, 0.0f),
            },
            .coneApexCutoff = {
                cluster.coneApex.x,
                cluster.coneApex.y,
                cluster.coneApex.z,
                cluster.coneCutoff,
            },
            .coneAxisLodError = {
                cluster.coneAxis.x,
                cluster.coneAxis.y,
                cluster.coneAxis.z,
                std::max(cluster.lodError, 0.0f),
            },
        });
        payloadMaterials.push_back(input.materialIndex);
    }

    MeshletStreamPayloadHeader header;
    header.magic = kPayloadMagic;
    header.version = kPayloadVersion;
    header.clusterCount = static_cast<uint32_t>(payloadClusters.size());
    header.vertexCount = static_cast<uint32_t>(payloadPositions.size());
    header.triangleIndexCount = static_cast<uint32_t>(payloadTriangles.size());
    header.primitiveIndex = input.primitiveIndex;
    header.materialIndex = input.materialIndex;
    header.lodLevel = input.lodLevel;
    header.lodGroupIndex = input.lodGroupIndex;
    header.attributeFlags = kMeshletStreamPayloadAttributePosition | kMeshletStreamPayloadAttributeMaterial;
    header.compressionMode = static_cast<uint32_t>(MeshletStreamPayloadCompression::None);
    header.positionFormat = static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x3);
    header.materialFormat = static_cast<uint32_t>(MeshletStreamPayloadFormat::Uint32);
    header.materialCount = static_cast<uint32_t>(payloadMaterials.size());
    if (hasNormals) {
        header.attributeFlags |= kMeshletStreamPayloadAttributeNormal;
        header.normalFormat = static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x4);
    }
    if (hasTangents) {
        header.attributeFlags |= kMeshletStreamPayloadAttributeTangent;
        header.tangentFormat = static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x4);
    }
    if (hasTexcoords0) {
        header.attributeFlags |= kMeshletStreamPayloadAttributeTexcoord0;
        header.texcoord0Format = static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x2);
    }

    outPayload.resize(sizeof(MeshletStreamPayloadHeader));
    appendPadding(outPayload, 16);
    header.clusterOffsetBytes = static_cast<uint32_t>(outPayload.size());
    appendBytes(outPayload, payloadClusters.data(), payloadClusters.size() * sizeof(MeshletStreamPayloadCluster));
    appendPadding(outPayload, 16);
    header.positionOffsetBytes = static_cast<uint32_t>(outPayload.size());
    appendBytes(outPayload, payloadPositions.data(), payloadPositions.size() * sizeof(PayloadPosition));
    appendPadding(outPayload, 16);
    if (hasNormals) {
        appendPadding(outPayload, 16);
        header.normalOffsetBytes = static_cast<uint32_t>(outPayload.size());
        appendBytes(outPayload, payloadNormals.data(), payloadNormals.size() * sizeof(PayloadNormal));
    }
    if (hasTangents) {
        appendPadding(outPayload, 16);
        header.tangentOffsetBytes = static_cast<uint32_t>(outPayload.size());
        appendBytes(outPayload, payloadTangents.data(), payloadTangents.size() * sizeof(PayloadTangent));
    }
    if (hasTexcoords0) {
        appendPadding(outPayload, 8);
        header.texcoord0OffsetBytes = static_cast<uint32_t>(outPayload.size());
        appendBytes(outPayload, payloadTexcoords0.data(), payloadTexcoords0.size() * sizeof(PayloadTexcoord));
    }
    appendPadding(outPayload, 4);
    header.materialOffsetBytes = static_cast<uint32_t>(outPayload.size());
    appendBytes(outPayload, payloadMaterials.data(), payloadMaterials.size() * sizeof(uint32_t));
    appendPadding(outPayload, 4);
    header.triangleOffsetBytes = static_cast<uint32_t>(outPayload.size());
    appendBytes(outPayload, payloadTriangles.data(), payloadTriangles.size());
    appendPadding(outPayload, 16);
    if (outPayload.size() > std::numeric_limits<uint32_t>::max()) {
        reason = "meshlet page payload exceeds 32-bit shader offsets";
        return false;
    }
    header.payloadByteSize = static_cast<uint32_t>(outPayload.size());
    header.uncompressedPayloadByteSize = header.payloadByteSize;
    std::memcpy(outPayload.data(), &header, sizeof(header));

    outPageInfo.uncompressedSize = outPayload.size();
    outPageInfo.payloadSize = outPayload.size();
    outPageInfo.primitiveIndex = input.primitiveIndex;
    outPageInfo.lodLevel = input.lodLevel;
    outPageInfo.lodGroupIndex = input.lodGroupIndex;
    outPageInfo.clusterCount = header.clusterCount;
    outPageInfo.vertexCount = header.vertexCount;
    outPageInfo.triangleIndexCount = header.triangleIndexCount;
    outPageInfo.materialIndex = input.materialIndex;
    outPageInfo.attributeFlags = header.attributeFlags;
    outPageInfo.payloadFlags = kMeshletStreamPayloadCompactPositions;
    outPageInfo.compressionMode = header.compressionMode;
    outPageInfo.primitiveGroupOffset = input.groupIndexOffset;
    outPageInfo.bounds = pageBounds.valid ? makeStreamBounds(pageBounds) : makeStreamBounds(input.bounds);
    outPageInfo.maxQuadricError = input.maxQuadricError;
    return true;
}

bool writePayload(
    std::ostream& stream,
    const std::vector<uint8_t>& payload,
    uint64_t& outOffset)
{
    if (!alignStream(stream, kFileAlignment)) {
        return false;
    }
    const std::streampos pos = stream.tellp();
    if (pos == std::streampos(-1)) {
        return false;
    }
    outOffset = static_cast<uint64_t>(pos);
    if (!payload.empty()) {
        stream.write(
            reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size()));
    }
    return stream.good();
}

void copyMatrix(const float4x4& matrix, float outValues[16])
{
    for (size_t index = 0; index < 16; ++index) {
        outValues[index] = matrix.a[index];
    }
}

bool validateStreamTopology(
    std::span<const MeshletStreamPrimitiveInfo> primitives,
    std::span<const MeshletStreamGroupInfo> groups,
    std::span<const uint32_t> refinedGroups,
    std::vector<uint32_t>& terminalGroups,
    std::vector<uint32_t>& terminalOffsets,
    bool validateFlags,
    std::string& reason)
{
    std::vector<uint8_t> refined(groups.size(), 0);
    uint64_t expectedClusterOffset = 0;
    for (uint32_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        const MeshletStreamGroupInfo& group = groups[groupIndex];
        if (group.clusterCount == 0 || group.clusterCount > kMeshletLODGroupSize ||
            group.clusterRefinedOffset != expectedClusterOffset ||
            group.clusterRefinedOffset > refinedGroups.size() ||
            group.clusterCount > refinedGroups.size() - group.clusterRefinedOffset) {
            reason = "streamasset group cluster refinement range is invalid";
            return false;
        }
        expectedClusterOffset += group.clusterCount;
        for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
            const uint32_t child = refinedGroups[group.clusterRefinedOffset + cluster];
            if (child == kMeshletStreamInvalidGroupIndex) {
                continue;
            }
            if (child >= groupIndex || groups[child].primitiveIndex != group.primitiveIndex ||
                groups[child].lodLevel >= group.lodLevel ||
                groups[child].maxQuadricError > group.maxQuadricError) {
                reason = "streamasset refinement must reference an earlier lower LOD in the same primitive";
                return false;
            }
            refined[child] = 1;
        }
    }
    if (expectedClusterOffset != refinedGroups.size()) {
        reason = "streamasset cluster refinement table size does not match group clusters";
        return false;
    }
    terminalGroups.clear();
    terminalOffsets.clear();
    terminalOffsets.push_back(0);
    uint64_t expectedGroupOffset = 0;
    for (uint32_t primitiveIndex = 0; primitiveIndex < primitives.size(); ++primitiveIndex) {
        const MeshletStreamPrimitiveInfo& primitive = primitives[primitiveIndex];
        if (primitive.groupOffset != expectedGroupOffset || primitive.groupCount == 0 ||
            primitive.groupOffset > groups.size() ||
            primitive.groupCount > groups.size() - primitive.groupOffset) {
            reason = "streamasset primitive topology range is invalid";
            return false;
        }
        expectedGroupOffset += primitive.groupCount;
        for (uint32_t local = 0; local < primitive.groupCount; ++local) {
            const uint32_t groupIndex = primitive.groupOffset + local;
            const MeshletStreamGroupInfo& group = groups[groupIndex];
            const uint32_t expectedFlags = refined[groupIndex] == 0 ? kMeshletStreamGroupTerminal : 0;
            if (group.primitiveIndex != primitiveIndex || (validateFlags && group.flags != expectedFlags)) {
                reason = "streamasset group terminal flags or primitive ownership are invalid";
                return false;
            }
            if (expectedFlags != 0) {
                terminalGroups.push_back(groupIndex);
            }
        }
        if (terminalGroups.size() == terminalOffsets.back()) {
            reason = "streamasset primitive has no terminal group";
            return false;
        }
        terminalOffsets.push_back(static_cast<uint32_t>(terminalGroups.size()));
    }
    if (expectedGroupOffset != groups.size()) {
        reason = "streamasset primitive topology ranges do not cover all groups";
        return false;
    }
    return true;
}

struct MeshletStreamBuildState {
    MeshletStreamFileHeader header;
    std::vector<MeshletStreamPrimitiveInfo> primitives;
    std::vector<MeshletStreamInstanceInfo> instances;
    std::vector<MeshletStreamGeometryInfo> geometries;
    std::vector<MeshletStreamLODLevelInfo> lodLevels;
    std::vector<MeshletStreamGroupInfo> groups;
    std::vector<uint32_t> refinedGroups;
    std::vector<MeshletStreamNodeInfo> nodes;
    std::vector<MeshletStreamPageInfo> pages;
    std::vector<uint64_t> pageOffsets;
    std::vector<char> sourceDependencyPaths;
    std::vector<MeshletStreamAssemblyDescriptor> assemblies;
    std::vector<MeshletStreamAssemblyPartPlacement> assemblyParts;
    std::vector<MeshletStreamAssemblyBoneInfluence> assemblyBoneInfluences;
    std::vector<MeshletStreamAssemblyInstance> assemblyInstances;
    std::vector<MeshletStreamVoxelCluster> voxelClusters;
    std::vector<MeshletStreamVoxelBrick> voxelBricks;
    std::vector<MeshletStreamVoxelAttribute> voxelAttributes;
    std::vector<MeshletStreamVoxelInstance> voxelInstances;
    std::vector<MeshletStreamPartialGeometryEntry> partialGeometryEntries;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> storedPayload;
    uint32_t sourceDependencyCount = 0;
    uint32_t nextRenderPrimitiveIndex = 0;
};

struct MeshletStreamPartialBuildContext {
    std::filesystem::path partialPath;
    uint32_t maxNewGeometriesPerInvocation = 0;
    uint32_t checkpointGeometryInterval = 64;
    uint32_t newGeometryCount = 0;
    uint32_t geometriesSinceCheckpoint = 0;
    MeshletStreamAssetOfflineBuildStats* stats = nullptr;
    const MeshletStreamAssetOfflineBuildDesc* desc = nullptr;
    bool paused = false;
};

MeshletStreamFileHeader makeStreamFileHeader(
    const std::filesystem::path& sourcePath,
    uint64_t sourceDependencyFingerprint)
{
    MeshletStreamFileHeader header;
    std::memcpy(header.magic, kMeshletStreamMagic.data(), kMeshletStreamMagic.size());
    header.version = kMeshletStreamVersion;
    header.reserved1 = kGeometryCookRevision;
    header.endian = kMeshletStreamEndian;
    header.sourceFileSize = sourceFileSizeFor(sourcePath);
    header.sourceWriteTime = sourceWriteTimeFor(sourcePath);
    header.sourceDependencyFingerprint = sourceDependencyFingerprint;
    header.pagePayloadAlignment = static_cast<uint32_t>(kPageSlotAlignment);
    header.maxVertices = kMeshletClusterMaxVertices;
    header.minTriangles = kMeshletClusterMinTriangles;
    header.maxTriangles = kMeshletClusterMaxTriangles;
    header.lodGroupSize = kMeshletLODGroupSize;
    header.fillWeight = kMeshletClusterFillWeight;
    header.lodErrorMergePrevious = kMeshletLODErrorMergePrevious;
    header.lodErrorMergeAdditive = kMeshletLODErrorMergeAdditive;
    return header;
}

std::filesystem::path meshletStreamPartialPathFor(const std::filesystem::path& outputPath)
{
    std::filesystem::path path = outputPath;
    path += ".partial";
    return path;
}

std::filesystem::path meshoptDecodeCachePathFor(const std::filesystem::path& outputPath)
{
    std::filesystem::path path = outputPath;
    path += ".meshopt-cache";
    return path;
}

bool openStreamAssetBuildFile(
    const std::filesystem::path& outputPath,
    std::ofstream& stream,
    std::string& reason)
{
    std::error_code createError;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), createError);
        if (createError) {
            reason = createError.message();
            return false;
        }
    }

    stream.open(outputPath, std::ios::binary | std::ios::trunc);
    if (!stream) {
        reason = "streamasset output file cannot be opened";
        return false;
    }
    return true;
}

bool openStreamAssetBuildFile(
    const std::filesystem::path& outputPath,
    std::fstream& stream,
    std::string& reason)
{
    std::error_code createError;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), createError);
        if (createError) {
            reason = createError.message();
            return false;
        }
    }

    stream.open(outputPath, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!stream) {
        reason = "streamasset output file cannot be opened";
        return false;
    }
    return true;
}

bool openStreamAssetResumeFile(
    const std::filesystem::path& outputPath,
    uint64_t payloadWriteOffset,
    std::fstream& stream,
    std::string& reason)
{
    if (payloadWriteOffset < sizeof(MeshletStreamFileHeader)) {
        reason = "streamasset partial cache payload offset is invalid";
        return false;
    }

    std::error_code resizeError;
    std::filesystem::resize_file(outputPath, payloadWriteOffset, resizeError);
    if (resizeError) {
        reason = "streamasset partial output truncate failed: " + resizeError.message();
        return false;
    }

    stream.open(outputPath, std::ios::binary | std::ios::in | std::ios::out);
    if (!stream) {
        reason = "streamasset partial output file cannot be reopened";
        return false;
    }
    stream.seekp(static_cast<std::streamoff>(payloadWriteOffset));
    if (!stream) {
        reason = "streamasset partial output seek failed";
        return false;
    }
    return true;
}

bool writeStreamAssetHeaderPlaceholder(
    std::ostream& stream,
    const MeshletStreamFileHeader& header,
    std::string& reason)
{
    if (!writePod(stream, header)) {
        reason = "streamasset header placeholder write failed";
        return false;
    }
    return true;
}

void sortStreamNodesSpatially(std::vector<MeshletStreamNodeInfo>& nodes)
{
    if (nodes.size() < 2) {
        return;
    }

    float minCenter[3] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
    };
    float maxCenter[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
    };
    for (const MeshletStreamNodeInfo& node : nodes) {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            minCenter[axis] = std::min(minCenter[axis], node.boundsCenterRadius[axis]);
            maxCenter[axis] = std::max(maxCenter[axis], node.boundsCenterRadius[axis]);
        }
    }
    uint32_t sortAxis = 0;
    for (uint32_t axis = 1; axis < 3; ++axis) {
        if (maxCenter[axis] - minCenter[axis] > maxCenter[sortAxis] - minCenter[sortAxis]) {
            sortAxis = axis;
        }
    }
    std::stable_sort(
        nodes.begin(),
        nodes.end(),
        [sortAxis](const MeshletStreamNodeInfo& lhs, const MeshletStreamNodeInfo& rhs) {
            return lhs.boundsCenterRadius[sortAxis] < rhs.boundsCenterRadius[sortAxis];
        });
}

MeshletStreamNodeInfo makeStreamInteriorNode(
    uint32_t primitiveIndex,
    uint32_t lodLevel,
    uint32_t childOffset,
    std::span<const MeshletStreamNodeInfo> children)
{
    MeshletStreamNodeInfo node;
    node.primitiveIndex = primitiveIndex;
    node.childOffset = childOffset;
    node.childCount = static_cast<uint32_t>(children.size());
    node.groupIndex = kMeshletStreamInvalidGroupIndex;
    node.lodLevel = lodLevel;

    float minBounds[3] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
    };
    float maxBounds[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
    };
    for (const MeshletStreamNodeInfo& child : children) {
        const float radius = std::max(child.boundsCenterRadius[3], 0.0f);
        for (uint32_t axis = 0; axis < 3; ++axis) {
            minBounds[axis] = std::min(minBounds[axis], child.boundsCenterRadius[axis] - radius);
            maxBounds[axis] = std::max(maxBounds[axis], child.boundsCenterRadius[axis] + radius);
        }
        node.maxQuadricError = std::max(node.maxQuadricError, child.maxQuadricError);
    }
    for (uint32_t axis = 0; axis < 3; ++axis) {
        node.boundsCenterRadius[axis] = (minBounds[axis] + maxBounds[axis]) * 0.5f;
    }
    float enclosingRadius = 0.0f;
    for (const MeshletStreamNodeInfo& child : children) {
        const float dx = child.boundsCenterRadius[0] - node.boundsCenterRadius[0];
        const float dy = child.boundsCenterRadius[1] - node.boundsCenterRadius[1];
        const float dz = child.boundsCenterRadius[2] - node.boundsCenterRadius[2];
        enclosingRadius = std::max(
            enclosingRadius,
            std::sqrt(dx * dx + dy * dy + dz * dz) + child.boundsCenterRadius[3]);
    }
    node.boundsCenterRadius[3] = enclosingRadius;
    return node;
}

bool buildStreamLodNodeTree(
    MeshletStreamBuildState& state,
    const MeshletStreamPrimitiveInfo& primitive,
    const MeshletStreamLODLevelInfo& lod,
    MeshletStreamNodeInfo& outRoot,
    std::string& reason)
{
    if (lod.pageCount == 0 ||
        lod.pageOffset < primitive.pageOffset ||
        lod.pageOffset - primitive.pageOffset > primitive.groupCount ||
        lod.pageCount > primitive.groupCount - (lod.pageOffset - primitive.pageOffset)) {
        reason = "streamasset LOD cannot be mapped to hierarchy groups";
        return false;
    }

    std::vector<MeshletStreamNodeInfo> current;
    current.reserve(lod.pageCount);
    const uint32_t firstGroup = primitive.groupOffset + (lod.pageOffset - primitive.pageOffset);
    for (uint32_t groupChild = 0; groupChild < lod.pageCount; ++groupChild) {
        const uint32_t groupIndex = firstGroup + groupChild;
        if (groupIndex >= state.groups.size()) {
            reason = "streamasset hierarchy group index is out of range";
            return false;
        }
        const MeshletStreamGroupInfo& group = state.groups[groupIndex];
        if (group.primitiveIndex != lod.primitiveIndex || group.lodLevel != lod.lodLevel) {
            reason = "streamasset hierarchy group does not match its LOD";
            return false;
        }
        MeshletStreamNodeInfo leaf;
        leaf.primitiveIndex = lod.primitiveIndex;
        leaf.groupIndex = groupIndex;
        std::copy(
            std::begin(group.boundsCenterRadius),
            std::end(group.boundsCenterRadius),
            std::begin(leaf.boundsCenterRadius));
        leaf.maxQuadricError = group.maxQuadricError;
        leaf.lodLevel = lod.lodLevel;
        current.push_back(leaf);
    }

    std::vector<MeshletStreamNodeInfo> localNodes;
    while (current.size() > 1) {
        sortStreamNodesSpatially(current);
        const uint32_t childOffset = static_cast<uint32_t>(localNodes.size());
        localNodes.insert(localNodes.end(), current.begin(), current.end());

        std::vector<MeshletStreamNodeInfo> parents;
        parents.reserve((current.size() + kMeshletStreamNodeWidth - 1u) / kMeshletStreamNodeWidth);
        for (uint32_t firstChild = 0; firstChild < current.size(); firstChild += kMeshletStreamNodeWidth) {
            const uint32_t childCount = std::min<uint32_t>(
                kMeshletStreamNodeWidth,
                static_cast<uint32_t>(current.size()) - firstChild);
            parents.push_back(makeStreamInteriorNode(
                lod.primitiveIndex,
                lod.lodLevel,
                childOffset + firstChild,
                std::span<const MeshletStreamNodeInfo>(current.data() + firstChild, childCount)));
        }
        current = std::move(parents);
    }

    const uint32_t globalNodeOffset = static_cast<uint32_t>(state.nodes.size());
    for (MeshletStreamNodeInfo& node : localNodes) {
        if (node.childCount != 0) {
            node.childOffset += globalNodeOffset;
        }
        state.nodes.push_back(node);
    }
    outRoot = current.front();
    if (outRoot.childCount != 0) {
        outRoot.childOffset += globalNodeOffset;
    }
    return true;
}

bool appendStreamPrimitiveHierarchy(
    MeshletStreamBuildState& state,
    MeshletStreamPrimitiveInfo& primitive,
    std::string& reason)
{
    if (primitive.lodLevelCount == 0 || primitive.lodLevelCount > 32) {
        reason = "streamasset primitive hierarchy requires between 1 and 32 LOD roots";
        return false;
    }

    primitive.nodeOffset = static_cast<uint32_t>(state.nodes.size());
    state.nodes.resize(state.nodes.size() + 1u + primitive.lodLevelCount);
    const uint32_t lodRootOffset = primitive.nodeOffset + 1u;
    for (uint32_t lodChild = 0; lodChild < primitive.lodLevelCount; ++lodChild) {
        const MeshletStreamLODLevelInfo& lod = state.lodLevels[primitive.lodLevelOffset + lodChild];
        MeshletStreamNodeInfo root;
        if (!buildStreamLodNodeTree(state, primitive, lod, root, reason)) {
            return false;
        }
        state.nodes[lodRootOffset + lodChild] = root;
    }

    MeshletStreamNodeInfo& root = state.nodes[primitive.nodeOffset];
    root = makeStreamInteriorNode(
        state.lodLevels[primitive.lodLevelOffset].primitiveIndex,
        kMeshletStreamInvalidNodeIndex,
        lodRootOffset,
        std::span<const MeshletStreamNodeInfo>(state.nodes.data() + lodRootOffset, primitive.lodLevelCount));
    primitive.nodeCount = static_cast<uint32_t>(state.nodes.size()) - primitive.nodeOffset;
    return true;
}

bool appendStreamPrimitivePages(
    std::ostream& stream,
    MeshletStreamBuildState& state,
    const RenderPrimitive& primitive,
    uint32_t renderPrimitiveIndex,
    MeshletStreamPayloadCompression compressionMode,
    int32_t& outPrimitiveIndex,
    std::string& reason)
{
    outPrimitiveIndex = kInvalidSceneIndex;
    if (primitive.mode != 4 || primitive.positions.empty()) {
        return true;
    }

    const bool hasLodGroups =
        !primitive.meshletLodLevels.empty() &&
        !primitive.meshletLodGroups.empty() &&
        !primitive.meshletLodClusters.empty() &&
        !primitive.meshletLodVertices.empty() &&
        !primitive.meshletLodTriangles.empty();
    const bool hasBaseMeshlets =
        !primitive.meshletClusters.empty() &&
        !primitive.meshletVertices.empty() &&
        !primitive.meshletTriangles.empty();
    if (!hasLodGroups && !hasBaseMeshlets) {
        return true;
    }

    const uint32_t primitiveIndex = static_cast<uint32_t>(state.primitives.size());
    MeshletStreamPrimitiveInfo primitiveInfo;
    primitiveInfo.renderPrimitiveIndex = renderPrimitiveIndex;
    primitiveInfo.materialIndex = static_cast<uint32_t>(std::max(primitive.materialIndex, 0));
    primitiveInfo.lodLevelOffset = static_cast<uint32_t>(state.lodLevels.size());
    primitiveInfo.pageOffset = static_cast<uint32_t>(state.pages.size());
    primitiveInfo.groupOffset = static_cast<uint32_t>(state.groups.size());
    primitiveInfo.bounds = makeStreamBounds(primitive.localBounds);

    if (hasLodGroups) {
        uint32_t bestFallbackPageCount = std::numeric_limits<uint32_t>::max();
        for (uint32_t lodLevelIndex = 0; lodLevelIndex < primitive.meshletLodLevels.size(); ++lodLevelIndex) {
            const MeshletLODLevel& sourceLevel = primitive.meshletLodLevels[lodLevelIndex];
            if (sourceLevel.groupOffset > primitive.meshletLodGroups.size() ||
                sourceLevel.groupCount > primitive.meshletLodGroups.size() - sourceLevel.groupOffset) {
                reason = "primitive meshlet LOD level has invalid group range";
                return false;
            }

            MeshletStreamLODLevelInfo lodInfo;
            lodInfo.primitiveIndex = primitiveIndex;
            lodInfo.lodLevel = lodLevelIndex;
            lodInfo.pageOffset = static_cast<uint32_t>(state.pages.size());
            lodInfo.minBoundingSphereRadius = sourceLevel.minBoundingSphereRadius;
            lodInfo.minMaxQuadricError = sourceLevel.minMaxQuadricError;

            for (uint32_t groupChild = 0; groupChild < sourceLevel.groupCount; ++groupChild) {
                const uint32_t groupIndex = sourceLevel.groupOffset + groupChild;
                const MeshletLODGroup& group = primitive.meshletLodGroups[groupIndex];
                if (group.clusterCount == 0 ||
                    group.clusterCount > kMeshletLODGroupSize ||
                    group.clusterOffset > primitive.meshletLodClusters.size() ||
                    group.clusterCount > primitive.meshletLodClusters.size() - group.clusterOffset) {
                    reason = "primitive meshlet LOD group has an invalid cluster range";
                    return false;
                }
                const uint32_t pageIndex = static_cast<uint32_t>(state.pages.size());
                PagePayloadBuildInput pageInput{
                    .primitive = &primitive,
                    .clusters = &primitive.meshletLodClusters,
                    .vertices = &primitive.meshletLodVertices,
                    .triangles = &primitive.meshletLodTriangles,
                    .firstCluster = group.clusterOffset,
                    .clusterCount = group.clusterCount,
                    .primitiveIndex = primitiveIndex,
                    .lodLevel = lodLevelIndex,
                    .lodGroupIndex = primitiveInfo.groupOffset + groupIndex,
                    .groupIndexOffset = primitiveInfo.groupOffset,
                    .materialIndex = primitiveInfo.materialIndex,
                    .bounds = makeBounds(makeStreamBounds(group.bounds)),
                    .maxQuadricError = group.maxQuadricError,
                };
                MeshletStreamPageInfo pageInfo;
                if (!buildPagePayload(pageInput, state.payload, pageInfo, reason)) {
                    return false;
                }
                if (!encodePayloadForStorage(
                        state.payload,
                        compressionMode,
                        state.storedPayload,
                        pageInfo,
                        reason)) {
                    return false;
                }
                uint64_t payloadOffset = 0;
                if (!writePayload(stream, state.storedPayload, payloadOffset)) {
                    reason = "streamasset page payload write failed";
                    return false;
                }
                pageInfo.payloadOffset = payloadOffset;
                state.header.maxPagePayloadBytes = std::max<uint32_t>(
                    state.header.maxPagePayloadBytes,
                    static_cast<uint32_t>(pageInfo.uncompressedSize));
                lodInfo.clusterCount += pageInfo.clusterCount;
                state.pages.push_back(pageInfo);
                state.pageOffsets.push_back(payloadOffset);

                MeshletStreamGroupInfo groupInfo;
                groupInfo.primitiveIndex = primitiveIndex;
                groupInfo.pageIndex = pageIndex;
                groupInfo.lodLevel = lodLevelIndex;
                groupInfo.clusterCount = group.clusterCount;
                groupInfo.boundsCenterRadius[0] = group.boundingSphereCenter.x;
                groupInfo.boundsCenterRadius[1] = group.boundingSphereCenter.y;
                groupInfo.boundsCenterRadius[2] = group.boundingSphereCenter.z;
                groupInfo.boundsCenterRadius[3] = group.boundingSphereRadius;
                groupInfo.maxQuadricError = group.maxQuadricError;
                groupInfo.clusterRefinedOffset = static_cast<uint32_t>(state.refinedGroups.size());
                groupInfo.flags = kMeshletStreamGroupTerminal;
                for (uint32_t clusterChild = 0; clusterChild < group.clusterCount; ++clusterChild) {
                    const MeshletCluster& cluster =
                        primitive.meshletLodClusters[group.clusterOffset + clusterChild];
                    if (cluster.lodGroupIndex != static_cast<int32_t>(groupIndex) ||
                        cluster.lodGroupChildIndex != clusterChild ||
                        (cluster.refinedGroupIndex != kInvalidSceneIndex &&
                            (cluster.refinedGroupIndex < 0 ||
                                cluster.refinedGroupIndex >= static_cast<int32_t>(groupIndex) ||
                                static_cast<size_t>(cluster.refinedGroupIndex) >=
                                    primitive.meshletLodGroups.size()))) {
                        reason = "primitive meshlet LOD cluster has invalid DAG metadata";
                        return false;
                    }
                    const uint32_t refined = cluster.refinedGroupIndex == kInvalidSceneIndex
                        ? kMeshletStreamInvalidGroupIndex
                        : primitiveInfo.groupOffset + static_cast<uint32_t>(cluster.refinedGroupIndex);
                    if (refined != kMeshletStreamInvalidGroupIndex) {
                        if (refined >= state.groups.size() ||
                            state.groups[refined].lodLevel >= lodLevelIndex ||
                            state.groups[refined].maxQuadricError > groupInfo.maxQuadricError) {
                            reason = "primitive meshlet LOD refinement is not a monotonic lower LOD";
                            return false;
                        }
                        state.groups[refined].flags &= ~kMeshletStreamGroupTerminal;
                    }
                    state.refinedGroups.push_back(refined);
                }
                state.groups.push_back(groupInfo);
            }

            lodInfo.pageCount = static_cast<uint32_t>(state.pages.size()) - lodInfo.pageOffset;
            if (lodInfo.pageCount > 0 && lodInfo.pageCount < bestFallbackPageCount) {
                primitiveInfo.fallbackPageOffset = lodInfo.pageOffset;
                primitiveInfo.fallbackPageCount = lodInfo.pageCount;
                primitiveInfo.fallbackGroupOffset =
                    primitiveInfo.groupOffset + sourceLevel.groupOffset;
                primitiveInfo.fallbackGroupCount = sourceLevel.groupCount;
                bestFallbackPageCount = lodInfo.pageCount;
            }
            state.lodLevels.push_back(lodInfo);
        }
    } else {
        MeshletStreamLODLevelInfo lodInfo;
        lodInfo.primitiveIndex = primitiveIndex;
        lodInfo.lodLevel = 0;
        lodInfo.pageOffset = static_cast<uint32_t>(state.pages.size());

        for (uint32_t firstCluster = 0; firstCluster < primitive.meshletClusters.size();) {
            const uint32_t clusterCount = std::min<uint32_t>(
                kMeshletLODGroupSize,
                static_cast<uint32_t>(primitive.meshletClusters.size()) - firstCluster);
            const uint32_t pageIndex = static_cast<uint32_t>(state.pages.size());
            PagePayloadBuildInput pageInput{
                .primitive = &primitive,
                .clusters = &primitive.meshletClusters,
                .vertices = &primitive.meshletVertices,
                .triangles = &primitive.meshletTriangles,
                .firstCluster = firstCluster,
                .clusterCount = clusterCount,
                .primitiveIndex = primitiveIndex,
                .lodLevel = 0,
                .lodGroupIndex = static_cast<uint32_t>(state.groups.size()),
                .groupIndexOffset = primitiveInfo.groupOffset,
                .materialIndex = primitiveInfo.materialIndex,
                .bounds = primitive.localBounds,
            };
            MeshletStreamPageInfo pageInfo;
            if (!buildPagePayload(pageInput, state.payload, pageInfo, reason)) {
                return false;
            }
            if (!encodePayloadForStorage(
                    state.payload,
                    compressionMode,
                    state.storedPayload,
                    pageInfo,
                    reason)) {
                return false;
            }
            uint64_t payloadOffset = 0;
            if (!writePayload(stream, state.storedPayload, payloadOffset)) {
                reason = "streamasset fallback page payload write failed";
                return false;
            }
            pageInfo.payloadOffset = payloadOffset;
            state.header.maxPagePayloadBytes = std::max<uint32_t>(
                state.header.maxPagePayloadBytes,
                static_cast<uint32_t>(pageInfo.uncompressedSize));
            lodInfo.clusterCount += pageInfo.clusterCount;
            state.pages.push_back(pageInfo);
            state.pageOffsets.push_back(payloadOffset);

            MeshletStreamGroupInfo groupInfo;
            groupInfo.primitiveIndex = primitiveIndex;
            groupInfo.pageIndex = pageIndex;
            groupInfo.lodLevel = 0;
            groupInfo.clusterCount = clusterCount;
            const float3 center = primitive.localBounds.center();
            groupInfo.boundsCenterRadius[0] = center.x;
            groupInfo.boundsCenterRadius[1] = center.y;
            groupInfo.boundsCenterRadius[2] = center.z;
            groupInfo.boundsCenterRadius[3] = primitive.localBounds.radius();
            groupInfo.maxQuadricError = kMeshletStreamTerminalGroupError;
            groupInfo.clusterRefinedOffset = static_cast<uint32_t>(state.refinedGroups.size());
            groupInfo.flags = kMeshletStreamGroupTerminal;
            state.refinedGroups.insert(state.refinedGroups.end(), clusterCount, kMeshletStreamInvalidGroupIndex);
            state.groups.push_back(groupInfo);
            firstCluster += clusterCount;
        }
        lodInfo.pageCount = static_cast<uint32_t>(state.pages.size()) - lodInfo.pageOffset;
        primitiveInfo.fallbackPageOffset = lodInfo.pageOffset;
        primitiveInfo.fallbackPageCount = lodInfo.pageCount;
        primitiveInfo.fallbackGroupOffset = primitiveInfo.groupOffset;
        primitiveInfo.fallbackGroupCount = lodInfo.pageCount;
        state.lodLevels.push_back(lodInfo);
    }

    primitiveInfo.lodLevelCount = static_cast<uint32_t>(state.lodLevels.size()) - primitiveInfo.lodLevelOffset;
    primitiveInfo.pageCount = static_cast<uint32_t>(state.pages.size()) - primitiveInfo.pageOffset;
    primitiveInfo.groupCount = static_cast<uint32_t>(state.groups.size()) - primitiveInfo.groupOffset;
    if (primitiveInfo.pageCount == 0 ||
        primitiveInfo.groupCount == 0 ||
        primitiveInfo.pageCount != primitiveInfo.groupCount ||
        primitiveInfo.fallbackPageCount == 0 ||
        primitiveInfo.fallbackGroupCount == 0) {
        reason = "primitive meshlet stream directories are incomplete";
        return false;
    }
    if (!appendStreamPrimitiveHierarchy(state, primitiveInfo, reason) || primitiveInfo.nodeCount == 0) {
        return false;
    }

    uint64_t payloadFileBegin = std::numeric_limits<uint64_t>::max();
    uint64_t payloadFileEnd = 0;
    for (uint32_t page = 0; page < primitiveInfo.pageCount; ++page) {
        const MeshletStreamPageInfo& pageInfo = state.pages[primitiveInfo.pageOffset + page];
        payloadFileBegin = std::min(payloadFileBegin, pageInfo.payloadOffset);
        payloadFileEnd = std::max(payloadFileEnd, pageInfo.payloadOffset + pageInfo.payloadSize);
    }
    state.geometries.push_back(MeshletStreamGeometryInfo{
        .primitiveIndex = primitiveIndex,
        .renderPrimitiveIndex = primitiveInfo.renderPrimitiveIndex,
        .pageOffset = primitiveInfo.pageOffset,
        .pageCount = primitiveInfo.pageCount,
        .pagePayloadOffsetTableOffset = primitiveInfo.pageOffset,
        .pagePayloadOffsetTableCount = primitiveInfo.pageCount,
        .payloadFileOffset = payloadFileBegin == std::numeric_limits<uint64_t>::max() ? 0u : payloadFileBegin,
        .payloadFileSize = payloadFileEnd > payloadFileBegin ? payloadFileEnd - payloadFileBegin : 0u,
    });
    state.primitives.push_back(primitiveInfo);
    outPrimitiveIndex = static_cast<int32_t>(primitiveIndex);
    return true;
}

struct AssemblyCandidateSubtree {
    float4x4 worldMatrix = float4x4::Identity();
    std::array<double, 16> worldMatrixDouble{};
    bool hasWorldMatrixDouble = false;
    bool visible = true;
    bool hasChildren = false;
    uint32_t ownInstanceBegin = 0;
    uint32_t ownInstanceEnd = 0;
    uint32_t subtreeInstanceBegin = 0;
    uint32_t subtreeInstanceEnd = 0;
};

using AssemblyDouble4x4 = std::array<double, 16>;

AssemblyDouble4x4 makeIdentityAssemblyDouble4x4()
{
    return {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
}

AssemblyDouble4x4 assemblyDouble4x4FromFloat4x4(const float4x4& m)
{
    AssemblyDouble4x4 d{};
    for (size_t i = 0; i < 16; ++i) {
        d[i] = static_cast<double>(m.a[i]);
    }
    return d;
}

AssemblyDouble4x4 assemblyDouble4x4FromFloatArray(const float m[16])
{
    AssemblyDouble4x4 d{};
    for (size_t i = 0; i < 16; ++i) {
        d[i] = static_cast<double>(m[i]);
    }
    return d;
}

float4x4 float4x4FromAssemblyDouble4x4(const AssemblyDouble4x4& d)
{
    float4x4 m;
    for (size_t i = 0; i < 16; ++i) {
        m.a[i] = static_cast<float>(d[i]);
    }
    return m;
}

AssemblyDouble4x4 multiplyAssemblyDouble4x4(const AssemblyDouble4x4& a, const AssemblyDouble4x4& b)
{
    // Column-major layout: element (row, col) = m[col * 4 + row].
    AssemblyDouble4x4 out{};
    for (uint32_t col = 0u; col < 4u; ++col) {
        for (uint32_t row = 0u; row < 4u; ++row) {
            double sum = 0.0;
            for (uint32_t k = 0u; k < 4u; ++k) {
                sum += a[k * 4u + row] * b[col * 4u + k];
            }
            out[col * 4u + row] = sum;
        }
    }
    return out;
}

bool invertAffineDoubleMatrixForAssembly(const AssemblyDouble4x4& m, AssemblyDouble4x4& outInv)
{
    // Column-major layout: col0 = m[0..3], col1 = m[4..7], col2 = m[8..11], col3 = m[12..15].
    const double m00 = m[0], m10 = m[1], m20 = m[2];
    const double m01 = m[4], m11 = m[5], m21 = m[6];
    const double m02 = m[8], m12 = m[9], m22 = m[10];
    const double tx = m[12], ty = m[13], tz = m[14];

    const double c00 = m11 * m22 - m12 * m21;
    const double c01 = -(m10 * m22 - m12 * m20);
    const double c02 = m10 * m21 - m11 * m20;
    const double det = m00 * c00 + m01 * c01 + m02 * c02;
    if (!std::isfinite(det) || std::abs(det) < 1e-12) {
        return false;
    }
    const double invDet = 1.0 / det;
    const double r00 = c00 * invDet;
    const double r01 = (m02 * m21 - m01 * m22) * invDet;
    const double r02 = (m01 * m12 - m02 * m11) * invDet;
    const double r10 = c01 * invDet;
    const double r11 = (m00 * m22 - m02 * m20) * invDet;
    const double r12 = (m02 * m10 - m00 * m12) * invDet;
    const double r20 = c02 * invDet;
    const double r21 = (m01 * m20 - m00 * m21) * invDet;
    const double r22 = (m00 * m11 - m01 * m10) * invDet;

    outInv = makeIdentityAssemblyDouble4x4();
    outInv[0] = r00; outInv[1] = r10; outInv[2] = r20; outInv[3] = 0.0;
    outInv[4] = r01; outInv[5] = r11; outInv[6] = r21; outInv[7] = 0.0;
    outInv[8] = r02; outInv[9] = r12; outInv[10] = r22; outInv[11] = 0.0;
    outInv[12] = -(r00 * tx + r01 * ty + r02 * tz);
    outInv[13] = -(r10 * tx + r11 * ty + r12 * tz);
    outInv[14] = -(r20 * tx + r21 * ty + r22 * tz);
    outInv[15] = 1.0;
    return true;
}

void storeRelativeDoubleMatrixToPartRows(
    const AssemblyDouble4x4& rel,
    MeshletStreamAssemblyPartPlacement& outPart)
{
    outPart.localToAssemblyRow0[0] = static_cast<float>(rel[0]);
    outPart.localToAssemblyRow0[1] = static_cast<float>(rel[4]);
    outPart.localToAssemblyRow0[2] = static_cast<float>(rel[8]);
    outPart.localToAssemblyRow0[3] = static_cast<float>(rel[12]);
    outPart.localToAssemblyRow1[0] = static_cast<float>(rel[1]);
    outPart.localToAssemblyRow1[1] = static_cast<float>(rel[5]);
    outPart.localToAssemblyRow1[2] = static_cast<float>(rel[9]);
    outPart.localToAssemblyRow1[3] = static_cast<float>(rel[13]);
    outPart.localToAssemblyRow2[0] = static_cast<float>(rel[2]);
    outPart.localToAssemblyRow2[1] = static_cast<float>(rel[6]);
    outPart.localToAssemblyRow2[2] = static_cast<float>(rel[10]);
    outPart.localToAssemblyRow2[3] = static_cast<float>(rel[14]);
}

void computeStreamPrimitiveLocalSphere(
    const MeshletStreamPrimitiveInfo& primitive,
    float& outCx, float& outCy, float& outCz, float& outRadius)
{
    if (primitive.bounds.valid == 0u) {
        outCx = outCy = outCz = 0.0f;
        outRadius = 0.0f;
        return;
    }
    outCx = 0.5f * (primitive.bounds.min[0] + primitive.bounds.max[0]);
    outCy = 0.5f * (primitive.bounds.min[1] + primitive.bounds.max[1]);
    outCz = 0.5f * (primitive.bounds.min[2] + primitive.bounds.max[2]);
    const float ex = 0.5f * (primitive.bounds.max[0] - primitive.bounds.min[0]);
    const float ey = 0.5f * (primitive.bounds.max[1] - primitive.bounds.min[1]);
    const float ez = 0.5f * (primitive.bounds.max[2] - primitive.bounds.min[2]);
    outRadius = std::sqrt(ex * ex + ey * ey + ez * ez);
}

void storeColumnMatrixToAssemblyInstance(
    const float4x4& m,
    MeshletStreamAssemblyInstance& outInst)
{
    for (uint32_t row = 0u; row < 4u; ++row) {
        outInst.currWorld0[row] = outInst.prevWorld0[row] = m.a[0u + row];
        outInst.currWorld1[row] = outInst.prevWorld1[row] = m.a[4u + row];
        outInst.currWorld2[row] = outInst.prevWorld2[row] = m.a[8u + row];
        outInst.currWorld3[row] = outInst.prevWorld3[row] = m.a[12u + row];
    }
}

bool validateStreamAssemblies(
    std::span<const MeshletStreamPrimitiveInfo> primitives,
    std::span<const MeshletStreamInstanceInfo> instances,
    std::span<const MeshletStreamAssemblyDescriptor> assemblies,
    std::span<const MeshletStreamAssemblyPartPlacement> parts,
    std::span<const MeshletStreamAssemblyBoneInfluence> boneInfluences,
    std::span<const MeshletStreamAssemblyInstance> assemblyInstances,
    std::string& reason)
{
    for (const MeshletStreamAssemblyDescriptor& desc : assemblies) {
        if (desc.basePrimitiveIndex != kMeshletStreamAssemblyInvalidIndex &&
            desc.basePrimitiveIndex >= primitives.size()) {
            reason = "streamasset assembly basePrimitiveIndex is out of range";
            return false;
        }
        if (desc.partOffset > parts.size() || desc.partCount > parts.size() - desc.partOffset) {
            reason = "streamasset assembly part range exceeds part table";
            return false;
        }
        if (desc.partCount == 0u && desc.basePrimitiveIndex == kMeshletStreamAssemblyInvalidIndex) {
            reason = "streamasset assembly has neither base primitive nor child parts";
            return false;
        }
    }
    for (const MeshletStreamAssemblyPartPlacement& part : parts) {
        if (part.partPrimitiveIndex >= primitives.size()) {
            reason = "streamasset assembly partPrimitiveIndex is out of range";
            return false;
        }
        if (part.boneInfluenceCount >= 2u &&
            (part.boneInfluenceOffset > boneInfluences.size() ||
             part.boneInfluenceCount > boneInfluences.size() - part.boneInfluenceOffset)) {
            reason = "streamasset assembly bone influence range exceeds table";
            return false;
        }
    }
    for (const MeshletStreamAssemblyInstance& inst : assemblyInstances) {
        if (inst.assemblyIndex >= assemblies.size()) {
            reason = "streamasset assembly instance assemblyIndex is out of range";
            return false;
        }
        if (!instances.empty() && inst.templateInstanceIndex >= instances.size()) {
            reason = "streamasset assembly instance templateInstanceIndex is out of range";
            return false;
        }
    }
    return true;
}

bool applyStreamAssemblyCookOptions(
    MeshletStreamBuildState& state,
    std::span<const AssemblyCandidateSubtree> candidates,
    const MeshletStreamAssemblyCookOptions& options,
    std::string& reason,
    std::span<const AssemblyDouble4x4> instanceWorldMatricesDouble = {})
{
    state.assemblies.clear();
    state.assemblyParts.clear();
    state.assemblyBoneInfluences.clear();
    state.assemblyInstances.clear();

    if (!options.assemblies.empty()) {
        state.assemblies = options.assemblies;
        state.assemblyParts = options.parts;
        state.assemblyBoneInfluences = options.boneInfluences;
        state.assemblyInstances = options.instances;
        return validateStreamAssemblies(
            state.primitives,
            state.instances,
            state.assemblies,
            state.assemblyParts,
            state.assemblyBoneInfluences,
            state.assemblyInstances,
            reason);
    }

    if (!options.autoExtract || candidates.empty() || state.instances.empty()) {
        return true;
    }

    const uint32_t minInstances = std::max(options.minAssemblyInstances, 2u);
    const uint32_t minParts = std::max(options.minPartsPerAssembly, 1u);
    const uint32_t maxParts = std::max(options.maxPartsPerAssembly, minParts);

    // Exact integer topology signature (immune to floating-point quantization bin edges).
    struct TopologyPartKey {
        uint32_t primitiveIndex = 0;
        uint32_t materialIndex = 0;
        auto operator<=>(const TopologyPartKey&) const = default;
    };
    struct TopologySignature {
        uint32_t basePrimitiveIndex = kMeshletStreamAssemblyInvalidIndex;
        uint32_t baseMaterialIndex = kMeshletStreamAssemblyInvalidIndex;
        std::vector<TopologyPartKey> partTypes;
        auto operator<=>(const TopologySignature&) const = default;
    };
    struct CandidateOccurrence {
        uint32_t candidateIndex = 0;
        uint32_t basePrimitiveIndex = kMeshletStreamAssemblyInvalidIndex;
        uint32_t baseMaterialIndex = kMeshletStreamAssemblyInvalidIndex;
        std::vector<MeshletStreamAssemblyPartPlacement> placements;
        std::vector<MeshletStreamAssemblyPartPlacement> sortedPlacements;
        float boundsCenterX = 0.0f;
        float boundsCenterY = 0.0f;
        float boundsCenterZ = 0.0f;
        float boundsRadius = 0.0f;
    };

    auto partLess = [](const MeshletStreamAssemblyPartPlacement& a, const MeshletStreamAssemblyPartPlacement& b) {
        if (a.partPrimitiveIndex != b.partPrimitiveIndex) {
            return a.partPrimitiveIndex < b.partPrimitiveIndex;
        }
        if (a.materialOverrideIndex != b.materialOverrideIndex) {
            return a.materialOverrideIndex < b.materialOverrideIndex;
        }
        constexpr float kOrderEps = 5e-3f;
        auto cmpRow = [&](const float ra[4], const float rb[4]) -> int {
            for (int k : {3, 0, 1, 2}) {
                const float diff = ra[k] - rb[k];
                if (std::abs(diff) > kOrderEps) { return diff < 0.0f ? -1 : 1; }
            }
            return 0;
        };
        if (const int c0 = cmpRow(a.localToAssemblyRow0, b.localToAssemblyRow0); c0 != 0) { return c0 < 0; }
        if (const int c1 = cmpRow(a.localToAssemblyRow1, b.localToAssemblyRow1); c1 != 0) { return c1 < 0; }
        if (const int c2 = cmpRow(a.localToAssemblyRow2, b.localToAssemblyRow2); c2 != 0) { return c2 < 0; }
        return false;
    };

    auto partsMatchWithinTolerance = [](
        std::span<const MeshletStreamAssemblyPartPlacement> a,
        std::span<const MeshletStreamAssemblyPartPlacement> b) -> bool {
        if (a.size() != b.size()) { return false; }
        constexpr float kRotScaleTol = 1e-3f;
        constexpr float kTransTol = 2e-3f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].partPrimitiveIndex != b[i].partPrimitiveIndex ||
                a[i].materialOverrideIndex != b[i].materialOverrideIndex) {
                return false;
            }
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (std::abs(a[i].localToAssemblyRow0[k] - b[i].localToAssemblyRow0[k]) > kRotScaleTol ||
                    std::abs(a[i].localToAssemblyRow1[k] - b[i].localToAssemblyRow1[k]) > kRotScaleTol ||
                    std::abs(a[i].localToAssemblyRow2[k] - b[i].localToAssemblyRow2[k]) > kRotScaleTol) {
                    return false;
                }
            }
            if (std::abs(a[i].localToAssemblyRow0[3] - b[i].localToAssemblyRow0[3]) > kTransTol ||
                std::abs(a[i].localToAssemblyRow1[3] - b[i].localToAssemblyRow1[3]) > kTransTol ||
                std::abs(a[i].localToAssemblyRow2[3] - b[i].localToAssemblyRow2[3]) > kTransTol) {
                return false;
            }
        }
        return true;
    };

    std::map<TopologySignature, std::vector<std::vector<CandidateOccurrence>>> groupedByTopology;
    for (uint32_t candIdx = 0u; candIdx < candidates.size(); ++candIdx) {
        const AssemblyCandidateSubtree& cand = candidates[candIdx];
        if (!cand.hasChildren || cand.subtreeInstanceEnd <= cand.subtreeInstanceBegin ||
            cand.subtreeInstanceEnd > state.instances.size()) {
            continue;
        }
        const uint32_t subCount = cand.subtreeInstanceEnd - cand.subtreeInstanceBegin;
        const uint32_t ownCount = cand.ownInstanceEnd > cand.ownInstanceBegin
            ? (cand.ownInstanceEnd - cand.ownInstanceBegin) : 0u;
        const bool hasSingleOwnBase = (ownCount == 1u) &&
            (cand.ownInstanceBegin == cand.subtreeInstanceBegin) &&
            (subCount > 1u);
        const uint32_t partCount = hasSingleOwnBase ? (subCount - 1u) : subCount;
        if (partCount < minParts || partCount > maxParts) {
            continue;
        }
        const AssemblyDouble4x4 rootDouble = cand.hasWorldMatrixDouble
            ? cand.worldMatrixDouble
            : assemblyDouble4x4FromFloat4x4(cand.worldMatrix);
        AssemblyDouble4x4 invRootDouble;
        if (!invertAffineDoubleMatrixForAssembly(rootDouble, invRootDouble)) {
            continue;
        }

        TopologySignature topoKey;
        CandidateOccurrence occ;
        occ.candidateIndex = candIdx;

        uint32_t partBegin = cand.subtreeInstanceBegin;
        Bounds localUnion;
        if (hasSingleOwnBase) {
            const MeshletStreamInstanceInfo& baseInst = state.instances[cand.ownInstanceBegin];
            topoKey.basePrimitiveIndex = baseInst.primitiveIndex;
            topoKey.baseMaterialIndex = baseInst.materialIndex;
            occ.basePrimitiveIndex = baseInst.primitiveIndex;
            occ.baseMaterialIndex = baseInst.materialIndex;
            partBegin = cand.ownInstanceEnd;
            if (baseInst.primitiveIndex < state.primitives.size() &&
                state.primitives[baseInst.primitiveIndex].bounds.valid != 0u) {
                localUnion.include(makeBounds(state.primitives[baseInst.primitiveIndex].bounds));
            }
        }

        topoKey.partTypes.reserve(partCount);
        occ.placements.reserve(partCount);

        for (uint32_t instIdx = partBegin; instIdx < cand.subtreeInstanceEnd; ++instIdx) {
            const MeshletStreamInstanceInfo& childInst = state.instances[instIdx];
            const AssemblyDouble4x4 childWorldDouble =
                instIdx < instanceWorldMatricesDouble.size()
                    ? instanceWorldMatricesDouble[instIdx]
                    : assemblyDouble4x4FromFloatArray(childInst.worldMatrix);
            const AssemblyDouble4x4 relDouble = multiplyAssemblyDouble4x4(invRootDouble, childWorldDouble);

            MeshletStreamAssemblyPartPlacement pl{};
            pl.partPrimitiveIndex = childInst.primitiveIndex;
            pl.materialOverrideIndex = childInst.materialIndex;
            pl.boneInfluenceOffset = 0u;
            pl.boneInfluenceCount = 0u;
            storeRelativeDoubleMatrixToPartRows(relDouble, pl);
            pl.flags = kMeshletStreamAssemblyPartFlagOrthogonalize;
            if (childInst.primitiveIndex < state.primitives.size()) {
                const MeshletStreamPrimitiveInfo& prim = state.primitives[childInst.primitiveIndex];
                computeStreamPrimitiveLocalSphere(
                    prim, pl.boundsCenterX, pl.boundsCenterY, pl.boundsCenterZ, pl.boundsRadius);
                if (prim.bounds.valid != 0u) {
                    const Bounds b = makeBounds(prim.bounds);
                    for (uint32_t corner = 0u; corner < 8u; ++corner) {
                        const float lx = (corner & 1u) ? b.max.x : b.min.x;
                        const float ly = (corner & 2u) ? b.max.y : b.min.y;
                        const float lz = (corner & 4u) ? b.max.z : b.min.z;
                        const float ax = pl.localToAssemblyRow0[0] * lx + pl.localToAssemblyRow0[1] * ly +
                            pl.localToAssemblyRow0[2] * lz + pl.localToAssemblyRow0[3];
                        const float ay = pl.localToAssemblyRow1[0] * lx + pl.localToAssemblyRow1[1] * ly +
                            pl.localToAssemblyRow1[2] * lz + pl.localToAssemblyRow1[3];
                        const float az = pl.localToAssemblyRow2[0] * lx + pl.localToAssemblyRow2[1] * ly +
                            pl.localToAssemblyRow2[2] * lz + pl.localToAssemblyRow2[3];
                        localUnion.include(float3(ax, ay, az));
                    }
                }
            }

            topoKey.partTypes.push_back({childInst.primitiveIndex, childInst.materialIndex});
            occ.placements.push_back(pl);
        }

        std::sort(topoKey.partTypes.begin(), topoKey.partTypes.end());
        occ.sortedPlacements = occ.placements;
        std::stable_sort(occ.sortedPlacements.begin(), occ.sortedPlacements.end(), partLess);

        if (localUnion.valid) {
            const float3 center = 0.5f * (localUnion.min + localUnion.max);
            const float3 ext = 0.5f * (localUnion.max - localUnion.min);
            occ.boundsCenterX = center.x;
            occ.boundsCenterY = center.y;
            occ.boundsCenterZ = center.z;
            occ.boundsRadius = std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
        }

        auto& clusters = groupedByTopology[std::move(topoKey)];
        bool matched = false;
        for (auto& cluster : clusters) {
            const CandidateOccurrence& proto = cluster.front();
            if (partsMatchWithinTolerance(proto.placements, occ.placements) ||
                partsMatchWithinTolerance(proto.sortedPlacements, occ.sortedPlacements)) {
                cluster.push_back(std::move(occ));
                matched = true;
                break;
            }
        }
        if (!matched) {
            clusters.emplace_back();
            clusters.back().push_back(std::move(occ));
        }
    }

    // Rank groups by total saved instance count descending so top-level assemblies claim before nested ones.
    std::vector<const std::vector<CandidateOccurrence>*> ranked;
    for (const auto& [_, clusters] : groupedByTopology) {
        for (const auto& occs : clusters) {
            if (occs.size() >= minInstances) {
                ranked.push_back(&occs);
            }
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [&](const auto* a, const auto* b) {
        const uint64_t scoreA = uint64_t(a->size()) * uint64_t((*a)[0].placements.size() +
            ((*a)[0].basePrimitiveIndex != kMeshletStreamAssemblyInvalidIndex ? 1u : 0u));
        const uint64_t scoreB = uint64_t(b->size()) * uint64_t((*b)[0].placements.size() +
            ((*b)[0].basePrimitiveIndex != kMeshletStreamAssemblyInvalidIndex ? 1u : 0u));
        return scoreA > scoreB;
    });

    std::vector<uint8_t> claimedInstances(state.instances.size(), 0u);
    for (const auto* occs : ranked) {
        std::vector<const CandidateOccurrence*> available;
        available.reserve(occs->size());
        for (const CandidateOccurrence& occ : *occs) {
            const AssemblyCandidateSubtree& cand = candidates[occ.candidateIndex];
            bool overlap = false;
            for (uint32_t i = cand.subtreeInstanceBegin; i < cand.subtreeInstanceEnd; ++i) {
                if (claimedInstances[i] != 0u) { overlap = true; break; }
            }
            if (!overlap) {
                available.push_back(&occ);
            }
        }
        if (available.size() < minInstances) {
            continue;
        }

        const CandidateOccurrence& proto = *available.front();
        const uint32_t assemblyIndex = static_cast<uint32_t>(state.assemblies.size());
        MeshletStreamAssemblyDescriptor desc{};
        desc.basePrimitiveIndex = proto.basePrimitiveIndex;
        desc.baseMaterialIndex = proto.baseMaterialIndex;
        desc.partOffset = static_cast<uint32_t>(state.assemblyParts.size());
        desc.partCount = static_cast<uint32_t>(proto.placements.size());
        desc.boundsCenterX = proto.boundsCenterX;
        desc.boundsCenterY = proto.boundsCenterY;
        desc.boundsCenterZ = proto.boundsCenterZ;
        desc.boundsRadius = proto.boundsRadius;
        desc.coarseSwitchError = std::max(options.defaultCoarseSwitchError, 0.0f);
        if (desc.basePrimitiveIndex != kMeshletStreamAssemblyInvalidIndex) {
            desc.flags = kMeshletStreamAssemblyFlagKeepBaseWhenExpanded;
        }
        state.assemblies.push_back(desc);
        state.assemblyParts.insert(state.assemblyParts.end(), proto.placements.begin(), proto.placements.end());

        for (const CandidateOccurrence* occ : available) {
            const AssemblyCandidateSubtree& cand = candidates[occ->candidateIndex];
            for (uint32_t i = cand.subtreeInstanceBegin; i < cand.subtreeInstanceEnd; ++i) {
                claimedInstances[i] = 1u;
                state.instances[i].visible |= kMeshletStreamInstanceAssemblyOwned;
            }
            MeshletStreamAssemblyInstance asmInst{};
            asmInst.assemblyIndex = assemblyIndex;
            asmInst.templateInstanceIndex = cand.subtreeInstanceBegin;
            asmInst.templateGpuSceneInstanceIndex = cand.subtreeInstanceBegin;
            asmInst.flags = cand.visible ? kMeshletStreamAssemblyInstFlagVisible : 0u;
            storeColumnMatrixToAssemblyInstance(cand.worldMatrix, asmInst);
            state.assemblyInstances.push_back(asmInst);
        }
    }

    return validateStreamAssemblies(
        state.primitives,
        state.instances,
        state.assemblies,
        state.assemblyParts,
        state.assemblyBoneInfluences,
        state.assemblyInstances,
        reason);
}

uint32_t packCookVoxelNormalOct16(float nx, float ny, float nz)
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
    return static_cast<uint32_t>(static_cast<uint16_t>(qx)) |
        (static_cast<uint32_t>(static_cast<uint16_t>(qy)) << 16u);
}

uint16_t floatToCookHalfBits(float value)
{
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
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
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

uint32_t packCookVoxelUVHalf16(float u, float v)
{
    return static_cast<uint32_t>(floatToCookHalfBits(u)) |
        (static_cast<uint32_t>(floatToCookHalfBits(v)) << 16u);
}

uint64_t reverseCookBits64(uint64_t mask)
{
    uint64_t rev = 0ull;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (((mask >> i) & 1ull) != 0ull) {
            rev |= (1ull << (63u - i));
        }
    }
    return rev;
}

int32_t floorDiv4Cook(int32_t v)
{
    return v >= 0 ? (v / 4) : -(((-v) + 3) / 4);
}

MeshletStreamVoxelBrick packCookVoxelBrick(
    uint64_t forwardOccupancyMask,
    int32_t startX, int32_t startY, int32_t startZ,
    uint32_t maxX, uint32_t maxY, uint32_t maxZ,
    uint32_t vertOffset)
{
    const uint64_t rev = reverseCookBits64(forwardOccupancyMask);
    const uint32_t mx = std::clamp(maxX, 1u, 4u) - 1u;
    const uint32_t my = std::clamp(maxY, 1u, 4u) - 1u;
    const uint32_t mz = std::clamp(maxZ, 1u, 4u) - 1u;
    const uint32_t sx = static_cast<uint32_t>(std::clamp(startX, -262144, 262143)) & 0x7ffffu;
    const uint32_t sy = static_cast<uint32_t>(std::clamp(startY, -262144, 262143)) & 0x7ffffu;
    const uint32_t sz = static_cast<uint32_t>(std::clamp(startZ, -262144, 262143)) & 0x7ffffu;

    MeshletStreamVoxelBrick brick{};
    brick.reverseBrickBitsLo = static_cast<uint32_t>(rev & 0xffffffffull);
    brick.reverseBrickBitsHi = static_cast<uint32_t>(rev >> 32u);
    brick.packedBrickMaxStartPos0 =
        mx | (my << 2u) | (mz << 4u) | (sx << 6u) | ((sy & 0x7fu) << 25u);
    brick.packedStartPos1 = ((sy >> 7u) & 0xfffu) | (sz << 12u);
    brick.packedVertOffsetBone = vertOffset & 0xffffu;
    return brick;
}

bool validateStreamVoxels(
    std::span<const MeshletStreamVoxelCluster> clusters,
    std::span<const MeshletStreamVoxelBrick> bricks,
    std::span<const MeshletStreamVoxelAttribute> attributes,
    std::span<const MeshletStreamVoxelInstance> instances,
    std::span<const MeshletStreamAssemblyDescriptor> assemblies,
    std::string& reason,
    std::span<const MeshletStreamAssemblyPartPlacement> assemblyParts = {})
{
    for (const MeshletStreamVoxelCluster& cluster : clusters) {
        if (cluster.brickCount == 0u ||
            cluster.brickOffset > bricks.size() ||
            cluster.brickCount > bricks.size() - cluster.brickOffset ||
            cluster.attrBaseOffset > attributes.size() ||
            !std::isfinite(cluster.voxelSize) || cluster.voxelSize <= 0.0f) {
            reason = "streamasset voxel cluster has invalid brick/attribute range or voxelSize";
            return false;
        }
        if ((cluster.flags & kMeshletStreamVoxelClusterFlagHasUvDensity) != 0u &&
            !std::isfinite(cluster.uvDensityLodConstant)) {
            reason = "streamasset voxel cluster has non-finite uvDensityLodConstant";
            return false;
        }
        const uint64_t availAttrs = static_cast<uint64_t>(attributes.size() - cluster.attrBaseOffset);
        for (uint32_t b = 0u; b < cluster.brickCount; ++b) {
            const MeshletStreamVoxelBrick& brick = bricks[cluster.brickOffset + b];
            const uint64_t revBits = uint64_t(brick.reverseBrickBitsLo) | (uint64_t(brick.reverseBrickBitsHi) << 32u);
            const uint32_t occCount = static_cast<uint32_t>(std::popcount(revBits));
            const uint32_t vertOffset = brick.packedVertOffsetBone & 0xffffu;
            if (static_cast<uint64_t>(vertOffset) + occCount > availAttrs) {
                reason = "streamasset voxel brick attribute range exceeds attribute table";
                return false;
            }
        }
    }
    for (const MeshletStreamVoxelInstance& inst : instances) {
        if (inst.clusterIndex >= clusters.size()) {
            reason = "streamasset voxel instance clusterIndex is out of range";
            return false;
        }
    }
    for (const MeshletStreamAssemblyDescriptor& desc : assemblies) {
        if ((desc.flags & kMeshletStreamAssemblyFlagVoxelCoarseProxy) != 0u) {
            if (desc.voxelClusterIndex >= clusters.size()) {
                reason = "streamasset assembly voxelClusterIndex is out of range";
                return false;
            }
        }
        if ((desc.flags & kMeshletStreamAssemblyFlagVoxelUltraFarProxy) != 0u) {
            if (desc.ultraFarVoxelClusterIndex >= clusters.size()) {
                reason = "streamasset assembly ultraFarVoxelClusterIndex is out of range";
                return false;
            }
        }
    }
    for (const MeshletStreamAssemblyPartPlacement& part : assemblyParts) {
        if ((part.flags & kMeshletStreamAssemblyPartFlagVoxelProxy) != 0u) {
            if (part.voxelClusterIndex >= clusters.size()) {
                reason = "streamasset assembly part voxelClusterIndex is out of range";
                return false;
            }
        }
    }
    return true;
}

struct CookVoxelTriangle {
    float p0[3], p1[3], p2[3];
    float n0[3], n1[3], n2[3];
    float uv0[2], uv1[2], uv2[2];
    uint32_t materialIndex = 0u;
};

bool readPrimitiveTrianglesFromBuiltStream(
    std::ifstream& reader,
    const MeshletStreamBuildState& state,
    uint32_t primitiveIndex,
    std::vector<CookVoxelTriangle>& outTriangles,
    std::string& reason)
{
    outTriangles.clear();
    if (primitiveIndex >= state.primitives.size()) {
        reason = "voxelizer primitive index out of range";
        return false;
    }
    const MeshletStreamPrimitiveInfo& prim = state.primitives[primitiveIndex];
    std::vector<uint8_t> rawPage;
    std::vector<uint8_t> scratch;

    for (uint32_t p = prim.pageOffset; p < prim.pageOffset + prim.pageCount; ++p) {
        const MeshletStreamPageInfo& page = state.pages[p];
        if (page.lodLevel != 0u) { continue; }
        rawPage.resize(static_cast<size_t>(page.payloadSize));
        reader.clear();
        reader.seekg(static_cast<std::streamoff>(page.payloadOffset), std::ios::beg);
        if (!reader.read(reinterpret_cast<char*>(rawPage.data()), static_cast<std::streamsize>(rawPage.size()))) {
            reason = "voxelizer failed to read LOD0 page payload";
            return false;
        }
        std::span<const uint8_t> bytes;
        if (!decodeMeshletStreamPayloadForDevice(page, rawPage, scratch, bytes, reason)) {
            return false;
        }
        MeshletStreamPayloadHeader header{};
        std::memcpy(&header, bytes.data(), sizeof(header));
        const uint32_t posStride = header.positionFormat == static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x3) ? 12u : 16u;
        const bool hasNormal = (header.attributeFlags & kMeshletStreamPayloadAttributeNormal) != 0u;
        const bool hasUv = (header.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) != 0u;

        auto readPos = [&](uint32_t v, float (&dst)[3]) {
            std::memcpy(dst, bytes.data() + header.positionOffsetBytes + static_cast<size_t>(v) * posStride, 12u);
        };
        auto readNormal = [&](uint32_t v, float (&dst)[3]) {
            if (hasNormal) {
                std::memcpy(dst, bytes.data() + header.normalOffsetBytes + static_cast<size_t>(v) * 16u, 12u);
            } else {
                dst[0] = 0.0f; dst[1] = 1.0f; dst[2] = 0.0f;
            }
        };
        auto readUv = [&](uint32_t v, float (&dst)[2]) {
            if (hasUv) {
                std::memcpy(dst, bytes.data() + header.texcoord0OffsetBytes + static_cast<size_t>(v) * 8u, 8u);
            } else {
                dst[0] = 0.5f; dst[1] = 0.5f;
            }
        };

        for (uint32_t c = 0u; c < header.clusterCount; ++c) {
            MeshletStreamPayloadCluster cluster{};
            std::memcpy(&cluster, bytes.data() + header.clusterOffsetBytes + static_cast<size_t>(c) * sizeof(cluster), sizeof(cluster));
            const uint8_t* indices = bytes.data() + header.triangleOffsetBytes + cluster.triangleOffset;
            for (uint32_t t = 0u; t < cluster.triangleCount; ++t) {
                const uint32_t i0 = cluster.vertexOffset + indices[t * 3u + 0u];
                const uint32_t i1 = cluster.vertexOffset + indices[t * 3u + 1u];
                const uint32_t i2 = cluster.vertexOffset + indices[t * 3u + 2u];
                if (i0 >= header.vertexCount || i1 >= header.vertexCount || i2 >= header.vertexCount) { continue; }
                CookVoxelTriangle tri{};
                readPos(i0, tri.p0); readPos(i1, tri.p1); readPos(i2, tri.p2);
                readNormal(i0, tri.n0); readNormal(i1, tri.n1); readNormal(i2, tri.n2);
                readUv(i0, tri.uv0); readUv(i1, tri.uv1); readUv(i2, tri.uv2);
                tri.materialIndex = prim.materialIndex;
                outTriangles.push_back(tri);
            }
        }
    }
    return true;
}

struct CookVoxelTextureImage {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<uint8_t> rgba0;
    uint32_t mipWidth = 0u;
    uint32_t mipHeight = 0u;
    std::vector<float> mipLinearRgba;
};

struct CookVoxelMaterialInfo {
    bool doubleSided = false;
    bool alphaMasked = false;
    float alphaCutoff = 0.5f;
    bool wrapRepeatU = true;
    bool wrapRepeatV = true;
    bool identityUvTransform = true;
    std::array<float, 6> uvTransform{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    int32_t imageIndex = -1;
};

const std::array<float, 256>& cookVoxelSrgbToLinearTable()
{
    static const std::array<float, 256> kTable = [] {
        std::array<float, 256> table{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            const float s = static_cast<float>(i) / 255.0f;
            table[i] = (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
        }
        return table;
    }();
    return kTable;
}

void buildCookVoxelTextureMip(CookVoxelTextureImage& image)
{
    image.mipWidth = 0u;
    image.mipHeight = 0u;
    image.mipLinearRgba.clear();
    if (image.width == 0u || image.height == 0u ||
        image.rgba0.size() < static_cast<size_t>(image.width) * image.height * 4u) {
        return;
    }

    const auto& srgbLut = cookVoxelSrgbToLinearTable();
    uint32_t curW = image.width;
    uint32_t curH = image.height;
    std::vector<float> cur(static_cast<size_t>(curW) * curH * 4u);
    for (size_t p = 0u, count = static_cast<size_t>(curW) * curH; p < count; ++p) {
        cur[p * 4u + 0u] = srgbLut[image.rgba0[p * 4u + 0u]];
        cur[p * 4u + 1u] = srgbLut[image.rgba0[p * 4u + 1u]];
        cur[p * 4u + 2u] = srgbLut[image.rgba0[p * 4u + 2u]];
        cur[p * 4u + 3u] = static_cast<float>(image.rgba0[p * 4u + 3u]) * (1.0f / 255.0f);
    }

    // Downsample up to 3 levels (~mip 3) in linear space so MASK candidate scoring can prefer
    // interior leaf texels that stay opaque and unpolluted by transparent background at mid/far mips.
    for (uint32_t level = 0u; level < 3u; ++level) {
        if (curW <= 8u || curH <= 8u) { break; }
        const uint32_t nextW = std::max(curW / 2u, 1u);
        const uint32_t nextH = std::max(curH / 2u, 1u);
        std::vector<float> next(static_cast<size_t>(nextW) * nextH * 4u);
        for (uint32_t y = 0u; y < nextH; ++y) {
            const uint32_t sy0 = std::min(y * 2u, curH - 1u);
            const uint32_t sy1 = std::min(sy0 + 1u, curH - 1u);
            for (uint32_t x = 0u; x < nextW; ++x) {
                const uint32_t sx0 = std::min(x * 2u, curW - 1u);
                const uint32_t sx1 = std::min(sx0 + 1u, curW - 1u);
                const size_t i00 = (static_cast<size_t>(sy0) * curW + sx0) * 4u;
                const size_t i10 = (static_cast<size_t>(sy0) * curW + sx1) * 4u;
                const size_t i01 = (static_cast<size_t>(sy1) * curW + sx0) * 4u;
                const size_t i11 = (static_cast<size_t>(sy1) * curW + sx1) * 4u;
                const size_t dst = (static_cast<size_t>(y) * nextW + x) * 4u;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    next[dst + c] = 0.25f * (cur[i00 + c] + cur[i10 + c] + cur[i01 + c] + cur[i11 + c]);
                }
            }
        }
        cur = std::move(next);
        curW = nextW;
        curH = nextH;
    }

    image.mipWidth = curW;
    image.mipHeight = curH;
    image.mipLinearRgba = std::move(cur);
}

struct CookVoxelMaterialContext {
    std::vector<CookVoxelMaterialInfo> materials;
    std::vector<CookVoxelTextureImage> images;

    const CookVoxelMaterialInfo* materialFor(uint32_t materialIndex) const
    {
        return materialIndex < materials.size() ? &materials[materialIndex] : nullptr;
    }

    const CookVoxelTextureImage* imageFor(const CookVoxelMaterialInfo* mat) const
    {
        if (mat == nullptr || mat->imageIndex < 0 ||
            static_cast<size_t>(mat->imageIndex) >= images.size()) {
            return nullptr;
        }
        const CookVoxelTextureImage& img = images[static_cast<size_t>(mat->imageIndex)];
        return (img.width > 0u && img.height > 0u && !img.rgba0.empty()) ? &img : nullptr;
    }

    static float sampleAlphaFast(
        const CookVoxelMaterialInfo& mat,
        const CookVoxelTextureImage& img,
        float u,
        float v)
    {
        const auto& xf = mat.uvTransform;
        float tu = xf[0] * u + xf[1] * v + xf[2];
        float tv = xf[3] * u + xf[4] * v + xf[5];
        if (!std::isfinite(tu)) { tu = 0.5f; }
        if (!std::isfinite(tv)) { tv = 0.5f; }
        tu = mat.wrapRepeatU ? (tu - std::floor(tu)) : std::clamp(tu, 0.0f, 1.0f);
        tv = mat.wrapRepeatV ? (tv - std::floor(tv)) : std::clamp(tv, 0.0f, 1.0f);

        const uint32_t x0 = std::min(static_cast<uint32_t>(tu * static_cast<float>(img.width)), img.width - 1u);
        const uint32_t y0 = std::min(static_cast<uint32_t>(tv * static_cast<float>(img.height)), img.height - 1u);
        const size_t idx0 = (static_cast<size_t>(y0) * img.width + x0) * 4u;
        return static_cast<float>(img.rgba0[idx0 + 3u]) * (1.0f / 255.0f);
    }

    static void sampleTexture(
        const CookVoxelMaterialInfo& mat,
        const CookVoxelTextureImage& img,
        float u,
        float v,
        float& outR0,
        float& outG0,
        float& outB0,
        float& outA0,
        float& outRMip,
        float& outGMip,
        float& outBMip,
        float& outAMip)
    {
        const auto& xf = mat.uvTransform;
        float tu = xf[0] * u + xf[1] * v + xf[2];
        float tv = xf[3] * u + xf[4] * v + xf[5];
        if (!std::isfinite(tu)) { tu = 0.5f; }
        if (!std::isfinite(tv)) { tv = 0.5f; }
        tu = mat.wrapRepeatU ? (tu - std::floor(tu)) : std::clamp(tu, 0.0f, 1.0f);
        tv = mat.wrapRepeatV ? (tv - std::floor(tv)) : std::clamp(tv, 0.0f, 1.0f);

        const uint32_t x0 = std::min(static_cast<uint32_t>(tu * static_cast<float>(img.width)), img.width - 1u);
        const uint32_t y0 = std::min(static_cast<uint32_t>(tv * static_cast<float>(img.height)), img.height - 1u);
        const size_t idx0 = (static_cast<size_t>(y0) * img.width + x0) * 4u;
        const auto& srgbLut = cookVoxelSrgbToLinearTable();
        outR0 = srgbLut[img.rgba0[idx0 + 0u]];
        outG0 = srgbLut[img.rgba0[idx0 + 1u]];
        outB0 = srgbLut[img.rgba0[idx0 + 2u]];
        outA0 = static_cast<float>(img.rgba0[idx0 + 3u]) * (1.0f / 255.0f);

        if (img.mipWidth > 0u && img.mipHeight > 0u && !img.mipLinearRgba.empty()) {
            const uint32_t xm = std::min(static_cast<uint32_t>(tu * static_cast<float>(img.mipWidth)), img.mipWidth - 1u);
            const uint32_t ym = std::min(static_cast<uint32_t>(tv * static_cast<float>(img.mipHeight)), img.mipHeight - 1u);
            const size_t idxM = (static_cast<size_t>(ym) * img.mipWidth + xm) * 4u;
            outRMip = img.mipLinearRgba[idxM + 0u];
            outGMip = img.mipLinearRgba[idxM + 1u];
            outBMip = img.mipLinearRgba[idxM + 2u];
            outAMip = img.mipLinearRgba[idxM + 3u];
        } else {
            outRMip = outR0;
            outGMip = outG0;
            outBMip = outB0;
            outAMip = outA0;
        }
    }
};

// UE6 SGGX.h (Heitz et al. 2015) microflake covariance NDF for coverage-conserving thinning.
struct CookSGGX {
    float xx = 0.0f, yy = 0.0f, zz = 0.0f;
    float xy = 0.0f, xz = 0.0f, yz = 0.0f;

    void addNormal(float nx, float ny, float nz)
    {
        xx += nx * nx;
        yy += ny * ny;
        zz += nz * nz;
        xy += nx * ny;
        xz += nx * nz;
        yz += ny * nz;
    }

    void scale(float s)
    {
        xx *= s; yy *= s; zz *= s;
        xy *= s; xz *= s; yz *= s;
    }

    void blendIn(const CookSGGX& src, float srcScale, float dstScale)
    {
        xx = src.xx * srcScale + xx * dstScale;
        yy = src.yy * srcScale + yy * dstScale;
        zz = src.zz * srcScale + zz * dstScale;
        xy = src.xy * srcScale + xy * dstScale;
        xz = src.xz * srcScale + xz * dstScale;
        yz = src.yz * srcScale + yz * dstScale;
    }

    float projectedArea(float dx, float dy, float dz) const
    {
        const float x = dx * xx + dy * xy + dz * xz;
        const float y = dx * xy + dy * yy + dz * yz;
        const float z = dx * xz + dy * yz + dz * zz;
        const float wSw = dx * x + dy * y + dz * z;
        return std::sqrt(std::max(0.0f, wSw));
    }
};

constexpr uint32_t kCookVoxelNumRays = 64u;
constexpr uint32_t kCookVoxelRayVariations = 64u;
constexpr uint32_t kCookVoxelDirBins = 7u;

struct CookUnitVoxelRay {
    float ox, oy, oz;
    float dx, dy, dz;
    float invDx, invDy, invDz;
    float tMax;
    uint8_t dirBin;
};

float cookRadicalInverse(uint32_t index, uint32_t base)
{
    float invBase = 1.0f / static_cast<float>(base);
    float invBi = invBase;
    float result = 0.0f;
    while (index > 0u) {
        const uint32_t digit = index % base;
        result += static_cast<float>(digit) * invBi;
        index /= base;
        invBi *= invBase;
    }
    return result;
}

uint32_t cookVoxelHash3(int32_t x, int32_t y, int32_t z)
{
    uint32_t h = static_cast<uint32_t>(x) * 73856093u ^
                 static_cast<uint32_t>(y) * 19349663u ^
                 static_cast<uint32_t>(z) * 83492791u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

uint64_t packCookVoxelGridKey(int32_t gx, int32_t gy, int32_t gz)
{
    // Bias by 2^20 so signed grid coordinates in [-1M, +1M) pack losslessly into 63 bits.
    constexpr int64_t kBias = 1ll << 20;
    const uint64_t ux = static_cast<uint64_t>(static_cast<int64_t>(gx) + kBias) & 0x1fffffull;
    const uint64_t uy = static_cast<uint64_t>(static_cast<int64_t>(gy) + kBias) & 0x1fffffull;
    const uint64_t uz = static_cast<uint64_t>(static_cast<int64_t>(gz) + kBias) & 0x1fffffull;
    return ux | (uy << 21u) | (uz << 42u);
}

// Precomputed 64-variation x 64-ray table in unit-voxel coordinates [0, 1]^3
// (UE6 Cluster.cpp::GenerateRay uniform-line-through-cube sampler + 7 orientation-agnostic direction bins).
const std::array<std::array<CookUnitVoxelRay, kCookVoxelNumRays>, kCookVoxelRayVariations>& cookUnitVoxelRayTable()
{
    static const auto kTable = [] {
        constexpr float kTwoPi = 6.28318530717958647692f;
        constexpr float kHalfSqrt3 = 0.86602540378443864676f;
        constexpr float kInvSqrt3 = 0.57735026918962576451f;
        constexpr float kDirAxes[kCookVoxelDirBins][3] = {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
            { kInvSqrt3,  kInvSqrt3, kInvSqrt3},
            {-kInvSqrt3,  kInvSqrt3, kInvSqrt3},
            { kInvSqrt3, -kInvSqrt3, kInvSqrt3},
            {-kInvSqrt3, -kInvSqrt3, kInvSqrt3},
        };

        std::array<std::array<CookUnitVoxelRay, kCookVoxelNumRays>, kCookVoxelRayVariations> table{};
        for (uint32_t var = 0u; var < kCookVoxelRayVariations; ++var) {
            const float shift0 = cookRadicalInverse(var + 1u, 11u);
            const float shift1 = cookRadicalInverse(var + 1u, 13u);
            const float shift2 = cookRadicalInverse(var + 1u, 17u);
            const float shift3 = cookRadicalInverse(var + 1u, 19u);
            uint32_t sampleIdx = 1u;
            for (uint32_t r = 0u; r < kCookVoxelNumRays; ++r) {
                CookUnitVoxelRay ray{};
                for (;;) {
                    const uint32_t s = sampleIdx++;
                    float u0 = cookRadicalInverse(s, 2u) + shift0; u0 -= std::floor(u0);
                    float u1 = cookRadicalInverse(s, 3u) + shift1; u1 -= std::floor(u1);
                    float u2 = cookRadicalInverse(s, 5u) + shift2; u2 -= std::floor(u2);
                    float u3 = cookRadicalInverse(s, 7u) + shift3; u3 -= std::floor(u3);

                    const float dz = 1.0f - 2.0f * u0;
                    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - dz * dz));
                    const float phi = kTwoPi * u1;
                    const float dx = sinTheta * std::cos(phi);
                    const float dy = sinTheta * std::sin(phi);

                    // Duff et al. 2017 branchless orthonormal basis.
                    const float sign = dz >= 0.0f ? 1.0f : -1.0f;
                    const float a = -1.0f / (sign + dz);
                    const float b = dx * dy * a;
                    const float tx0 = 1.0f + sign * a * dx * dx, tx1 = sign * b, tx2 = -sign * dx;
                    const float ty0 = b, ty1 = sign + a * dy * dy, ty2 = -dy;

                    const float diskR = std::sqrt(u2) * kHalfSqrt3;
                    const float diskPhi = kTwoPi * u3;
                    const float diskX = diskR * std::cos(diskPhi);
                    const float diskY = diskR * std::sin(diskPhi);
                    const float ox0 = tx0 * diskX + ty0 * diskY;
                    const float oy0 = tx1 * diskX + ty1 * diskY;
                    const float oz0 = tx2 * diskX + ty2 * diskY;

                    auto safeInv = [](float d) -> float {
                        return std::abs(d) > 1e-7f ? (1.0f / d) : (d >= 0.0f ? 1e7f : -1e7f);
                    };
                    const float invX = safeInv(dx);
                    const float invY = safeInv(dy);
                    const float invZ = safeInv(dz);
                    const float cx = -ox0 * invX, cy = -oy0 * invY, cz = -oz0 * invZ;
                    const float ex = std::abs(invX) * 0.5f;
                    const float ey = std::abs(invY) * 0.5f;
                    const float ez = std::abs(invZ) * 0.5f;
                    const float t0 = std::max({cx - ex, cy - ey, cz - ez});
                    const float t1 = std::min({cx + ex, cy + ey, cz + ez});
                    if (t0 < t1 - 1e-5f) {
                        ray.ox = 0.5f + ox0 + dx * t0;
                        ray.oy = 0.5f + oy0 + dy * t0;
                        ray.oz = 0.5f + oz0 + dz * t0;
                        ray.dx = dx;
                        ray.dy = dy;
                        ray.dz = dz;
                        ray.invDx = invX;
                        ray.invDy = invY;
                        ray.invDz = invZ;
                        ray.tMax = t1 - t0;
                        uint8_t bestBin = 0u;
                        float bestAbsDot = -1.0f;
                        for (uint8_t bIdx = 0u; bIdx < kCookVoxelDirBins; ++bIdx) {
                            const float ad = std::abs(
                                dx * kDirAxes[bIdx][0] + dy * kDirAxes[bIdx][1] + dz * kDirAxes[bIdx][2]);
                            if (ad > bestAbsDot) {
                                bestAbsDot = ad;
                                bestBin = bIdx;
                            }
                        }
                        ray.dirBin = bestBin;
                        break;
                    }
                }
                table[var][r] = ray;
            }
        }
        return table;
    }();
    return kTable;
}

// Exact Akenine-Moller 13-axis SAT triangle vs unit voxel box [gx, gx+1]^3 overlap test.
bool cookTriOverlapsUnitBox(
    const float v0[3],
    const float v1[3],
    const float v2[3],
    int32_t gx,
    int32_t gy,
    int32_t gz)
{
    constexpr float kH = 0.50005f;
    const float cx = static_cast<float>(gx) + 0.5f;
    const float cy = static_cast<float>(gy) + 0.5f;
    const float cz = static_cast<float>(gz) + 0.5f;

    const float a0 = v0[0] - cx, a1 = v0[1] - cy, a2 = v0[2] - cz;
    const float b0 = v1[0] - cx, b1 = v1[1] - cy, b2 = v1[2] - cz;
    const float c0 = v2[0] - cx, c1 = v2[1] - cy, c2 = v2[2] - cz;

    // 3 box face axes
    if (std::min({a0, b0, c0}) > kH || std::max({a0, b0, c0}) < -kH) { return false; }
    if (std::min({a1, b1, c1}) > kH || std::max({a1, b1, c1}) < -kH) { return false; }
    if (std::min({a2, b2, c2}) > kH || std::max({a2, b2, c2}) < -kH) { return false; }

    const float e0x = b0 - a0, e0y = b1 - a1, e0z = b2 - a2;
    const float e1x = c0 - b0, e1y = c1 - b1, e1z = c2 - b2;
    const float e2x = a0 - c0, e2y = a1 - c1, e2z = a2 - c2;

    // 1 triangle normal axis
    const float nx = e0y * (c2 - a2) - e0z * (c1 - a1);
    const float ny = e0z * (c0 - a0) - e0x * (c2 - a2);
    const float nz = e0x * (c1 - a1) - e0y * (c0 - a0);
    const float planeD = nx * a0 + ny * a1 + nz * a2;
    const float planeR = kH * (std::abs(nx) + std::abs(ny) + std::abs(nz));
    if (std::abs(planeD) > planeR) { return false; }

    // 9 edge x box-axis cross products
    auto axisTest = [&](float ex, float ey, float ez) -> bool {
        // X x edge = (0, -ez, ey)
        {
            const float p0 = -ez * a1 + ey * a2;
            const float p1 = -ez * b1 + ey * b2;
            const float p2 = -ez * c1 + ey * c2;
            const float rad = kH * (std::abs(ez) + std::abs(ey));
            if (std::min({p0, p1, p2}) > rad || std::max({p0, p1, p2}) < -rad) { return false; }
        }
        // Y x edge = (ez, 0, -ex)
        {
            const float p0 = ez * a0 - ex * a2;
            const float p1 = ez * b0 - ex * b2;
            const float p2 = ez * c0 - ex * c2;
            const float rad = kH * (std::abs(ez) + std::abs(ex));
            if (std::min({p0, p1, p2}) > rad || std::max({p0, p1, p2}) < -rad) { return false; }
        }
        // Z x edge = (-ey, ex, 0)
        {
            const float p0 = -ey * a0 + ex * a1;
            const float p1 = -ey * b0 + ex * b1;
            const float p2 = -ey * c0 + ex * c1;
            const float rad = kH * (std::abs(ey) + std::abs(ex));
            if (std::min({p0, p1, p2}) > rad || std::max({p0, p1, p2}) < -rad) { return false; }
        }
        return true;
    };
    return axisTest(e0x, e0y, e0z) && axisTest(e1x, e1y, e1z) && axisTest(e2x, e2y, e2z);
}

struct CookRayTri {
    float v0[3];
    float e1[3];
    float e2[3];
    float minB[3];
    float maxB[3];
    uint32_t triIndex;
};

struct CookCellBvhNode {
    float minX, minY, minZ;
    uint32_t firstOrLeft;
    float maxX, maxY, maxZ;
    uint32_t count; // > 0 => leaf count, 0 => internal (children: firstOrLeft, firstOrLeft + 1)
};

void buildCookCellBvh(
    std::span<const CookRayTri> rayTris,
    std::vector<uint32_t>& cellTris,
    std::vector<CookCellBvhNode>& outNodes)
{
    outNodes.clear();
    if (cellTris.empty()) { return; }
    outNodes.reserve(cellTris.size() * 2u);

    auto makeBounds = [&](uint32_t begin, uint32_t end, CookCellBvhNode& node,
                          float (&cMin)[3], float (&cMax)[3]) {
        node.minX = node.minY = node.minZ = std::numeric_limits<float>::max();
        node.maxX = node.maxY = node.maxZ = std::numeric_limits<float>::lowest();
        cMin[0] = cMin[1] = cMin[2] = std::numeric_limits<float>::max();
        cMax[0] = cMax[1] = cMax[2] = std::numeric_limits<float>::lowest();
        for (uint32_t i = begin; i < end; ++i) {
            const CookRayTri& t = rayTris[cellTris[i]];
            node.minX = std::min(node.minX, t.minB[0]);
            node.minY = std::min(node.minY, t.minB[1]);
            node.minZ = std::min(node.minZ, t.minB[2]);
            node.maxX = std::max(node.maxX, t.maxB[0]);
            node.maxY = std::max(node.maxY, t.maxB[1]);
            node.maxZ = std::max(node.maxZ, t.maxB[2]);
            for (int a = 0; a < 3; ++a) {
                const float c = 0.5f * (t.minB[a] + t.maxB[a]);
                cMin[a] = std::min(cMin[a], c);
                cMax[a] = std::max(cMax[a], c);
            }
        }
    };

    struct BuildTask {
        uint32_t nodeIdx;
        uint32_t begin;
        uint32_t end;
    };
    outNodes.push_back({});
    std::array<BuildTask, 64> stack{};
    uint32_t sp = 0u;
    stack[sp++] = {0u, 0u, static_cast<uint32_t>(cellTris.size())};

    while (sp > 0u) {
        const BuildTask task = stack[--sp];
        float cMin[3], cMax[3];
        CookCellBvhNode node{};
        makeBounds(task.begin, task.end, node, cMin, cMax);
        const uint32_t count = task.end - task.begin;
        if (count <= 4u || sp + 2u >= stack.size()) {
            node.firstOrLeft = task.begin;
            node.count = count;
            outNodes[task.nodeIdx] = node;
            continue;
        }
        int axis = 0;
        float span = cMax[0] - cMin[0];
        if (cMax[1] - cMin[1] > span) { span = cMax[1] - cMin[1]; axis = 1; }
        if (cMax[2] - cMin[2] > span) { span = cMax[2] - cMin[2]; axis = 2; }
        if (span <= 1e-6f) {
            node.firstOrLeft = task.begin;
            node.count = count;
            outNodes[task.nodeIdx] = node;
            continue;
        }
        const uint32_t mid = task.begin + count / 2u;
        std::nth_element(
            cellTris.begin() + task.begin,
            cellTris.begin() + mid,
            cellTris.begin() + task.end,
            [&](uint32_t lhs, uint32_t rhs) {
                return (rayTris[lhs].minB[axis] + rayTris[lhs].maxB[axis]) <
                       (rayTris[rhs].minB[axis] + rayTris[rhs].maxB[axis]);
            });
        const uint32_t leftIdx = static_cast<uint32_t>(outNodes.size());
        outNodes.push_back({});
        outNodes.push_back({});
        node.firstOrLeft = leftIdx;
        node.count = 0u;
        outNodes[task.nodeIdx] = node;
        stack[sp++] = {leftIdx + 1u, mid, task.end};
        stack[sp++] = {leftIdx, task.begin, mid};
    }
}

bool voxelizeTrianglesTo4x4x4Bricks(
    std::span<const CookVoxelTriangle> triangles,
    uint32_t targetResolution,
    uint32_t defaultMaterialIndex,
    std::vector<MeshletStreamVoxelBrick>& ioBricks,
    std::vector<MeshletStreamVoxelAttribute>& ioAttributes,
    MeshletStreamVoxelCluster& outCluster,
    const CookVoxelMaterialContext* materialContext = nullptr)
{
    if (triangles.empty()) { return false; }

    float minP[3]{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float maxP[3]{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
    float foliageMinP[3]{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float foliageMaxP[3]{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
    bool hasDoubleSidedBounds = false;
    double sumLogUvDensity = 0.0;
    double sumUvDensityWeight = 0.0;
    for (const CookVoxelTriangle& tri : triangles) {
        const CookVoxelMaterialInfo* triMatInfo =
            materialContext != nullptr ? materialContext->materialFor(tri.materialIndex) : nullptr;
        const bool triDoubleSided = (triMatInfo != nullptr && triMatInfo->doubleSided);
        for (const float* pt : {tri.p0, tri.p1, tri.p2}) {
            for (int a = 0; a < 3; ++a) {
                minP[a] = std::min(minP[a], pt[a]);
                maxP[a] = std::max(maxP[a], pt[a]);
                if (triDoubleSided) {
                    foliageMinP[a] = std::min(foliageMinP[a], pt[a]);
                    foliageMaxP[a] = std::max(foliageMaxP[a], pt[a]);
                }
            }
        }
        if (triDoubleSided) { hasDoubleSidedBounds = true; }
        const float e0x = tri.p1[0] - tri.p0[0], e0y = tri.p1[1] - tri.p0[1], e0z = tri.p1[2] - tri.p0[2];
        const float e1x = tri.p2[0] - tri.p0[0], e1y = tri.p2[1] - tri.p0[1], e1z = tri.p2[2] - tri.p0[2];
        const float cx = e0y * e1z - e0z * e1y;
        const float cy = e0z * e1x - e0x * e1z;
        const float cz = e0x * e1y - e0y * e1x;
        const float localArea2x = std::sqrt(cx * cx + cy * cy + cz * cz);
        const float duX = tri.uv1[0] - tri.uv0[0], duY = tri.uv1[1] - tri.uv0[1];
        const float dvX = tri.uv2[0] - tri.uv0[0], dvY = tri.uv2[1] - tri.uv0[1];
        const float uvArea2x = std::abs(duX * dvY - duY * dvX);
        if (uvArea2x > 1e-7f && localArea2x > 1e-10f) {
            const float triLodConst = std::clamp(0.5f * std::log2(uvArea2x / localArea2x), -8.0f, 8.0f);
            const double w = 0.5 * static_cast<double>(localArea2x);
            sumLogUvDensity += static_cast<double>(triLodConst) * w;
            sumUvDensityWeight += w;
        }
    }
    const float extentX = std::max(maxP[0] - minP[0], 0.0f);
    const float extentY = std::max(maxP[1] - minP[1], 0.0f);
    const float extentZ = std::max(maxP[2] - minP[2], 0.0f);
    const float maxExtent = std::max({extentX, extentY, extentZ, 1e-4f});
    // Compute crown normal reference center exclusively from double-sided foliage bounds
    // so whole-tree (Tier-3) trunk bases do not skew canopy normals upward relative to Tier-2 parts.
    const float* crownMin = hasDoubleSidedBounds ? foliageMinP : minP;
    const float* crownMax = hasDoubleSidedBounds ? foliageMaxP : maxP;
    const float crownExtentX = std::max(crownMax[0] - crownMin[0], 0.0f);
    const float crownExtentY = std::max(crownMax[1] - crownMin[1], 0.0f);
    const float crownExtentZ = std::max(crownMax[2] - crownMin[2], 0.0f);
    const float crownMaxExtent = std::max({crownExtentX, crownExtentY, crownExtentZ, 1e-4f});
    const float crownCenterX = 0.5f * (crownMin[0] + crownMax[0]);
    const float crownCenterY = crownMin[1] + 0.50f * crownExtentY;
    const float crownCenterZ = 0.5f * (crownMin[2] + crownMax[2]);
    const float crownUpBiasY = std::max(0.12f * crownExtentY, 0.08f * crownMaxExtent);
    uint32_t res = std::clamp(targetResolution, 8u, 160u);

    constexpr uint32_t kMaxMaterials = 4u;
    constexpr uint32_t kMaxUVCandidates = 8u;
    struct CookVoxelUVCandidate {
        float u = 0.5f;
        float v = 0.5f;
        float r0 = 0.0f;
        float g0 = 0.0f;
        float b0 = 0.0f;
        float rMip = 0.0f;
        float gMip = 0.0f;
        float bMip = 0.0f;
        float aMip = 1.0f;
    };
    struct CookVoxelMaterialBucket {
        uint32_t matId = kMeshletStreamVoxelInvalidIndex;
        float weight = 0.0f;
        float bestSampleW = -1.0f;
        float bestU = 0.5f;
        float bestV = 0.5f;
        float colorSumR = 0.0f;
        float colorSumG = 0.0f;
        float colorSumB = 0.0f;
        float colorWeight = 0.0f;
        uint32_t sampleCount = 0u;
        uint32_t candCount = 0u;
        CookVoxelUVCandidate cands[kMaxUVCandidates]{};
    };
    struct VoxelAccum {
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        float weight = 0.0f;
        // Per-material accumulated area weighting (up to 4 distinct materials per voxel cell)
        // prevents one large twig/bark triangle from overriding dozens of smaller foliage leaf triangles.
        uint32_t matCount = 0u;
        CookVoxelMaterialBucket buckets[kMaxMaterials]{};

        void addMaterialSample(
            uint32_t matId,
            float sampleW,
            float u,
            float v,
            bool hasColor,
            float r0,
            float g0,
            float b0,
            float rMip,
            float gMip,
            float bMip,
            float aMip)
        {
            uint32_t slot = matCount;
            for (uint32_t i = 0u; i < matCount; ++i) {
                if (buckets[i].matId == matId) { slot = i; break; }
            }
            if (slot == matCount) {
                if (matCount < kMaxMaterials) {
                    buckets[matCount] = {};
                    buckets[matCount].matId = matId;
                    ++matCount;
                } else {
                    // Replace weakest bucket only if incoming sample exceeds it.
                    uint32_t minSlot = 0u;
                    for (uint32_t i = 1u; i < kMaxMaterials; ++i) {
                        if (buckets[i].weight < buckets[minSlot].weight) { minSlot = i; }
                    }
                    if (sampleW <= buckets[minSlot].weight) { return; }
                    slot = minSlot;
                    buckets[slot] = {};
                    buckets[slot].matId = matId;
                }
            }
            CookVoxelMaterialBucket& bucket = buckets[slot];
            bucket.weight += sampleW;
            if (sampleW >= bucket.bestSampleW) {
                bucket.bestSampleW = sampleW;
                bucket.bestU = u;
                bucket.bestV = v;
            }
            if (hasColor) {
                bucket.colorSumR += r0 * sampleW;
                bucket.colorSumG += g0 * sampleW;
                bucket.colorSumB += b0 * sampleW;
                bucket.colorWeight += sampleW;
                const CookVoxelUVCandidate cand{u, v, r0, g0, b0, rMip, gMip, bMip, aMip};
                const uint32_t idx = bucket.sampleCount++;
                if (bucket.candCount < kMaxUVCandidates) {
                    bucket.cands[bucket.candCount++] = cand;
                } else {
                    // Deterministic Knuth-hash reservoir sampling keeps an unbiased set of real
                    // triangle UVs without ever averaging UVs across disjoint atlas islands.
                    uint32_t h = (idx * 2654435761u) ^ (matId * 2246822519u);
                    h ^= (h >> 13u);
                    h *= 1274126177u;
                    h ^= (h >> 16u);
                    const uint32_t rSlot = h % (idx + 1u);
                    if (rSlot < kMaxUVCandidates) {
                        bucket.cands[rSlot] = cand;
                    }
                }
            }
        }
    };

    struct CandidateCell {
        int32_t gx = 0;
        int32_t gy = 0;
        int32_t gz = 0;
        uint64_t key = 0ull;
    };
    struct CellRecord {
        int32_t gx = 0;
        int32_t gy = 0;
        int32_t gz = 0;
        uint64_t key = 0ull;
        VoxelAccum acc{};
        CookSGGX ndf{};
        uint32_t winSlot = kMaxMaterials;
        uint32_t winMat = kMeshletStreamVoxelInvalidIndex;
        const CookVoxelMaterialInfo* winMatInfo = nullptr;
        bool winDoubleSided = false;
        bool winAlphaMasked = false;
        bool alive = false;
        float coverage = 1.0f;
    };

    const auto& rayTable = cookUnitVoxelRayTable();
    float voxelSize = std::max(maxExtent / static_cast<float>(res), 1e-4f);
    std::vector<CellRecord> cellRecords;
    size_t survivingTotal = 0u;

    // Pre-resolve per-material pointers once per triangle (zero map/bounds work inside ray loop).
    std::vector<const CookVoxelMaterialInfo*> triMatInfos(triangles.size(), nullptr);
    std::vector<const CookVoxelTextureImage*> triImages(triangles.size(), nullptr);
    for (size_t ti = 0u; ti < triangles.size(); ++ti) {
        const CookVoxelMaterialInfo* mi =
            materialContext != nullptr ? materialContext->materialFor(triangles[ti].materialIndex) : nullptr;
        triMatInfos[ti] = mi;
        triImages[ti] = materialContext != nullptr ? materialContext->imageFor(mi) : nullptr;
    }

    // Retry with coarser voxel size if surviving voxels would overflow 16-bit local vertOffset.
    for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
        const float invVoxel = 1.0f / voxelSize;

        // Step 1: Transform triangles to unit-voxel space & build conservative 26-connected CSR cell-tri table.
        std::vector<CookRayTri> rayTris;
        rayTris.reserve(triangles.size());
        std::unordered_map<uint64_t, uint32_t> cellKeyToId;
        cellKeyToId.reserve(std::min<size_t>(triangles.size() * 2u, 262144u));
        std::vector<CandidateCell> candidateCells;
        std::vector<std::pair<uint32_t, uint32_t>> cellTriPairs;
        cellTriPairs.reserve(triangles.size() * 3u);

        for (uint32_t ti = 0u; ti < static_cast<uint32_t>(triangles.size()); ++ti) {
            const CookVoxelTriangle& tri = triangles[ti];
            CookRayTri rt{};
            rt.triIndex = ti;
            const float v0[3] = {tri.p0[0] * invVoxel, tri.p0[1] * invVoxel, tri.p0[2] * invVoxel};
            const float v1[3] = {tri.p1[0] * invVoxel, tri.p1[1] * invVoxel, tri.p1[2] * invVoxel};
            const float v2[3] = {tri.p2[0] * invVoxel, tri.p2[1] * invVoxel, tri.p2[2] * invVoxel};
            for (int a = 0; a < 3; ++a) {
                rt.v0[a] = v0[a];
                rt.e1[a] = v1[a] - v0[a];
                rt.e2[a] = v2[a] - v0[a];
                rt.minB[a] = std::min({v0[a], v1[a], v2[a]});
                rt.maxB[a] = std::max({v0[a], v1[a], v2[a]});
            }
            const uint32_t rtIdx = static_cast<uint32_t>(rayTris.size());
            rayTris.push_back(rt);

            const int32_t minX = static_cast<int32_t>(std::floor(rt.minB[0]));
            const int32_t minY = static_cast<int32_t>(std::floor(rt.minB[1]));
            const int32_t minZ = static_cast<int32_t>(std::floor(rt.minB[2]));
            const int32_t maxX = std::max(minX, static_cast<int32_t>(std::floor(rt.maxB[0] - 1e-5f)));
            const int32_t maxY = std::max(minY, static_cast<int32_t>(std::floor(rt.maxB[1] - 1e-5f)));
            const int32_t maxZ = std::max(minZ, static_cast<int32_t>(std::floor(rt.maxB[2] - 1e-5f)));

            auto addCellTri = [&](int32_t gx, int32_t gy, int32_t gz) {
                const uint64_t key = packCookVoxelGridKey(gx, gy, gz);
                auto [it, inserted] = cellKeyToId.emplace(key, static_cast<uint32_t>(candidateCells.size()));
                if (inserted) {
                    candidateCells.push_back({gx, gy, gz, key});
                }
                cellTriPairs.emplace_back(it->second, rtIdx);
            };

            if (minX == maxX && minY == maxY && minZ == maxZ) {
                addCellTri(minX, minY, minZ);
            } else {
                for (int32_t gz = minZ; gz <= maxZ; ++gz) {
                    for (int32_t gy = minY; gy <= maxY; ++gy) {
                        for (int32_t gx = minX; gx <= maxX; ++gx) {
                            if (cookTriOverlapsUnitBox(v0, v1, v2, gx, gy, gz)) {
                                addCellTri(gx, gy, gz);
                            }
                        }
                    }
                }
            }
        }

        if (candidateCells.empty()) { return false; }
        // Fast pre-reject before tracing if even aggressive thinning cannot fit inside 16-bit vertOffset.
        if (candidateCells.size() > 262144u) {
            voxelSize *= 1.10f;
            continue;
        }

        // Deterministic sort of candidate cells by (gx, gy, gz) -> bit-identical multi-threaded results.
        const size_t numCandidates = candidateCells.size();
        std::vector<uint32_t> order(numCandidates);
        for (uint32_t i = 0u; i < static_cast<uint32_t>(numCandidates); ++i) { order[i] = i; }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const CandidateCell& ca = candidateCells[a];
            const CandidateCell& cb = candidateCells[b];
            if (ca.gx != cb.gx) { return ca.gx < cb.gx; }
            if (ca.gy != cb.gy) { return ca.gy < cb.gy; }
            return ca.gz < cb.gz;
        });
        std::vector<uint32_t> oldToSorted(numCandidates, 0u);
        std::vector<CandidateCell> sortedCells(numCandidates);
        for (uint32_t i = 0u; i < static_cast<uint32_t>(numCandidates); ++i) {
            sortedCells[i] = candidateCells[order[i]];
            oldToSorted[order[i]] = i;
        }

        // Build CSR cell -> triangle indices table.
        std::vector<uint32_t> cellTriOffsets(numCandidates + 1u, 0u);
        for (const auto& [oldCell, rtIdx] : cellTriPairs) {
            (void)rtIdx;
            ++cellTriOffsets[oldToSorted[oldCell] + 1u];
        }
        for (size_t i = 0u; i < numCandidates; ++i) {
            cellTriOffsets[i + 1u] += cellTriOffsets[i];
        }
        std::vector<uint32_t> cellTriIndices(cellTriPairs.size(), 0u);
        {
            std::vector<uint32_t> writeCursor = cellTriOffsets;
            for (const auto& [oldCell, rtIdx] : cellTriPairs) {
                const uint32_t sc = oldToSorted[oldCell];
                cellTriIndices[writeCursor[sc]++] = rtIdx;
            }
        }

        // Step 2: Parallel multi-ray stratified Sobol tracing inside each candidate voxel cell
        // (UE6 Cluster.cpp::Voxelize multi-ray SGGX NDF + opacity sampling, alpha-masked pass-through).
        bool fitBudget = false;
        for (int alphaPass = 0; alphaPass < 2; ++alphaPass) {
            const bool enforceAlphaCutoff = (alphaPass == 0);
            std::vector<CellRecord> traced(numCandidates);

            auto traceCellRange = [&](size_t beginCell, size_t endCell,
                                      std::vector<uint32_t>& scratchTris,
                                      std::vector<CookCellBvhNode>& scratchNodes) {
                constexpr float kRayEps = 1e-4f;
                for (size_t ci = beginCell; ci < endCell; ++ci) {
                    const CandidateCell& cell = sortedCells[ci];
                    const uint32_t triBegin = cellTriOffsets[ci];
                    const uint32_t triEnd = cellTriOffsets[ci + 1u];
                    const uint32_t triCount = triEnd - triBegin;
                    if (triCount == 0u) { continue; }

                    const bool useBvh = (triCount > 16u);
                    if (useBvh) {
                        scratchTris.assign(cellTriIndices.begin() + triBegin, cellTriIndices.begin() + triEnd);
                        buildCookCellBvh(rayTris, scratchTris, scratchNodes);
                    }

                    const uint32_t varIdx = cookVoxelHash3(cell.gx, cell.gy, cell.gz) & (kCookVoxelRayVariations - 1u);
                    const auto& rays = rayTable[varIdx];
                    const float fx = static_cast<float>(cell.gx);
                    const float fy = static_cast<float>(cell.gy);
                    const float fz = static_cast<float>(cell.gz);

                    CellRecord& rec = traced[ci];
                    rec.gx = cell.gx;
                    rec.gy = cell.gy;
                    rec.gz = cell.gz;
                    rec.key = cell.key;

                    uint32_t hitCount = 0u;
                    uint32_t rayCountBin[kCookVoxelDirBins]{};
                    uint32_t hitCountBin[kCookVoxelDirBins]{};

                    for (uint32_t r = 0u; r < kCookVoxelNumRays; ++r) {
                        const CookUnitVoxelRay& ray = rays[r];
                        ++rayCountBin[ray.dirBin];

                        const float roX = fx + ray.ox;
                        const float roY = fy + ray.oy;
                        const float roZ = fz + ray.oz;
                        const float rdX = ray.dx;
                        const float rdY = ray.dy;
                        const float rdZ = ray.dz;
                        float bestT = ray.tMax + kRayEps;
                        uint32_t bestTriIdx = UINT32_MAX;
                        float bestU = 0.0f, bestV = 0.0f;

                        auto testTriangle = [&](uint32_t rtIdx) {
                            const CookRayTri& rt = rayTris[rtIdx];
                            const float px = rdY * rt.e2[2] - rdZ * rt.e2[1];
                            const float py = rdZ * rt.e2[0] - rdX * rt.e2[2];
                            const float pz = rdX * rt.e2[1] - rdY * rt.e2[0];
                            const float det = rt.e1[0] * px + rt.e1[1] * py + rt.e1[2] * pz;
                            if (std::abs(det) <= 1e-8f) { return; }
                            const float invDet = 1.0f / det;
                            const float tx = roX - rt.v0[0];
                            const float ty = roY - rt.v0[1];
                            const float tz = roZ - rt.v0[2];
                            const float u = (tx * px + ty * py + tz * pz) * invDet;
                            if (u < -1e-5f || u > 1.0f + 1e-5f) { return; }
                            const float qx = ty * rt.e1[2] - tz * rt.e1[1];
                            const float qy = tz * rt.e1[0] - tx * rt.e1[2];
                            const float qz = tx * rt.e1[1] - ty * rt.e1[0];
                            const float v = (rdX * qx + rdY * qy + rdZ * qz) * invDet;
                            if (v < -1e-5f || u + v > 1.0f + 1e-5f) { return; }
                            const float t = (rt.e2[0] * qx + rt.e2[1] * qy + rt.e2[2] * qz) * invDet;
                            if (t < -kRayEps || t > bestT) { return; }

                            const uint32_t ti = rt.triIndex;
                            const CookVoxelMaterialInfo* mi = triMatInfos[ti];
                            const CookVoxelTextureImage* img = triImages[ti];
                            const float cu = std::clamp(u, 0.0f, 1.0f);
                            const float cv = std::clamp(v, 0.0f, 1.0f - cu);
                            if (enforceAlphaCutoff && mi != nullptr && mi->alphaMasked && img != nullptr) {
                                const CookVoxelTriangle& srcTri = triangles[ti];
                                const float cw = 1.0f - cu - cv;
                                const float tu = cw * srcTri.uv0[0] + cu * srcTri.uv1[0] + cv * srcTri.uv2[0];
                                const float tv = cw * srcTri.uv0[1] + cu * srcTri.uv1[1] + cv * srcTri.uv2[1];
                                if (CookVoxelMaterialContext::sampleAlphaFast(*mi, *img, tu, tv) < mi->alphaCutoff) {
                                    return;
                                }
                            }
                            bestT = t;
                            bestTriIdx = ti;
                            bestU = cu;
                            bestV = cv;
                        };

                        if (!useBvh) {
                            for (uint32_t k = triBegin; k < triEnd; ++k) {
                                testTriangle(cellTriIndices[k]);
                            }
                        } else {
                            std::array<uint32_t, 64> bvhStack{};
                            uint32_t bsp = 0u;
                            bvhStack[bsp++] = 0u;
                            while (bsp > 0u) {
                                const CookCellBvhNode& node = scratchNodes[bvhStack[--bsp]];
                                const float tx0 = (node.minX - roX) * ray.invDx;
                                const float tx1 = (node.maxX - roX) * ray.invDx;
                                const float ty0 = (node.minY - roY) * ray.invDy;
                                const float ty1 = (node.maxY - roY) * ray.invDy;
                                const float tz0 = (node.minZ - roZ) * ray.invDz;
                                const float tz1 = (node.maxZ - roZ) * ray.invDz;
                                const float tEnter = std::max({std::min(tx0, tx1), std::min(ty0, ty1), std::min(tz0, tz1)});
                                const float tExit = std::min({std::max(tx0, tx1), std::max(ty0, ty1), std::max(tz0, tz1)});
                                if (tExit < -kRayEps || tEnter > bestT || tEnter > tExit + 1e-5f) { continue; }
                                if (node.count > 0u) {
                                    for (uint32_t k = 0u; k < node.count; ++k) {
                                        testTriangle(scratchTris[node.firstOrLeft + k]);
                                    }
                                } else if (bsp + 2u <= bvhStack.size()) {
                                    bvhStack[bsp++] = node.firstOrLeft;
                                    bvhStack[bsp++] = node.firstOrLeft + 1u;
                                }
                            }
                        }

                        if (bestTriIdx != UINT32_MAX) {
                            ++hitCount;
                            ++hitCountBin[ray.dirBin];

                            const CookVoxelTriangle& srcTri = triangles[bestTriIdx];
                            const float cw = 1.0f - bestU - bestV;
                            const float tu = cw * srcTri.uv0[0] + bestU * srcTri.uv1[0] + bestV * srcTri.uv2[0];
                            const float tv = cw * srcTri.uv0[1] + bestU * srcTri.uv1[1] + bestV * srcTri.uv2[1];
                            float nx = cw * srcTri.n0[0] + bestU * srcTri.n1[0] + bestV * srcTri.n2[0];
                            float ny = cw * srcTri.n0[1] + bestU * srcTri.n1[1] + bestV * srcTri.n2[1];
                            float nz = cw * srcTri.n0[2] + bestU * srcTri.n1[2] + bestV * srcTri.n2[2];
                            const float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
                            if (nLen > 1e-6f) {
                                const float invN = 1.0f / nLen;
                                nx *= invN; ny *= invN; nz *= invN;
                            } else {
                                nx = 0.0f; ny = 1.0f; nz = 0.0f;
                            }
                            rec.ndf.addNormal(nx, ny, nz);

                            const CookVoxelMaterialInfo* mi = triMatInfos[bestTriIdx];
                            const CookVoxelTextureImage* img = triImages[bestTriIdx];
                            const bool isDoubleSided = (mi != nullptr && mi->doubleSided);
                            if (isDoubleSided) {
                                // Flip downward/inward authored foliage normals into the outward crown hemisphere
                                // before accumulation so double-sided canopies do not bake inverted -Y normals.
                                const float hitPx = (roX + rdX * std::max(bestT, 0.0f)) * voxelSize;
                                const float hitPy = (roY + rdY * std::max(bestT, 0.0f)) * voxelSize;
                                const float hitPz = (roZ + rdZ * std::max(bestT, 0.0f)) * voxelSize;
                                const float rx = hitPx - crownCenterX;
                                const float ry = (hitPy - crownCenterY) + crownUpBiasY;
                                const float rz = hitPz - crownCenterZ;
                                if (nx * rx + ny * ry + nz * rz < 0.0f) {
                                    nx = -nx; ny = -ny; nz = -nz;
                                }
                            }

                            float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f, a0 = 1.0f;
                            float rMip = 0.0f, gMip = 0.0f, bMip = 0.0f, aMip = 1.0f;
                            const bool hasColor = (img != nullptr && mi != nullptr);
                            if (hasColor) {
                                CookVoxelMaterialContext::sampleTexture(
                                    *mi, *img, tu, tv, r0, g0, b0, a0, rMip, gMip, bMip, aMip);
                            }

                            rec.acc.nx += nx;
                            rec.acc.ny += ny;
                            rec.acc.nz += nz;
                            rec.acc.weight += 1.0f;
                            rec.acc.addMaterialSample(
                                srcTri.materialIndex, 1.0f, tu, tv,
                                hasColor, r0, g0, b0, rMip, gMip, bMip, aMip);
                        }
                    }

                    if (hitCount > 0u) {
                        rec.alive = true;
                        rec.ndf.scale(1.0f / static_cast<float>(kCookVoxelNumRays));
                        const float rayCov = static_cast<float>(hitCount) / static_cast<float>(kCookVoxelNumRays);
                        // Rotation-invariant directional peak coverage across 7 octahedral axes prevents
                        // single-layer broadleaf cards from over-thinning while keeping grazing tips &
                        // isotropic 3D conifer needles at exact UE6 multi-ray coverage.
                        float maxDirCov = 0.0f;
                        for (uint32_t bIdx = 0u; bIdx < kCookVoxelDirBins; ++bIdx) {
                            if (rayCountBin[bIdx] >= 4u) {
                                maxDirCov = std::max(
                                    maxDirCov,
                                    static_cast<float>(hitCountBin[bIdx]) / static_cast<float>(rayCountBin[bIdx]));
                            }
                        }
                        rec.coverage = std::clamp(std::max(rayCov, 0.60f * maxDirCov), 0.0f, 1.0f);
                    }
                }
            };

            const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
            const uint32_t workerCount = numCandidates >= 2048u ? std::min<uint32_t>(hwThreads, 16u) : 1u;
            if (workerCount <= 1u) {
                std::vector<uint32_t> scratchTris;
                std::vector<CookCellBvhNode> scratchNodes;
                traceCellRange(0u, numCandidates, scratchTris, scratchNodes);
            } else {
                std::atomic<size_t> nextCell{0u};
                constexpr size_t kChunkSize = 128u;
                std::vector<std::thread> workers;
                workers.reserve(workerCount);
                for (uint32_t w = 0u; w < workerCount; ++w) {
                    workers.emplace_back([&]() {
                        std::vector<uint32_t> scratchTris;
                        std::vector<CookCellBvhNode> scratchNodes;
                        for (;;) {
                            const size_t begin = nextCell.fetch_add(kChunkSize, std::memory_order_relaxed);
                            if (begin >= numCandidates) { break; }
                            const size_t end = std::min(begin + kChunkSize, numCandidates);
                            traceCellRange(begin, end, scratchTris, scratchNodes);
                        }
                    });
                }
                for (std::thread& t : workers) { t.join(); }
            }

            // Compact hit cells in-place (preserving deterministic sorted (gx, gy, gz) order and
            // halving temporary peak memory on dense 152^3 trees) and resolve dominant materials.
            size_t writeIdx = 0u;
            for (size_t i = 0u; i < traced.size(); ++i) {
                if (!traced[i].alive) { continue; }
                if (writeIdx != i) { traced[writeIdx] = std::move(traced[i]); }
                ++writeIdx;
            }
            traced.resize(writeIdx);
            cellRecords = std::move(traced);

            std::unordered_map<uint64_t, size_t> cellIndexMap;
            cellIndexMap.reserve(cellRecords.size());
            size_t foliageCellCount = 0u;
            double targetFoliageCoverageSum = 0.0;

            for (size_t idx = 0u; idx < cellRecords.size(); ++idx) {
                CellRecord& rec = cellRecords[idx];
                float winTotalW = -1.0f;
                for (uint32_t m = 0u; m < rec.acc.matCount; ++m) {
                    if (rec.acc.buckets[m].weight > winTotalW) {
                        winTotalW = rec.acc.buckets[m].weight;
                        rec.winSlot = m;
                    }
                }
                if (rec.winSlot < rec.acc.matCount) {
                    rec.winMat = rec.acc.buckets[rec.winSlot].matId;
                    rec.winMatInfo = materialContext != nullptr ? materialContext->materialFor(rec.winMat) : nullptr;
                    rec.winDoubleSided = (rec.winMatInfo != nullptr && rec.winMatInfo->doubleSided);
                    rec.winAlphaMasked = (rec.winMatInfo != nullptr && rec.winMatInfo->alphaMasked);
                }
                if (rec.winDoubleSided) {
                    ++foliageCellCount;
                    targetFoliageCoverageSum += static_cast<double>(rec.coverage);
                } else {
                    // Preserve 1-voxel-thick solid bark trunks & opaque surfaces without punching holes.
                    rec.coverage = 1.0f;
                }
                cellIndexMap.emplace(rec.key, idx);
            }

            if (cellRecords.empty()) { continue; }

            // Step 3: UE6 Cluster.cpp::Voxelize SGGX::ProjectedArea coverage-conserving thinning
            // down to crisp binary opaque voxels (eliminating outer silhouette puffiness while
            // conserving directional canopy density and promoting survivors to covU8 = 255).
            size_t deadFoliage = 0u;
            if (foliageCellCount >= 256u) {
                struct HeapEntry {
                    float cov = 0.0f;
                    size_t idx = 0u;
                    bool operator>(const HeapEntry& rhs) const {
                        if (cov != rhs.cov) { return cov > rhs.cov; }
                        return idx > rhs.idx;
                    }
                };
                std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> minHeap;
                for (size_t i = 0u; i < cellRecords.size(); ++i) {
                    if (cellRecords[i].winDoubleSided && cellRecords[i].coverage > 0.0f) {
                        minHeap.push({cellRecords[i].coverage, i});
                    }
                }
                const size_t targetSurvivingFoliage = static_cast<size_t>(std::ceil(targetFoliageCoverageSum));
                size_t survivingFoliage = foliageCellCount;

                struct NeighborOffset {
                    int32_t dx, dy, dz;
                    float nx, ny, nz;
                    float invDist;
                };
                static const std::array<NeighborOffset, 26> kNeighborOffsets = [] {
                    std::array<NeighborOffset, 26> arr{};
                    uint32_t k = 0u;
                    for (int32_t dz = -1; dz <= 1; ++dz) {
                        for (int32_t dy = -1; dy <= 1; ++dy) {
                            for (int32_t dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0) { continue; }
                                const float invD = 1.0f / std::sqrt(static_cast<float>(dx * dx + dy * dy + dz * dz));
                                arr[k++] = {
                                    dx, dy, dz,
                                    static_cast<float>(dx) * invD,
                                    static_cast<float>(dy) * invD,
                                    static_cast<float>(dz) * invD,
                                    invD,
                                };
                            }
                        }
                    }
                    return arr;
                }();

                std::array<std::pair<size_t, float>, 26> neighbors{};
                while (survivingFoliage > targetSurvivingFoliage && !minHeap.empty()) {
                    const HeapEntry top = minHeap.top();
                    minHeap.pop();
                    CellRecord& self = cellRecords[top.idx];
                    if (!self.alive) { continue; }
                    if (std::abs(top.cov - self.coverage) > 1e-6f) {
                        minHeap.push({self.coverage, top.idx});
                        continue;
                    }

                    uint32_t neighborCount = 0u;
                    float totalWeight = 0.0f;
                    for (const NeighborOffset& no : kNeighborOffsets) {
                        auto it = cellIndexMap.find(packCookVoxelGridKey(self.gx + no.dx, self.gy + no.dy, self.gz + no.dz));
                        if (it == cellIndexMap.end()) { continue; }
                        const CellRecord& nb = cellRecords[it->second];
                        if (!nb.alive || !nb.winDoubleSided) { continue; }
                        const float w = self.ndf.projectedArea(no.nx, no.ny, no.nz);
                        if (w > 1e-6f) {
                            neighbors[neighborCount++] = {it->second, w};
                            totalWeight += w;
                        }
                    }
                    if (neighborCount == 0u || totalWeight <= 1e-6f) {
                        // Fallback to isotropic 1/dist if SGGX projected area vanished on degenerate normals.
                        neighborCount = 0u;
                        totalWeight = 0.0f;
                        for (const NeighborOffset& no : kNeighborOffsets) {
                            auto it = cellIndexMap.find(packCookVoxelGridKey(self.gx + no.dx, self.gy + no.dy, self.gz + no.dz));
                            if (it == cellIndexMap.end()) { continue; }
                            const CellRecord& nb = cellRecords[it->second];
                            if (!nb.alive || !nb.winDoubleSided) { continue; }
                            neighbors[neighborCount++] = {it->second, no.invDist};
                            totalWeight += no.invDist;
                        }
                    }
                    if (neighborCount == 0u || totalWeight <= 1e-6f) {
                        // Keep dense isolated twig tips; discard faint floating grazing speckles.
                        if (self.coverage >= 0.45f) { continue; }
                        self.alive = false;
                        --survivingFoliage;
                        ++deadFoliage;
                        continue;
                    }

                    self.alive = false;
                    --survivingFoliage;
                    ++deadFoliage;
                    const float invTotalW = 1.0f / totalWeight;
                    for (uint32_t n = 0u; n < neighborCount; ++n) {
                        CellRecord& nb = cellRecords[neighbors[n].first];
                        const float wFrac = neighbors[n].second * invTotalW;
                        const float srcCov = self.coverage * wFrac;
                        const float dstCov = nb.coverage;
                        // UE6 Cluster.cpp:2093-2117 over/under blend for SGGX NDF + over-composition coverage.
                        const float srcBlend = 1.0f - 0.5f * dstCov;
                        const float dstBlend = 1.0f - 0.5f * srcCov;
                        nb.ndf.blendIn(self.ndf, srcBlend * wFrac, dstBlend);
                        nb.coverage = std::min(1.0f, srcCov + dstCov - srcCov * dstCov);
                    }
                }
            }

            survivingTotal = cellRecords.size() - deadFoliage;
            if (survivingTotal > 0u) {
                fitBudget = (survivingTotal <= 65535u);
                break;
            }
        }
        if (fitBudget) { break; }
        voxelSize *= 1.10f;
    }
    if (survivingTotal == 0u || survivingTotal > 65535u) { return false; }

    struct BrickBuild {
        uint64_t mask = 0ull;
        uint32_t maxX = 1u, maxY = 1u, maxZ = 1u;
        std::array<MeshletStreamVoxelAttribute, 64> attrs{};
    };
    using BrickKey = std::tuple<int32_t, int32_t, int32_t>; // (bz, by, bx)
    std::map<BrickKey, BrickBuild> brickMap;

    int32_t minGx = std::numeric_limits<int32_t>::max();
    int32_t minGy = minGx, minGz = minGx;
    int32_t maxGx = std::numeric_limits<int32_t>::min();
    int32_t maxGy = maxGx, maxGz = maxGx;

    for (const CellRecord& rec : cellRecords) {
        if (!rec.alive) { continue; }
        const VoxelAccum& acc = rec.acc;
        const int32_t gx = rec.gx;
        const int32_t gy = rec.gy;
        const int32_t gz = rec.gz;
        minGx = std::min(minGx, gx); maxGx = std::max(maxGx, gx);
        minGy = std::min(minGy, gy); maxGy = std::max(maxGy, gy);
        minGz = std::min(minGz, gz); maxGz = std::max(maxGz, gz);

        const int32_t bx = floorDiv4Cook(gx);
        const int32_t by = floorDiv4Cook(gy);
        const int32_t bz = floorDiv4Cook(gz);
        const uint32_t lx = static_cast<uint32_t>(gx - bx * 4);
        const uint32_t ly = static_cast<uint32_t>(gy - by * 4);
        const uint32_t lz = static_cast<uint32_t>(gz - bz * 4);
        const uint32_t localIdx = lx + ly * 4u + lz * 16u;

        auto& bb = brickMap[{bz, by, bx}];
        bb.mask |= (1ull << localIdx);
        bb.maxX = std::max(bb.maxX, lx + 1u);
        bb.maxY = std::max(bb.maxY, ly + 1u);
        bb.maxZ = std::max(bb.maxZ, lz + 1u);

        const uint32_t winSlot = rec.winSlot;
        uint32_t winMat = rec.winMat;
        float winU = 0.5f, winV = 0.5f;
        const CookVoxelMaterialInfo* winMatInfo = rec.winMatInfo;
        if (winSlot < acc.matCount) {
            const CookVoxelMaterialBucket& wb = acc.buckets[winSlot];
            winU = wb.bestU;
            winV = wb.bestV;
            if (wb.candCount > 0u && wb.colorWeight > 1e-12f) {
                const float invCW = 1.0f / wb.colorWeight;
                const float targetR = wb.colorSumR * invCW;
                const float targetG = wb.colorSumG * invCW;
                const float targetB = wb.colorSumB * invCW;
                const bool winMasked = (winMatInfo != nullptr && winMatInfo->alphaMasked);
                const float winCutoff = winMatInfo != nullptr ? winMatInfo->alphaCutoff : 0.5f;
                float bestScore = std::numeric_limits<float>::max();
                for (uint32_t c = 0u; c < wb.candCount; ++c) {
                    const CookVoxelUVCandidate& cand = wb.cands[c];
                    const float d0r = cand.r0 - targetR;
                    const float d0g = cand.g0 - targetG;
                    const float d0b = cand.b0 - targetB;
                    const float dist0 = d0r * d0r + d0g * d0g + d0b * d0b;
                    float score = dist0;
                    if (winMasked) {
                        const float dmr = cand.rMip - targetR;
                        const float dmg = cand.gMip - targetG;
                        const float dmb = cand.bMip - targetB;
                        const float distMip = dmr * dmr + dmg * dmg + dmb * dmb;
                        score = 0.35f * dist0 + 0.65f * distMip;
                        if (cand.aMip < winCutoff) {
                            score += 1.0f + (winCutoff - cand.aMip);
                        } else {
                            score += 0.02f * (1.0f - cand.aMip);
                        }
                    }
                    if (score < bestScore) {
                        bestScore = score;
                        winU = cand.u;
                        winV = cand.v;
                    }
                }
            }
            if (winMatInfo != nullptr && materialContext->imageFor(winMatInfo) != nullptr &&
                winMatInfo->identityUvTransform) {
                if (winMatInfo->wrapRepeatU && std::isfinite(winU)) { winU -= std::floor(winU); }
                if (winMatInfo->wrapRepeatV && std::isfinite(winV)) { winV -= std::floor(winV); }
            }
        }

        // Normal coherence ratio detects chaotic double-sided foliage (low coherence) vs solid
        // surfaces (high coherence). Blend low-coherence and double-sided foliage normals with a
        // smooth outward/upward crown puff normal while leaving single-sided solid surfaces untouched.
        const float sumLen = std::sqrt(acc.nx * acc.nx + acc.ny * acc.ny + acc.nz * acc.nz);
        const float coherence = acc.weight > 1e-12f ? std::clamp(sumLen / acc.weight, 0.0f, 1.0f) : 1.0f;
        float fnx = sumLen > 1e-6f ? (acc.nx / sumLen) : 0.0f;
        float fny = sumLen > 1e-6f ? (acc.ny / sumLen) : 1.0f;
        float fnz = sumLen > 1e-6f ? (acc.nz / sumLen) : 0.0f;

        const bool winDoubleSided = rec.winDoubleSided;
        float radialWeight = std::clamp((0.75f - coherence) / 0.65f, 0.0f, 0.45f);
        if (winDoubleSided) {
            radialWeight = std::clamp(std::max(radialWeight, 0.18f), 0.0f, 0.42f);
        }
        if (radialWeight > 1e-3f) {
            const float vcx = (static_cast<float>(gx) + 0.5f) * voxelSize;
            const float vcy = (static_cast<float>(gy) + 0.5f) * voxelSize;
            const float vcz = (static_cast<float>(gz) + 0.5f) * voxelSize;
            float rx = vcx - crownCenterX;
            float ry = (vcy - crownCenterY) + crownUpBiasY;
            float rz = vcz - crownCenterZ;
            const float rLen = std::sqrt(rx * rx + ry * ry + rz * rz);
            if (rLen > 1e-5f) {
                rx /= rLen; ry /= rLen; rz /= rLen;
            } else {
                rx = 0.0f; ry = 1.0f; rz = 0.0f;
            }
            const float geoW = 1.0f - radialWeight;
            fnx = fnx * geoW + rx * radialWeight;
            fny = fny * geoW + ry * radialWeight;
            fnz = fnz * geoW + rz * radialWeight;
        }

        // UE6 binary-opaque promotion (Cluster.cpp bVoxelOpacity=false): multi-ray SGGX::ProjectedArea
        // thinning already conserved directional projected silhouette area in the 64-bit BrickMask, so
        // every surviving voxel promotes to full opaque covU16=65535 (covU8=255), unlocking the zero-IGN
        // zero-coverage-fetch opaque DDA fast path across VBuffer & VSM while keeping double-sided flag.
        const uint32_t attrMetaFlags = winDoubleSided ? kMeshletStreamVoxelAttrFlagDoubleSided : 0u;
        const uint32_t coverageU16 = 65535u;
        const uint32_t coherenceU8 = static_cast<uint32_t>(std::lround(coherence * 255.0f));

        MeshletStreamVoxelAttribute attr{};
        attr.packedNormal = packCookVoxelNormalOct16(fnx, fny, fnz);
        attr.packedUV = packCookVoxelUVHalf16(winU, winV);
        attr.materialIndex = winMat;
        attr.packedMeta = (coverageU16 & 0xffffu) | attrMetaFlags | ((coherenceU8 & 0xffu) << 24u);
        bb.attrs[localIdx] = attr;
    }

    const uint32_t brickOffset = static_cast<uint32_t>(ioBricks.size());
    const uint32_t attrBaseOffset = static_cast<uint32_t>(ioAttributes.size());
    uint32_t localVertOffset = 0u;
    uint32_t totalOccupied = 0u;

    for (const auto& [bkey, bb] : brickMap) {
        const auto [bz, by, bx] = bkey;
        ioBricks.push_back(packCookVoxelBrick(
            bb.mask, bx * 4, by * 4, bz * 4, bb.maxX, bb.maxY, bb.maxZ, localVertOffset));
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if (((bb.mask >> bit) & 1ull) != 0ull) {
                ioAttributes.push_back(bb.attrs[bit]);
                ++localVertOffset;
                ++totalOccupied;
            }
        }
    }

    const float bxMin = static_cast<float>(minGx) * voxelSize;
    const float byMin = static_cast<float>(minGy) * voxelSize;
    const float bzMin = static_cast<float>(minGz) * voxelSize;
    const float bxMax = static_cast<float>(maxGx + 1) * voxelSize;
    const float byMax = static_cast<float>(maxGy + 1) * voxelSize;
    const float bzMax = static_cast<float>(maxGz + 1) * voxelSize;
    const float cx = 0.5f * (bxMin + bxMax);
    const float cy = 0.5f * (byMin + byMax);
    const float cz = 0.5f * (bzMin + bzMax);
    const float ex = 0.5f * (bxMax - bxMin);
    const float ey = 0.5f * (byMax - byMin);
    const float ez = 0.5f * (bzMax - bzMin);

    outCluster = {};
    outCluster.brickOffset = brickOffset;
    outCluster.brickCount = static_cast<uint32_t>(ioBricks.size()) - brickOffset;
    outCluster.attrBaseOffset = attrBaseOffset;
    outCluster.materialIndex = defaultMaterialIndex;
    outCluster.boundsCenterX = cx;
    outCluster.boundsCenterY = cy;
    outCluster.boundsCenterZ = cz;
    outCluster.boundsRadius = std::sqrt(ex * ex + ey * ey + ez * ez);
    outCluster.voxelSize = voxelSize;
    outCluster.occupancy = std::clamp(
        static_cast<float>(totalOccupied) / static_cast<float>(std::max(outCluster.brickCount * 64u, 1u)),
        0.05f, 1.0f);
    if (sumUvDensityWeight > 1e-12) {
        outCluster.flags |= kMeshletStreamVoxelClusterFlagHasUvDensity;
        outCluster.uvDensityLodConstant = static_cast<float>(sumLogUvDensity / sumUvDensityWeight);
    } else {
        outCluster.flags &= ~kMeshletStreamVoxelClusterFlagHasUvDensity;
        outCluster.uvDensityLodConstant = 0.0f;
    }
    return true;
}

bool applyStreamVoxelCookOptions(
    const std::filesystem::path& outputPath,
    MeshletStreamBuildState& state,
    const MeshletStreamVoxelCookOptions& options,
    std::string& reason,
    const CookVoxelMaterialContext* materialContext = nullptr)
{
    state.voxelClusters.clear();
    state.voxelBricks.clear();
    state.voxelAttributes.clear();
    state.voxelInstances.clear();

    if (!options.clusters.empty()) {
        state.voxelClusters = options.clusters;
        state.voxelBricks = options.bricks;
        state.voxelAttributes = options.attributes;
        state.voxelInstances = options.instances;
        return validateStreamVoxels(
            state.voxelClusters,
            state.voxelBricks,
            state.voxelAttributes,
            state.voxelInstances,
            state.assemblies,
            reason);
    }

    const bool wantAssemblyVoxels = options.autoBakeForAssemblies && !state.assemblies.empty();
    const bool wantStandaloneVoxels = options.autoBakeStandalonePrimitives && !state.primitives.empty();
    if (!wantAssemblyVoxels && !wantStandaloneVoxels) {
        return true;
    }

    std::ifstream reader(outputPath, std::ios::binary);
    if (!reader) {
        reason = "streamasset voxelizer failed to reopen output file for LOD0 page reads";
        return false;
    }

    std::unordered_map<uint32_t, std::vector<CookVoxelTriangle>> primitiveTriangleCache;
    auto getPrimitiveTriangles = [&](uint32_t primIdx) -> const std::vector<CookVoxelTriangle>* {
        auto it = primitiveTriangleCache.find(primIdx);
        if (it != primitiveTriangleCache.end()) { return &it->second; }
        std::vector<CookVoxelTriangle> tris;
        if (!readPrimitiveTrianglesFromBuiltStream(reader, state, primIdx, tris, reason)) {
            return nullptr;
        }
        auto [inserted, _] = primitiveTriangleCache.emplace(primIdx, std::move(tris));
        return &inserted->second;
    };

    if (wantAssemblyVoxels) {
        std::unordered_map<uint64_t, uint32_t> partPrimToFineCluster;
        for (MeshletStreamAssemblyDescriptor& asmDesc : state.assemblies) {
            std::vector<CookVoxelTriangle> combined;
            uint32_t defaultMat = asmDesc.baseMaterialIndex != kMeshletStreamAssemblyInvalidIndex
                ? asmDesc.baseMaterialIndex : 0u;

            if (asmDesc.basePrimitiveIndex != kMeshletStreamAssemblyInvalidIndex) {
                const auto* baseTris = getPrimitiveTriangles(asmDesc.basePrimitiveIndex);
                if (baseTris == nullptr) { return false; }
                const uint32_t baseMat = asmDesc.baseMaterialIndex != kMeshletStreamAssemblyInvalidIndex
                    ? asmDesc.baseMaterialIndex
                    : state.primitives[asmDesc.basePrimitiveIndex].materialIndex;
                defaultMat = baseMat;
                for (CookVoxelTriangle t : *baseTris) {
                    t.materialIndex = baseMat;
                    combined.push_back(t);
                }
            }

            for (uint32_t p = 0u; p < asmDesc.partCount; ++p) {
                const MeshletStreamAssemblyPartPlacement& part = state.assemblyParts[asmDesc.partOffset + p];
                const auto* partTris = getPrimitiveTriangles(part.partPrimitiveIndex);
                if (partTris == nullptr) { return false; }
                const uint32_t partMat = part.materialOverrideIndex != kMeshletStreamAssemblyInvalidIndex
                    ? part.materialOverrideIndex
                    : state.primitives[part.partPrimitiveIndex].materialIndex;
                if (asmDesc.basePrimitiveIndex == kMeshletStreamAssemblyInvalidIndex && p == 0u) {
                    defaultMat = partMat;
                }
                const float (&r0)[4] = part.localToAssemblyRow0;
                const float (&r1)[4] = part.localToAssemblyRow1;
                const float (&r2)[4] = part.localToAssemblyRow2;
                // Cofactor matrix of upper 3x3 for exact normal transform under scale/rotation.
                const float c00 = r1[1] * r2[2] - r1[2] * r2[1];
                const float c01 = r1[2] * r2[0] - r1[0] * r2[2];
                const float c02 = r1[0] * r2[1] - r1[1] * r2[0];
                const float c10 = r2[1] * r0[2] - r2[2] * r0[1];
                const float c11 = r2[2] * r0[0] - r2[0] * r0[2];
                const float c12 = r2[0] * r0[1] - r2[1] * r0[0];
                const float c20 = r0[1] * r1[2] - r0[2] * r1[1];
                const float c21 = r0[2] * r1[0] - r0[0] * r1[2];
                const float c22 = r0[0] * r1[1] - r0[1] * r1[0];
                const float det = r0[0] * c00 + r0[1] * c01 + r0[2] * c02;
                const float sign = det < 0.0f ? -1.0f : 1.0f;

                auto xformPos = [&](const float src[3], float dst[3]) {
                    dst[0] = r0[0] * src[0] + r0[1] * src[1] + r0[2] * src[2] + r0[3];
                    dst[1] = r1[0] * src[0] + r1[1] * src[1] + r1[2] * src[2] + r1[3];
                    dst[2] = r2[0] * src[0] + r2[1] * src[1] + r2[2] * src[2] + r2[3];
                };
                auto xformNrm = [&](const float src[3], float dst[3]) {
                    const float nx = (c00 * src[0] + c01 * src[1] + c02 * src[2]) * sign;
                    const float ny = (c10 * src[0] + c11 * src[1] + c12 * src[2]) * sign;
                    const float nz = (c20 * src[0] + c21 * src[1] + c22 * src[2]) * sign;
                    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (len > 1e-6f) { dst[0] = nx / len; dst[1] = ny / len; dst[2] = nz / len; }
                    else { dst[0] = 0.0f; dst[1] = 1.0f; dst[2] = 0.0f; }
                };

                for (const CookVoxelTriangle& src : *partTris) {
                    CookVoxelTriangle dst = src;
                    xformPos(src.p0, dst.p0); xformPos(src.p1, dst.p1); xformPos(src.p2, dst.p2);
                    xformNrm(src.n0, dst.n0); xformNrm(src.n1, dst.n1); xformNrm(src.n2, dst.n2);
                    dst.materialIndex = partMat;
                    combined.push_back(dst);
                }
            }

            MeshletStreamVoxelCluster cluster{};
            if (voxelizeTrianglesTo4x4x4Bricks(
                    combined, options.targetResolution, defaultMat,
                    state.voxelBricks, state.voxelAttributes, cluster, materialContext)) {
                const uint32_t clusterIdx = static_cast<uint32_t>(state.voxelClusters.size());
                state.voxelClusters.push_back(cluster);
                asmDesc.voxelClusterIndex = clusterIdx;
                asmDesc.flags |= kMeshletStreamAssemblyFlagVoxelCoarseProxy;
                const float minVoxelSwitchError =
                    std::max(cluster.voxelSize * std::max(options.coarseSwitchVoxelSizeMultiplier, 1.0f), 1e-4f);
                if (options.defaultCoarseSwitchError > 0.0f) {
                    if (asmDesc.coarseSwitchError <= 0.0f) {
                        asmDesc.coarseSwitchError = options.defaultCoarseSwitchError;
                    }
                } else {
                    // UE6 Nanite Voxels: never switch to voxels before single-voxel error reaches voxelSize.
                    asmDesc.coarseSwitchError = std::max(asmDesc.coarseSwitchError, minVoxelSwitchError);
                }

                // Optional Tier-4 ultra-far 24^3 coarse voxel cluster (~9x fewer bricks beyond 550 m
                // while remaining subpixel on distant mountain ridges).
                if (options.ultraFarTargetResolution >= 8u &&
                    options.targetResolution >= options.ultraFarTargetResolution + 16u) {
                    MeshletStreamVoxelCluster ultraCluster{};
                    if (voxelizeTrianglesTo4x4x4Bricks(
                            combined, options.ultraFarTargetResolution, defaultMat,
                            state.voxelBricks, state.voxelAttributes, ultraCluster, materialContext) &&
                        ultraCluster.brickCount < cluster.brickCount) {
                        const uint32_t ultraIdx = static_cast<uint32_t>(state.voxelClusters.size());
                        state.voxelClusters.push_back(ultraCluster);
                        asmDesc.ultraFarVoxelClusterIndex = ultraIdx;
                        asmDesc.flags |= kMeshletStreamAssemblyFlagVoxelUltraFarProxy;
                    }
                }

                // P2 Two-Level Voxel Pyramid: bake adaptive fine Part-level voxels (~0.58x of
                // whole-tree voxelSize) for 100% of foliage canopy Boughs so mid-distance trees
                // transition incrementally Bough-by-Bough (Triangles -> PartFineVox -> WholeVox)
                // instead of snapping an entire tree at once. Keep compact deep-DAG solid trunks
                // as crisp triangles until whole-tree switch.
                if (options.autoBakeAssemblyParts && options.partTargetResolution >= 8u) {
                    for (uint32_t p = 0u; p < asmDesc.partCount; ++p) {
                        MeshletStreamAssemblyPartPlacement& part = state.assemblyParts[asmDesc.partOffset + p];
                        const uint32_t partPrimIdx = part.partPrimitiveIndex;
                        const auto* partTris = getPrimitiveTriangles(partPrimIdx);
                        if (partTris == nullptr || partTris->size() < 128u) { continue; }

                        const uint32_t primDefaultMat = state.primitives[partPrimIdx].materialIndex;
                        const uint32_t effectivePartMat = part.materialOverrideIndex != kMeshletStreamAssemblyInvalidIndex
                            ? part.materialOverrideIndex
                            : primDefaultMat;
                        const CookVoxelMaterialInfo* partMatInfo =
                            materialContext != nullptr ? materialContext->materialFor(effectivePartMat) : nullptr;
                        const bool partIsFoliage = (partMatInfo != nullptr && partMatInfo->doubleSided);
                        const MeshletStreamPrimitiveInfo& partPrimInfo = state.primitives[partPrimIdx];
                        if (!partIsFoliage && partPrimInfo.lodLevelCount >= 5u && partPrimInfo.groupCount <= 64u) {
                            continue;
                        }

                        const float s0 = std::sqrt(
                            part.localToAssemblyRow0[0] * part.localToAssemblyRow0[0] +
                            part.localToAssemblyRow1[0] * part.localToAssemblyRow1[0] +
                            part.localToAssemblyRow2[0] * part.localToAssemblyRow2[0]);
                        const float s1 = std::sqrt(
                            part.localToAssemblyRow0[1] * part.localToAssemblyRow0[1] +
                            part.localToAssemblyRow1[1] * part.localToAssemblyRow1[1] +
                            part.localToAssemblyRow2[1] * part.localToAssemblyRow2[1]);
                        const float s2 = std::sqrt(
                            part.localToAssemblyRow0[2] * part.localToAssemblyRow0[2] +
                            part.localToAssemblyRow1[2] * part.localToAssemblyRow1[2] +
                            part.localToAssemblyRow2[2] * part.localToAssemblyRow2[2]);
                        const float partLocalScale = std::max({s0, s1, s2, 1e-4f});

                        float pMin[3]{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
                        float pMax[3]{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
                        for (const CookVoxelTriangle& tri : *partTris) {
                            for (const float* pt : {tri.p0, tri.p1, tri.p2}) {
                                for (int a = 0; a < 3; ++a) {
                                    pMin[a] = std::min(pMin[a], pt[a]);
                                    pMax[a] = std::max(pMax[a], pt[a]);
                                }
                            }
                        }
                        const float partMaxExtent = std::max({pMax[0] - pMin[0], pMax[1] - pMin[1], pMax[2] - pMin[2], 1e-4f});
                        const float desiredLocalVoxel = std::max((cluster.voxelSize * 0.58f) / partLocalScale, 1e-4f);
                        const uint32_t adaptivePartRes = std::clamp(
                            static_cast<uint32_t>(std::ceil(partMaxExtent / desiredLocalVoxel)),
                            options.partTargetResolution,
                            128u);

                        const uint64_t cacheKey =
                            (static_cast<uint64_t>(partPrimIdx) << 16u) | static_cast<uint64_t>(adaptivePartRes);
                        auto cached = partPrimToFineCluster.find(cacheKey);
                        uint32_t partClusterIdx = kMeshletStreamVoxelInvalidIndex;
                        if (cached != partPrimToFineCluster.end()) {
                            partClusterIdx = cached->second;
                        } else {
                            MeshletStreamVoxelCluster partCluster{};
                            if (voxelizeTrianglesTo4x4x4Bricks(
                                    *partTris, adaptivePartRes, effectivePartMat,
                                    state.voxelBricks, state.voxelAttributes, partCluster, materialContext)) {
                                partClusterIdx = static_cast<uint32_t>(state.voxelClusters.size());
                                state.voxelClusters.push_back(partCluster);
                            }
                            partPrimToFineCluster.emplace(cacheKey, partClusterIdx);
                        }
                        if (partClusterIdx != kMeshletStreamVoxelInvalidIndex) {
                            const float partEffectiveVoxelSize =
                                state.voxelClusters[partClusterIdx].voxelSize * partLocalScale;
                            if (partEffectiveVoxelSize < cluster.voxelSize * 0.85f) {
                                part.voxelClusterIndex = partClusterIdx;
                                part.flags |= kMeshletStreamAssemblyPartFlagVoxelProxy;
                            }
                        }
                    }
                }
            }
        }
    }

    if (wantStandaloneVoxels) {
        std::unordered_map<uint32_t, uint32_t> primToCluster;
        for (const MeshletStreamInstanceInfo& inst : state.instances) {
            if ((inst.visible & kMeshletStreamInstanceVisible) == 0u ||
                (inst.visible & kMeshletStreamInstanceAssemblyOwned) != 0u) {
                continue;
            }
            auto it = primToCluster.find(inst.primitiveIndex);
            uint32_t clusterIdx = kMeshletStreamVoxelInvalidIndex;
            if (it != primToCluster.end()) {
                clusterIdx = it->second;
            } else {
                const auto* primTris = getPrimitiveTriangles(inst.primitiveIndex);
                if (primTris == nullptr) { return false; }
                MeshletStreamVoxelCluster cluster{};
                if (voxelizeTrianglesTo4x4x4Bricks(
                        *primTris, options.targetResolution,
                        state.primitives[inst.primitiveIndex].materialIndex,
                        state.voxelBricks, state.voxelAttributes, cluster, materialContext)) {
                    clusterIdx = static_cast<uint32_t>(state.voxelClusters.size());
                    state.voxelClusters.push_back(cluster);
                }
                primToCluster.emplace(inst.primitiveIndex, clusterIdx);
            }
            if (clusterIdx == kMeshletStreamVoxelInvalidIndex) { continue; }
            MeshletStreamVoxelInstance vInst{};
            vInst.clusterIndex = clusterIdx;
            vInst.materialOverrideIndex = inst.materialIndex;
            vInst.flags = kMeshletStreamVoxelInstFlagVisible;
            for (int row = 0; row < 4; ++row) {
                vInst.currWorld0[row] = inst.worldMatrix[0 * 4 + row];
                vInst.currWorld1[row] = inst.worldMatrix[1 * 4 + row];
                vInst.currWorld2[row] = inst.worldMatrix[2 * 4 + row];
                vInst.currWorld3[row] = inst.worldMatrix[3 * 4 + row];
                vInst.prevWorld0[row] = vInst.currWorld0[row];
                vInst.prevWorld1[row] = vInst.currWorld1[row];
                vInst.prevWorld2[row] = vInst.currWorld2[row];
                vInst.prevWorld3[row] = vInst.currWorld3[row];
            }
            state.voxelInstances.push_back(vInst);
        }
    }

    return validateStreamVoxels(
        state.voxelClusters,
        state.voxelBricks,
        state.voxelAttributes,
        state.voxelInstances,
        state.assemblies,
        reason,
        state.assemblyParts);
}

bool finalizeStreamAssetBuild(std::ostream& stream, MeshletStreamBuildState& state, std::string& reason)
{
    if (state.primitives.empty() || state.pages.empty()) {
        reason = "scene contains no meshlet data suitable for streamasset";
        return false;
    }

    std::vector<uint32_t> terminalGroups;
    std::vector<uint32_t> terminalOffsets;
    if (!validateStreamTopology(state.primitives, state.groups, state.refinedGroups,
            terminalGroups, terminalOffsets, true, reason)) {
        return false;
    }

    if (state.instances.empty()) {
        for (uint32_t primitiveIndex = 0; primitiveIndex < state.primitives.size(); ++primitiveIndex) {
            MeshletStreamInstanceInfo instance;
            instance.primitiveIndex = primitiveIndex;
            instance.materialIndex = state.primitives[primitiveIndex].materialIndex;
            instance.visible = 1;
            copyMatrix(float4x4::Identity(), instance.worldMatrix);
            state.instances.push_back(instance);
        }
    }

    if (!alignStream(stream, kFileAlignment)) {
        reason = "streamasset directory alignment failed";
        return false;
    }
    state.header.primitiveOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.primitives) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset primitive directory write failed";
        return false;
    }
    state.header.instanceOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.instances) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset instance directory write failed";
        return false;
    }
    state.header.geometryOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.geometries) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset geometry directory write failed";
        return false;
    }
    state.header.lodLevelOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.lodLevels) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset LOD directory write failed";
        return false;
    }
    state.header.groupInfoOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.groups) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset group directory write failed";
        return false;
    }
    state.header.reservedClusterRefOffset = static_cast<uint64_t>(stream.tellp());
    state.header.reservedClusterRefCount = static_cast<uint32_t>(state.refinedGroups.size());
    if (!writeArray(stream, state.refinedGroups) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset cluster refinement directory write failed";
        return false;
    }
    state.header.nodeInfoOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.nodes) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset hierarchy node directory write failed";
        return false;
    }
    state.header.pageInfoOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.pages) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset page directory write failed";
        return false;
    }
    state.header.pageOffsetTableOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.pageOffsets) || !alignStream(stream, kFileAlignment)) {
        reason = "streamasset page offset table write failed";
        return false;
    }
    state.header.sourceDependencyPathOffset = static_cast<uint64_t>(stream.tellp());
    if (!writeArray(stream, state.sourceDependencyPaths)) {
        reason = "streamasset source dependency directory write failed";
        return false;
    }

    if (!state.assemblies.empty()) {
        if (!validateStreamAssemblies(
                state.primitives,
                state.instances,
                state.assemblies,
                state.assemblyParts,
                state.assemblyBoneInfluences,
                state.assemblyInstances,
                reason)) {
            return false;
        }
        if (!alignStream(stream, kFileAlignment)) {
            reason = "streamasset assembly directory alignment failed";
            return false;
        }
        MeshletStreamAssemblyDirectoryFooter footer{};
        std::memcpy(footer.magic, kMeshletStreamAssemblyFooterMagic.data(), kMeshletStreamAssemblyFooterMagic.size());
        footer.version = kMeshletStreamAssemblyFooterVersion;
        footer.sectionStartOffset = static_cast<uint64_t>(stream.tellp());

        footer.assemblyOffset = static_cast<uint64_t>(stream.tellp());
        footer.assemblyCount = static_cast<uint32_t>(state.assemblies.size());
        if (!writeArray(stream, state.assemblies) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset assembly descriptor directory write failed";
            return false;
        }

        footer.partOffset = static_cast<uint64_t>(stream.tellp());
        footer.partCount = static_cast<uint32_t>(state.assemblyParts.size());
        if (!writeArray(stream, state.assemblyParts) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset assembly part directory write failed";
            return false;
        }

        footer.boneInfluenceOffset = static_cast<uint64_t>(stream.tellp());
        footer.boneInfluenceCount = static_cast<uint32_t>(state.assemblyBoneInfluences.size());
        if (!writeArray(stream, state.assemblyBoneInfluences) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset assembly bone influence directory write failed";
            return false;
        }

        footer.instanceOffset = static_cast<uint64_t>(stream.tellp());
        footer.instanceCount = static_cast<uint32_t>(state.assemblyInstances.size());
        if (!writeArray(stream, state.assemblyInstances) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset assembly instance directory write failed";
            return false;
        }

        footer.endMagic = kMeshletStreamAssemblyFooterEndMagic;
        if (!writePod(stream, footer)) {
            reason = "streamasset assembly directory footer write failed";
            return false;
        }
    }

    if (!state.voxelClusters.empty()) {
        if (!validateStreamVoxels(
                state.voxelClusters,
                state.voxelBricks,
                state.voxelAttributes,
                state.voxelInstances,
                state.assemblies,
                reason)) {
            return false;
        }
        if (!alignStream(stream, kFileAlignment)) {
            reason = "streamasset voxel directory alignment failed";
            return false;
        }
        MeshletStreamVoxelDirectoryFooter vFooter{};
        std::memcpy(vFooter.magic, kMeshletStreamVoxelFooterMagic.data(), kMeshletStreamVoxelFooterMagic.size());
        vFooter.version = kMeshletStreamVoxelFooterVersion;
        vFooter.sectionStartOffset = static_cast<uint64_t>(stream.tellp());

        vFooter.clusterOffset = static_cast<uint64_t>(stream.tellp());
        vFooter.clusterCount = static_cast<uint32_t>(state.voxelClusters.size());
        if (!writeArray(stream, state.voxelClusters) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset voxel cluster directory write failed";
            return false;
        }

        vFooter.brickOffset = static_cast<uint64_t>(stream.tellp());
        vFooter.brickCount = static_cast<uint32_t>(state.voxelBricks.size());
        if (!writeArray(stream, state.voxelBricks) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset voxel brick directory write failed";
            return false;
        }

        vFooter.attributeOffset = static_cast<uint64_t>(stream.tellp());
        vFooter.attributeCount = static_cast<uint32_t>(state.voxelAttributes.size());
        if (!writeArray(stream, state.voxelAttributes) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset voxel attribute directory write failed";
            return false;
        }

        vFooter.instanceOffset = static_cast<uint64_t>(stream.tellp());
        vFooter.instanceCount = static_cast<uint32_t>(state.voxelInstances.size());
        if (!writeArray(stream, state.voxelInstances) || !alignStream(stream, kFileAlignment)) {
            reason = "streamasset voxel instance directory write failed";
            return false;
        }

        vFooter.endMagic = kMeshletStreamVoxelFooterEndMagic;
        if (!writePod(stream, vFooter)) {
            reason = "streamasset voxel directory footer write failed";
            return false;
        }
    }

    state.header.sourceDependencyCount = state.sourceDependencyCount;
    state.header.sourceDependencyPathByteCount =
        static_cast<uint32_t>(state.sourceDependencyPaths.size());
    state.header.primitiveCount = static_cast<uint32_t>(state.primitives.size());
    state.header.instanceCount = static_cast<uint32_t>(state.instances.size());
    state.header.geometryCount = static_cast<uint32_t>(state.geometries.size());
    state.header.lodLevelCount = static_cast<uint32_t>(state.lodLevels.size());
    state.header.groupCount = static_cast<uint32_t>(state.groups.size());
    state.header.nodeCount = static_cast<uint32_t>(state.nodes.size());
    state.header.pageCount = static_cast<uint32_t>(state.pages.size());
    state.header.fileSize = static_cast<uint64_t>(stream.tellp());
    stream.seekp(0);
    if (!writePod(stream, state.header)) {
        reason = "streamasset header patch write failed";
        return false;
    }
    return true;
}

bool validGltfIndex(int32_t index, size_t size)
{
    return index >= 0 && static_cast<size_t>(index) < size;
}

std::string lowerExtensionForStreamBuilder(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return extension;
}

bool streamBuilderSupportsRequiredExtension(std::string_view extension)
{
    return extension == "KHR_lights_punctual" ||
        extension == kExtensionNodeVisibility ||
        extension == "KHR_materials_diffuse_transmission" ||
        extension == "KHR_materials_emissive_strength" ||
        extension == "KHR_materials_ior" ||
        extension == "KHR_materials_transmission" ||
        extension == "KHR_materials_volume" ||
        extension == "KHR_mesh_quantization" ||
        extension == "KHR_texture_transform";
}

float3 makeFloat3ForStreamBuilder(const std::vector<double>& values, const float3& fallback)
{
    if (values.size() < 3) {
        return fallback;
    }
    return float3(
        static_cast<float>(values[0]),
        static_cast<float>(values[1]),
        static_cast<float>(values[2]));
}

float4 makeQuaternionForStreamBuilder(const std::vector<double>& values)
{
    if (values.size() < 4) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return float4(
        static_cast<float>(values[0]),
        static_cast<float>(values[1]),
        static_cast<float>(values[2]),
        static_cast<float>(values[3]));
}

float4x4 makeMatrixFromGltfForStreamBuilder(const std::vector<double>& values)
{
    if (values.size() != 16) {
        return float4x4::Identity();
    }

    float4x4 matrix;
    for (size_t index = 0; index < values.size(); ++index) {
        matrix.a[index] = static_cast<float>(values[index]);
    }
    return matrix;
}

bool readNodeVisibilityForStreamBuilder(const tinygltf::Node& node)
{
    const auto extension = node.extensions.find(kExtensionNodeVisibility);
    if (extension == node.extensions.end()) {
        return true;
    }

    const tinygltf::Value& value = extension->second;
    if (!value.IsObject() || !value.Has("visible") || !value.Get("visible").IsBool()) {
        return true;
    }
    return value.Get("visible").Get<bool>();
}

Bounds boundsFromPositionsForStreamBuilder(std::span<const float3> positions)
{
    Bounds bounds;
    for (const float3& position : positions) {
        bounds.include(position);
    }
    return bounds;
}

struct StreamglTFSource {
    struct MeshoptCompression {
        int32_t buffer = -1;
        uint64_t byteOffset = 0;
        uint64_t byteLength = 0;
        uint64_t count = 0;
        uint64_t stride = 0;
        std::string mode;
        std::string filter;

        bool valid() const { return buffer >= 0; }
    };

    tinygltf::Model model;
    nlohmann::json terrainRegions;
    std::filesystem::path directory;
    std::vector<uint64_t> bufferByteLengths;
    std::vector<std::string> externalBufferUris;
    std::vector<bool> nodeVisibility;
    std::vector<MeshoptCompression> meshoptCompressions;
    std::filesystem::path meshoptDecodeCacheDirectory;
    mutable std::vector<uint8_t> meshoptDecodeCacheReady;
    mutable size_t decodedMeshoptBufferView = std::numeric_limits<size_t>::max();
    mutable std::vector<uint8_t> decodedMeshoptBytes;
    MeshletStreamAssetOfflineBuildStats* stats = nullptr;
    bool rangeReadExternalBuffers = false;
};

std::filesystem::path pathFromUtf8ForStreamBuilder(std::string_view value)
{
#if defined(__cpp_char8_t)
    return std::filesystem::path(std::u8string(
        reinterpret_cast<const char8_t*>(value.data()),
        value.size()));
#else
    return std::filesystem::path(value);
#endif
}

bool addWithin(uint64_t lhs, uint64_t rhs, uint64_t limit, uint64_t& result)
{
    if (lhs > limit || rhs > limit - lhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

std::filesystem::path meshoptDecodedBufferViewPathForStreamBuilder(
    const StreamglTFSource& source,
    size_t bufferViewIndex)
{
    return source.meshoptDecodeCacheDirectory /
        ("buffer_view_" + std::to_string(bufferViewIndex) + ".bin");
}

void removeMeshoptDecodeCacheForStreamBuilder(const std::filesystem::path& outputPath)
{
    std::error_code removeError;
    std::filesystem::remove_all(meshoptDecodeCachePathFor(outputPath), removeError);
}

bool prepareMeshoptDecodeCacheForStreamBuilder(
    StreamglTFSource& source,
    const std::filesystem::path& outputPath,
    uint64_t sourceDependencyFingerprint,
    std::string& reason)
{
    if (std::none_of(
            source.meshoptCompressions.begin(),
            source.meshoptCompressions.end(),
            [](const StreamglTFSource::MeshoptCompression& compression) {
                return compression.valid();
            })) {
        return true;
    }

    source.meshoptDecodeCacheDirectory = meshoptDecodeCachePathFor(outputPath);
    source.meshoptDecodeCacheReady.assign(source.meshoptCompressions.size(), 0);
    const std::filesystem::path headerPath =
        source.meshoptDecodeCacheDirectory / "header.bin";

    bool cacheHeaderValid = false;
    {
        std::ifstream headerFile(headerPath, std::ios::binary);
        MeshoptDecodeCacheHeader header;
        if (headerFile && readPod(headerFile, header)) {
            cacheHeaderValid =
                std::memcmp(header.magic, kMeshoptDecodeCacheMagic.data(),
                    kMeshoptDecodeCacheMagic.size()) == 0 &&
                header.version == kMeshoptDecodeCacheVersion &&
                header.endian == kMeshletStreamEndian &&
                header.sourceDependencyFingerprint == sourceDependencyFingerprint &&
                header.bufferViewCount == source.model.bufferViews.size();
        }
    }

    if (!cacheHeaderValid) {
        std::error_code removeError;
        std::filesystem::remove_all(source.meshoptDecodeCacheDirectory, removeError);
        if (removeError) {
            reason = "streamasset builder cannot reset meshopt decode cache: " +
                removeError.message();
            return false;
        }
        std::error_code createError;
        std::filesystem::create_directories(source.meshoptDecodeCacheDirectory, createError);
        if (createError) {
            reason = "streamasset builder cannot create meshopt decode cache: " +
                createError.message();
            return false;
        }

        MeshoptDecodeCacheHeader header;
        std::memcpy(header.magic, kMeshoptDecodeCacheMagic.data(), kMeshoptDecodeCacheMagic.size());
        header.version = kMeshoptDecodeCacheVersion;
        header.endian = kMeshletStreamEndian;
        header.sourceDependencyFingerprint = sourceDependencyFingerprint;
        header.bufferViewCount = source.model.bufferViews.size();
        std::filesystem::path tempHeaderPath = headerPath;
        tempHeaderPath += ".tmp";
        std::ofstream headerFile(tempHeaderPath, std::ios::binary | std::ios::trunc);
        if (!headerFile || !writePod(headerFile, header)) {
            reason = "streamasset builder cannot write meshopt decode cache header";
            return false;
        }
        headerFile.close();
        if (!headerFile) {
            reason = "streamasset builder cannot close meshopt decode cache header";
            return false;
        }
        std::error_code renameError;
        if (!publishFileReplacingDestination(tempHeaderPath, headerPath, renameError)) {
            std::error_code cleanupError;
            std::filesystem::remove(tempHeaderPath, cleanupError);
            reason = "streamasset builder cannot publish meshopt decode cache header: " +
                renameError.message();
            return false;
        }
    }

    for (size_t bufferViewIndex = 0;
         bufferViewIndex < source.meshoptCompressions.size();
         ++bufferViewIndex) {
        if (!source.meshoptCompressions[bufferViewIndex].valid() ||
            bufferViewIndex >= source.model.bufferViews.size()) {
            continue;
        }
        std::error_code sizeError;
        const uint64_t cachedSize = std::filesystem::file_size(
            meshoptDecodedBufferViewPathForStreamBuilder(source, bufferViewIndex),
            sizeError);
        if (!sizeError && cachedSize == source.model.bufferViews[bufferViewIndex].byteLength) {
            source.meshoptDecodeCacheReady[bufferViewIndex] = 1;
        }
    }
    return true;
}

bool validMeshoptCompressionForStreamBuilder(
    const StreamglTFSource::MeshoptCompression& compression,
    uint64_t decodedByteLength)
{
    if (compression.stride == 0 ||
        compression.count > std::numeric_limits<uint64_t>::max() / compression.stride) {
        return false;
    }
    const bool attributeMode = compression.mode == "ATTRIBUTES";
    const bool triangleMode = compression.mode == "TRIANGLES";
    const bool indexMode = compression.mode == "INDICES";
    if ((!attributeMode && !triangleMode && !indexMode) ||
        (attributeMode && (compression.stride % 4u != 0 || compression.stride > 256u)) ||
        (triangleMode && compression.count % 3u != 0) ||
        ((triangleMode || indexMode) && compression.stride != 2u && compression.stride != 4u) ||
        decodedByteLength != compression.count * compression.stride) {
        return false;
    }

    if (triangleMode || indexMode) {
        return compression.filter.empty() || compression.filter == "NONE";
    }
    if (compression.filter.empty() || compression.filter == "NONE") {
        return true;
    }
    if (compression.filter == "OCTAHEDRAL") {
        return compression.stride == 4u || compression.stride == 8u;
    }
    if (compression.filter == "QUATERNION") {
        return compression.stride == 8u;
    }
    if (compression.filter == "EXPONENTIAL") {
        return compression.stride % 4u == 0;
    }
    if (compression.filter == "COLOR") {
        return compression.stride == 4u || compression.stride == 8u;
    }
    return false;
}

bool decodeMeshoptBufferViewForStreamBuilder(
    const StreamglTFSource& source,
    size_t bufferViewIndex,
    std::string& reason)
{
    const bool diskCacheEnabled = !source.meshoptDecodeCacheDirectory.empty();
    if (bufferViewIndex >= source.meshoptCompressions.size()) {
        reason = "streamasset builder meshopt bufferView metadata is missing";
        return false;
    }
    const StreamglTFSource::MeshoptCompression& compression =
        source.meshoptCompressions[bufferViewIndex];
    const uint64_t decodedByteLength = bufferViewIndex < source.model.bufferViews.size()
        ? source.model.bufferViews[bufferViewIndex].byteLength
        : 0;
    if (!compression.valid() ||
        !validGltfIndex(compression.buffer, source.model.buffers.size()) ||
        static_cast<size_t>(compression.buffer) >= source.bufferByteLengths.size() ||
        compression.byteLength == 0 || compression.count == 0 || compression.stride == 0 ||
        compression.byteOffset > source.bufferByteLengths[compression.buffer] ||
        compression.byteLength > source.bufferByteLengths[compression.buffer] - compression.byteOffset ||
        compression.byteLength > std::numeric_limits<size_t>::max() ||
        compression.count > std::numeric_limits<size_t>::max() / compression.stride ||
        !validMeshoptCompressionForStreamBuilder(compression, decodedByteLength)) {
        reason = "streamasset builder meshopt bufferView metadata is invalid";
        return false;
    }
    if (diskCacheEnabled &&
        bufferViewIndex < source.meshoptDecodeCacheReady.size() &&
        source.meshoptDecodeCacheReady[bufferViewIndex] != 0) {
        return true;
    }
    if (!diskCacheEnabled && source.decodedMeshoptBufferView == bufferViewIndex) {
        return true;
    }
    source.decodedMeshoptBufferView = std::numeric_limits<size_t>::max();
    source.decodedMeshoptBytes.clear();

    const tinygltf::Buffer& buffer = source.model.buffers[compression.buffer];
    std::vector<uint8_t> encoded(static_cast<size_t>(compression.byteLength));
    if (!source.rangeReadExternalBuffers || !buffer.data.empty()) {
        if (compression.byteOffset > buffer.data.size() ||
            compression.byteLength > buffer.data.size() - compression.byteOffset) {
            reason = "streamasset builder meshopt range exceeds loaded buffer data";
            return false;
        }
        std::memcpy(encoded.data(), buffer.data.data() + compression.byteOffset, encoded.size());
    } else {
        std::string decodedUri;
        if (!tinygltf::URIDecode(buffer.uri, &decodedUri, nullptr) || decodedUri.empty()) {
            reason = "streamasset builder failed to decode meshopt buffer URI";
            return false;
        }
        const std::filesystem::path bufferPath =
            source.directory / pathFromUtf8ForStreamBuilder(decodedUri);
        std::ifstream file(bufferPath, std::ios::binary);
        if (!file || compression.byteOffset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            reason = "streamasset builder cannot open or seek meshopt buffer: " + bufferPath.string();
            return false;
        }
        file.seekg(static_cast<std::streamoff>(compression.byteOffset));
        if (!file || encoded.size() > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            reason = "streamasset builder meshopt range exceeds stream read limits";
            return false;
        }
        file.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
        if (!file || static_cast<size_t>(file.gcount()) != encoded.size()) {
            reason = "streamasset builder failed to read meshopt buffer range: " + bufferPath.string();
            return false;
        }
        if (source.stats != nullptr) {
            source.stats->accessorRangeReadBytes = compression.byteLength >
                    std::numeric_limits<uint64_t>::max() - source.stats->accessorRangeReadBytes
                ? std::numeric_limits<uint64_t>::max()
                : source.stats->accessorRangeReadBytes + compression.byteLength;
            source.stats->maxAccessorRangeReadBytes = std::max(
                source.stats->maxAccessorRangeReadBytes,
                compression.byteLength);
            ++source.stats->accessorRangeReadCount;
        }
    }

    source.decodedMeshoptBytes.resize(static_cast<size_t>(compression.count * compression.stride));
    int decodeResult = -1;
    if (compression.mode == "ATTRIBUTES") {
        decodeResult = meshopt_decodeVertexBuffer(
            source.decodedMeshoptBytes.data(), compression.count, compression.stride,
            encoded.data(), encoded.size());
    } else if (compression.mode == "TRIANGLES") {
        decodeResult = meshopt_decodeIndexBuffer(
            source.decodedMeshoptBytes.data(), compression.count, compression.stride,
            encoded.data(), encoded.size());
    } else if (compression.mode == "INDICES") {
        decodeResult = meshopt_decodeIndexSequence(
            source.decodedMeshoptBytes.data(), compression.count, compression.stride,
            encoded.data(), encoded.size());
    }
    if (decodeResult != 0) {
        source.decodedMeshoptBytes.clear();
        reason = "streamasset builder meshopt bufferView decode failed";
        return false;
    }
    if (compression.filter == "OCTAHEDRAL") {
        meshopt_decodeFilterOct(source.decodedMeshoptBytes.data(), compression.count, compression.stride);
    } else if (compression.filter == "QUATERNION") {
        meshopt_decodeFilterQuat(source.decodedMeshoptBytes.data(), compression.count, compression.stride);
    } else if (compression.filter == "EXPONENTIAL") {
        meshopt_decodeFilterExp(source.decodedMeshoptBytes.data(), compression.count, compression.stride);
    } else if (compression.filter == "COLOR") {
        meshopt_decodeFilterColor(source.decodedMeshoptBytes.data(), compression.count, compression.stride);
    }

    if (diskCacheEnabled) {
        if (bufferViewIndex >= source.meshoptDecodeCacheReady.size() ||
            source.decodedMeshoptBytes.size() >
                static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            reason = "streamasset builder decoded meshopt bufferView exceeds cache limits";
            return false;
        }
        const std::filesystem::path cachePath =
            meshoptDecodedBufferViewPathForStreamBuilder(source, bufferViewIndex);
        std::filesystem::path tempPath = cachePath;
        tempPath += ".tmp";
        std::ofstream cacheFile(tempPath, std::ios::binary | std::ios::trunc);
        if (!cacheFile) {
            reason = "streamasset builder cannot open decoded meshopt cache file";
            return false;
        }
        cacheFile.write(
            reinterpret_cast<const char*>(source.decodedMeshoptBytes.data()),
            static_cast<std::streamsize>(source.decodedMeshoptBytes.size()));
        cacheFile.close();
        if (!cacheFile) {
            reason = "streamasset builder cannot write decoded meshopt cache file";
            return false;
        }
        std::error_code renameError;
        if (!publishFileReplacingDestination(tempPath, cachePath, renameError)) {
            std::error_code cleanupError;
            std::filesystem::remove(tempPath, cleanupError);
            reason = "streamasset builder cannot publish decoded meshopt cache file: " +
                renameError.message();
            return false;
        }
        source.meshoptDecodeCacheReady[bufferViewIndex] = 1;
        std::vector<uint8_t>().swap(source.decodedMeshoptBytes);
        return true;
    }
    source.decodedMeshoptBufferView = bufferViewIndex;
    return true;
}

bool readAccessorRangeForStreamBuilder(
    const StreamglTFSource& source,
    const tinygltf::Accessor& accessor,
    size_t elementByteSize,
    std::vector<uint8_t>& outBytes,
    size_t& outStride,
    std::string& reason)
{
    outBytes.clear();
    outStride = 0;
    if (accessor.sparse.isSparse) {
        reason = "streamasset builder does not support sparse accessors";
        return false;
    }
    if (!validGltfIndex(accessor.bufferView, source.model.bufferViews.size())) {
        reason = "streamasset builder accessor has an invalid bufferView";
        return false;
    }
    const tinygltf::BufferView& bufferView =
        source.model.bufferViews[static_cast<size_t>(accessor.bufferView)];
    const size_t bufferViewIndex = static_cast<size_t>(accessor.bufferView);
    const bool meshoptCompressed = bufferViewIndex < source.meshoptCompressions.size() &&
        source.meshoptCompressions[bufferViewIndex].valid();
    if (!meshoptCompressed &&
        (!validGltfIndex(bufferView.buffer, source.model.buffers.size()) ||
            static_cast<size_t>(bufferView.buffer) >= source.bufferByteLengths.size())) {
        reason = "streamasset builder bufferView has an invalid buffer";
        return false;
    }

    const int stride = accessor.ByteStride(bufferView);
    if (stride <= 0 || static_cast<size_t>(stride) < elementByteSize) {
        reason = "streamasset builder accessor has an invalid byte stride";
        return false;
    }
    if (accessor.count == 0) {
        reason = "streamasset builder accessor is empty";
        return false;
    }

    const uint64_t countMinusOne = static_cast<uint64_t>(accessor.count - 1u);
    if (countMinusOne > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(stride)) {
        reason = "streamasset builder accessor byte range overflows";
        return false;
    }
    const uint64_t stridedBytes = countMinusOne * static_cast<uint64_t>(stride);
    uint64_t rangeByteSize = 0;
    if (!addWithin(stridedBytes, elementByteSize, std::numeric_limits<uint64_t>::max(), rangeByteSize)) {
        reason = "streamasset builder accessor byte range overflows";
        return false;
    }
    if (meshoptCompressed) {
        if (!decodeMeshoptBufferViewForStreamBuilder(source, bufferViewIndex, reason)) {
            return false;
        }
        const uint64_t rangeOffset = accessor.byteOffset;
        const uint64_t decodedByteLength = bufferView.byteLength;
        if (rangeOffset > decodedByteLength ||
            rangeByteSize > decodedByteLength - rangeOffset ||
            rangeByteSize > std::numeric_limits<size_t>::max()) {
            reason = "streamasset builder accessor byte range exceeds decoded meshopt bufferView";
            return false;
        }
        outBytes.resize(static_cast<size_t>(rangeByteSize));
        if (!source.meshoptDecodeCacheDirectory.empty()) {
            if (rangeOffset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
                outBytes.size() > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
                reason = "streamasset builder decoded meshopt cache range exceeds stream limits";
                return false;
            }
            const std::filesystem::path cachePath =
                meshoptDecodedBufferViewPathForStreamBuilder(source, bufferViewIndex);
            std::ifstream cacheFile(cachePath, std::ios::binary);
            if (!cacheFile) {
                reason = "streamasset builder cannot open decoded meshopt cache file";
                return false;
            }
            cacheFile.seekg(static_cast<std::streamoff>(rangeOffset));
            cacheFile.read(
                reinterpret_cast<char*>(outBytes.data()),
                static_cast<std::streamsize>(outBytes.size()));
            if (!cacheFile || static_cast<size_t>(cacheFile.gcount()) != outBytes.size()) {
                reason = "streamasset builder cannot read decoded meshopt cache range";
                return false;
            }
        } else {
            if (decodedByteLength != source.decodedMeshoptBytes.size()) {
                reason = "streamasset builder decoded meshopt bufferView cache is invalid";
                return false;
            }
            std::memcpy(
                outBytes.data(),
                source.decodedMeshoptBytes.data() + rangeOffset,
                outBytes.size());
        }
        outStride = static_cast<size_t>(stride);
        return true;
    }
    uint64_t rangeOffset = 0;
    if (!addWithin(
            static_cast<uint64_t>(bufferView.byteOffset),
            static_cast<uint64_t>(accessor.byteOffset),
            std::numeric_limits<uint64_t>::max(),
            rangeOffset)) {
        reason = "streamasset builder accessor byte offset overflows";
        return false;
    }
    const uint64_t bufferByteLength = source.bufferByteLengths[static_cast<size_t>(bufferView.buffer)];
    if (rangeOffset > bufferByteLength || rangeByteSize > bufferByteLength - rangeOffset) {
        reason = "streamasset builder accessor byte range exceeds its buffer";
        return false;
    }
    uint64_t bufferViewEnd = 0;
    if (!addWithin(
            static_cast<uint64_t>(bufferView.byteOffset),
            static_cast<uint64_t>(bufferView.byteLength),
            std::numeric_limits<uint64_t>::max(),
            bufferViewEnd)) {
        reason = "streamasset builder bufferView byte range overflows";
        return false;
    }
    if (rangeOffset < bufferView.byteOffset ||
        rangeOffset > bufferViewEnd ||
        rangeByteSize > bufferViewEnd - rangeOffset) {
        reason = "streamasset builder accessor byte range exceeds its bufferView";
        return false;
    }
    if (rangeByteSize > std::numeric_limits<size_t>::max()) {
        reason = "streamasset builder accessor byte range exceeds host address space";
        return false;
    }

    outBytes.resize(static_cast<size_t>(rangeByteSize));
    const tinygltf::Buffer& buffer = source.model.buffers[static_cast<size_t>(bufferView.buffer)];
    if (!source.rangeReadExternalBuffers || !buffer.data.empty()) {
        if (rangeOffset > buffer.data.size() || rangeByteSize > buffer.data.size() - rangeOffset) {
            reason = "streamasset builder accessor byte range exceeds loaded buffer data";
            outBytes.clear();
            return false;
        }
        std::memcpy(outBytes.data(), buffer.data.data() + rangeOffset, outBytes.size());
    } else {
        std::string decodedUri;
        if (!tinygltf::URIDecode(buffer.uri, &decodedUri, nullptr) || decodedUri.empty()) {
            reason = "streamasset builder failed to decode external buffer URI";
            outBytes.clear();
            return false;
        }
        const std::filesystem::path bufferPath =
            source.directory / pathFromUtf8ForStreamBuilder(decodedUri);
        std::ifstream file(bufferPath, std::ios::binary);
        if (!file) {
            reason = "streamasset builder cannot open external buffer: " + bufferPath.string();
            outBytes.clear();
            return false;
        }
        if (rangeOffset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            reason = "streamasset builder external buffer offset exceeds stream limits";
            outBytes.clear();
            return false;
        }
        file.seekg(static_cast<std::streamoff>(rangeOffset));
        if (!file) {
            reason = "streamasset builder failed to seek external buffer: " + bufferPath.string();
            outBytes.clear();
            return false;
        }
        if (outBytes.size() > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            reason = "streamasset builder accessor range exceeds stream read limits";
            outBytes.clear();
            return false;
        }
        file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(outBytes.size()));
        if (!file || static_cast<size_t>(file.gcount()) != outBytes.size()) {
            reason = "streamasset builder failed to read accessor range from: " + bufferPath.string();
            outBytes.clear();
            return false;
        }
        if (source.stats != nullptr) {
            source.stats->accessorRangeReadBytes = rangeByteSize >
                    std::numeric_limits<uint64_t>::max() - source.stats->accessorRangeReadBytes
                ? std::numeric_limits<uint64_t>::max()
                : source.stats->accessorRangeReadBytes + rangeByteSize;
            source.stats->maxAccessorRangeReadBytes = std::max(
                source.stats->maxAccessorRangeReadBytes,
                rangeByteSize);
            ++source.stats->accessorRangeReadCount;
        }
    }

    outStride = static_cast<size_t>(stride);
    return true;
}

float readAccessorFloatComponentForStreamBuilder(
    const tinygltf::Accessor& accessor,
    const uint8_t* data)
{
    switch (accessor.componentType) {
    case TINYGLTF_COMPONENT_TYPE_BYTE: {
        int8_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? std::max(static_cast<float>(value) / 127.0f, -1.0f)
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE: {
        uint8_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? static_cast<float>(value) / 255.0f
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_SHORT: {
        int16_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? std::max(static_cast<float>(value) / 32767.0f, -1.0f)
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
        uint16_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? static_cast<float>(value) / 65535.0f
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_INT: {
        int32_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? std::max(static_cast<float>(static_cast<double>(value) / 2147483647.0), -1.0f)
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
        uint32_t value = 0;
        std::memcpy(&value, data, sizeof(value));
        return accessor.normalized
            ? static_cast<float>(static_cast<double>(value) / 4294967295.0)
            : static_cast<float>(value);
    }
    case TINYGLTF_COMPONENT_TYPE_FLOAT: {
        float value = 0.0f;
        std::memcpy(&value, data, sizeof(value));
        return value;
    }
    case TINYGLTF_COMPONENT_TYPE_DOUBLE: {
        double value = 0.0;
        std::memcpy(&value, data, sizeof(value));
        return static_cast<float>(value);
    }
    default:
        return 0.0f;
    }
}

std::vector<float4> readFloat4AccessorForStreamBuilder(
    const StreamglTFSource& source,
    const tinygltf::Accessor& accessor,
    std::string& reason)
{
    std::vector<float4> values;
    const int32_t componentSize = tinygltf::GetComponentSizeInBytes(accessor.componentType);
    if (accessor.type != TINYGLTF_TYPE_VEC4 || componentSize <= 0) {
        return values;
    }

    std::vector<uint8_t> bytes;
    size_t stride = 0;
    if (!readAccessorRangeForStreamBuilder(
            source,
            accessor,
            static_cast<size_t>(componentSize) * 4u,
            bytes,
            stride,
            reason)) {
        return values;
    }

    values.reserve(accessor.count);
    for (size_t index = 0; index < accessor.count; ++index) {
        const uint8_t* data = bytes.data() + stride * index;
        const size_t componentByteSize = static_cast<size_t>(componentSize);
        values.emplace_back(
            readAccessorFloatComponentForStreamBuilder(accessor, data),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize * 2u),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize * 3u));
    }
    return values;
}

std::vector<float3> readFloat3AccessorForStreamBuilder(
    const StreamglTFSource& source,
    const tinygltf::Accessor& accessor,
    std::string& reason)
{
    std::vector<float3> values;
    const int32_t componentSize = tinygltf::GetComponentSizeInBytes(accessor.componentType);
    if (accessor.type != TINYGLTF_TYPE_VEC3 || componentSize <= 0) {
        return values;
    }

    std::vector<uint8_t> bytes;
    size_t stride = 0;
    if (!readAccessorRangeForStreamBuilder(
            source,
            accessor,
            static_cast<size_t>(componentSize) * 3u,
            bytes,
            stride,
            reason)) {
        return values;
    }

    values.reserve(accessor.count);
    for (size_t index = 0; index < accessor.count; ++index) {
        const uint8_t* data = bytes.data() + stride * index;
        const size_t componentByteSize = static_cast<size_t>(componentSize);
        values.emplace_back(
            readAccessorFloatComponentForStreamBuilder(accessor, data),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize * 2u));
    }
    return values;
}

std::vector<float2> readFloat2AccessorForStreamBuilder(
    const StreamglTFSource& source,
    const tinygltf::Accessor& accessor,
    std::string& reason)
{
    std::vector<float2> values;
    const int32_t componentSize = tinygltf::GetComponentSizeInBytes(accessor.componentType);
    if (accessor.type != TINYGLTF_TYPE_VEC2 || componentSize <= 0) {
        return values;
    }

    std::vector<uint8_t> bytes;
    size_t stride = 0;
    if (!readAccessorRangeForStreamBuilder(
            source,
            accessor,
            static_cast<size_t>(componentSize) * 2u,
            bytes,
            stride,
            reason)) {
        return values;
    }

    values.reserve(accessor.count);
    for (size_t index = 0; index < accessor.count; ++index) {
        const uint8_t* data = bytes.data() + stride * index;
        const size_t componentByteSize = static_cast<size_t>(componentSize);
        values.emplace_back(
            readAccessorFloatComponentForStreamBuilder(accessor, data),
            readAccessorFloatComponentForStreamBuilder(accessor, data + componentByteSize));
    }
    return values;
}

std::vector<uint32_t> readIndexAccessorForStreamBuilder(
    const StreamglTFSource& source,
    const tinygltf::Accessor& accessor,
    std::string& reason)
{
    std::vector<uint32_t> indices;
    if (accessor.type != TINYGLTF_TYPE_SCALAR) {
        return indices;
    }

    size_t componentSize = 0;
    switch (accessor.componentType) {
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
        componentSize = sizeof(uint8_t);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
        componentSize = sizeof(uint16_t);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
        componentSize = sizeof(uint32_t);
        break;
    default:
        return indices;
    }

    std::vector<uint8_t> bytes;
    size_t stride = 0;
    if (!readAccessorRangeForStreamBuilder(source, accessor, componentSize, bytes, stride, reason)) {
        return indices;
    }

    indices.reserve(accessor.count);
    for (size_t index = 0; index < accessor.count; ++index) {
        const uint8_t* data = bytes.data() + stride * index;

        switch (accessor.componentType) {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
            indices.push_back(*data);
            break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            uint16_t value = 0;
            std::memcpy(&value, data, sizeof(value));
            indices.push_back(value);
            break;
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
            uint32_t value = 0;
            std::memcpy(&value, data, sizeof(value));
            indices.push_back(value);
            break;
        }
        default:
            break;
        }
    }
    return indices;
}

uint64_t triangleCountForStreamPrimitive(int32_t mode, uint64_t elementCount)
{
    switch (mode) {
    case TINYGLTF_MODE_TRIANGLES:
        return elementCount / 3u;
    case TINYGLTF_MODE_TRIANGLE_STRIP:
    case TINYGLTF_MODE_TRIANGLE_FAN:
        return elementCount >= 3u ? elementCount - 2u : 0u;
    default:
        return 0;
    }
}

std::vector<double> jsonNumberArrayForStreamBuilder(const nlohmann::json& value)
{
    std::vector<double> result;
    if (!value.is_array()) {
        return result;
    }
    result.reserve(value.size());
    for (const nlohmann::json& component : value) {
        if (!component.is_number()) {
            result.clear();
            return result;
        }
        result.push_back(component.get<double>());
    }
    return result;
}

std::vector<int> jsonIntArrayForStreamBuilder(const nlohmann::json& value)
{
    std::vector<int> result;
    if (!value.is_array()) {
        return result;
    }
    result.reserve(value.size());
    for (const nlohmann::json& component : value) {
        if (!component.is_number_integer()) {
            result.clear();
            return result;
        }
        result.push_back(component.get<int>());
    }
    return result;
}

int accessorTypeForStreamBuilder(std::string_view type)
{
    if (type == "SCALAR") {
        return TINYGLTF_TYPE_SCALAR;
    }
    if (type == "VEC2") {
        return TINYGLTF_TYPE_VEC2;
    }
    if (type == "VEC3") {
        return TINYGLTF_TYPE_VEC3;
    }
    if (type == "VEC4") {
        return TINYGLTF_TYPE_VEC4;
    }
    if (type == "MAT2") {
        return TINYGLTF_TYPE_MAT2;
    }
    if (type == "MAT3") {
        return TINYGLTF_TYPE_MAT3;
    }
    if (type == "MAT4") {
        return TINYGLTF_TYPE_MAT4;
    }
    return -1;
}

bool isDataUriForStreamBuilder(std::string_view uri)
{
    return uri.size() >= 5 &&
        std::tolower(static_cast<unsigned char>(uri[0])) == 'd' &&
        std::tolower(static_cast<unsigned char>(uri[1])) == 'a' &&
        std::tolower(static_cast<unsigned char>(uri[2])) == 't' &&
        std::tolower(static_cast<unsigned char>(uri[3])) == 'a' &&
        uri[4] == ':';
}

void appendFingerprintBytes(uint64_t& fingerprint, std::string_view bytes)
{
    constexpr uint64_t kFnvPrime = 1099511628211ull;
    for (const unsigned char byte : bytes) {
        fingerprint ^= byte;
        fingerprint *= kFnvPrime;
    }
}

void appendFingerprintUint64(uint64_t& fingerprint, uint64_t value)
{
    std::array<char, sizeof(value)> bytes{};
    for (size_t byteIndex = 0; byteIndex < bytes.size(); ++byteIndex) {
        bytes[byteIndex] = static_cast<char>((value >> (byteIndex * 8u)) & 0xffu);
    }
    appendFingerprintBytes(fingerprint, std::string_view(bytes.data(), bytes.size()));
}

bool appendFileMetadataFingerprint(
    uint64_t& fingerprint,
    const std::filesystem::path& path)
{
    std::error_code sizeError;
    const uint64_t byteSize = std::filesystem::file_size(path, sizeError);
    std::error_code timeError;
    const auto writeTime = std::filesystem::last_write_time(path, timeError);
    if (sizeError || timeError) {
        return false;
    }
    appendFingerprintUint64(fingerprint, byteSize);
    appendFingerprintUint64(
        fingerprint,
        static_cast<uint64_t>(writeTime.time_since_epoch().count()));
    return true;
}

template <typename UriRange>
uint64_t sourceDependencyFingerprintFor(
    const std::filesystem::path& sourcePath,
    const UriRange& externalBufferUris)
{
    constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ull;
    uint64_t fingerprint = kFnvOffsetBasis;
    if (!appendFileMetadataFingerprint(fingerprint, sourcePath)) {
        return 0;
    }
    appendFingerprintUint64(fingerprint, static_cast<uint64_t>(externalBufferUris.size()));
    for (const auto& uriValue : externalBufferUris) {
        const std::string_view decodedUri(uriValue);
        if (decodedUri.empty()) {
            return 0;
        }
        appendFingerprintUint64(fingerprint, static_cast<uint64_t>(decodedUri.size()));
        appendFingerprintBytes(fingerprint, decodedUri);
        if (!appendFileMetadataFingerprint(
                fingerprint,
                sourcePath.parent_path() / pathFromUtf8ForStreamBuilder(decodedUri))) {
            return 0;
        }
    }
    return fingerprint == 0 ? 1 : fingerprint;
}

bool setStreamSourceDependencies(
    MeshletStreamBuildState& state,
    const std::vector<std::string>& externalBufferUris,
    std::string& reason)
{
    if (externalBufferUris.size() > std::numeric_limits<uint32_t>::max()) {
        reason = "streamasset source dependency count exceeds the format limit";
        return false;
    }
    state.sourceDependencyPaths.clear();
    state.sourceDependencyCount = static_cast<uint32_t>(externalBufferUris.size());
    for (const std::string& uri : externalBufferUris) {
        if (uri.empty() ||
            uri.find('\0') != std::string::npos ||
            uri.size() >= std::numeric_limits<uint32_t>::max() ||
            state.sourceDependencyPaths.size() >
                std::numeric_limits<uint32_t>::max() - uri.size() - 1u) {
            reason = "streamasset source dependency path directory exceeds the format limit";
            return false;
        }
        state.sourceDependencyPaths.insert(
            state.sourceDependencyPaths.end(),
            uri.begin(),
            uri.end());
        state.sourceDependencyPaths.push_back('\0');
    }
    return true;
}

bool loadSourceDependencyUris(
    const std::filesystem::path& sourcePath,
    std::vector<std::string>& externalBufferUris,
    std::string& reason)
{
    externalBufferUris.clear();
    if (lowerExtensionForStreamBuilder(sourcePath) != ".gltf") {
        return true;
    }

    std::ifstream file(sourcePath, std::ios::binary);
    if (!file) {
        reason = "streamasset builder cannot open glTF dependency metadata";
        return false;
    }
    try {
        nlohmann::json root;
        file >> root;
        const nlohmann::json buffers = root.value("buffers", nlohmann::json::array());
        if (!buffers.is_array()) {
            reason = "streamasset builder glTF buffers are invalid";
            return false;
        }
        for (const nlohmann::json& bufferJson : buffers) {
            if (!bufferJson.is_object()) {
                reason = "streamasset builder glTF buffer entry is invalid";
                return false;
            }
            const std::string uri = bufferJson.value("uri", std::string{});
            if (uri.empty() || isDataUriForStreamBuilder(uri)) {
                continue;
            }
            std::string decodedUri;
            if (!tinygltf::URIDecode(uri, &decodedUri, nullptr) || decodedUri.empty()) {
                reason = "streamasset builder failed to decode external buffer URI";
                return false;
            }
            externalBufferUris.push_back(std::move(decodedUri));
        }
    } catch (const std::exception& exception) {
        reason = "streamasset builder failed to parse glTF dependency metadata: ";
        reason += exception.what();
        return false;
    }
    return true;
}

bool loadExternalGltfMetadataForStreamAssetBuilder(
    const std::filesystem::path& sourcePath,
    StreamglTFSource& source,
    bool& applicable,
    std::string& reason)
{
    applicable = false;
    std::ifstream file(sourcePath, std::ios::binary);
    if (!file) {
        reason = "streamasset builder cannot open glTF metadata";
        return false;
    }

    nlohmann::json root;
    try {
        file >> root;
        if (!root.is_object()) {
            reason = "streamasset builder glTF root is not an object";
            return false;
        }

        const nlohmann::json buffers = root.value("buffers", nlohmann::json::array());
        if (!buffers.is_array() || buffers.empty()) {
            reason = "streamasset builder glTF has no buffers";
            return false;
        }
        bool hasExternalBuffer = false;
        for (const nlohmann::json& bufferJson : buffers) {
            if (!bufferJson.is_object()) {
                reason = "streamasset builder glTF buffer entry is invalid";
                return false;
            }
            const std::string uri = bufferJson.value("uri", std::string{});
            if (isDataUriForStreamBuilder(uri)) {
                return true;
            }
            hasExternalBuffer = hasExternalBuffer || !uri.empty();
        }
        if (!hasExternalBuffer) {
            return true;
        }
        applicable = true;

        source = {};
        source.directory = sourcePath.parent_path();
        source.rangeReadExternalBuffers = true;
        if (const auto extras = root.find("extras"); extras != root.end() && extras->is_object()) {
            if (const auto regions = extras->find("metallicTerrainRegions"); regions != extras->end()) {
                source.terrainRegions = *regions;
            }
        }
        glTFInstanceExpansion expansion;
        if (!detail::expandGltfGpuInstances(root, source.directory, expansion, reason)) { return false; }
        tinygltf::Model& model = source.model;
        model.defaultScene = root.value("scene", -1);

        const nlohmann::json extensionsRequired =
            root.value("extensionsRequired", nlohmann::json::array());
        if (extensionsRequired.is_array()) {
            for (const nlohmann::json& extension : extensionsRequired) {
                if (extension.is_string()) {
                    model.extensionsRequired.push_back(extension.get<std::string>());
                }
            }
        }

        model.buffers.reserve(buffers.size());
        source.bufferByteLengths.reserve(buffers.size());
        for (const nlohmann::json& bufferJson : buffers) {
            if (!bufferJson.contains("byteLength") || !bufferJson["byteLength"].is_number_unsigned()) {
                reason = "streamasset builder glTF buffer byteLength is missing or invalid";
                return false;
            }
            const uint64_t byteLength = bufferJson["byteLength"].get<uint64_t>();
            tinygltf::Buffer buffer;
            buffer.name = bufferJson.value("name", std::string{});
            buffer.uri = bufferJson.value("uri", std::string{});
            source.bufferByteLengths.push_back(byteLength);

            if (buffer.uri.empty()) {
                model.buffers.push_back(std::move(buffer));
                continue;
            }

            std::string decodedUri;
            if (!tinygltf::URIDecode(buffer.uri, &decodedUri, nullptr) || decodedUri.empty()) {
                reason = "streamasset builder failed to decode external buffer URI";
                return false;
            }
            const std::filesystem::path bufferPath =
                source.directory / pathFromUtf8ForStreamBuilder(decodedUri);
            std::error_code sizeError;
            const uint64_t actualByteLength = std::filesystem::file_size(bufferPath, sizeError);
            if (sizeError) {
                reason = "streamasset builder cannot stat external buffer: " + bufferPath.string();
                return false;
            }
            if (actualByteLength < byteLength) {
                reason = "streamasset builder external buffer is smaller than its declared byteLength: " +
                    bufferPath.string();
                return false;
            }
            model.buffers.push_back(std::move(buffer));
            source.externalBufferUris.push_back(std::move(decodedUri));
        }

        const nlohmann::json bufferViews = root.value("bufferViews", nlohmann::json::array());
        if (!bufferViews.is_array()) {
            reason = "streamasset builder glTF bufferViews is invalid";
            return false;
        }
        model.bufferViews.reserve(bufferViews.size());
        source.meshoptCompressions.reserve(bufferViews.size());
        for (const nlohmann::json& viewJson : bufferViews) {
            tinygltf::BufferView view;
            view.name = viewJson.value("name", std::string{});
            view.buffer = viewJson.value("buffer", -1);
            view.byteOffset = viewJson.value("byteOffset", size_t{0});
            view.byteLength = viewJson.value("byteLength", size_t{0});
            view.byteStride = viewJson.value("byteStride", size_t{0});
            view.target = viewJson.value("target", 0);
            StreamglTFSource::MeshoptCompression meshoptCompression;
            const auto extensions = viewJson.find("extensions");
            if (extensions != viewJson.end() && extensions->is_object()) {
                const auto meshopt = extensions->find("EXT_meshopt_compression");
                if (meshopt != extensions->end()) {
                    if (!meshopt->is_object() ||
                        !meshopt->contains("buffer") || !(*meshopt)["buffer"].is_number_integer() ||
                        !meshopt->contains("byteLength") || !(*meshopt)["byteLength"].is_number_unsigned() ||
                        !meshopt->contains("count") || !(*meshopt)["count"].is_number_unsigned() ||
                        !meshopt->contains("byteStride") || !(*meshopt)["byteStride"].is_number_unsigned() ||
                        !meshopt->contains("mode") || !(*meshopt)["mode"].is_string()) {
                        reason = "streamasset builder meshopt bufferView extension is invalid";
                        return false;
                    }
                    meshoptCompression.buffer = (*meshopt)["buffer"].get<int32_t>();
                    meshoptCompression.byteOffset = meshopt->value("byteOffset", uint64_t{0});
                    meshoptCompression.byteLength = (*meshopt)["byteLength"].get<uint64_t>();
                    meshoptCompression.count = (*meshopt)["count"].get<uint64_t>();
                    meshoptCompression.stride = (*meshopt)["byteStride"].get<uint64_t>();
                    meshoptCompression.mode = (*meshopt)["mode"].get<std::string>();
                    meshoptCompression.filter = meshopt->value("filter", std::string{"NONE"});
                    if (meshoptCompression.stride > std::numeric_limits<size_t>::max() ||
                        (view.byteStride != 0 && view.byteStride != meshoptCompression.stride)) {
                        reason = "streamasset builder meshopt bufferView stride is invalid";
                        return false;
                    }
                    view.byteStride = static_cast<size_t>(meshoptCompression.stride);
                }
            }
            model.bufferViews.push_back(std::move(view));
            source.meshoptCompressions.push_back(std::move(meshoptCompression));
        }

        for (size_t viewIndex = 0; viewIndex < model.bufferViews.size(); ++viewIndex) {
            const tinygltf::BufferView& view = model.bufferViews[viewIndex];
            if (!validGltfIndex(view.buffer, model.buffers.size()) ||
                static_cast<size_t>(view.buffer) >= source.bufferByteLengths.size()) {
                reason = "streamasset builder bufferView has an invalid logical buffer";
                return false;
            }
            const uint64_t logicalBufferByteLength =
                source.bufferByteLengths[static_cast<size_t>(view.buffer)];
            if (view.byteOffset > logicalBufferByteLength ||
                view.byteLength > logicalBufferByteLength - view.byteOffset) {
                reason = "streamasset builder bufferView exceeds its logical buffer";
                return false;
            }

            const StreamglTFSource::MeshoptCompression& compression =
                source.meshoptCompressions[viewIndex];
            if (model.buffers[static_cast<size_t>(view.buffer)].uri.empty() &&
                !compression.valid()) {
                reason = "streamasset builder virtual logical bufferView is missing "
                    "EXT_meshopt_compression";
                return false;
            }
            if (compression.valid() &&
                (!validGltfIndex(compression.buffer, model.buffers.size()) ||
                    static_cast<size_t>(compression.buffer) >= source.bufferByteLengths.size() ||
                    model.buffers[static_cast<size_t>(compression.buffer)].uri.empty())) {
                reason = "streamasset builder meshopt bufferView has no external source buffer";
                return false;
            }
        }

        const nlohmann::json accessors = root.value("accessors", nlohmann::json::array());
        if (!accessors.is_array()) {
            reason = "streamasset builder glTF accessors is invalid";
            return false;
        }
        model.accessors.reserve(accessors.size());
        for (const nlohmann::json& accessorJson : accessors) {
            tinygltf::Accessor accessor;
            accessor.name = accessorJson.value("name", std::string{});
            accessor.bufferView = accessorJson.value("bufferView", -1);
            accessor.byteOffset = accessorJson.value("byteOffset", size_t{0});
            accessor.normalized = accessorJson.value("normalized", false);
            accessor.componentType = accessorJson.value("componentType", -1);
            accessor.count = accessorJson.value("count", size_t{0});
            accessor.type = accessorTypeForStreamBuilder(accessorJson.value("type", std::string{}));
            accessor.minValues = jsonNumberArrayForStreamBuilder(
                accessorJson.value("min", nlohmann::json::array()));
            accessor.maxValues = jsonNumberArrayForStreamBuilder(
                accessorJson.value("max", nlohmann::json::array()));
            accessor.sparse.isSparse = accessorJson.contains("sparse");
            model.accessors.push_back(std::move(accessor));
        }

        const nlohmann::json meshes = root.value("meshes", nlohmann::json::array());
        if (!meshes.is_array()) {
            reason = "streamasset builder glTF meshes is invalid";
            return false;
        }
        model.meshes.reserve(meshes.size());
        for (const nlohmann::json& meshJson : meshes) {
            tinygltf::Mesh mesh;
            mesh.name = meshJson.value("name", std::string{});
            const nlohmann::json primitives = meshJson.value("primitives", nlohmann::json::array());
            if (!primitives.is_array()) {
                reason = "streamasset builder glTF mesh primitives is invalid";
                return false;
            }
            mesh.primitives.reserve(primitives.size());
            for (const nlohmann::json& primitiveJson : primitives) {
                tinygltf::Primitive primitive;
                primitive.material = primitiveJson.value("material", -1);
                primitive.indices = primitiveJson.value("indices", -1);
                primitive.mode = primitiveJson.value("mode", TINYGLTF_MODE_TRIANGLES);
                primitive.targets = primitiveJson.value("targets", decltype(primitive.targets){});
                if (const auto extras = primitiveJson.find("extras"); extras != primitiveJson.end()) {
                    const auto lock = extras->find(kMeshletLODBoundaryLockExtra);
                    if (lock != extras->end() && lock->is_boolean() && lock->get<bool>()) {
                        primitive.extras = tinygltf::Value(tinygltf::Value::Object{
                            {kMeshletLODBoundaryLockExtra, tinygltf::Value(true)}});
                    }
                }
                const nlohmann::json attributes =
                    primitiveJson.value("attributes", nlohmann::json::object());
                if (!attributes.is_object()) {
                    reason = "streamasset builder glTF primitive attributes is invalid";
                    return false;
                }
                for (const auto& [name, accessorIndex] : attributes.items()) {
                    if (!accessorIndex.is_number_integer()) {
                        reason = "streamasset builder glTF attribute accessor is not an integer";
                        return false;
                    }
                    primitive.attributes[name] = accessorIndex.get<int>();
                }
                mesh.primitives.push_back(std::move(primitive));
            }
            model.meshes.push_back(std::move(mesh));
        }

        const nlohmann::json nodes = root.value("nodes", nlohmann::json::array());
        if (!nodes.is_array()) {
            reason = "streamasset builder glTF nodes is invalid";
            return false;
        }
        model.nodes.reserve(nodes.size());
        source.nodeVisibility.reserve(nodes.size());
        for (const nlohmann::json& nodeJson : nodes) {
            tinygltf::Node node;
            node.name = nodeJson.value("name", std::string{});
            node.mesh = nodeJson.value("mesh", -1);
            node.children = jsonIntArrayForStreamBuilder(
                nodeJson.value("children", nlohmann::json::array()));
            node.rotation = jsonNumberArrayForStreamBuilder(
                nodeJson.value("rotation", nlohmann::json::array()));
            node.scale = jsonNumberArrayForStreamBuilder(
                nodeJson.value("scale", nlohmann::json::array()));
            node.translation = jsonNumberArrayForStreamBuilder(
                nodeJson.value("translation", nlohmann::json::array()));
            node.matrix = jsonNumberArrayForStreamBuilder(
                nodeJson.value("matrix", nlohmann::json::array()));

            bool visible = true;
            const auto extensions = nodeJson.find("extensions");
            if (extensions != nodeJson.end() && extensions->is_object()) {
                const auto visibility = extensions->find(kExtensionNodeVisibility);
                if (visibility != extensions->end() && visibility->is_object()) {
                    const auto visibleValue = visibility->find("visible");
                    if (visibleValue != visibility->end() && visibleValue->is_boolean()) {
                        visible = visibleValue->get<bool>();
                    }
                }
            }
            model.nodes.push_back(std::move(node));
            source.nodeVisibility.push_back(visible);
        }

        const nlohmann::json scenes = root.value("scenes", nlohmann::json::array());
        if (!scenes.is_array()) {
            reason = "streamasset builder glTF scenes is invalid";
            return false;
        }
        model.scenes.reserve(scenes.size());
        for (const nlohmann::json& sceneJson : scenes) {
            tinygltf::Scene scene;
            scene.name = sceneJson.value("name", std::string{});
            scene.nodes = jsonIntArrayForStreamBuilder(
                sceneJson.value("nodes", nlohmann::json::array()));
            model.scenes.push_back(std::move(scene));
        }

        const nlohmann::json samplers = root.value("samplers", nlohmann::json::array());
        if (samplers.is_array()) {
            model.samplers.reserve(samplers.size());
            for (const nlohmann::json& samplerJson : samplers) {
                tinygltf::Sampler sampler;
                if (samplerJson.is_object()) {
                    sampler.wrapS = samplerJson.value("wrapS", TINYGLTF_TEXTURE_WRAP_REPEAT);
                    sampler.wrapT = samplerJson.value("wrapT", TINYGLTF_TEXTURE_WRAP_REPEAT);
                }
                model.samplers.push_back(std::move(sampler));
            }
        }

        const nlohmann::json images = root.value("images", nlohmann::json::array());
        if (images.is_array()) {
            model.images.reserve(images.size());
            for (const nlohmann::json& imageJson : images) {
                tinygltf::Image image;
                if (imageJson.is_object()) {
                    image.name = imageJson.value("name", std::string{});
                    image.uri = imageJson.value("uri", std::string{});
                    image.mimeType = imageJson.value("mimeType", std::string{});
                    image.bufferView = imageJson.value("bufferView", -1);
                }
                model.images.push_back(std::move(image));
            }
        }

        const nlohmann::json textures = root.value("textures", nlohmann::json::array());
        if (textures.is_array()) {
            model.textures.reserve(textures.size());
            for (const nlohmann::json& texJson : textures) {
                tinygltf::Texture tex;
                if (texJson.is_object()) {
                    tex.name = texJson.value("name", std::string{});
                    tex.source = texJson.value("source", -1);
                    tex.sampler = texJson.value("sampler", -1);
                }
                model.textures.push_back(std::move(tex));
            }
        }

        const nlohmann::json materials = root.value("materials", nlohmann::json::array());
        if (materials.is_array()) {
            model.materials.reserve(materials.size());
            for (const nlohmann::json& matJson : materials) {
                tinygltf::Material mat;
                if (matJson.is_object()) {
                    mat.name = matJson.value("name", std::string{});
                    mat.doubleSided = matJson.value("doubleSided", false);
                    mat.alphaMode = matJson.value("alphaMode", std::string{"OPAQUE"});
                    mat.alphaCutoff = matJson.value("alphaCutoff", 0.5);
                    const auto pbrIt = matJson.find("pbrMetallicRoughness");
                    if (pbrIt != matJson.end() && pbrIt->is_object()) {
                        const auto bctIt = pbrIt->find("baseColorTexture");
                        if (bctIt != pbrIt->end() && bctIt->is_object()) {
                            mat.pbrMetallicRoughness.baseColorTexture.index = bctIt->value("index", -1);
                            mat.pbrMetallicRoughness.baseColorTexture.texCoord = bctIt->value("texCoord", 0);
                            const auto extIt = bctIt->find("extensions");
                            if (extIt != bctIt->end() && extIt->is_object()) {
                                const auto xfIt = extIt->find("KHR_texture_transform");
                                if (xfIt != extIt->end() && xfIt->is_object()) {
                                    tinygltf::Value::Object xfObj;
                                    auto copyVec2 = [&](const char* key) {
                                        const auto it = xfIt->find(key);
                                        if (it != xfIt->end() && it->is_array() && it->size() >= 2u &&
                                            (*it)[0].is_number() && (*it)[1].is_number()) {
                                            xfObj[key] = tinygltf::Value(tinygltf::Value::Array{
                                                tinygltf::Value((*it)[0].get<double>()),
                                                tinygltf::Value((*it)[1].get<double>()),
                                            });
                                        }
                                    };
                                    copyVec2("offset");
                                    copyVec2("scale");
                                    if (const auto rotIt = xfIt->find("rotation");
                                        rotIt != xfIt->end() && rotIt->is_number()) {
                                        xfObj["rotation"] = tinygltf::Value(rotIt->get<double>());
                                    }
                                    mat.pbrMetallicRoughness.baseColorTexture.extensions["KHR_texture_transform"] =
                                        tinygltf::Value(std::move(xfObj));
                                }
                            }
                        }
                    }
                }
                model.materials.push_back(std::move(mat));
            }
        }
    } catch (const std::exception& exception) {
        reason = "streamasset builder failed to parse glTF metadata: ";
        reason += exception.what();
        return false;
    }
    return true;
}

bool loadGltfModelForStreamAssetBuilder(
    const std::filesystem::path& sourcePath,
    StreamglTFSource& source,
    std::string& reason)
{
    if (lowerExtensionForStreamBuilder(sourcePath) == ".gltf") {
        bool externalMetadataApplicable = false;
        if (!loadExternalGltfMetadataForStreamAssetBuilder(
                sourcePath,
                source,
                externalMetadataApplicable,
                reason)) {
            return false;
        }
        if (externalMetadataApplicable) {
            for (const std::string& extension : source.model.extensionsRequired) {
                if (extension != "EXT_meshopt_compression" &&
                    !streamBuilderSupportsRequiredExtension(extension)) {
                    reason = "Required extension unsupported by meshstream builder: " + extension;
                    return false;
                }
            }
            return true;
        }
    }

    source = {};
    source.directory = sourcePath.parent_path();
    tinygltf::TinyGLTF loader;
    loader.SetImagesAsIs(true);
    loader.SetMaxExternalFileSize(static_cast<size_t>(-1));
    loader.SetImageLoader(
        [](tinygltf::Image* image,
           const int,
           std::string*,
           std::string*,
           int,
           int,
           const unsigned char*,
           int,
           void*) {
            if (image != nullptr) {
                image->image.clear();
                image->width = 0;
                image->height = 0;
                image->component = 0;
                image->bits = 8;
                image->pixel_type = TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE;
            }
            return true;
        },
        nullptr);

    std::string error;
    std::string warning;
    const std::string filenameString = sourcePath.string();
    const bool ok = lowerExtensionForStreamBuilder(sourcePath) == ".glb"
        ? loader.LoadBinaryFromFile(&source.model, &error, &warning, filenameString)
        : loader.LoadASCIIFromFile(&source.model, &error, &warning, filenameString);
    if (!ok) {
        reason = error.empty() ? "tinygltf failed to load streamasset source" : error;
        if (!warning.empty()) {
            reason += " warning: " + warning;
        }
        return false;
    }

    source.bufferByteLengths.reserve(source.model.buffers.size());
    for (const tinygltf::Buffer& buffer : source.model.buffers) {
        source.bufferByteLengths.push_back(buffer.data.size());
    }
    if (!loadSourceDependencyUris(sourcePath, source.externalBufferUris, reason)) {
        return false;
    }
    source.nodeVisibility.reserve(source.model.nodes.size());
    for (const tinygltf::Node& node : source.model.nodes) {
        source.nodeVisibility.push_back(readNodeVisibilityForStreamBuilder(node));
    }

    for (const std::string& extension : source.model.extensionsRequired) {
        if (!streamBuilderSupportsRequiredExtension(extension)) {
            reason = "Required extension unsupported by meshstream builder: " + extension;
            return false;
        }
    }
    return true;
}

bool cookVoxelIsIdentityUVTransform(const std::array<float, 6>& xf)
{
    return std::abs(xf[0] - 1.0f) < 1e-5f &&
        std::abs(xf[1]) < 1e-5f &&
        std::abs(xf[2]) < 1e-5f &&
        std::abs(xf[3]) < 1e-5f &&
        std::abs(xf[4] - 1.0f) < 1e-5f &&
        std::abs(xf[5]) < 1e-5f;
}

bool decodeCookVoxelImageFromFile(const std::filesystem::path& path, CookVoxelTextureImage& outImage)
{
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* decoded = stbi_load(path.string().c_str(), &width, &height, &channels, 4);
    if (decoded == nullptr || width <= 0 || height <= 0) {
        if (decoded != nullptr) { stbi_image_free(decoded); }
        return false;
    }
    outImage.width = static_cast<uint32_t>(width);
    outImage.height = static_cast<uint32_t>(height);
    const size_t byteSize = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    outImage.rgba0.assign(decoded, decoded + byteSize);
    stbi_image_free(decoded);
    buildCookVoxelTextureMip(outImage);
    return true;
}

bool decodeCookVoxelImageFromMemory(std::span<const uint8_t> encoded, CookVoxelTextureImage& outImage)
{
    if (encoded.empty() || encoded.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* decoded = stbi_load_from_memory(
        encoded.data(), static_cast<int>(encoded.size()), &width, &height, &channels, 4);
    if (decoded == nullptr || width <= 0 || height <= 0) {
        if (decoded != nullptr) { stbi_image_free(decoded); }
        return false;
    }
    outImage.width = static_cast<uint32_t>(width);
    outImage.height = static_cast<uint32_t>(height);
    const size_t byteSize = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    outImage.rgba0.assign(decoded, decoded + byteSize);
    stbi_image_free(decoded);
    buildCookVoxelTextureMip(outImage);
    return true;
}

CookVoxelMaterialContext buildCookVoxelMaterialContextFromScene(
    const Scene& scene,
    const std::filesystem::path& sourcePath)
{
    CookVoxelMaterialContext ctx;
    const auto& mats = scene.materials();
    const auto& textures = scene.textures();
    const auto& images = scene.images();
    const std::filesystem::path baseDir = sourcePath.parent_path();

    ctx.materials.resize(mats.size());
    ctx.images.resize(images.size());
    std::vector<uint8_t> imageDecoded(images.size(), 0u);

    for (size_t i = 0u; i < mats.size(); ++i) {
        const RenderMaterial& srcMat = mats[i];
        CookVoxelMaterialInfo& dst = ctx.materials[i];
        dst.doubleSided = srcMat.doubleSided;
        dst.alphaMasked = (srcMat.alphaMode == "MASK");
        dst.alphaCutoff = srcMat.alphaCutoff;
        dst.uvTransform = srcMat.baseColorTexture.uvTransform;
        dst.identityUvTransform = cookVoxelIsIdentityUVTransform(dst.uvTransform);

        const int32_t texIdx = srcMat.baseColorTexture.textureIndex;
        if (texIdx < 0 || static_cast<size_t>(texIdx) >= textures.size()) { continue; }
        const int32_t imgIdx = textures[static_cast<size_t>(texIdx)].imageIndex;
        if (imgIdx < 0 || static_cast<size_t>(imgIdx) >= images.size()) { continue; }
        dst.imageIndex = imgIdx;

        if (imageDecoded[static_cast<size_t>(imgIdx)] != 0u) { continue; }
        imageDecoded[static_cast<size_t>(imgIdx)] = 1u;

        const RenderImage& srcImg = images[static_cast<size_t>(imgIdx)];
        CookVoxelTextureImage& dstImg = ctx.images[static_cast<size_t>(imgIdx)];
        if (!srcImg.decodedMips.empty() &&
            srcImg.decodedFormat == RenderImage::PixelFormat::RGBA8Unorm &&
            srcImg.decodedMips[0].width > 0u && srcImg.decodedMips[0].height > 0u &&
            srcImg.decodedMips[0].pixels.size() >=
                static_cast<size_t>(srcImg.decodedMips[0].width) * srcImg.decodedMips[0].height * 4u) {
            dstImg.width = srcImg.decodedMips[0].width;
            dstImg.height = srcImg.decodedMips[0].height;
            dstImg.rgba0 = srcImg.decodedMips[0].pixels;
            buildCookVoxelTextureMip(dstImg);
        } else if (!srcImg.encodedData.empty()) {
            decodeCookVoxelImageFromMemory(srcImg.encodedData, dstImg);
        } else if (!srcImg.uri.empty() && !isDataUriForStreamBuilder(srcImg.uri)) {
            std::string decodedUri;
            if (tinygltf::URIDecode(srcImg.uri, &decodedUri, nullptr) && !decodedUri.empty()) {
                decodeCookVoxelImageFromFile(baseDir / pathFromUtf8ForStreamBuilder(decodedUri), dstImg);
            }
        }
    }
    return ctx;
}

CookVoxelMaterialContext buildCookVoxelMaterialContextFromGltf(const StreamglTFSource& source)
{
    CookVoxelMaterialContext ctx;
    const tinygltf::Model& model = source.model;
    ctx.materials.resize(model.materials.size());
    ctx.images.resize(model.images.size());
    std::vector<uint8_t> imageDecoded(model.images.size(), 0u);

    for (size_t i = 0u; i < model.materials.size(); ++i) {
        const tinygltf::Material& srcMat = model.materials[i];
        CookVoxelMaterialInfo& dst = ctx.materials[i];
        dst.doubleSided = srcMat.doubleSided;
        dst.alphaMasked = (srcMat.alphaMode == "MASK");
        dst.alphaCutoff = static_cast<float>(srcMat.alphaCutoff);

        const auto& bct = srcMat.pbrMetallicRoughness.baseColorTexture;
        const auto extIt = bct.extensions.find("KHR_texture_transform");
        if (extIt != bct.extensions.end() && extIt->second.IsObject()) {
            float offset[2]{0.0f, 0.0f};
            float scale[2]{1.0f, 1.0f};
            float rotation = 0.0f;
            if (extIt->second.Has("offset")) {
                const auto& v = extIt->second.Get("offset");
                if (v.IsArray() && v.ArrayLen() >= 2u && v.Get(0).IsNumber() && v.Get(1).IsNumber()) {
                    offset[0] = static_cast<float>(v.Get(0).GetNumberAsDouble());
                    offset[1] = static_cast<float>(v.Get(1).GetNumberAsDouble());
                }
            }
            if (extIt->second.Has("scale")) {
                const auto& v = extIt->second.Get("scale");
                if (v.IsArray() && v.ArrayLen() >= 2u && v.Get(0).IsNumber() && v.Get(1).IsNumber()) {
                    scale[0] = static_cast<float>(v.Get(0).GetNumberAsDouble());
                    scale[1] = static_cast<float>(v.Get(1).GetNumberAsDouble());
                }
            }
            if (extIt->second.Has("rotation")) {
                const auto& v = extIt->second.Get("rotation");
                if (v.IsNumber()) {
                    rotation = static_cast<float>(v.GetNumberAsDouble());
                }
            }
            const float c = std::cos(rotation);
            const float s = std::sin(rotation);
            dst.uvTransform = {c * scale[0], -s * scale[1], offset[0], s * scale[0], c * scale[1], offset[1]};
            dst.identityUvTransform = cookVoxelIsIdentityUVTransform(dst.uvTransform);
        }

        if (bct.index < 0 || static_cast<size_t>(bct.index) >= model.textures.size()) { continue; }
        const tinygltf::Texture& tex = model.textures[static_cast<size_t>(bct.index)];
        if (tex.sampler >= 0 && static_cast<size_t>(tex.sampler) < model.samplers.size()) {
            const tinygltf::Sampler& samp = model.samplers[static_cast<size_t>(tex.sampler)];
            dst.wrapRepeatU = (samp.wrapS == TINYGLTF_TEXTURE_WRAP_REPEAT || samp.wrapS == 0);
            dst.wrapRepeatV = (samp.wrapT == TINYGLTF_TEXTURE_WRAP_REPEAT || samp.wrapT == 0);
        }
        if (tex.source < 0 || static_cast<size_t>(tex.source) >= model.images.size()) { continue; }
        dst.imageIndex = tex.source;

        if (imageDecoded[static_cast<size_t>(tex.source)] != 0u) { continue; }
        imageDecoded[static_cast<size_t>(tex.source)] = 1u;

        const tinygltf::Image& srcImg = model.images[static_cast<size_t>(tex.source)];
        CookVoxelTextureImage& dstImg = ctx.images[static_cast<size_t>(tex.source)];
        if (!srcImg.uri.empty() && !isDataUriForStreamBuilder(srcImg.uri)) {
            std::string decodedUri;
            if (tinygltf::URIDecode(srcImg.uri, &decodedUri, nullptr) && !decodedUri.empty()) {
                if (!decodeCookVoxelImageFromFile(source.directory / pathFromUtf8ForStreamBuilder(decodedUri), dstImg) &&
                    srcImg.extras.IsObject() && srcImg.extras.Has("metallicCookSourceUri")) {
                    const auto& fallbackUri = srcImg.extras.Get("metallicCookSourceUri");
                    if (fallbackUri.IsString() && !fallbackUri.Get<std::string>().empty()) {
                        std::string decodedFallback;
                        if (tinygltf::URIDecode(fallbackUri.Get<std::string>(), &decodedFallback, nullptr) &&
                            !decodedFallback.empty()) {
                            const std::filesystem::path fallbackPath = pathFromUtf8ForStreamBuilder(decodedFallback);
                            decodeCookVoxelImageFromFile(
                                fallbackPath.is_absolute() ? fallbackPath : (source.directory / fallbackPath),
                                dstImg);
                        }
                    }
                }
            }
        } else if (srcImg.bufferView >= 0 &&
                   static_cast<size_t>(srcImg.bufferView) < model.bufferViews.size()) {
            const tinygltf::BufferView& bv = model.bufferViews[static_cast<size_t>(srcImg.bufferView)];
            if (bv.buffer >= 0 && static_cast<size_t>(bv.buffer) < model.buffers.size()) {
                const auto& buf = model.buffers[static_cast<size_t>(bv.buffer)].data;
                if (bv.byteOffset <= buf.size() && bv.byteLength <= buf.size() - bv.byteOffset) {
                    decodeCookVoxelImageFromMemory(
                        std::span<const uint8_t>(buf.data() + bv.byteOffset, bv.byteLength), dstImg);
                }
            }
        }
    }
    return ctx;
}

bool loadRenderPrimitiveForStreamAssetBuilder(
    const StreamglTFSource& source,
    int32_t meshIndex,
    int32_t primitiveIndex,
    RenderPrimitive& outPrimitive,
    std::string& reason,
    bool referencePrecision = false)
{
    outPrimitive = {};
    const tinygltf::Model& model = source.model;
    if (!validGltfIndex(meshIndex, model.meshes.size())) {
        reason = "streamasset builder mesh index is out of range";
        return false;
    }

    const tinygltf::Mesh& mesh = model.meshes[static_cast<size_t>(meshIndex)];
    if (!validGltfIndex(primitiveIndex, mesh.primitives.size())) {
        reason = "streamasset builder primitive index is out of range";
        return false;
    }

    const tinygltf::Primitive& gltfPrimitive = mesh.primitives[static_cast<size_t>(primitiveIndex)];
    if (!gltfPrimitive.targets.empty()) { reason = "streamasset cook requires static attributes"; return false; }
    for (const char* semantic : {"POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"}) {
        const auto attribute = gltfPrimitive.attributes.find(semantic);
        if (attribute != gltfPrimitive.attributes.end() && !validGltfIndex(attribute->second, model.accessors.size())) {
            reason = std::string("streamasset invalid attribute accessor: ") + semantic;
            return false;
        }
    }
    outPrimitive.name = mesh.name.empty()
        ? "Primitive " + std::to_string(primitiveIndex)
        : mesh.name;
    outPrimitive.meshIndex = meshIndex;
    outPrimitive.primitiveIndex = primitiveIndex;
    outPrimitive.materialIndex = gltfPrimitive.material;
    outPrimitive.mode = gltfPrimitive.mode;
    outPrimitive.lockMeshletLODBoundary = readMeshletLODBoundaryLock(gltfPrimitive.extras);
    if (outPrimitive.mode != TINYGLTF_MODE_TRIANGLES) {
        return true;
    }

    const auto positionAccessorIter = gltfPrimitive.attributes.find("POSITION");
    if (positionAccessorIter == gltfPrimitive.attributes.end() ||
        !validGltfIndex(positionAccessorIter->second, model.accessors.size())) {
        return true;
    }

    const tinygltf::Accessor& positionAccessor =
        model.accessors[static_cast<size_t>(positionAccessorIter->second)];
    outPrimitive.vertexCount = positionAccessor.count;
    if (outPrimitive.vertexCount > std::numeric_limits<uint32_t>::max()) {
        reason = "streamasset builder primitive vertex count exceeds 32-bit indices";
        return false;
    }
    outPrimitive.positions = readFloat3AccessorForStreamBuilder(source, positionAccessor, reason);
    if (outPrimitive.positions.empty()) {
        reason = "streamasset builder failed to read primitive POSITION accessor";
        return false;
    }
    if (referencePrecision) {
        for (auto& position : outPrimitive.positions) {
            for (float* component : {&position.x, &position.y, &position.z}) {
                *component = std::bit_cast<float>(std::bit_cast<uint32_t>(*component) & ~uint32_t(127));
            }
        }
    }
    outPrimitive.localBounds = boundsFromPositionsForStreamBuilder(outPrimitive.positions);

    const auto normalAccessorIter = gltfPrimitive.attributes.find("NORMAL");
    if (normalAccessorIter != gltfPrimitive.attributes.end() &&
        validGltfIndex(normalAccessorIter->second, model.accessors.size())) {
        outPrimitive.normals = readFloat3AccessorForStreamBuilder(
            source,
            model.accessors[static_cast<size_t>(normalAccessorIter->second)],
            reason);
        if (outPrimitive.normals.size() != outPrimitive.positions.size()) {
            reason = "streamasset NORMAL accessor count/read failure";
            return false;
        } else {
            outPrimitive.hasAuthoredNormals = true;
        }
    }

    const auto texcoordAccessorIter = gltfPrimitive.attributes.find("TEXCOORD_0");
    if (texcoordAccessorIter != gltfPrimitive.attributes.end() &&
        validGltfIndex(texcoordAccessorIter->second, model.accessors.size())) {
        outPrimitive.texcoords0 = readFloat2AccessorForStreamBuilder(
            source,
            model.accessors[static_cast<size_t>(texcoordAccessorIter->second)],
            reason);
        if (outPrimitive.texcoords0.size() != outPrimitive.positions.size()) {
            reason = "streamasset TEXCOORD_0 accessor count/read failure";
            return false;
        }
    }

    const auto tangentAccessorIter = gltfPrimitive.attributes.find("TANGENT");
    if (referencePrecision) {
        for (auto& texcoord : outPrimitive.texcoords0) {
            for (float* component : {&texcoord.x, &texcoord.y}) {
                *component = std::bit_cast<float>(std::bit_cast<uint32_t>(*component) & ~uint32_t(127));
            }
        }
    }
    if (tangentAccessorIter != gltfPrimitive.attributes.end() &&
        validGltfIndex(tangentAccessorIter->second, model.accessors.size())) {
        outPrimitive.tangents = readFloat4AccessorForStreamBuilder(
            source,
            model.accessors[static_cast<size_t>(tangentAccessorIter->second)],
            reason);
        if (outPrimitive.tangents.size() != outPrimitive.positions.size()) {
            reason = "streamasset TANGENT accessor count/read failure";
            return false;
        } else {
            outPrimitive.hasAuthoredTangents = true;
        }
    }

    if (validGltfIndex(gltfPrimitive.indices, model.accessors.size())) {
        const tinygltf::Accessor& indexAccessor =
            model.accessors[static_cast<size_t>(gltfPrimitive.indices)];
        outPrimitive.indexCount = indexAccessor.count;
        outPrimitive.indices = readIndexAccessorForStreamBuilder(source, indexAccessor, reason);
        if (outPrimitive.indices.empty()) {
            reason = "streamasset builder failed to read primitive index accessor";
            return false;
        }
    } else {
        outPrimitive.indexCount = outPrimitive.vertexCount;
        outPrimitive.indices.reserve(static_cast<size_t>(outPrimitive.vertexCount));
        for (uint64_t index = 0; index < outPrimitive.vertexCount; ++index) {
            outPrimitive.indices.push_back(static_cast<uint32_t>(index));
        }
    }

    outPrimitive.triangleCount = triangleCountForStreamPrimitive(outPrimitive.mode, outPrimitive.indexCount);
    const uint32_t repairedNormals = repairZeroGeometryNormals(outPrimitive);
    if (repairedNormals != 0) {
        spdlog::warn("Stream cook mesh {} primitive {}: repaired {} zero-length normals from geometry",
            meshIndex, primitiveIndex, repairedNormals);
    }
    if (!validateGeometryAttributes(outPrimitive, reason)) { return false; }
    generateMissingTangents(outPrimitive);
    return true;
}

uint64_t gltfPrimitiveKey(int32_t meshIndex, int32_t primitiveIndex)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(meshIndex)) << 32u) |
        static_cast<uint32_t>(primitiveIndex);
}

std::string gltfGeometryKey(const tinygltf::Primitive& primitive)
{
    // Every geometry attribute participates. Instance material bindings are
    // independent; the page material is the canonical representative only.
    return nlohmann::json{{"mode", primitive.mode}, {"indices", primitive.indices},
        {"attributes", primitive.attributes}, {"targets", primitive.targets},
        {"lockMeshletLODBoundary", readMeshletLODBoundaryLock(primitive.extras)}}.dump();
}

MeshletStreamPartialFileHeader makePartialBuildHeader(
    const MeshletStreamBuildState& state,
    MeshletStreamPayloadCompression compressionMode,
    uint64_t payloadWriteOffset)
{
    MeshletStreamPartialFileHeader header;
    std::memcpy(header.magic, kMeshletStreamPartialMagic.data(), kMeshletStreamPartialMagic.size());
    header.version = kMeshletStreamPartialVersion;
    header.endian = kMeshletStreamEndian;
    header.sourceFileSize = state.header.sourceFileSize;
    header.sourceWriteTime = state.header.sourceWriteTime;
    header.sourceDependencyFingerprint = state.header.sourceDependencyFingerprint;
    header.payloadWriteOffset = payloadWriteOffset;
    header.reserved1 = kGeometryCookRevision;
    header.compressionMode = static_cast<uint32_t>(compressionMode);
    header.nextRenderPrimitiveIndex = state.nextRenderPrimitiveIndex;
    header.primitiveCount = static_cast<uint32_t>(state.primitives.size());
    header.geometryCount = static_cast<uint32_t>(state.geometries.size());
    header.lodLevelCount = static_cast<uint32_t>(state.lodLevels.size());
    header.groupCount = static_cast<uint32_t>(state.groups.size());
    header.reservedClusterRefCount = static_cast<uint32_t>(state.refinedGroups.size());
    header.nodeCount = static_cast<uint32_t>(state.nodes.size());
    header.pageCount = static_cast<uint32_t>(state.pages.size());
    header.pageOffsetCount = static_cast<uint32_t>(state.pageOffsets.size());
    header.geometryEntryCount = static_cast<uint32_t>(state.partialGeometryEntries.size());
    header.maxPagePayloadBytes = state.header.maxPagePayloadBytes;
    header.pagePayloadAlignment = static_cast<uint32_t>(kPageSlotAlignment);
    header.maxVertices = kMeshletClusterMaxVertices;
    header.minTriangles = kMeshletClusterMinTriangles;
    header.maxTriangles = kMeshletClusterMaxTriangles;
    header.lodGroupSize = kMeshletLODGroupSize;
    header.fillWeight = kMeshletClusterFillWeight;
    header.lodErrorMergePrevious = kMeshletLODErrorMergePrevious;
    header.lodErrorMergeAdditive = kMeshletLODErrorMergeAdditive;
    return header;
}

bool directoryRangeValid(uint32_t offset, uint32_t count, size_t size)
{
    return offset <= size && count <= size - offset;
}

bool validStreamGroupMetric(const MeshletStreamGroupInfo& group)
{
    for (float value : group.boundsCenterRadius) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return group.boundsCenterRadius[3] >= 0.0f &&
        std::isfinite(group.maxQuadricError) &&
        group.maxQuadricError >= 0.0f;
}

bool validStreamNodeMetric(const MeshletStreamNodeInfo& node)
{
    for (float value : node.boundsCenterRadius) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return node.boundsCenterRadius[3] >= 0.0f &&
        std::isfinite(node.maxQuadricError) &&
        node.maxQuadricError >= 0.0f;
}

bool streamHierarchyValid(
    std::span<const MeshletStreamPrimitiveInfo> primitives,
    std::span<const MeshletStreamGroupInfo> groups,
    std::span<const MeshletStreamNodeInfo> nodes)
{
    uint32_t expectedNodeOffset = 0;
    std::vector<uint8_t> reached(nodes.size(), 0);
    std::vector<uint8_t> groupReached(groups.size(), 0);
    std::vector<uint32_t> stack;
    for (uint32_t primitiveIndex = 0; primitiveIndex < primitives.size(); ++primitiveIndex) {
        const MeshletStreamPrimitiveInfo& primitive = primitives[primitiveIndex];
        if (primitive.lodLevelCount == 0 ||
            primitive.nodeCount <= primitive.lodLevelCount ||
            primitive.nodeOffset != expectedNodeOffset ||
            !directoryRangeValid(primitive.nodeOffset, primitive.nodeCount, nodes.size())) {
            return false;
        }
        expectedNodeOffset += primitive.nodeCount;

        const MeshletStreamNodeInfo& root = nodes[primitive.nodeOffset];
        if (root.primitiveIndex != primitiveIndex ||
            root.groupIndex != kMeshletStreamInvalidGroupIndex ||
            root.childCount != primitive.lodLevelCount ||
            root.childOffset != primitive.nodeOffset + 1u ||
            root.lodLevel != kMeshletStreamInvalidNodeIndex) {
            return false;
        }
        for (uint32_t lodChild = 0; lodChild < root.childCount; ++lodChild) {
            if (nodes[root.childOffset + lodChild].lodLevel != lodChild) {
                return false;
            }
        }

        stack.clear();
        stack.push_back(primitive.nodeOffset);
        uint32_t reachedCount = 0;
        while (!stack.empty()) {
            const uint32_t nodeIndex = stack.back();
            stack.pop_back();
            if (nodeIndex < primitive.nodeOffset ||
                nodeIndex >= primitive.nodeOffset + primitive.nodeCount ||
                reached[nodeIndex] != 0) {
                return false;
            }
            reached[nodeIndex] = 1;
            ++reachedCount;

            const MeshletStreamNodeInfo& node = nodes[nodeIndex];
            if (node.primitiveIndex != primitiveIndex || !validStreamNodeMetric(node)) {
                return false;
            }
            if (node.childCount == 0) {
                if (node.groupIndex < primitive.groupOffset ||
                    node.groupIndex >= primitive.groupOffset + primitive.groupCount ||
                    node.groupIndex >= groups.size() ||
                    groupReached[node.groupIndex] != 0 ||
                    groups[node.groupIndex].primitiveIndex != primitiveIndex ||
                    groups[node.groupIndex].lodLevel != node.lodLevel) {
                    return false;
                }
                groupReached[node.groupIndex] = 1;
                continue;
            }
            if (node.childCount > 32 ||
                node.groupIndex != kMeshletStreamInvalidGroupIndex ||
                !directoryRangeValid(node.childOffset, node.childCount, nodes.size()) ||
                node.childOffset < primitive.nodeOffset ||
                node.childOffset + node.childCount > primitive.nodeOffset + primitive.nodeCount) {
                return false;
            }
            for (uint32_t child = 0; child < node.childCount; ++child) {
                stack.push_back(node.childOffset + child);
            }
        }
        if (reachedCount != primitive.nodeCount) {
            return false;
        }
        for (uint32_t groupChild = 0; groupChild < primitive.groupCount; ++groupChild) {
            if (groupReached[primitive.groupOffset + groupChild] == 0) {
                return false;
            }
        }
    }
    return expectedNodeOffset == nodes.size();
}

bool addArrayByteSize(uint64_t count, uint64_t elementSize, uint64_t& inOutByteSize)
{
    if (count != 0 && elementSize > std::numeric_limits<uint64_t>::max() / count) {
        return false;
    }
    const uint64_t byteSize = count * elementSize;
    if (byteSize > std::numeric_limits<uint64_t>::max() - inOutByteSize) {
        return false;
    }
    inOutByteSize += byteSize;
    return true;
}

bool partialBuildStateRangesValid(
    const MeshletStreamBuildState& state,
    uint64_t payloadWriteOffset)
{
    std::vector<uint32_t> terminalGroups;
    std::vector<uint32_t> terminalOffsets;
    std::string topologyReason;
    if (!validateStreamTopology(state.primitives, state.groups, state.refinedGroups,
            terminalGroups, terminalOffsets, true, topologyReason)) {
        return false;
    }

    if (state.primitives.size() != state.geometries.size() ||
        state.pages.size() != state.groups.size() ||
        state.pages.size() != state.pageOffsets.size() ||
        state.partialGeometryEntries.size() != state.primitives.size() ||
        payloadWriteOffset < sizeof(MeshletStreamFileHeader)) {
        return false;
    }

    for (uint32_t primitiveIndex = 0; primitiveIndex < state.primitives.size(); ++primitiveIndex) {
        const MeshletStreamPrimitiveInfo& primitive = state.primitives[primitiveIndex];
        if (primitive.pageCount == 0 ||
            primitive.groupCount == 0 ||
            primitive.pageCount != primitive.groupCount ||
            primitive.fallbackPageCount == 0 ||
            primitive.fallbackGroupCount == 0 ||
            !directoryRangeValid(primitive.lodLevelOffset, primitive.lodLevelCount, state.lodLevels.size()) ||
            !directoryRangeValid(primitive.pageOffset, primitive.pageCount, state.pages.size()) ||
            !directoryRangeValid(primitive.fallbackPageOffset, primitive.fallbackPageCount, state.pages.size()) ||
            !directoryRangeValid(primitive.groupOffset, primitive.groupCount, state.groups.size()) ||
            !directoryRangeValid(
                primitive.fallbackGroupOffset,
                primitive.fallbackGroupCount,
                state.groups.size()) ||
            !directoryRangeValid(primitive.nodeOffset, primitive.nodeCount, state.nodes.size())) {
            return false;
        }
    }

    for (uint32_t groupIndex = 0; groupIndex < state.groups.size(); ++groupIndex) {
        const MeshletStreamGroupInfo& group = state.groups[groupIndex];
        if (group.primitiveIndex >= state.primitives.size() ||
            group.pageIndex >= state.pages.size() ||
            group.clusterCount == 0 ||
            group.clusterCount > kMeshletLODGroupSize ||
            !validStreamGroupMetric(group)) {
            return false;
        }
        const MeshletStreamPrimitiveInfo& primitive = state.primitives[group.primitiveIndex];
        const MeshletStreamPageInfo& page = state.pages[group.pageIndex];
        if (groupIndex < primitive.groupOffset ||
            groupIndex >= primitive.groupOffset + primitive.groupCount ||
            group.pageIndex != primitive.pageOffset + (groupIndex - primitive.groupOffset) ||
            page.primitiveIndex != group.primitiveIndex ||
            page.lodLevel != group.lodLevel ||
            page.lodGroupIndex != groupIndex ||
            page.primitiveGroupOffset != primitive.groupOffset ||
            page.clusterCount != group.clusterCount) {
            return false;
        }
    }
    if (!streamHierarchyValid(state.primitives, state.groups, state.nodes)) {
        return false;
    }

    for (uint32_t geometryIndex = 0; geometryIndex < state.geometries.size(); ++geometryIndex) {
        const MeshletStreamGeometryInfo& geometry = state.geometries[geometryIndex];
        if (geometry.primitiveIndex >= state.primitives.size() ||
            geometry.pageCount == 0 ||
            !directoryRangeValid(geometry.pageOffset, geometry.pageCount, state.pages.size()) ||
            !directoryRangeValid(
                geometry.pagePayloadOffsetTableOffset,
                geometry.pagePayloadOffsetTableCount,
                state.pageOffsets.size()) ||
            geometry.pagePayloadOffsetTableCount != geometry.pageCount) {
            return false;
        }

        const MeshletStreamPrimitiveInfo& primitive = state.primitives[geometry.primitiveIndex];
        if (geometry.pageOffset != primitive.pageOffset ||
            geometry.pageCount != primitive.pageCount ||
            geometry.renderPrimitiveIndex != primitive.renderPrimitiveIndex ||
            geometry.pagePayloadOffsetTableOffset != primitive.pageOffset) {
            return false;
        }
    }

    for (uint32_t pageIndex = 0; pageIndex < state.pages.size(); ++pageIndex) {
        const MeshletStreamPageInfo& page = state.pages[pageIndex];
        if (page.payloadOffset != state.pageOffsets[pageIndex] ||
            page.payloadOffset % kFileAlignment != 0 ||
            page.payloadSize == 0 ||
            page.payloadOffset > payloadWriteOffset ||
            page.payloadSize > payloadWriteOffset - page.payloadOffset) {
            return false;
        }
    }

    for (const MeshletStreamPartialGeometryEntry& entry : state.partialGeometryEntries) {
        if (entry.streamPrimitiveIndex >= state.primitives.size() ||
            entry.renderPrimitiveIndex >= state.nextRenderPrimitiveIndex) {
            return false;
        }
    }

    return true;
}

bool savePartialBuildState(
    const MeshletStreamPartialBuildContext& context,
    const MeshletStreamBuildState& state,
    MeshletStreamPayloadCompression compressionMode,
    uint64_t payloadWriteOffset,
    std::string& reason)
{
    if (!partialBuildStateRangesValid(state, payloadWriteOffset)) {
        reason = "streamasset partial cache state is invalid";
        return false;
    }

    std::error_code createError;
    if (context.partialPath.has_parent_path()) {
        std::filesystem::create_directories(context.partialPath.parent_path(), createError);
        if (createError) {
            reason = "streamasset partial cache directory create failed: " + createError.message();
            return false;
        }
    }

    std::filesystem::path tempPath = context.partialPath;
    tempPath += ".tmp";
    std::ofstream file(tempPath, std::ios::binary | std::ios::trunc);
    if (!file) {
        reason = "streamasset partial cache file cannot be opened";
        return false;
    }

    const MeshletStreamPartialFileHeader header =
        makePartialBuildHeader(state, compressionMode, payloadWriteOffset);
    if (!writePod(file, header) ||
        !writeArray(file, state.primitives) ||
        !writeArray(file, state.geometries) ||
        !writeArray(file, state.lodLevels) ||
        !writeArray(file, state.groups) ||
        !writeArray(file, state.refinedGroups) ||
        !writeArray(file, state.nodes) ||
        !writeArray(file, state.pages) ||
        !writeArray(file, state.pageOffsets) ||
        !writeArray(file, state.partialGeometryEntries)) {
        reason = "streamasset partial cache write failed";
        return false;
    }
    file.close();
    if (!file) {
        reason = "streamasset partial cache close failed";
        return false;
    }

    std::error_code renameError;
    if (!publishFileReplacingDestination(tempPath, context.partialPath, renameError)) {
        std::error_code cleanupError;
        std::filesystem::remove(tempPath, cleanupError);
        reason = "streamasset partial cache publish failed: " + renameError.message();
        return false;
    }

    return true;
}

bool checkpointPartialBuildState(
    std::ostream& stream,
    MeshletStreamPartialBuildContext& context,
    const MeshletStreamBuildState& state,
    MeshletStreamPayloadCompression compressionMode,
    bool force,
    std::string& reason)
{
    if (context.geometriesSinceCheckpoint == 0) {
        return true;
    }
    const bool periodicCheckpoint = context.checkpointGeometryInterval != 0 &&
        (context.newGeometryCount == 1 ||
            context.geometriesSinceCheckpoint >= context.checkpointGeometryInterval);
    if (!force && !periodicCheckpoint) {
        return true;
    }

    stream.flush();
    const std::streampos payloadWritePosition = stream.tellp();
    if (!stream || payloadWritePosition == std::streampos(-1)) {
        reason = "streamasset partial payload checkpoint flush failed";
        return false;
    }
    if (!savePartialBuildState(
            context,
            state,
            compressionMode,
            static_cast<uint64_t>(payloadWritePosition),
            reason)) {
        return false;
    }
    context.geometriesSinceCheckpoint = 0;
    if (context.stats != nullptr) {
        ++context.stats->partialCheckpointCount;
    }
    return true;
}

bool loadPartialBuildState(
    const std::filesystem::path& partialPath,
    const std::filesystem::path& outputPath,
    const std::filesystem::path& sourcePath,
    uint64_t sourceDependencyFingerprint,
    MeshletStreamPayloadCompression compressionMode,
    MeshletStreamBuildState& state,
    std::unordered_map<uint64_t, uint32_t>& primitiveMap,
    uint64_t& payloadWriteOffset)
{
    std::error_code existsError;
    if (!std::filesystem::exists(partialPath, existsError) || existsError) {
        return false;
    }

    std::ifstream file(partialPath, std::ios::binary);
    if (!file) {
        return false;
    }

    MeshletStreamPartialFileHeader partialHeader;
    if (!readPod(file, partialHeader)) {
        return false;
    }
    if (std::memcmp(partialHeader.magic, kMeshletStreamPartialMagic.data(), kMeshletStreamPartialMagic.size()) != 0 ||
        partialHeader.version != kMeshletStreamPartialVersion ||
        partialHeader.endian != kMeshletStreamEndian ||
        partialHeader.sourceFileSize != sourceFileSizeFor(sourcePath) ||
        partialHeader.sourceWriteTime != sourceWriteTimeFor(sourcePath) ||
        partialHeader.sourceDependencyFingerprint != sourceDependencyFingerprint ||
        partialHeader.compressionMode != static_cast<uint32_t>(compressionMode) ||
        !meshletStreamPartialBuildParamsMatch(partialHeader) ||
        partialHeader.maxPagePayloadBytes == 0 ||
        partialHeader.payloadWriteOffset < sizeof(MeshletStreamFileHeader)) {
        return false;
    }

    std::error_code sizeError;
    const uint64_t outputFileSize = std::filesystem::file_size(outputPath, sizeError);
    if (sizeError || outputFileSize < partialHeader.payloadWriteOffset) {
        return false;
    }

    std::error_code partialSizeError;
    const uint64_t partialFileSize = std::filesystem::file_size(partialPath, partialSizeError);
    if (partialSizeError) {
        return false;
    }
    uint64_t requiredPartialFileSize = sizeof(MeshletStreamPartialFileHeader);
    if (!addArrayByteSize(partialHeader.primitiveCount, sizeof(MeshletStreamPrimitiveInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.geometryCount, sizeof(MeshletStreamGeometryInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.lodLevelCount, sizeof(MeshletStreamLODLevelInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.groupCount, sizeof(MeshletStreamGroupInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.reservedClusterRefCount, sizeof(uint32_t), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.nodeCount, sizeof(MeshletStreamNodeInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.pageCount, sizeof(MeshletStreamPageInfo), requiredPartialFileSize) ||
        !addArrayByteSize(partialHeader.pageOffsetCount, sizeof(uint64_t), requiredPartialFileSize) ||
        !addArrayByteSize(
            partialHeader.geometryEntryCount,
            sizeof(MeshletStreamPartialGeometryEntry),
            requiredPartialFileSize) ||
        requiredPartialFileSize > partialFileSize) {
        return false;
    }

    MeshletStreamBuildState loaded;
    loaded.header = makeStreamFileHeader(sourcePath, sourceDependencyFingerprint);
    loaded.header.maxPagePayloadBytes = partialHeader.maxPagePayloadBytes;
    loaded.nextRenderPrimitiveIndex = partialHeader.nextRenderPrimitiveIndex;
    if (!readArray(file, partialHeader.primitiveCount, loaded.primitives) ||
        !readArray(file, partialHeader.geometryCount, loaded.geometries) ||
        !readArray(file, partialHeader.lodLevelCount, loaded.lodLevels) ||
        !readArray(file, partialHeader.groupCount, loaded.groups) ||
        !readArray(file, partialHeader.reservedClusterRefCount, loaded.refinedGroups) ||
        !readArray(file, partialHeader.nodeCount, loaded.nodes) ||
        !readArray(file, partialHeader.pageCount, loaded.pages) ||
        !readArray(file, partialHeader.pageOffsetCount, loaded.pageOffsets) ||
        !readArray(file, partialHeader.geometryEntryCount, loaded.partialGeometryEntries)) {
        return false;
    }

    if (!partialBuildStateRangesValid(loaded, partialHeader.payloadWriteOffset)) {
        return false;
    }

    primitiveMap.clear();
    primitiveMap.reserve(loaded.partialGeometryEntries.size() * 2u);
    for (const MeshletStreamPartialGeometryEntry& entry : loaded.partialGeometryEntries) {
        primitiveMap[gltfPrimitiveKey(entry.meshIndex, entry.primitiveIndex)] = entry.streamPrimitiveIndex;
    }

    state = std::move(loaded);
    payloadWriteOffset = partialHeader.payloadWriteOffset;
    return true;
}

bool buildStreamAssetGeometryPayloadsFromGltf(
    std::ostream& stream,
    MeshletStreamBuildState& state,
    const StreamglTFSource& source,
    MeshletStreamPayloadCompression compressionMode,
    std::unordered_map<uint64_t, uint32_t>& primitiveMap,
    MeshletStreamPartialBuildContext* partialContext,
    std::string& reason)
{
    const tinygltf::Model& model = source.model;
    std::map<std::string, uint32_t> reusedGeometries;
    for (const auto& entry : state.partialGeometryEntries) {
        if (!validGltfIndex(entry.meshIndex, model.meshes.size()) ||
            !validGltfIndex(entry.primitiveIndex, model.meshes[entry.meshIndex].primitives.size())) {
            reason = "Partial cache has an invalid source geometry";
            return false;
        }
        reusedGeometries.emplace(gltfGeometryKey(model.meshes[entry.meshIndex].primitives[entry.primitiveIndex]), entry.streamPrimitiveIndex);
    }
    uint32_t renderPrimitiveIndex = 0;
    for (size_t meshIndex = 0; meshIndex < model.meshes.size(); ++meshIndex) {
        const tinygltf::Mesh& mesh = model.meshes[meshIndex];
        for (size_t primitiveIndex = 0; primitiveIndex < mesh.primitives.size(); ++primitiveIndex) {
            const uint32_t sourceRenderPrimitiveIndex = renderPrimitiveIndex++;
            const auto geometryKey = gltfGeometryKey(mesh.primitives[primitiveIndex]);
            if (const auto found = reusedGeometries.find(geometryKey); found != reusedGeometries.end()) {
                primitiveMap[gltfPrimitiveKey(static_cast<int32_t>(meshIndex), static_cast<int32_t>(primitiveIndex))] = found->second;
                state.nextRenderPrimitiveIndex = std::max(state.nextRenderPrimitiveIndex, sourceRenderPrimitiveIndex + 1u);
                continue;
            }
            if (sourceRenderPrimitiveIndex < state.nextRenderPrimitiveIndex) {
                continue;
            }
            if (partialContext != nullptr &&
                partialContext->maxNewGeometriesPerInvocation != 0 &&
                partialContext->newGeometryCount >= partialContext->maxNewGeometriesPerInvocation) {
                if (!checkpointPartialBuildState(
                        stream,
                        *partialContext,
                        state,
                        compressionMode,
                        true,
                        reason)) {
                    return false;
                }
                partialContext->paused = true;
                return true;
            }

            RenderPrimitive primitive;
            using CookClock = std::chrono::steady_clock;
            const auto started = CookClock::now();
            MeshletStreamCookProgress progress{
                .phase = "decode",
                .sourcePrimitiveIndex = sourceRenderPrimitiveIndex,
                .meshIndex = static_cast<uint32_t>(meshIndex),
                .primitiveIndex = static_cast<uint32_t>(primitiveIndex),
                .completedGeometries = static_cast<uint32_t>(state.primitives.size()),
            };
            const auto notify = [&]() {
                if (partialContext && partialContext->desc && partialContext->desc->progress) {
                    partialContext->desc->progress(progress);
                }
            };
            notify();
            if (!loadRenderPrimitiveForStreamAssetBuilder(
                    source,
                    static_cast<int32_t>(meshIndex),
                    static_cast<int32_t>(primitiveIndex),
                    primitive,
                    reason,
                    compressionMode == MeshletStreamPayloadCompression::Reference)) {
                return false;
            }

            if (primitive.positions.empty()) {
                continue;
            }

            const auto decoded = CookClock::now();
            progress.decodeSeconds = std::chrono::duration<double>(decoded - started).count();
            progress.vertices = primitive.positions.size();
            progress.triangles = primitive.triangleCount;
            progress.phase = "build";
            notify();
            if (!buildStreamMeshletsForPrimitive(primitive,
                    partialContext && partialContext->desc ?
                        partialContext->desc->meshletOptions : MeshletBuildOptions{})) {
                reason = "streamasset meshlet construction failed for source primitive " +
                    std::to_string(sourceRenderPrimitiveIndex);
                return false;
            }
            const auto built = CookClock::now();
            progress.buildSeconds = std::chrono::duration<double>(built - decoded).count();
            progress.clusters = primitive.meshletLodClusters.empty() ?
                primitive.meshletClusters.size() : primitive.meshletLodClusters.size();
            progress.groups = static_cast<uint32_t>(primitive.meshletLodGroups.size());
            progress.phase = "encode";
            notify();
            const auto payloadStart = stream.tellp();
            int32_t streamPrimitiveIndex = kInvalidSceneIndex;
            if (!appendStreamPrimitivePages(
                    stream,
                    state,
                    primitive,
                    sourceRenderPrimitiveIndex,
                    compressionMode,
                    streamPrimitiveIndex,
                    reason)) {
                return false;
            }
            if (streamPrimitiveIndex >= 0) {
                reusedGeometries.emplace(geometryKey, static_cast<uint32_t>(streamPrimitiveIndex));
                primitiveMap[gltfPrimitiveKey(static_cast<int32_t>(meshIndex), static_cast<int32_t>(primitiveIndex))] =
                    static_cast<uint32_t>(streamPrimitiveIndex);
                state.partialGeometryEntries.push_back(MeshletStreamPartialGeometryEntry{
                    .meshIndex = static_cast<int32_t>(meshIndex),
                    .primitiveIndex = static_cast<int32_t>(primitiveIndex),
                    .renderPrimitiveIndex = sourceRenderPrimitiveIndex,
                    .streamPrimitiveIndex = static_cast<uint32_t>(streamPrimitiveIndex),
                });
                state.nextRenderPrimitiveIndex = sourceRenderPrimitiveIndex + 1u;
                if (partialContext != nullptr) {
                    ++partialContext->newGeometryCount;
                    ++partialContext->geometriesSinceCheckpoint;
                    if (!checkpointPartialBuildState(
                            stream,
                            *partialContext,
                            state,
                            compressionMode,
                            false,
                            reason)) {
                        return false;
                    }
                }
                progress.encodeSeconds = std::chrono::duration<double>(CookClock::now() - built).count();
                progress.payloadBytes = static_cast<uint64_t>(stream.tellp() - payloadStart);
                progress.completedGeometries = static_cast<uint32_t>(state.primitives.size());
                progress.phase = "complete";
                notify();
            }
        }
    }
    return true;
}

AssemblyDouble4x4 makeNodeLocalDouble4x4ForStreamBuilder(const tinygltf::Node& node)
{
    if (node.matrix.size() == 16) {
        AssemblyDouble4x4 m{};
        for (size_t i = 0; i < 16; ++i) {
            m[i] = node.matrix[i];
        }
        return m;
    }

    const double tx = node.translation.size() == 3 ? node.translation[0] : 0.0;
    const double ty = node.translation.size() == 3 ? node.translation[1] : 0.0;
    const double tz = node.translation.size() == 3 ? node.translation[2] : 0.0;

    double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
    if (node.rotation.size() == 4) {
        qx = node.rotation[0];
        qy = node.rotation[1];
        qz = node.rotation[2];
        qw = node.rotation[3];
        const double len = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (len > 1e-12) {
            qx /= len; qy /= len; qz /= len; qw /= len;
        }
    }

    const double sx = node.scale.size() == 3 ? node.scale[0] : 1.0;
    const double sy = node.scale.size() == 3 ? node.scale[1] : 1.0;
    const double sz = node.scale.size() == 3 ? node.scale[2] : 1.0;

    // Column-major T * R * S in double precision.
    const double r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    const double r01 = 2.0 * (qx * qy - qz * qw);
    const double r02 = 2.0 * (qx * qz + qy * qw);
    const double r10 = 2.0 * (qx * qy + qz * qw);
    const double r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    const double r12 = 2.0 * (qy * qz - qx * qw);
    const double r20 = 2.0 * (qx * qz - qy * qw);
    const double r21 = 2.0 * (qy * qz + qx * qw);
    const double r22 = 1.0 - 2.0 * (qx * qx + qy * qy);

    return {
        r00 * sx, r10 * sx, r20 * sx, 0.0,
        r01 * sy, r11 * sy, r21 * sy, 0.0,
        r02 * sz, r12 * sz, r22 * sz, 0.0,
        tx,       ty,       tz,       1.0,
    };
}

bool appendStreamAssetInstancesFromGltf(
    MeshletStreamBuildState& state,
    const StreamglTFSource& source,
    int32_t sceneIndex,
    const std::unordered_map<uint64_t, uint32_t>& primitiveMap,
    std::string& reason,
    std::vector<AssemblyCandidateSubtree>* outAssemblyCandidates = nullptr,
    std::vector<AssemblyDouble4x4>* outInstanceWorldMatricesDouble = nullptr)
{
    const tinygltf::Model& model = source.model;
    if (!validGltfIndex(sceneIndex, model.scenes.size())) {
        reason = "streamasset builder default scene index is out of range";
        return false;
    }

    uint32_t renderNodeIndex = 0;
    std::function<bool(int32_t, const AssemblyDouble4x4&, bool)> traverseNode;
    traverseNode = [&](int32_t nodeIndex, const AssemblyDouble4x4& parentWorldDouble, bool parentVisible) -> bool {
        if (!validGltfIndex(nodeIndex, model.nodes.size())) {
            reason = "streamasset builder scene references an out-of-range node";
            return false;
        }

        const tinygltf::Node& node = model.nodes[static_cast<size_t>(nodeIndex)];
        const AssemblyDouble4x4 worldDouble =
            multiplyAssemblyDouble4x4(parentWorldDouble, makeNodeLocalDouble4x4ForStreamBuilder(node));
        const float4x4 worldMatrix = float4x4FromAssemblyDouble4x4(worldDouble);
        const bool nodeVisible = static_cast<size_t>(nodeIndex) < source.nodeVisibility.size()
            ? source.nodeVisibility[static_cast<size_t>(nodeIndex)]
            : readNodeVisibilityForStreamBuilder(node);
        const bool visible = parentVisible && nodeVisible;
        const uint32_t subtreeBegin = static_cast<uint32_t>(state.instances.size());
        if (validGltfIndex(node.mesh, model.meshes.size())) {
            const tinygltf::Mesh& mesh = model.meshes[static_cast<size_t>(node.mesh)];
            for (size_t primitiveIndex = 0; primitiveIndex < mesh.primitives.size(); ++primitiveIndex) {
                const auto mappedPrimitive = primitiveMap.find(
                    gltfPrimitiveKey(node.mesh, static_cast<int32_t>(primitiveIndex)));
                if (mappedPrimitive == primitiveMap.end()) {
                    continue;
                }

                const uint32_t streamPrimitiveIndex = mappedPrimitive->second;
                if (streamPrimitiveIndex >= state.primitives.size()) {
                    reason = "streamasset builder instance references an invalid primitive";
                    return false;
                }

                const tinygltf::Primitive& gltfPrimitive = mesh.primitives[primitiveIndex];
                MeshletStreamInstanceInfo instance;
                instance.renderNodeIndex = renderNodeIndex++;
                instance.primitiveIndex = streamPrimitiveIndex;
                instance.materialIndex = static_cast<uint32_t>(std::max(gltfPrimitive.material, 0));
                instance.visible = visible ? kMeshletStreamInstanceVisible : 0u;
                copyMatrix(worldMatrix, instance.worldMatrix);
                state.instances.push_back(instance);
                if (outInstanceWorldMatricesDouble != nullptr) {
                    outInstanceWorldMatricesDouble->push_back(worldDouble);
                }
            }
        }
        const uint32_t ownEnd = static_cast<uint32_t>(state.instances.size());

        for (const int32_t childIndex : node.children) {
            if (!traverseNode(childIndex, worldDouble, visible)) {
                return false;
            }
        }
        const uint32_t subtreeEnd = static_cast<uint32_t>(state.instances.size());
        if (outAssemblyCandidates != nullptr && !node.children.empty() && subtreeEnd > subtreeBegin) {
            outAssemblyCandidates->push_back(AssemblyCandidateSubtree{
                .worldMatrix = worldMatrix,
                .worldMatrixDouble = worldDouble,
                .hasWorldMatrixDouble = true,
                .visible = visible,
                .hasChildren = true,
                .ownInstanceBegin = subtreeBegin,
                .ownInstanceEnd = ownEnd,
                .subtreeInstanceBegin = subtreeBegin,
                .subtreeInstanceEnd = subtreeEnd,
            });
        }
        return true;
    };

    const tinygltf::Scene& scene = model.scenes[static_cast<size_t>(sceneIndex)];
    const AssemblyDouble4x4 identityDouble = makeIdentityAssemblyDouble4x4();
    for (const int32_t rootNodeIndex : scene.nodes) {
        if (!traverseNode(rootNodeIndex, identityDouble, true)) {
            return false;
        }
    }
    return true;
}

bool appendCookedTerrainRegion(
    std::ostream& stream, MeshletStreamBuildState& state, const MeshletStreamAsset& region,
    uint32_t materialBase, uint32_t materialCount, const std::string& id,
    nlohmann::json& receipt, std::string& reason)
{
    const auto primitiveBase = uint32_t(state.primitives.size());
    const auto lodBase = uint32_t(state.lodLevels.size());
    const auto groupBase = uint32_t(state.groups.size());
    const auto refinedBase = uint32_t(state.refinedGroups.size());
    const auto nodeBase = uint32_t(state.nodes.size());
    const auto pageBase = uint32_t(state.pages.size());
    const auto fits = [](size_t current, size_t added) {
        return added <= std::numeric_limits<uint32_t>::max() - current;
    };
    if (!fits(primitiveBase, region.primitiveCount()) || !fits(lodBase, region.lodLevelCount()) ||
        !fits(groupBase, region.groupCount()) || !fits(refinedBase, region.refinedGroups().size()) ||
        !fits(nodeBase, region.nodeCount()) || !fits(pageBase, region.pageCount())) {
        reason = "terrain region directories exceed StreamAsset index limits";
        return false;
    }
    const auto rebaseGroup = [groupBase](uint32_t group) {
        return group == kMeshletStreamInvalidGroupIndex ? group : group + groupBase;
    };
    for (auto primitive : region.primitives()) {
        if (primitive.materialIndex >= materialCount) {
            reason = "terrain region primitive references an undeclared material";
            return false;
        }
        primitive.renderPrimitiveIndex += primitiveBase;
        primitive.materialIndex += materialBase;
        primitive.lodLevelOffset += lodBase;
        primitive.pageOffset += pageBase;
        primitive.fallbackPageOffset += pageBase;
        primitive.groupOffset += groupBase;
        primitive.fallbackGroupOffset += groupBase;
        primitive.nodeOffset += nodeBase;
        state.primitives.push_back(primitive);
    }
    for (auto lod : region.lodLevels()) {
        lod.primitiveIndex += primitiveBase;
        lod.pageOffset += pageBase;
        state.lodLevels.push_back(lod);
    }
    for (auto group : region.groups()) {
        group.primitiveIndex += primitiveBase;
        group.pageIndex += pageBase;
        group.clusterRefinedOffset += refinedBase;
        state.groups.push_back(group);
    }
    for (const uint32_t group : region.refinedGroups()) {
        state.refinedGroups.push_back(rebaseGroup(group));
    }
    for (auto node : region.nodes()) {
        node.primitiveIndex += primitiveBase;
        if (node.childCount != 0) { node.childOffset += nodeBase; }
        node.groupIndex = rebaseGroup(node.groupIndex);
        state.nodes.push_back(node);
    }

    for (uint32_t index = 0; index < region.pageCount(); ++index) {
        auto page = region.pages()[index];
        if (page.compressionMode != uint32_t(MeshletStreamPayloadCompression::None) ||
            page.materialIndex >= materialCount) {
            reason = "terrain region packing requires uncompressed pages with region-local materials";
            return false;
        }
        const auto payload = region.pagePayload(index);
        page.payloadOffset = 0;
        if (!validatePayloadHeader(payload.data(), payload.size(), page, index, reason) ||
            !validateDevicePayloadClusters(payload, page, reason)) {
            return false;
        }
        state.payload.assign(payload.begin(), payload.end());
        MeshletStreamPayloadHeader header;
        std::memcpy(&header, state.payload.data(), sizeof(header));
        header.primitiveIndex += primitiveBase;
        header.materialIndex += materialBase;
        header.lodGroupIndex += groupBase;
        std::memcpy(state.payload.data(), &header, sizeof(header));
        for (uint32_t i = 0; i < header.clusterCount; ++i) {
            auto* bytes = state.payload.data() + header.clusterOffsetBytes + size_t(i) * sizeof(MeshletStreamPayloadCluster);
            MeshletStreamPayloadCluster cluster;
            std::memcpy(&cluster, bytes, sizeof(cluster));
            cluster.primitiveIndex += primitiveBase;
            cluster.materialIndex += materialBase;
            cluster.lodGroupIndex += groupBase;
            cluster.refinedGroupIndex = rebaseGroup(cluster.refinedGroupIndex);
            std::memcpy(bytes, &cluster, sizeof(cluster));
        }
        for (uint32_t i = 0; i < header.materialCount; ++i) {
            auto* bytes = state.payload.data() + header.materialOffsetBytes + size_t(i) * sizeof(uint32_t);
            uint32_t material;
            std::memcpy(&material, bytes, sizeof(material));
            if (material >= materialCount) {
                reason = "terrain region payload references an undeclared material";
                return false;
            }
            material += materialBase;
            std::memcpy(bytes, &material, sizeof(material));
        }
        page.primitiveIndex += primitiveBase;
        page.materialIndex += materialBase;
        page.lodGroupIndex += groupBase;
        page.primitiveGroupOffset += groupBase;
        if (!writePayload(stream, state.payload, page.payloadOffset)) {
            reason = "terrain region page write failed";
            return false;
        }
        state.header.maxPagePayloadBytes = std::max(state.header.maxPagePayloadBytes, uint32_t(page.payloadSize));
        state.pageOffsets.push_back(page.payloadOffset);
        state.pages.push_back(page);
    }
    for (auto geometry : region.geometries()) {
        geometry.primitiveIndex += primitiveBase;
        geometry.renderPrimitiveIndex += primitiveBase;
        geometry.pageOffset += pageBase;
        geometry.pagePayloadOffsetTableOffset += pageBase;
        const auto& last = state.pages[geometry.pageOffset + geometry.pageCount - 1];
        geometry.payloadFileOffset = state.pages[geometry.pageOffset].payloadOffset;
        geometry.payloadFileSize = last.payloadOffset + last.payloadSize - geometry.payloadFileOffset;
        state.geometries.push_back(geometry);
    }
    std::set<uint32_t> terminalPages;
    for (const uint32_t group : region.terminalGroups()) {
        terminalPages.insert(pageBase + region.groups()[group].pageIndex);
    }
    uint64_t terminalBytes = 0;
    for (const uint32_t page : terminalPages) {
        const auto bytes = meshletStreamDevicePayloadSize(state.pages[page]);
        terminalBytes += (bytes + kPageSlotAlignment - 1) / kPageSlotAlignment * kPageSlotAlignment;
    }
    receipt.push_back({{"id", id}, {"firstPage", pageBase}, {"pageCount", region.pageCount()},
        {"terminalPages", terminalPages}, {"terminalBytes", terminalBytes}});
    return true;
}

bool packCookedTerrainRegions(
    const MeshletStreamAssetOfflineBuildDesc& desc, StreamglTFSource& source,
    int32_t sceneIndex, const std::filesystem::path& outputPath, std::string& reason)
{
    if (desc.compressionMode != MeshletStreamPayloadCompression::None || desc.maxNewGeometriesPerInvocation != 0) {
        reason = "terrain region packaging requires uncompressed complete offline cooks";
        return false;
    }
    const auto receiptPath = outputPath.parent_path() / (desc.sourcePath.stem().string() + ".meshstream.regions.json");
    const std::filesystem::path temporary = outputPath.string() + ".packing";
    const std::filesystem::path temporaryReceipt = receiptPath.string() + ".packing";
    std::ofstream stream;
    struct Cleanup {
        std::ofstream& stream;
        const std::filesystem::path& pack;
        const std::filesystem::path& receipt;
        ~Cleanup() {
            stream.close();
            std::error_code ignored;
            std::filesystem::remove(pack, ignored);
            std::filesystem::remove(receipt, ignored);
        }
    } cleanup{stream, temporary, temporaryReceipt};
    if (!openStreamAssetBuildFile(temporary, stream, reason)) { return false; }
    MeshletStreamBuildState state;
    nlohmann::json receipt = nlohmann::json::array();
    state.header = makeStreamFileHeader(desc.sourcePath, 0);
    if (!writeStreamAssetHeaderPlaceholder(stream, state.header, reason)) { return false; }

    std::unordered_map<uint64_t, uint32_t> primitiveMap;
    std::vector<MeshletStreamInstanceInfo> expectedInstances;
    uint32_t materialBase = 0;
    std::set<std::string> ids;
    try {
        const auto& regions = source.terrainRegions.at("regions");
        if (!regions.is_array() || regions.empty()) {
            reason = "terrain region package requires a nonempty region list";
            return false;
        }
        for (const auto& record : regions) {
            const auto id = record.at("id").get<std::string>();
            const auto gltf = record.at("gltf").get<std::string>();
            const auto cook = record.at("streamAsset").get<std::string>();
            const auto primitiveBase = uint32_t(state.primitives.size());
            const auto primitiveCount = record.at("primitiveCount").get<uint32_t>();
            const auto materialCount = record.at("materialCount").get<uint32_t>();
            const auto sibling = [](const std::string& name) {
                const std::filesystem::path path(name);
                return !name.empty() && path == path.filename() && path != "." && path != "..";
            };
            if (id.empty() || !ids.insert(id).second || !sibling(gltf) || !sibling(cook) ||
                primitiveCount == 0 || materialCount == 0 ||
                uint64_t(materialBase) + materialCount > std::numeric_limits<uint32_t>::max() ||
                uint64_t(primitiveBase) + primitiveCount > source.model.meshes.size() ||
                record.at("sourcePrimitiveOffset").get<uint32_t>() != primitiveBase ||
                record.at("sourceInstanceOffset").get<uint32_t>() != expectedInstances.size() ||
                record.at("instanceCount").get<uint32_t>() != primitiveCount ||
                record.at("materialOffset").get<uint32_t>() != materialBase) {
                reason = "terrain region package has invalid names, paths or directory ranges";
                return false;
            }
            MeshletStreamAsset region;
            if (!region.open(source.directory / cook, reason)) {
                reason = "cannot open independent terrain cook " + id + ": " + reason;
                return false;
            }
            if (!region.isCurrentForSource(source.directory / gltf) ||
                region.primitiveCount() != primitiveCount || region.instanceCount() != primitiveCount) {
                reason = "independent terrain cook " + id + " is stale or has a different topology";
                return false;
            }
            for (uint32_t local = 0; local < primitiveCount; ++local) {
                const auto index = primitiveBase + local;
                const auto& packedMesh = source.model.meshes[index];
                auto instance = region.instances()[local];
                if (packedMesh.primitives.size() != 1 || instance.renderNodeIndex != local ||
                    instance.primitiveIndex != local || region.primitives()[local].renderPrimitiveIndex != local ||
                    instance.materialIndex >= materialCount ||
                    packedMesh.primitives[0].material != int32_t(instance.materialIndex + materialBase)) {
                    reason = "terrain region package requires matching ordered single-primitive meshes";
                    return false;
                }
                primitiveMap.emplace(gltfPrimitiveKey(int32_t(index), 0), index);
                instance.primitiveIndex = index;
                instance.renderNodeIndex = index;
                instance.materialIndex += materialBase;
                expectedInstances.push_back(instance);
            }
            if (!appendCookedTerrainRegion(stream, state, region, materialBase, materialCount, id, receipt, reason)) {
                return false;
            }
            source.externalBufferUris.push_back(gltf);
            source.externalBufferUris.push_back(cook);
            materialBase += materialCount;
        }
    } catch (const nlohmann::json::exception& error) {
        reason = std::string("invalid terrain region package: ") + error.what();
        return false;
    }
    if (state.primitives.size() != source.model.meshes.size() ||
        !appendStreamAssetInstancesFromGltf(state, source, sceneIndex, primitiveMap, reason) ||
        state.instances.size() != expectedInstances.size()) {
        if (reason.empty()) { reason = "terrain region package does not cover the aggregate scene"; }
        return false;
    }
    for (size_t i = 0; i < state.instances.size(); ++i) {
        const auto& actual = state.instances[i];
        const auto& expected = expectedInstances[i];
        if (actual.primitiveIndex != expected.primitiveIndex || actual.materialIndex != expected.materialIndex ||
            actual.visible != expected.visible || !std::ranges::equal(actual.worldMatrix, expected.worldMatrix)) {
            reason = "terrain region package changes an independently cooked instance";
            return false;
        }
    }
    state.header.sourceDependencyFingerprint = sourceDependencyFingerprintFor(desc.sourcePath, source.externalBufferUris);
    if (state.header.sourceDependencyFingerprint == 0 ||
        !setStreamSourceDependencies(state, source.externalBufferUris, reason) ||
        !finalizeStreamAssetBuild(stream, state, reason)) {
        if (reason.empty()) { reason = "cannot fingerprint terrain region dependencies"; }
        return false;
    }
    stream.close();
    std::ofstream receiptFile(temporaryReceipt);
    receiptFile << nlohmann::json{{"regions", std::move(receipt)}}.dump(2) << '\n';
    receiptFile.close();
    if (!stream || !receiptFile) {
        reason = "terrain region pack or receipt write failed";
        return false;
    }
    std::error_code error;
    if (!publishFileReplacingDestination(temporary, outputPath, error) ||
        !publishFileReplacingDestination(temporaryReceipt, receiptPath, error)) {
        reason = "cannot publish terrain region pack: " + error.message();
        return false;
    }
    return true;
}

} // namespace

struct MeshletStreamAsset::Impl {
    ~Impl()
    {
#ifdef _WIN32
        if (data != nullptr) {
            UnmapViewOfFile(data);
        }
        if (mapping != nullptr) {
            CloseHandle(mapping);
        }
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
        }
#endif
    }

#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
#endif
    std::vector<uint8_t> ownedData;
    const uint8_t* data = nullptr;
    uint64_t dataSize = 0;
    MeshletStreamFileHeader header;
    std::span<const MeshletStreamPrimitiveInfo> primitives;
    std::span<const MeshletStreamInstanceInfo> instances;
    std::span<const MeshletStreamGeometryInfo> geometries;
    std::span<const MeshletStreamLODLevelInfo> lodLevels;
    std::vector<MeshletStreamGroupInfo> ownedGroups;
    std::vector<uint32_t> legacyRefinedGroups;
    std::vector<uint32_t> terminalGroups;
    std::vector<uint32_t> terminalOffsets;
    std::span<const MeshletStreamGroupInfo> groups;
    std::span<const uint32_t> refinedGroups;
    std::span<const MeshletStreamNodeInfo> nodes;
    std::span<const MeshletStreamPageInfo> pages;
    std::vector<MeshletStreamPageInfo> devicePages;
    std::span<const uint64_t> pageOffsets;
    std::span<const char> sourceDependencyPaths;
    std::span<const MeshletStreamAssemblyDescriptor> assemblies;
    std::span<const MeshletStreamAssemblyPartPlacement> assemblyParts;
    std::span<const MeshletStreamAssemblyBoneInfluence> assemblyBoneInfluences;
    std::span<const MeshletStreamAssemblyInstance> assemblyInstances;
    std::span<const MeshletStreamVoxelCluster> voxelClusters;
    std::span<const MeshletStreamVoxelBrick> voxelBricks;
    std::span<const MeshletStreamVoxelAttribute> voxelAttributes;
    std::span<const MeshletStreamVoxelInstance> voxelInstances;
};

MeshletStreamAsset::MeshletStreamAsset() = default;

MeshletStreamAsset::~MeshletStreamAsset()
{
    close();
}

MeshletStreamAsset::MeshletStreamAsset(MeshletStreamAsset&& other) noexcept
    : path_(std::move(other.path_))
    , impl_(other.impl_)
{
    other.impl_ = nullptr;
}

MeshletStreamAsset& MeshletStreamAsset::operator=(MeshletStreamAsset&& other) noexcept
{
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool MeshletStreamAsset::open(const std::filesystem::path& path, std::string& reason)
{
    close();
    reason.clear();

    auto impl = std::make_unique<Impl>();
    impl->dataSize = sourceFileSizeFor(path);
    if (impl->dataSize == 0) {
        reason = "streamasset file is empty or cannot be stat'ed";
        return false;
    }

#ifdef _WIN32
    impl->file = CreateFileW(
        path.wstring().c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (impl->file == INVALID_HANDLE_VALUE) {
        reason = "streamasset file cannot be opened";
        return false;
    }
    LARGE_INTEGER fileSize{};
    if (!GetFileSizeEx(impl->file, &fileSize) || fileSize.QuadPart <= 0) {
        reason = "streamasset file size is invalid";
        return false;
    }
    impl->dataSize = static_cast<uint64_t>(fileSize.QuadPart);
    impl->mapping = CreateFileMappingW(impl->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (impl->mapping == nullptr) {
        reason = "streamasset file cannot be memory mapped";
        return false;
    }
    impl->data = static_cast<const uint8_t*>(MapViewOfFile(impl->mapping, FILE_MAP_READ, 0, 0, 0));
    if (impl->data == nullptr) {
        reason = "streamasset file mapping view cannot be opened";
        return false;
    }
#else
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        reason = "streamasset file cannot be opened";
        return false;
    }
    impl->ownedData.resize(static_cast<size_t>(impl->dataSize));
    file.read(reinterpret_cast<char*>(impl->ownedData.data()), static_cast<std::streamsize>(impl->ownedData.size()));
    if (!file) {
        reason = "streamasset file cannot be read";
        return false;
    }
    impl->data = impl->ownedData.data();
#endif

    if (impl->dataSize < sizeof(MeshletStreamFileHeader)) {
        reason = "streamasset header is truncated";
        return false;
    }

    std::memcpy(&impl->header, impl->data, sizeof(impl->header));
    if (std::memcmp(impl->header.magic, kMeshletStreamMagic.data(), kMeshletStreamMagic.size()) != 0 ||
        (impl->header.version != 10 && impl->header.version != kMeshletStreamVersion && impl->header.version != kMeshletStreamLegacyVersion) ||
        impl->header.endian != kMeshletStreamEndian) {
        reason = "streamasset header magic or version is unsupported";
        return false;
    }
    if (impl->header.fileSize != impl->dataSize ||
        !meshletStreamBuildParamsMatch(impl->header) ||
        impl->header.sourceDependencyFingerprint == 0 ||
        impl->header.maxPagePayloadBytes == 0 ||
        impl->header.groupCount == 0 ||
        impl->header.groupCount != impl->header.pageCount ||
        impl->header.nodeCount == 0) {
        reason = "streamasset header metadata is invalid";
        return false;
    }
    if (!rangeWithin<MeshletStreamPrimitiveInfo>(impl->dataSize, impl->header.primitiveOffset, impl->header.primitiveCount) ||
        !rangeWithin<MeshletStreamInstanceInfo>(impl->dataSize, impl->header.instanceOffset, impl->header.instanceCount) ||
        !rangeWithin<MeshletStreamGeometryInfo>(impl->dataSize, impl->header.geometryOffset, impl->header.geometryCount) ||
        !rangeWithin<MeshletStreamLODLevelInfo>(impl->dataSize, impl->header.lodLevelOffset, impl->header.lodLevelCount) ||
        (impl->header.version == kMeshletStreamLegacyVersion
            ? !rangeWithin<MeshletStreamLegacyGroupInfo>(impl->dataSize, impl->header.groupInfoOffset, impl->header.groupCount)
            : (!rangeWithin<MeshletStreamGroupInfo>(impl->dataSize, impl->header.groupInfoOffset, impl->header.groupCount) ||
                !rangeWithin<uint32_t>(impl->dataSize, impl->header.reservedClusterRefOffset, impl->header.reservedClusterRefCount))) ||
        !rangeWithin<MeshletStreamNodeInfo>(impl->dataSize, impl->header.nodeInfoOffset, impl->header.nodeCount) ||
        !rangeWithin<MeshletStreamPageInfo>(impl->dataSize, impl->header.pageInfoOffset, impl->header.pageCount) ||
        !rangeWithin<uint64_t>(impl->dataSize, impl->header.pageOffsetTableOffset, impl->header.pageCount) ||
        !rangeWithin<char>(
            impl->dataSize,
            impl->header.sourceDependencyPathOffset,
            impl->header.sourceDependencyPathByteCount)) {
        reason = "streamasset directory exceeds file bounds";
        return false;
    }

    impl->primitives = makeSpan<MeshletStreamPrimitiveInfo>(impl->data, impl->header.primitiveOffset, impl->header.primitiveCount);
    impl->instances = makeSpan<MeshletStreamInstanceInfo>(impl->data, impl->header.instanceOffset, impl->header.instanceCount);
    impl->geometries = makeSpan<MeshletStreamGeometryInfo>(impl->data, impl->header.geometryOffset, impl->header.geometryCount);
    impl->lodLevels = makeSpan<MeshletStreamLODLevelInfo>(impl->data, impl->header.lodLevelOffset, impl->header.lodLevelCount);
    impl->ownedGroups.resize(impl->header.groupCount);
    if (impl->header.version == kMeshletStreamLegacyVersion) {
        const auto legacyGroups = makeSpan<MeshletStreamLegacyGroupInfo>(
            impl->data, impl->header.groupInfoOffset, impl->header.groupCount);
        for (size_t group = 0; group < legacyGroups.size(); ++group) {
            std::memcpy(&impl->ownedGroups[group], &legacyGroups[group], sizeof(MeshletStreamLegacyGroupInfo));
        }
    } else {
        const auto storedGroups = makeSpan<MeshletStreamGroupInfo>(
            impl->data, impl->header.groupInfoOffset, impl->header.groupCount);
        std::copy(storedGroups.begin(), storedGroups.end(), impl->ownedGroups.begin());
        impl->refinedGroups = makeSpan<uint32_t>(
            impl->data, impl->header.reservedClusterRefOffset, impl->header.reservedClusterRefCount);
    }
    impl->groups = impl->ownedGroups;
    impl->nodes = makeSpan<MeshletStreamNodeInfo>(impl->data, impl->header.nodeInfoOffset, impl->header.nodeCount);
    impl->pages = makeSpan<MeshletStreamPageInfo>(impl->data, impl->header.pageInfoOffset, impl->header.pageCount);
    impl->pageOffsets = makeSpan<uint64_t>(impl->data, impl->header.pageOffsetTableOffset, impl->header.pageCount);
    impl->sourceDependencyPaths = makeSpan<char>(
        impl->data,
        impl->header.sourceDependencyPathOffset,
        impl->header.sourceDependencyPathByteCount);

    size_t dependencyPathOffset = 0;
    for (uint32_t dependencyIndex = 0;
         dependencyIndex < impl->header.sourceDependencyCount;
         ++dependencyIndex) {
        if (dependencyPathOffset >= impl->sourceDependencyPaths.size()) {
            reason = "streamasset source dependency directory is truncated";
            return false;
        }
        const char* pathBegin = impl->sourceDependencyPaths.data() + dependencyPathOffset;
        const size_t remainingBytes = impl->sourceDependencyPaths.size() - dependencyPathOffset;
        const void* terminator = std::memchr(pathBegin, '\0', remainingBytes);
        if (terminator == nullptr || terminator == pathBegin) {
            reason = "streamasset source dependency path is invalid";
            return false;
        }
        dependencyPathOffset =
            static_cast<const char*>(terminator) - impl->sourceDependencyPaths.data() + 1u;
    }
    if (dependencyPathOffset != impl->sourceDependencyPaths.size()) {
        reason = "streamasset source dependency directory size is invalid";
        return false;
    }

    // Optional trailing directories (chaining from EOF backwards: Voxels -> Assemblies).
    const uint64_t dependencyEndOffset =
        impl->header.sourceDependencyPathOffset + impl->header.sourceDependencyPathByteCount;
    uint64_t trailingEndOffset = impl->dataSize;

    if (trailingEndOffset >= dependencyEndOffset + sizeof(MeshletStreamVoxelDirectoryFooter)) {
        const uint64_t vFooterOffset = trailingEndOffset - sizeof(MeshletStreamVoxelDirectoryFooter);
        MeshletStreamVoxelDirectoryFooter vFooter{};
        std::memcpy(&vFooter, impl->data + vFooterOffset, sizeof(vFooter));
        if (std::memcmp(vFooter.magic, kMeshletStreamVoxelFooterMagic.data(), kMeshletStreamVoxelFooterMagic.size()) == 0 &&
            vFooter.endMagic == kMeshletStreamVoxelFooterEndMagic) {
            if (vFooter.version != kMeshletStreamVoxelFooterVersion ||
                vFooter.sectionStartOffset < dependencyEndOffset ||
                vFooter.sectionStartOffset > vFooterOffset ||
                !rangeWithin<MeshletStreamVoxelCluster>(vFooterOffset, vFooter.clusterOffset, vFooter.clusterCount) ||
                !rangeWithin<MeshletStreamVoxelBrick>(vFooterOffset, vFooter.brickOffset, vFooter.brickCount) ||
                !rangeWithin<MeshletStreamVoxelAttribute>(vFooterOffset, vFooter.attributeOffset, vFooter.attributeCount) ||
                !rangeWithin<MeshletStreamVoxelInstance>(vFooterOffset, vFooter.instanceOffset, vFooter.instanceCount) ||
                vFooter.clusterOffset < vFooter.sectionStartOffset ||
                vFooter.brickOffset < vFooter.sectionStartOffset ||
                vFooter.attributeOffset < vFooter.sectionStartOffset ||
                vFooter.instanceOffset < vFooter.sectionStartOffset) {
                reason = "streamasset voxel directory footer is invalid or out of bounds";
                return false;
            }
            impl->voxelClusters = makeSpan<MeshletStreamVoxelCluster>(impl->data, vFooter.clusterOffset, vFooter.clusterCount);
            impl->voxelBricks = makeSpan<MeshletStreamVoxelBrick>(impl->data, vFooter.brickOffset, vFooter.brickCount);
            impl->voxelAttributes = makeSpan<MeshletStreamVoxelAttribute>(impl->data, vFooter.attributeOffset, vFooter.attributeCount);
            impl->voxelInstances = makeSpan<MeshletStreamVoxelInstance>(impl->data, vFooter.instanceOffset, vFooter.instanceCount);
            trailingEndOffset = vFooter.sectionStartOffset;
        }
    }

    if (trailingEndOffset >= dependencyEndOffset + sizeof(MeshletStreamAssemblyDirectoryFooter)) {
        const uint64_t footerOffset = trailingEndOffset - sizeof(MeshletStreamAssemblyDirectoryFooter);
        MeshletStreamAssemblyDirectoryFooter footer{};
        std::memcpy(&footer, impl->data + footerOffset, sizeof(footer));
        if (std::memcmp(footer.magic, kMeshletStreamAssemblyFooterMagic.data(), kMeshletStreamAssemblyFooterMagic.size()) == 0 &&
            footer.endMagic == kMeshletStreamAssemblyFooterEndMagic) {
            if (footer.version != kMeshletStreamAssemblyFooterVersion ||
                footer.sectionStartOffset < dependencyEndOffset ||
                footer.sectionStartOffset > footerOffset ||
                !rangeWithin<MeshletStreamAssemblyDescriptor>(footerOffset, footer.assemblyOffset, footer.assemblyCount) ||
                !rangeWithin<MeshletStreamAssemblyPartPlacement>(footerOffset, footer.partOffset, footer.partCount) ||
                !rangeWithin<MeshletStreamAssemblyBoneInfluence>(footerOffset, footer.boneInfluenceOffset, footer.boneInfluenceCount) ||
                !rangeWithin<MeshletStreamAssemblyInstance>(footerOffset, footer.instanceOffset, footer.instanceCount) ||
                footer.assemblyOffset < footer.sectionStartOffset ||
                footer.partOffset < footer.sectionStartOffset ||
                footer.boneInfluenceOffset < footer.sectionStartOffset ||
                footer.instanceOffset < footer.sectionStartOffset) {
                reason = "streamasset assembly directory footer is invalid or out of bounds";
                return false;
            }
            impl->assemblies = makeSpan<MeshletStreamAssemblyDescriptor>(impl->data, footer.assemblyOffset, footer.assemblyCount);
            impl->assemblyParts = makeSpan<MeshletStreamAssemblyPartPlacement>(impl->data, footer.partOffset, footer.partCount);
            impl->assemblyBoneInfluences = makeSpan<MeshletStreamAssemblyBoneInfluence>(impl->data, footer.boneInfluenceOffset, footer.boneInfluenceCount);
            impl->assemblyInstances = makeSpan<MeshletStreamAssemblyInstance>(impl->data, footer.instanceOffset, footer.instanceCount);
            if (!validateStreamAssemblies(
                    impl->primitives,
                    impl->instances,
                    impl->assemblies,
                    impl->assemblyParts,
                    impl->assemblyBoneInfluences,
                    impl->assemblyInstances,
                    reason)) {
                return false;
            }
        }
    }

    if (!impl->voxelClusters.empty() || !impl->assemblies.empty()) {
        if (!validateStreamVoxels(
                impl->voxelClusters,
                impl->voxelBricks,
                impl->voxelAttributes,
                impl->voxelInstances,
                impl->assemblies,
                reason,
                impl->assemblyParts)) {
            return false;
        }
    }

    for (uint32_t primitiveIndex = 0; primitiveIndex < impl->primitives.size(); ++primitiveIndex) {
        const MeshletStreamPrimitiveInfo& primitive = impl->primitives[primitiveIndex];
        if (primitive.lodLevelCount == 0 ||
            primitive.pageCount == 0 ||
            primitive.groupCount == 0 ||
            primitive.pageCount != primitive.groupCount ||
            primitive.fallbackPageCount == 0 ||
            primitive.fallbackGroupCount == 0 ||
            primitive.lodLevelOffset > impl->lodLevels.size() ||
            primitive.lodLevelCount > impl->lodLevels.size() - primitive.lodLevelOffset ||
            primitive.pageOffset > impl->pages.size() ||
            primitive.pageCount > impl->pages.size() - primitive.pageOffset ||
            primitive.fallbackPageOffset > impl->pages.size() ||
            primitive.fallbackPageCount > impl->pages.size() - primitive.fallbackPageOffset ||
            primitive.groupOffset > impl->groups.size() ||
            primitive.groupCount > impl->groups.size() - primitive.groupOffset ||
            primitive.fallbackGroupOffset > impl->groups.size() ||
            primitive.fallbackGroupCount > impl->groups.size() - primitive.fallbackGroupOffset ||
            primitive.nodeOffset > impl->nodes.size() ||
            primitive.nodeCount > impl->nodes.size() - primitive.nodeOffset) {
            reason = "streamasset primitive directory contains invalid ranges";
            return false;
        }
    }

    if (impl->geometries.size() != impl->primitives.size()) {
        reason = "streamasset geometry directory does not match primitive directory";
        return false;
    }
    for (uint32_t geometryIndex = 0; geometryIndex < impl->geometries.size(); ++geometryIndex) {
        const MeshletStreamGeometryInfo& geometry = impl->geometries[geometryIndex];
        if (geometry.primitiveIndex >= impl->primitives.size() ||
            geometry.pageCount == 0 ||
            geometry.pageOffset > impl->pages.size() ||
            geometry.pageCount > impl->pages.size() - geometry.pageOffset ||
            geometry.pagePayloadOffsetTableOffset > impl->pageOffsets.size() ||
            geometry.pagePayloadOffsetTableCount != geometry.pageCount ||
            geometry.pagePayloadOffsetTableCount >
                impl->pageOffsets.size() - geometry.pagePayloadOffsetTableOffset) {
            reason = "streamasset geometry directory contains invalid ranges";
            return false;
        }

        const MeshletStreamPrimitiveInfo& primitive = impl->primitives[geometry.primitiveIndex];
        if (geometry.pageOffset != primitive.pageOffset ||
            geometry.pageCount != primitive.pageCount ||
            geometry.renderPrimitiveIndex != primitive.renderPrimitiveIndex ||
            geometry.pagePayloadOffsetTableOffset != primitive.pageOffset) {
            reason = "streamasset geometry directory does not match primitive ranges";
            return false;
        }
    }

    for (const MeshletStreamInstanceInfo& instance : impl->instances) {
        if (instance.primitiveIndex >= impl->primitives.size()) {
            reason = "streamasset instance directory references an invalid primitive";
            return false;
        }
    }

    for (uint32_t lodIndex = 0; lodIndex < impl->lodLevels.size(); ++lodIndex) {
        const MeshletStreamLODLevelInfo& lod = impl->lodLevels[lodIndex];
        if (lod.primitiveIndex >= impl->primitives.size() ||
            lod.pageCount == 0 ||
            lod.pageOffset > impl->pages.size() ||
            lod.pageCount > impl->pages.size() - lod.pageOffset) {
            reason = "streamasset LOD directory contains invalid ranges";
            return false;
        }
        for (uint32_t localPage = 0; localPage < lod.pageCount; ++localPage) {
            const MeshletStreamPageInfo& page = impl->pages[lod.pageOffset + localPage];
            if (page.primitiveIndex != lod.primitiveIndex || page.lodLevel != lod.lodLevel) {
                reason = "streamasset LOD directory does not match page directory";
                return false;
            }
        }
    }

    for (uint32_t groupIndex = 0; groupIndex < impl->groups.size(); ++groupIndex) {
        const MeshletStreamGroupInfo& group = impl->groups[groupIndex];
        if (group.primitiveIndex >= impl->primitives.size() ||
            group.pageIndex >= impl->pages.size() ||
            group.clusterCount == 0 ||
            group.clusterCount > kMeshletLODGroupSize ||
            !validStreamGroupMetric(group)) {
            reason = "streamasset group directory contains invalid ranges";
            return false;
        }
        const MeshletStreamPrimitiveInfo& primitive = impl->primitives[group.primitiveIndex];
        const MeshletStreamPageInfo& page = impl->pages[group.pageIndex];
        if (groupIndex < primitive.groupOffset ||
            groupIndex >= primitive.groupOffset + primitive.groupCount ||
            group.pageIndex != primitive.pageOffset + (groupIndex - primitive.groupOffset) ||
            page.primitiveIndex != group.primitiveIndex ||
            page.lodLevel != group.lodLevel ||
            page.lodGroupIndex != groupIndex ||
            page.primitiveGroupOffset != primitive.groupOffset ||
            page.clusterCount != group.clusterCount) {
            reason = "streamasset group directory does not match primitive/page directories";
            return false;
        }
    }
    if (!streamHierarchyValid(impl->primitives, impl->groups, impl->nodes)) {
        reason = "streamasset hierarchy node directory is invalid";
        return false;
    }

    for (uint32_t pageIndex = 0; pageIndex < impl->header.pageCount; ++pageIndex) {
        const MeshletStreamPageInfo& page = impl->pages[pageIndex];
        if (page.primitiveIndex >= impl->primitives.size() ||
            page.payloadOffset != impl->pageOffsets[pageIndex] ||
            page.payloadOffset % kFileAlignment != 0 ||
            page.payloadOffset > impl->dataSize ||
            page.payloadSize > impl->dataSize - page.payloadOffset ||
            page.uncompressedSize == 0 ||
            (page.payloadFlags & kMeshletStreamPayloadCompactShading) != 0u ||
            page.payloadSize == 0 ||
            page.payloadSize > std::numeric_limits<uint32_t>::max() ||
            !meshletStreamCompressionSupported(page.compressionMode) ||
            (page.compressionMode == uint32_t(MeshletStreamPayloadCompression::GPUTiles) &&
                (impl->header.version < 10 || !(page.payloadFlags & kMeshletStreamPayloadCompactPositions))) ||
            (page.compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::None) &&
                page.payloadSize != page.uncompressedSize) ||
            (page.compressionMode != static_cast<uint32_t>(MeshletStreamPayloadCompression::None) &&
                page.uncompressedSize < sizeof(MeshletStreamPayloadHeader)) ||
            page.uncompressedSize > impl->header.maxPagePayloadBytes) {
            reason = "streamasset page payload exceeds file bounds";
            return false;
        }
    }

    for (const MeshletStreamGeometryInfo& geometry : impl->geometries) {
        uint64_t payloadFileBegin = std::numeric_limits<uint64_t>::max();
        uint64_t payloadFileEnd = 0;
        for (uint32_t page = 0; page < geometry.pageCount; ++page) {
            const MeshletStreamPageInfo& pageInfo = impl->pages[geometry.pageOffset + page];
            payloadFileBegin = std::min(payloadFileBegin, pageInfo.payloadOffset);
            payloadFileEnd = std::max(payloadFileEnd, pageInfo.payloadOffset + pageInfo.payloadSize);
        }
        const uint64_t expectedOffset =
            payloadFileBegin == std::numeric_limits<uint64_t>::max() ? 0u : payloadFileBegin;
        const uint64_t expectedSize = payloadFileEnd > payloadFileBegin ? payloadFileEnd - payloadFileBegin : 0u;
        if (geometry.payloadFileOffset != expectedOffset || geometry.payloadFileSize != expectedSize) {
            reason = "streamasset geometry payload span does not match page directory";
            return false;
        }
    }

    if (impl->header.version == kMeshletStreamLegacyVersion) {
        // Legacy assets store DAG edges only in payloads. Recover them once at open;
        // current assets keep payload decoding deferred until the page is requested.
        std::vector<uint8_t> scratch;
        for (MeshletStreamGroupInfo& group : impl->ownedGroups) {
            const MeshletStreamPageInfo& page = impl->pages[group.pageIndex];
            std::span<const uint8_t> decoded;
            if (!decodeMeshletStreamPayloadForDevice(page,
                    {impl->data + page.payloadOffset, static_cast<size_t>(page.payloadSize)},
                    scratch, decoded, reason)) {
                reason = "legacy streamasset topology recovery failed: " + reason;
                return false;
            }
            MeshletStreamPayloadHeader header;
            std::memcpy(&header, decoded.data(), sizeof(header));
            group.clusterRefinedOffset = static_cast<uint32_t>(impl->legacyRefinedGroups.size());
            for (uint32_t cluster = 0; cluster < header.clusterCount; ++cluster) {
                MeshletStreamPayloadCluster payloadCluster;
                std::memcpy(&payloadCluster,
                    decoded.data() + header.clusterOffsetBytes + cluster * sizeof(payloadCluster),
                    sizeof(payloadCluster));
                impl->legacyRefinedGroups.push_back(payloadCluster.refinedGroupIndex);
            }
        }
        impl->refinedGroups = impl->legacyRefinedGroups;
    }
    if (!validateStreamTopology(impl->primitives, impl->ownedGroups, impl->refinedGroups,
            impl->terminalGroups, impl->terminalOffsets,
            impl->header.version >= kMeshletStreamVersion, reason)) {
        return false;
    }

    if (impl->header.version == kMeshletStreamLegacyVersion) {
        for (uint32_t groupIndex : impl->terminalGroups) {
            impl->ownedGroups[groupIndex].flags = kMeshletStreamGroupTerminal;
        }
    }

    path_ = path;
    impl_ = impl.release();
    return true;
}

void MeshletStreamAsset::close()
{
    if (impl_ == nullptr) {
        return;
    }
    delete impl_;
    impl_ = nullptr;
    path_.clear();
}

bool MeshletStreamAsset::valid() const
{
    return impl_ != nullptr && impl_->data != nullptr;
}

bool MeshletStreamAsset::isCurrentForSource(const std::filesystem::path& sourcePath) const
{
    std::string reason;
    return valid() && impl_->header.reserved1 == kGeometryCookRevision &&
        validateSourceDependencies(sourcePath, reason);
}

bool MeshletStreamAsset::validateSourceDependencies(const std::filesystem::path& sourcePath, std::string& reason) const
{
    reason.clear();
    if (!valid()) {
        reason = "streamasset is not open";
        return false;
    }
    std::vector<std::string_view> externalBufferUris;
    externalBufferUris.reserve(impl_->header.sourceDependencyCount);
    size_t dependencyPathOffset = 0;
    while (dependencyPathOffset < impl_->sourceDependencyPaths.size()) {
        const char* path = impl_->sourceDependencyPaths.data() + dependencyPathOffset;
        const size_t pathByteSize = std::strlen(path);
        externalBufferUris.emplace_back(path, pathByteSize);
        dependencyPathOffset += pathByteSize + 1u;
    }
    const uint64_t sourceDependencyFingerprint =
        sourceDependencyFingerprintFor(sourcePath, externalBufferUris);
    if (sourceDependencyFingerprint == 0 ||
        impl_->header.sourceFileSize != sourceFileSizeFor(sourcePath) ||
        impl_->header.sourceWriteTime != sourceWriteTimeFor(sourcePath) ||
        impl_->header.sourceDependencyFingerprint != sourceDependencyFingerprint) {
        reason = "source file or external buffer dependencies changed or are unavailable";
        return false;
    }
    if (!meshletStreamBuildParamsMatch(impl_->header)) {
        reason = "meshlet build parameters changed";
        return false;
    }
    return true;
}

bool MeshletStreamAsset::isRuntimeCompatibleForSource(const std::filesystem::path& sourcePath, std::string& reason) const
{
    if (!validateSourceDependencies(sourcePath, reason)) {
        return false;
    }
    if (impl_->header.reserved1 == kGeometryCookRevision) {
        return true;
    }
    reason = "geometry cook revision " + std::to_string(impl_->header.reserved1) +
        " requires re-cooking for revision " + std::to_string(kGeometryCookRevision);
    return false;
}

uint32_t MeshletStreamAsset::cookRevision() const
{
    return valid() ? impl_->header.reserved1 : 0;
}

uint32_t MeshletStreamAsset::primitiveCount() const
{
    return valid() ? impl_->header.primitiveCount : 0;
}

uint32_t MeshletStreamAsset::instanceCount() const
{
    return valid() ? impl_->header.instanceCount : 0;
}

uint32_t MeshletStreamAsset::geometryCount() const
{
    return valid() ? impl_->header.geometryCount : 0;
}

uint32_t MeshletStreamAsset::lodLevelCount() const
{
    return valid() ? impl_->header.lodLevelCount : 0;
}

uint32_t MeshletStreamAsset::groupCount() const
{
    return valid() ? impl_->header.groupCount : 0;
}

uint32_t MeshletStreamAsset::nodeCount() const
{
    return valid() ? impl_->header.nodeCount : 0;
}

uint32_t MeshletStreamAsset::pageCount() const
{
    return valid() ? impl_->header.pageCount : 0;
}

bool MeshletStreamAsset::hasAssemblies() const
{
    return valid() && !impl_->assemblies.empty();
}

uint32_t MeshletStreamAsset::assemblyCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->assemblies.size()) : 0;
}

uint32_t MeshletStreamAsset::assemblyPartCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->assemblyParts.size()) : 0;
}

uint32_t MeshletStreamAsset::assemblyBoneInfluenceCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->assemblyBoneInfluences.size()) : 0;
}

uint32_t MeshletStreamAsset::assemblyInstanceCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->assemblyInstances.size()) : 0;
}

bool MeshletStreamAsset::hasVoxels() const
{
    return valid() && !impl_->voxelClusters.empty() && !impl_->voxelBricks.empty();
}

uint32_t MeshletStreamAsset::voxelClusterCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->voxelClusters.size()) : 0;
}

uint32_t MeshletStreamAsset::voxelBrickCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->voxelBricks.size()) : 0;
}

uint32_t MeshletStreamAsset::voxelAttributeCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->voxelAttributes.size()) : 0;
}

uint32_t MeshletStreamAsset::voxelInstanceCount() const
{
    return valid() ? static_cast<uint32_t>(impl_->voxelInstances.size()) : 0;
}

uint32_t MeshletStreamAsset::maxPagePayloadBytes() const
{
    return valid() ? impl_->header.maxPagePayloadBytes : 0;
}

uint32_t MeshletStreamAsset::maxClusterVertices() const
{
    return valid() ? impl_->header.maxVertices : 0;
}

uint32_t MeshletStreamAsset::maxClusterTriangles() const
{
    return valid() ? impl_->header.maxTriangles : 0;
}

uint32_t MeshletStreamAsset::maxPageClusters() const
{
    return valid() ? impl_->header.lodGroupSize : 0;
}

uint64_t MeshletStreamAsset::sourceFileSize() const
{
    return valid() ? impl_->header.sourceFileSize : 0;
}

int64_t MeshletStreamAsset::sourceWriteTime() const
{
    return valid() ? impl_->header.sourceWriteTime : 0;
}

std::span<const MeshletStreamPrimitiveInfo> MeshletStreamAsset::primitives() const
{
    return valid() ? impl_->primitives : std::span<const MeshletStreamPrimitiveInfo>{};
}

std::span<const MeshletStreamInstanceInfo> MeshletStreamAsset::instances() const
{
    return valid() ? impl_->instances : std::span<const MeshletStreamInstanceInfo>{};
}

std::span<const MeshletStreamGeometryInfo> MeshletStreamAsset::geometries() const
{
    return valid() ? impl_->geometries : std::span<const MeshletStreamGeometryInfo>{};
}

std::span<const MeshletStreamLODLevelInfo> MeshletStreamAsset::lodLevels() const
{
    return valid() ? impl_->lodLevels : std::span<const MeshletStreamLODLevelInfo>{};
}

std::span<const MeshletStreamGroupInfo> MeshletStreamAsset::groups() const
{
    return valid() ? impl_->groups : std::span<const MeshletStreamGroupInfo>{};
}

std::span<const uint32_t> MeshletStreamAsset::refinedGroups() const
{
    return valid() ? impl_->refinedGroups : std::span<const uint32_t>{};
}

std::span<const uint32_t> MeshletStreamAsset::terminalGroups() const
{
    return valid() ? std::span<const uint32_t>(impl_->terminalGroups) : std::span<const uint32_t>{};
}

std::span<const uint32_t> MeshletStreamAsset::primitiveTerminalGroups(uint32_t primitiveIndex) const
{
    if (!valid() || primitiveIndex >= impl_->primitives.size()) {
        return {};
    }
    return std::span<const uint32_t>(impl_->terminalGroups).subspan(
        impl_->terminalOffsets[primitiveIndex],
        impl_->terminalOffsets[primitiveIndex + 1] - impl_->terminalOffsets[primitiveIndex]);
}

std::span<const MeshletStreamNodeInfo> MeshletStreamAsset::nodes() const
{
    return valid() ? impl_->nodes : std::span<const MeshletStreamNodeInfo>{};
}

std::span<const MeshletStreamPageInfo> MeshletStreamAsset::pages() const
{
    return valid() ? impl_->pages : std::span<const MeshletStreamPageInfo>{};
}

std::span<const uint64_t> MeshletStreamAsset::pagePayloadOffsets() const
{
    return valid() ? impl_->pageOffsets : std::span<const uint64_t>{};
}

std::span<const uint64_t> MeshletStreamAsset::geometryPagePayloadOffsets(uint32_t geometryIndex) const
{
    if (!valid() || geometryIndex >= impl_->geometries.size()) {
        return {};
    }
    const MeshletStreamGeometryInfo& geometry = impl_->geometries[geometryIndex];
    return std::span<const uint64_t>(
        impl_->pageOffsets.data() + geometry.pagePayloadOffsetTableOffset,
        static_cast<size_t>(geometry.pagePayloadOffsetTableCount));
}

std::span<const uint8_t> MeshletStreamAsset::pagePayload(uint32_t pageIndex) const
{
    if (!valid() || pageIndex >= impl_->pages.size()) {
        return {};
    }
    const MeshletStreamPageInfo& page = impl_->pages[pageIndex];
    return std::span<const uint8_t>(
        impl_->data + page.payloadOffset,
        static_cast<size_t>(page.payloadSize));
}

std::span<const MeshletStreamAssemblyDescriptor> MeshletStreamAsset::assemblies() const
{
    return valid() ? impl_->assemblies : std::span<const MeshletStreamAssemblyDescriptor>{};
}

std::span<const MeshletStreamAssemblyPartPlacement> MeshletStreamAsset::assemblyParts() const
{
    return valid() ? impl_->assemblyParts : std::span<const MeshletStreamAssemblyPartPlacement>{};
}

std::span<const MeshletStreamAssemblyBoneInfluence> MeshletStreamAsset::assemblyBoneInfluences() const
{
    return valid() ? impl_->assemblyBoneInfluences : std::span<const MeshletStreamAssemblyBoneInfluence>{};
}

std::span<const MeshletStreamAssemblyInstance> MeshletStreamAsset::assemblyInstances() const
{
    return valid() ? impl_->assemblyInstances : std::span<const MeshletStreamAssemblyInstance>{};
}

std::span<const MeshletStreamVoxelCluster> MeshletStreamAsset::voxelClusters() const
{
    return valid() ? impl_->voxelClusters : std::span<const MeshletStreamVoxelCluster>{};
}

std::span<const MeshletStreamVoxelBrick> MeshletStreamAsset::voxelBricks() const
{
    return valid() ? impl_->voxelBricks : std::span<const MeshletStreamVoxelBrick>{};
}

std::span<const MeshletStreamVoxelAttribute> MeshletStreamAsset::voxelAttributes() const
{
    return valid() ? impl_->voxelAttributes : std::span<const MeshletStreamVoxelAttribute>{};
}

std::span<const MeshletStreamVoxelInstance> MeshletStreamAsset::voxelInstances() const
{
    return valid() ? impl_->voxelInstances : std::span<const MeshletStreamVoxelInstance>{};
}

bool MeshletStreamAsset::compactShadingForDevice(std::string& reason)
{
    if (!valid()) { reason = "Compact shading requires an open asset"; return false; }
    constexpr uint32_t flags = kMeshletStreamPayloadAttributeNormal | kMeshletStreamPayloadAttributeTangent;
    for (const auto& page : impl_->pages) {
        if ((page.attributeFlags & flags) && page.compressionMode == uint32_t(MeshletStreamPayloadCompression::GPUTiles)) {
            reason = "Compact shading requires a raw/ByteRle cook; GPU tile layouts cannot be resized during upload";
            return false;
        }
    }
    if (impl_->devicePages.empty()) { impl_->devicePages.assign(impl_->pages.begin(), impl_->pages.end()); }
    for (auto& page : impl_->devicePages) {
        if (page.attributeFlags & flags) { page.payloadFlags |= kMeshletStreamPayloadCompactShading; }
    }
    impl_->pages = impl_->devicePages;
    return true;
}

namespace {
bool compactDevicePositions(
    const MeshletStreamPageInfo& page,
    std::span<const uint8_t> payload,
    std::vector<uint8_t>& storage,
    std::span<const uint8_t>& output,
    std::string& reason)
{
    if ((page.payloadFlags & kMeshletStreamPayloadCompactPositions) != 0u) {
        output = payload;
        return true;
    }
    MeshletStreamPayloadHeader header;
    std::memcpy(&header, payload.data(), sizeof(header));
    const uint64_t end = uint64_t(header.positionOffsetBytes) + uint64_t(header.vertexCount) * 16u;
    const uint64_t clusterEnd = uint64_t(header.clusterOffsetBytes) +
        uint64_t(header.clusterCount) * sizeof(MeshletStreamPayloadCluster);
    // Only canonical, disjoint sections can be shifted. Validate before writing
    // so malformed caches cannot underflow an offset or corrupt another array.
    if (end > payload.size() || header.positionOffsetBytes < clusterEnd ||
        header.clusterOffsetBytes < sizeof(header)) {
        reason = "streamasset legacy position section is not disjoint";
        return false;
    }
    for (uint32_t offset : {header.normalOffsetBytes, header.tangentOffsetBytes,
             header.texcoord0OffsetBytes, header.materialOffsetBytes, header.triangleOffsetBytes}) {
        if (offset != 0u && offset < end) {
            reason = "streamasset legacy attribute overlaps its position section";
            return false;
        }
    }
    if (payload.data() != storage.data()) {
        storage.assign(payload.begin(), payload.end());
    }
    const uint32_t saved = uint32_t(uint64_t(page.vertexCount) * 4u & ~uint64_t(15));
    auto* positions = storage.data() + header.positionOffsetBytes;
    for (uint32_t i = 0; i < header.vertexCount; ++i) {
        std::memmove(positions + uint64_t(i) * 12u, positions + uint64_t(i) * 16u, 12u);
    }
    std::memmove(storage.data() + end - saved, storage.data() + end, storage.size() - end);
    for (uint32_t* offset : {&header.normalOffsetBytes, &header.tangentOffsetBytes,
             &header.texcoord0OffsetBytes, &header.materialOffsetBytes, &header.triangleOffsetBytes}) {
        if (*offset != 0u) { *offset -= saved; }
    }
    storage.resize(storage.size() - saved);
    header.positionFormat = static_cast<uint32_t>(MeshletStreamPayloadFormat::Float32x3);
    header.payloadByteSize = header.uncompressedPayloadByteSize = uint32_t(storage.size());
    std::memcpy(storage.data(), &header, sizeof(header));
    output = storage;
    return true;
}

bool compactDeviceShading(const MeshletStreamPageInfo& page, std::vector<uint8_t>& storage,
    std::span<const uint8_t>& output, std::string& reason)
{
    if (!(page.payloadFlags & kMeshletStreamPayloadCompactShading)) { return true; }
    if (output.data() != storage.data()) { storage.assign(output.begin(), output.end()); }
    MeshletStreamPayloadHeader header;
    std::memcpy(&header, storage.data(), sizeof(header));
    for (bool tangent : {false, true}) {
        const uint32_t flag = tangent ? kMeshletStreamPayloadAttributeTangent : kMeshletStreamPayloadAttributeNormal;
        if (!(header.attributeFlags & flag)) { continue; }
        const uint32_t start = tangent ? header.tangentOffsetBytes : header.normalOffsetBytes;
        const uint64_t end = uint64_t(start) + uint64_t(header.vertexCount) * 16u;
        if (start < sizeof(header) || end > storage.size()) { reason = "Compact shading range is invalid"; return false; }
        const std::pair<uint32_t,uint64_t> otherSections[] = {
            {header.clusterOffsetBytes, uint64_t(header.clusterCount)*sizeof(MeshletStreamPayloadCluster)},
            {header.positionOffsetBytes, uint64_t(header.vertexCount)*meshletStreamPositionStride(header.positionFormat)},
            {header.texcoord0OffsetBytes, (header.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) ? uint64_t(header.vertexCount)*8u : 0u},
            {header.materialOffsetBytes, uint64_t(header.materialCount)*4u},
            {header.triangleOffsetBytes, header.triangleIndexCount},
            {tangent ? header.normalOffsetBytes : header.tangentOffsetBytes,
                (header.attributeFlags & (tangent ? kMeshletStreamPayloadAttributeNormal : kMeshletStreamPayloadAttributeTangent))
                    ? uint64_t(header.vertexCount)*(tangent ? 4u : 16u) : 0u},
        };
        for (const auto& [offset, size] : otherSections) {
            if (size && uint64_t(offset)<end && uint64_t(offset)+size>start) {
                reason = "Compact shading sections overlap"; return false;
            }
        }
        for (uint32_t v=0; v<header.vertexCount; ++v) {
            float value[4]; std::memcpy(value, storage.data()+start+uint64_t(v)*16u, 16);
            const uint32_t packed = tangent ? packSceneTangent(value[0],value[1],value[2],value[3])
                : packSceneNormal(value[0],value[1],value[2]);
            std::memcpy(storage.data()+start+uint64_t(v)*4u, &packed, 4);
        }
        const uint32_t saved = header.vertexCount*16u-uint32_t(alignUp(uint64_t(header.vertexCount)*4u,16));
        std::memmove(storage.data()+end-saved,storage.data()+end,storage.size()-end);
        for (uint32_t* offset : {&header.clusterOffsetBytes,&header.positionOffsetBytes,
                 &header.normalOffsetBytes,&header.tangentOffsetBytes,&header.texcoord0OffsetBytes,
                 &header.materialOffsetBytes,&header.triangleOffsetBytes}) {
            if (*offset>start) { *offset-=saved; }
        }
        storage.resize(storage.size()-saved);
        (tangent ? header.tangentFormat : header.normalFormat) = uint32_t(tangent
            ? MeshletStreamPayloadFormat::OctahedralTangent : MeshletStreamPayloadFormat::OctahedralNormal);
    }
    header.payloadByteSize = header.uncompressedPayloadByteSize = uint32_t(storage.size());
    std::memcpy(storage.data(), &header, sizeof(header));
    output = storage;
    if (output.size()!=meshletStreamDevicePayloadSize(page)) { reason="Compact shading size mismatch"; return false; }
    return true;
}
} // namespace

bool validateMeshletStreamDeviceHeader(const MeshletStreamPayloadHeader& header,
    const MeshletStreamPageInfo& page, std::string& reason)
{
    // Header validation only reads sizeof(header); section ranges are checked
    // against the decoded size without requiring the decoded bytes on the CPU.
    auto decodedPage = page;
    decodedPage.payloadOffset = 0;
    decodedPage.payloadSize = decodedPage.uncompressedSize = meshletStreamDevicePayloadSize(page);
    decodedPage.payloadFlags |= kMeshletStreamPayloadCompactPositions;
    decodedPage.compressionMode = uint32_t(MeshletStreamPayloadCompression::None);
    return validatePayloadHeader(reinterpret_cast<const uint8_t*>(&header),
        decodedPage.payloadSize, decodedPage, 0, reason);
}

bool decodeMeshletStreamPayloadForDevice(
    const MeshletStreamPageInfo& page,
    std::span<const uint8_t> storedPayload,
    std::vector<uint8_t>& scratchPayload,
    std::span<const uint8_t>& outDevicePayload,
    std::string& reason)
{
    reason.clear();
    outDevicePayload = {};
    if (storedPayload.empty() ||
        storedPayload.size() != page.payloadSize ||
        page.uncompressedSize == 0 ||
        page.uncompressedSize > std::numeric_limits<uint32_t>::max()) {
        reason = "streamasset stored payload does not match page metadata";
        return false;
    }

    if (page.compressionMode == uint32_t(MeshletStreamPayloadCompression::GPUTiles)) {
        if (!decodeMeshletStreamGpuPage(page, storedPayload, scratchPayload, reason) ||
            !validateDevicePayloadClusters(scratchPayload, page, reason)) { return false; }
        outDevicePayload = scratchPayload;
        return true;
    }

    MeshletStreamPageInfo localPage = page;
    localPage.payloadOffset = 0;
    if (!validatePayloadHeader(
            storedPayload.data(),
            storedPayload.size(),
            localPage,
            0,
            reason)) {
        return false;
    }

    if (page.compressionMode == static_cast<uint32_t>(MeshletStreamPayloadCompression::None)) {
        if (page.payloadSize != page.uncompressedSize) {
            reason = "streamasset uncompressed payload has mismatched sizes";
            return false;
        }
        if (!validateDevicePayloadClusters(storedPayload, page, reason)) {
            return false;
        }
        return compactDevicePositions(page, storedPayload, scratchPayload, outDevicePayload, reason) &&
            compactDeviceShading(page, scratchPayload, outDevicePayload, reason);
    }

    if (page.compressionMode == uint32_t(MeshletStreamPayloadCompression::Reference)) {
        if (!decodeMeshletStreamReferencePage(storedPayload, scratchPayload, reason) ||
            scratchPayload.size() != page.uncompressedSize ||
            !validateDevicePayloadClusters(scratchPayload, page, reason)) {
            if (reason.empty()) { reason = "Reference decoded payload size does not match its page"; }
            return false;
        }
        return compactDevicePositions(page, scratchPayload, scratchPayload, outDevicePayload, reason) &&
            compactDeviceShading(page, scratchPayload, outDevicePayload, reason);
    }
    if (page.compressionMode != static_cast<uint32_t>(MeshletStreamPayloadCompression::ByteRle)) {
        reason = "streamasset compressed payload mode is unsupported";
        return false;
    }
    if (storedPayload.size() < sizeof(MeshletStreamPayloadHeader) ||
        page.uncompressedSize < sizeof(MeshletStreamPayloadHeader)) {
        reason = "streamasset compressed payload is too small";
        return false;
    }

    MeshletStreamPayloadHeader storedHeader;
    std::memcpy(&storedHeader, storedPayload.data(), sizeof(storedHeader));
    if (storedHeader.payloadByteSize != page.payloadSize ||
        storedHeader.uncompressedPayloadByteSize != page.uncompressedSize ||
        storedHeader.compressionMode != page.compressionMode) {
        reason = "streamasset compressed payload header does not match page metadata";
        return false;
    }

    scratchPayload.resize(static_cast<size_t>(page.uncompressedSize));
    std::memcpy(scratchPayload.data(), storedPayload.data(), sizeof(MeshletStreamPayloadHeader));

    const std::span<const uint8_t> encodedBody(
        storedPayload.data() + sizeof(MeshletStreamPayloadHeader),
        storedPayload.size() - sizeof(MeshletStreamPayloadHeader));
    std::span<uint8_t> decodedBody(
        scratchPayload.data() + sizeof(MeshletStreamPayloadHeader),
        scratchPayload.size() - sizeof(MeshletStreamPayloadHeader));
    if (!decodeByteRle(encodedBody, decodedBody)) {
        reason = "streamasset ByteRle payload decompression failed";
        return false;
    }

    auto* deviceHeader = reinterpret_cast<MeshletStreamPayloadHeader*>(scratchPayload.data());
    deviceHeader->payloadByteSize = static_cast<uint32_t>(page.uncompressedSize);
    deviceHeader->uncompressedPayloadByteSize = static_cast<uint32_t>(page.uncompressedSize);
    deviceHeader->compressionMode = static_cast<uint32_t>(MeshletStreamPayloadCompression::None);
    if (!validateDevicePayloadClusters(scratchPayload, page, reason)) {
        return false;
    }
    return compactDevicePositions(page, scratchPayload, scratchPayload, outDevicePayload, reason) &&
        compactDeviceShading(page, scratchPayload, outDevicePayload, reason);
}

std::filesystem::path meshletStreamAssetPathFor(const std::filesystem::path& sourcePath)
{
    std::filesystem::path path = sourcePath;
    path += kMeshletStreamAssetSuffix;
    return path;
}

bool buildMeshletStreamAsset(const MeshletStreamAssetBuildDesc& desc, std::string& reason)
{
    reason.clear();
    if (desc.scene == nullptr || !desc.scene->valid()) {
        reason = "streamasset build requires a loaded scene";
        return false;
    }

    const std::filesystem::path outputPath = desc.outputPath.empty()
        ? meshletStreamAssetPathFor(desc.sourcePath)
        : desc.outputPath;
    std::vector<std::string> externalBufferUris;
    if (!loadSourceDependencyUris(desc.sourcePath, externalBufferUris, reason)) {
        return false;
    }
    const uint64_t sourceDependencyFingerprint =
        sourceDependencyFingerprintFor(desc.sourcePath, externalBufferUris);
    if (sourceDependencyFingerprint == 0) {
        reason = "streamasset build cannot fingerprint source dependencies";
        return false;
    }
    std::ofstream stream;
    if (!openStreamAssetBuildFile(outputPath, stream, reason)) {
        return false;
    }

    MeshletStreamBuildState state;
    state.header = makeStreamFileHeader(desc.sourcePath, sourceDependencyFingerprint);
    if (!setStreamSourceDependencies(state, externalBufferUris, reason)) {
        return false;
    }
    if (!writeStreamAssetHeaderPlaceholder(stream, state.header, reason)) {
        return false;
    }

    StreamglTFSource referenceSource;
    std::string referenceSourceReason;
    const bool hasReferenceSource = desc.compressionMode == MeshletStreamPayloadCompression::Reference &&
        loadGltfModelForStreamAssetBuilder(desc.sourcePath, referenceSource, referenceSourceReason);
    const auto equalAttributeStream = [](const auto& lhs, const auto& rhs, size_t components) {
        if (lhs.size() != rhs.size()) { return false; }
        for (size_t i = 0; i < lhs.size(); ++i) {
            if (std::memcmp(&lhs[i].x, &rhs[i].x, components * sizeof(float)) != 0) { return false; }
        }
        return true;
    };
    const std::vector<RenderPrimitive>& renderPrimitives = desc.scene->renderPrimitives();
    std::vector<int32_t> primitiveMap(renderPrimitives.size(), kInvalidSceneIndex);
    for (size_t renderPrimitiveIndex = 0; renderPrimitiveIndex < renderPrimitives.size(); ++renderPrimitiveIndex) {
        const RenderPrimitive* primitive = &renderPrimitives[renderPrimitiveIndex];
        RenderPrimitive referencePrimitive;
        if (desc.compressionMode == MeshletStreamPayloadCompression::Reference) {
            bool preparedFromSource = false;
            if (hasReferenceSource) {
                RenderPrimitive sourcePrimitive;
                std::string sourceReason;
                if (loadRenderPrimitiveForStreamAssetBuilder(referenceSource, primitive->meshIndex,
                        primitive->primitiveIndex, sourcePrimitive, sourceReason) &&
                    sourcePrimitive.mode == primitive->mode && sourcePrimitive.indices == primitive->indices &&
                    equalAttributeStream(sourcePrimitive.positions, primitive->positions, 3) &&
                    equalAttributeStream(sourcePrimitive.normals, primitive->normals, 3) &&
                    equalAttributeStream(sourcePrimitive.texcoords0, primitive->texcoords0, 2) &&
                    equalAttributeStream(sourcePrimitive.tangents, primitive->tangents, 4) &&
                    loadRenderPrimitiveForStreamAssetBuilder(referenceSource, primitive->meshIndex,
                        primitive->primitiveIndex, referencePrimitive, sourceReason, true)) {
                    // A resident importer has already repaired zero normals
                    // and split generated tangents. Reprepare matching source
                    // geometry with quantized positions before either step.
                    referencePrimitive.name = primitive->name;
                    referencePrimitive.meshIndex = primitive->meshIndex;
                    referencePrimitive.primitiveIndex = primitive->primitiveIndex;
                    referencePrimitive.materialIndex = primitive->materialIndex;
                    preparedFromSource = true;
                }
            }
            if (!preparedFromSource) {
                // Custom or edited Scene geometry remains authoritative.
                referencePrimitive = *primitive;
                // Quantize before rebuilding the hierarchy so all bounds and
                // LOD errors describe the codec's reconstructed positions.
                for (auto& position : referencePrimitive.positions) {
                    for (float* component : {&position.x, &position.y, &position.z}) {
                        *component = std::bit_cast<float>(std::bit_cast<uint32_t>(*component) & ~uint32_t(127));
                    }
                }
                for (auto& texcoord : referencePrimitive.texcoords0) {
                    for (float* component : {&texcoord.x, &texcoord.y}) {
                        *component = std::bit_cast<float>(std::bit_cast<uint32_t>(*component) & ~uint32_t(127));
                    }
                }
                referencePrimitive.localBounds = boundsFromPositionsForStreamBuilder(referencePrimitive.positions);
                if (!referencePrimitive.hasAuthoredTangents) {
                    referencePrimitive.tangents.clear();
                    generateMissingTangents(referencePrimitive);
                }
            }
            if (!buildStreamMeshletsForPrimitive(referencePrimitive)) {
                reason = "reference streamasset build failed to rebuild quantized geometry";
                return false;
            }
            primitive = &referencePrimitive;
        }
        int32_t primitiveIndex = kInvalidSceneIndex;
        if (!appendStreamPrimitivePages(
                stream,
                state,
                *primitive,
                static_cast<uint32_t>(renderPrimitiveIndex),
                desc.compressionMode,
                primitiveIndex,
                reason)) {
            return false;
        }
        primitiveMap[renderPrimitiveIndex] = primitiveIndex;
    }

    const Scene& instanceScene = desc.instanceScene ? *desc.instanceScene : *desc.scene;
    std::vector<AssemblyCandidateSubtree> sceneAssemblyCandidates;
    if (desc.assemblyOptions.autoExtract && desc.assemblyOptions.assemblies.empty() &&
        !instanceScene.nodes().empty()) {
        // Group renderNode indices per SceneNode and traverse DFS so each subtree maps
        // to a contiguous range of state.instances.
        std::vector<std::vector<uint32_t>> nodeRenderNodes(instanceScene.nodes().size());
        for (size_t rni = 0; rni < instanceScene.renderNodes().size(); ++rni) {
            const RenderNode& rn = instanceScene.renderNodes()[rni];
            if (rn.nodeIndex >= 0 && static_cast<size_t>(rn.nodeIndex) < nodeRenderNodes.size()) {
                nodeRenderNodes[static_cast<size_t>(rn.nodeIndex)].push_back(static_cast<uint32_t>(rni));
            }
        }
        std::vector<uint8_t> visitedNodes(instanceScene.nodes().size(), 0u);
        std::function<void(int32_t)> traverseSceneNode = [&](int32_t nodeIdx) {
            if (nodeIdx < 0 || static_cast<size_t>(nodeIdx) >= instanceScene.nodes().size() ||
                visitedNodes[static_cast<size_t>(nodeIdx)] != 0u) {
                return;
            }
            visitedNodes[static_cast<size_t>(nodeIdx)] = 1u;
            const SceneNode& snode = instanceScene.nodes()[static_cast<size_t>(nodeIdx)];
            const uint32_t subBegin = static_cast<uint32_t>(state.instances.size());
            for (uint32_t rni : nodeRenderNodes[static_cast<size_t>(nodeIdx)]) {
                const RenderNode& renderNode = instanceScene.renderNodes()[rni];
                if (renderNode.renderPrimitiveIndex < 0 ||
                    static_cast<size_t>(renderNode.renderPrimitiveIndex) >= primitiveMap.size()) {
                    continue;
                }
                const int32_t primitiveIndex = primitiveMap[static_cast<size_t>(renderNode.renderPrimitiveIndex)];
                if (primitiveIndex < 0) { continue; }
                MeshletStreamInstanceInfo instance;
                instance.renderNodeIndex = rni;
                instance.primitiveIndex = static_cast<uint32_t>(primitiveIndex);
                instance.materialIndex = static_cast<uint32_t>(std::max(renderNode.materialIndex, 0));
                instance.visible = renderNode.visible ? kMeshletStreamInstanceVisible : 0u;
                copyMatrix(renderNode.worldMatrix, instance.worldMatrix);
                state.instances.push_back(instance);
            }
            const uint32_t ownEnd = static_cast<uint32_t>(state.instances.size());
            for (int32_t childIdx : snode.children) {
                traverseSceneNode(childIdx);
            }
            const uint32_t subEnd = static_cast<uint32_t>(state.instances.size());
            if (!snode.children.empty() && subEnd > subBegin) {
                sceneAssemblyCandidates.push_back(AssemblyCandidateSubtree{
                    .worldMatrix = snode.worldMatrix,
                    .visible = true,
                    .hasChildren = true,
                    .ownInstanceBegin = subBegin,
                    .ownInstanceEnd = ownEnd,
                    .subtreeInstanceBegin = subBegin,
                    .subtreeInstanceEnd = subEnd,
                });
            }
        };
        for (int32_t rootIdx : instanceScene.rootNodeIndices()) {
            traverseSceneNode(rootIdx);
        }
    } else {
        for (size_t renderNodeIndex = 0; renderNodeIndex < instanceScene.renderNodes().size(); ++renderNodeIndex) {
            const RenderNode& renderNode = instanceScene.renderNodes()[renderNodeIndex];
            if (renderNode.renderPrimitiveIndex < 0 ||
                static_cast<size_t>(renderNode.renderPrimitiveIndex) >= primitiveMap.size()) {
                continue;
            }
            const int32_t primitiveIndex = primitiveMap[static_cast<size_t>(renderNode.renderPrimitiveIndex)];
            if (primitiveIndex < 0) {
                continue;
            }

            MeshletStreamInstanceInfo instance;
            instance.renderNodeIndex = static_cast<uint32_t>(renderNodeIndex);
            instance.primitiveIndex = static_cast<uint32_t>(primitiveIndex);
            instance.materialIndex = static_cast<uint32_t>(std::max(renderNode.materialIndex, 0));
            instance.visible = renderNode.visible ? kMeshletStreamInstanceVisible : 0u;
            copyMatrix(renderNode.worldMatrix, instance.worldMatrix);
            state.instances.push_back(instance);
        }
    }

    if (!applyStreamAssemblyCookOptions(state, sceneAssemblyCandidates, desc.assemblyOptions, reason)) {
        return false;
    }
    stream.flush();
    CookVoxelMaterialContext voxelMaterialContext;
    const bool needVoxelMaterials =
        desc.voxelOptions.clusters.empty() &&
        ((desc.voxelOptions.autoBakeForAssemblies && !state.assemblies.empty()) ||
         (desc.voxelOptions.autoBakeStandalonePrimitives && !state.primitives.empty()));
    if (needVoxelMaterials) {
        const Scene& matScene = !instanceScene.materials().empty() ? instanceScene : *desc.scene;
        voxelMaterialContext = buildCookVoxelMaterialContextFromScene(matScene, desc.sourcePath);
    }
    if (!applyStreamVoxelCookOptions(
            outputPath, state, desc.voxelOptions, reason,
            needVoxelMaterials ? &voxelMaterialContext : nullptr)) {
        return false;
    }

    if (sourceDependencyFingerprintFor(desc.sourcePath, externalBufferUris) !=
        sourceDependencyFingerprint) {
        reason = "streamasset source dependencies changed during build";
        return false;
    }
    return finalizeStreamAssetBuild(stream, state, reason);
}

bool buildMeshletStreamAssetOffline(const MeshletStreamAssetOfflineBuildDesc& desc, std::string& reason)
{
    reason.clear();
    if (desc.stats != nullptr) {
        *desc.stats = {};
    }
    if (desc.sourcePath.empty()) {
        reason = "streamasset offline build requires a source path";
        return false;
    }

    StreamglTFSource source;
    if (!loadGltfModelForStreamAssetBuilder(desc.sourcePath, source, reason)) {
        return false;
    }
    const uint64_t sourceDependencyFingerprint =
        sourceDependencyFingerprintFor(desc.sourcePath, source.externalBufferUris);
    if (sourceDependencyFingerprint == 0) {
        reason = "streamasset offline build cannot fingerprint source dependencies";
        return false;
    }
    source.stats = desc.stats;
    if (desc.stats != nullptr && source.rangeReadExternalBuffers) {
        desc.stats->usedExternalBufferRangeReads = 1;
        for (const uint64_t byteLength : source.bufferByteLengths) {
            if (byteLength > std::numeric_limits<uint64_t>::max() -
                    desc.stats->externalBufferDeclaredBytes) {
                desc.stats->externalBufferDeclaredBytes = std::numeric_limits<uint64_t>::max();
                break;
            }
            desc.stats->externalBufferDeclaredBytes += byteLength;
        }
    }
    const tinygltf::Model& model = source.model;
    if (model.scenes.empty()) {
        reason = "glTF model contains no scenes";
        return false;
    }

    const int32_t sceneIndex = model.defaultScene >= 0 ? model.defaultScene : 0;
    if (!validGltfIndex(sceneIndex, model.scenes.size())) {
        reason = "glTF default scene index is out of range";
        return false;
    }

    const std::filesystem::path outputPath = desc.outputPath.empty()
        ? meshletStreamAssetPathFor(desc.sourcePath)
        : desc.outputPath;
    if (!source.terrainRegions.is_null()) {
        return packCookedTerrainRegions(desc, source, sceneIndex, outputPath, reason);
    }
    const std::filesystem::path partialPath = meshletStreamPartialPathFor(outputPath);
    {
        MeshletStreamAsset existingAsset;
        std::string existingReason;
        const bool assembliesRequested =
            desc.assemblyOptions.autoExtract || !desc.assemblyOptions.assemblies.empty();
        const bool voxelsRequested =
            desc.voxelOptions.autoBakeForAssemblies ||
            desc.voxelOptions.autoBakeStandalonePrimitives ||
            !desc.voxelOptions.clusters.empty();
        if (existingAsset.open(outputPath, existingReason) &&
            existingAsset.isCurrentForSource(desc.sourcePath) &&
            (!assembliesRequested || existingAsset.hasAssemblies()) &&
            (assembliesRequested || !existingAsset.hasAssemblies()) &&
            (!voxelsRequested || existingAsset.hasVoxels()) &&
            (voxelsRequested || !existingAsset.hasVoxels())) {
            bool compressionMatches = true;
            for (const MeshletStreamPageInfo& page : existingAsset.pages()) {
                if (page.compressionMode != static_cast<uint32_t>(desc.compressionMode)) {
                    compressionMatches = false;
                    break;
                }
            }
            if (compressionMatches) {
                std::error_code removeError;
                std::filesystem::remove(partialPath, removeError);
                removeMeshoptDecodeCacheForStreamBuilder(outputPath);
                return true;
            }
        }
    }
    if (!prepareMeshoptDecodeCacheForStreamBuilder(
            source,
            outputPath,
            sourceDependencyFingerprint,
            reason)) {
        return false;
    }

    std::fstream stream;
    MeshletStreamBuildState state;
    std::unordered_map<uint64_t, uint32_t> primitiveMap;
    primitiveMap.reserve(model.meshes.size() * 2u);
    uint64_t payloadWriteOffset = 0;
    const bool resumedPartial = loadPartialBuildState(
        partialPath,
        outputPath,
        desc.sourcePath,
        sourceDependencyFingerprint,
        desc.compressionMode,
        state,
        primitiveMap,
        payloadWriteOffset);
    if (resumedPartial) {
        if (!openStreamAssetResumeFile(outputPath, payloadWriteOffset, stream, reason)) {
            return false;
        }
    } else {
        std::error_code removeError;
        std::filesystem::remove(partialPath, removeError);
        state.header = makeStreamFileHeader(desc.sourcePath, sourceDependencyFingerprint);
        if (!openStreamAssetBuildFile(outputPath, stream, reason)) {
            return false;
        }
        if (!writeStreamAssetHeaderPlaceholder(stream, state.header, reason)) {
            return false;
        }
    }
    if (!setStreamSourceDependencies(state, source.externalBufferUris, reason)) {
        return false;
    }

    MeshletStreamPartialBuildContext partialContext{
        .partialPath = partialPath,
        .maxNewGeometriesPerInvocation = desc.maxNewGeometriesPerInvocation,
        .checkpointGeometryInterval = desc.partialCheckpointGeometryInterval,
        .stats = desc.stats,
        .desc = &desc,
    };
    if (!buildStreamAssetGeometryPayloadsFromGltf(
            stream,
            state,
            source,
            desc.compressionMode,
            primitiveMap,
            &partialContext,
            reason)) {
        return false;
    }
    if (partialContext.paused) {
        reason = "streamasset offline build paused after geometry budget; rerun the same build to resume";
        return false;
    }
    std::vector<AssemblyCandidateSubtree> gltfAssemblyCandidates;
    std::vector<AssemblyDouble4x4> gltfInstanceWorldMatricesDouble;
    if (!appendStreamAssetInstancesFromGltf(
            state,
            source,
            sceneIndex,
            primitiveMap,
            reason,
            desc.assemblyOptions.autoExtract ? &gltfAssemblyCandidates : nullptr,
            desc.assemblyOptions.autoExtract ? &gltfInstanceWorldMatricesDouble : nullptr)) {
        return false;
    }
    if (!applyStreamAssemblyCookOptions(
            state, gltfAssemblyCandidates, desc.assemblyOptions, reason, gltfInstanceWorldMatricesDouble)) {
        return false;
    }
    stream.flush();
    CookVoxelMaterialContext voxelMaterialContext;
    const bool needVoxelMaterials =
        desc.voxelOptions.clusters.empty() &&
        ((desc.voxelOptions.autoBakeForAssemblies && !state.assemblies.empty()) ||
         (desc.voxelOptions.autoBakeStandalonePrimitives && !state.primitives.empty()));
    if (needVoxelMaterials) {
        voxelMaterialContext = buildCookVoxelMaterialContextFromGltf(source);
    }
    if (!applyStreamVoxelCookOptions(
            outputPath, state, desc.voxelOptions, reason,
            needVoxelMaterials ? &voxelMaterialContext : nullptr)) {
        return false;
    }

    if (sourceDependencyFingerprintFor(desc.sourcePath, source.externalBufferUris) !=
        sourceDependencyFingerprint) {
        reason = "streamasset source dependencies changed during offline build";
        return false;
    }

    if (!finalizeStreamAssetBuild(stream, state, reason)) {
        return false;
    }
    std::error_code removeError;
    std::filesystem::remove(partialPath, removeError);
    removeMeshoptDecodeCacheForStreamBuilder(outputPath);
    return true;
}


bool transcodeMeshletStreamAsset(const std::filesystem::path& sourcePath,
    const std::filesystem::path& destination, bool compress, std::string& reason,
    const std::function<void(uint32_t, uint32_t)>& progress)
{
    // Refuse an existing output, including aliases of the mapped input. A failed
    // conversion leaves its original source and all published caches untouched.
    const auto temporary = std::filesystem::path(destination.string() + ".transcoding");
    if (std::filesystem::exists(destination) || std::filesystem::exists(temporary)) {
        reason = "transcode output or temporary file already exists"; return false;
    }
    MeshletStreamAsset asset;
    if (!asset.open(sourcePath, reason)) { return false; }
    std::ifstream input(sourcePath, std::ios::binary);
    MeshletStreamFileHeader header;
    input.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!input || header.version < 9) {
        reason = "transcode requires a v9 or newer topology directory"; return false;
    }
    const auto original = header;
    std::ofstream output;
    if (!openStreamAssetBuildFile(temporary, output, reason)) { return false; }
    struct Cleanup {
        std::ofstream& output;
        std::filesystem::path temporary;
        ~Cleanup() { output.close(); std::error_code error; std::filesystem::remove(temporary, error); }
    } cleanup{output, temporary};
    header.version = 10;
    header.maxPagePayloadBytes = 0;
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    const auto alignOutput = [&] {
        const uint64_t offset = uint64_t(output.tellp());
        const char padding[16]{};
        output.write(padding, (16 - offset % 16) % 16);
        return uint64_t(output.tellp());
    };
    std::vector<MeshletStreamPageInfo> pages(asset.pages().begin(), asset.pages().end());
    std::vector<uint64_t> offsets;
    offsets.reserve(pages.size());
    struct EncodedPage { std::vector<uint8_t> stored; uint32_t decodedSize = 0; };
    struct EncodedBatch { std::vector<EncodedPage> pages; std::string reason; };
    constexpr uint32_t kBatchPages = 128;
    const uint32_t concurrency = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    std::deque<std::future<EncodedBatch>> batches;
    uint32_t nextPage = 0;
    const auto schedule = [&] {
        if (nextPage >= pages.size()) { return; }
        const uint32_t begin = nextPage;
        const uint32_t end = std::min<uint32_t>(begin + kBatchPages, uint32_t(pages.size()));
        nextPage = end;
        batches.push_back(std::async(std::launch::async, [&, begin, end] {
            EncodedBatch result;
            result.pages.reserve(end - begin);
            std::vector<uint8_t> decoded;
            for (uint32_t index = begin; index < end; ++index) {
                std::span<const uint8_t> payload;
                EncodedPage output;
                if (!decodeMeshletStreamPayloadForDevice(asset.pages()[index], asset.pagePayload(index), decoded, payload, result.reason) ||
                    !encodeMeshletStreamGpuPage(payload, compress, output.stored, result.reason)) { return result; }
                output.decodedSize = uint32_t(payload.size());
                result.pages.push_back(std::move(output));
            }
            return result;
        }));
    };
    for (uint32_t i = 0; i < concurrency; ++i) { schedule(); }
    uint32_t written = 0;
    while (!batches.empty()) {
        auto batch = batches.front().get();
        batches.pop_front();
        if (!batch.reason.empty()) { reason = batch.reason; return false; }
        schedule();
        for (const auto& encoded : batch.pages) {
            auto& page = pages[written++];
            page.payloadOffset = alignOutput();
            page.payloadSize = encoded.stored.size();
            page.uncompressedSize = encoded.decodedSize;
            page.payloadFlags |= kMeshletStreamPayloadCompactPositions;
            page.compressionMode = uint32_t(MeshletStreamPayloadCompression::GPUTiles);
            header.maxPagePayloadBytes = std::max(header.maxPagePayloadBytes, encoded.decodedSize);
            offsets.push_back(page.payloadOffset);
            output.write(reinterpret_cast<const char*>(encoded.stored.data()), encoded.stored.size());
            if (!output) { reason = "transcode payload write failed"; return false; }
        }
        if (progress) { progress(written, uint32_t(pages.size())); }
    }
    const auto copyTable = [&](uint64_t sourceOffset, uint64_t size, uint64_t& destinationOffset) {
        destinationOffset = alignOutput();
        input.seekg(sourceOffset);
        std::array<char, 65536> bytes;
        while (size) {
            const auto count = std::min<uint64_t>(size, bytes.size());
            input.read(bytes.data(), count);
            output.write(bytes.data(), count);
            if (!input || !output) { return false; }
            size -= count;
        }
        return true;
    };
    if (!copyTable(original.primitiveOffset, uint64_t(header.primitiveCount) * sizeof(MeshletStreamPrimitiveInfo), header.primitiveOffset) ||
        !copyTable(original.instanceOffset, uint64_t(header.instanceCount) * sizeof(MeshletStreamInstanceInfo), header.instanceOffset) ||
        !copyTable(original.lodLevelOffset, uint64_t(header.lodLevelCount) * sizeof(MeshletStreamLODLevelInfo), header.lodLevelOffset) ||
        !copyTable(original.groupInfoOffset, uint64_t(header.groupCount) * sizeof(MeshletStreamGroupInfo), header.groupInfoOffset) ||
        !copyTable(original.reservedClusterRefOffset, uint64_t(header.reservedClusterRefCount) * sizeof(uint32_t), header.reservedClusterRefOffset) ||
        !copyTable(original.nodeInfoOffset, uint64_t(header.nodeCount) * sizeof(MeshletStreamNodeInfo), header.nodeInfoOffset) ||
        !copyTable(original.sourceDependencyPathOffset, header.sourceDependencyPathByteCount, header.sourceDependencyPathOffset)) {
        reason = "transcode directory copy failed"; return false;
    }
    std::vector<MeshletStreamGeometryInfo> geometries(asset.geometries().begin(), asset.geometries().end());
    for (auto& geometry : geometries) {
        uint64_t begin = UINT64_MAX, end = 0;
        for (uint32_t i = 0; i < geometry.pageCount; ++i) {
            const auto& page = pages[geometry.pageOffset + i];
            begin = std::min(begin, page.payloadOffset);
            end = std::max(end, page.payloadOffset + page.payloadSize);
        }
        geometry.payloadFileOffset = begin == UINT64_MAX ? 0 : begin;
        geometry.payloadFileSize = end > begin ? end - begin : 0;
    }
    header.geometryOffset = alignOutput();
    output.write(reinterpret_cast<const char*>(geometries.data()), geometries.size() * sizeof(geometries[0]));
    header.pageInfoOffset = alignOutput();
    output.write(reinterpret_cast<const char*>(pages.data()), pages.size() * sizeof(pages[0]));
    header.pageOffsetTableOffset = alignOutput();
    output.write(reinterpret_cast<const char*>(offsets.data()), offsets.size() * sizeof(offsets[0]));
    if (asset.hasAssemblies()) {
        MeshletStreamAssemblyDirectoryFooter footer{};
        std::memcpy(footer.magic, kMeshletStreamAssemblyFooterMagic.data(), kMeshletStreamAssemblyFooterMagic.size());
        footer.version = kMeshletStreamAssemblyFooterVersion;
        footer.sectionStartOffset = alignOutput();

        const auto assemblies = asset.assemblies();
        footer.assemblyOffset = footer.sectionStartOffset;
        footer.assemblyCount = static_cast<uint32_t>(assemblies.size());
        output.write(reinterpret_cast<const char*>(assemblies.data()), assemblies.size_bytes());

        const auto parts = asset.assemblyParts();
        footer.partOffset = alignOutput();
        footer.partCount = static_cast<uint32_t>(parts.size());
        output.write(reinterpret_cast<const char*>(parts.data()), parts.size_bytes());

        const auto influences = asset.assemblyBoneInfluences();
        footer.boneInfluenceOffset = alignOutput();
        footer.boneInfluenceCount = static_cast<uint32_t>(influences.size());
        output.write(reinterpret_cast<const char*>(influences.data()), influences.size_bytes());

        const auto asmInstances = asset.assemblyInstances();
        footer.instanceOffset = alignOutput();
        footer.instanceCount = static_cast<uint32_t>(asmInstances.size());
        output.write(reinterpret_cast<const char*>(asmInstances.data()), asmInstances.size_bytes());

        (void)alignOutput();
        footer.endMagic = kMeshletStreamAssemblyFooterEndMagic;
        output.write(reinterpret_cast<const char*>(&footer), sizeof(footer));
    }
    if (asset.hasVoxels()) {
        MeshletStreamVoxelDirectoryFooter vFooter{};
        std::memcpy(vFooter.magic, kMeshletStreamVoxelFooterMagic.data(), kMeshletStreamVoxelFooterMagic.size());
        vFooter.version = kMeshletStreamVoxelFooterVersion;
        vFooter.sectionStartOffset = alignOutput();

        const auto clusters = asset.voxelClusters();
        vFooter.clusterOffset = vFooter.sectionStartOffset;
        vFooter.clusterCount = static_cast<uint32_t>(clusters.size());
        output.write(reinterpret_cast<const char*>(clusters.data()), clusters.size_bytes());

        const auto bricks = asset.voxelBricks();
        vFooter.brickOffset = alignOutput();
        vFooter.brickCount = static_cast<uint32_t>(bricks.size());
        output.write(reinterpret_cast<const char*>(bricks.data()), bricks.size_bytes());

        const auto attrs = asset.voxelAttributes();
        vFooter.attributeOffset = alignOutput();
        vFooter.attributeCount = static_cast<uint32_t>(attrs.size());
        output.write(reinterpret_cast<const char*>(attrs.data()), attrs.size_bytes());

        const auto vInsts = asset.voxelInstances();
        vFooter.instanceOffset = alignOutput();
        vFooter.instanceCount = static_cast<uint32_t>(vInsts.size());
        output.write(reinterpret_cast<const char*>(vInsts.data()), vInsts.size_bytes());

        (void)alignOutput();
        vFooter.endMagic = kMeshletStreamVoxelFooterEndMagic;
        output.write(reinterpret_cast<const char*>(&vFooter), sizeof(vFooter));
    }
    header.fileSize = uint64_t(output.tellp());
    output.seekp(0);
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    output.close();
    if (!output) { reason = "transcode directory write failed"; return false; }
    MeshletStreamAsset verified;
    if (!verified.open(temporary, reason)) { return false; }
    verified.close();
    std::error_code error;
    std::filesystem::rename(temporary, destination, error);
    if (error) { reason = error.message(); return false; }
    return true;
}

bool validateMeshletStreamAttributes(const MeshletStreamAsset& asset,
    const std::filesystem::path& sourcePath, std::vector<MeshletStreamAttributeValidation>& results,
    std::string& reason)
{
    results.clear();
    if (!asset.valid()) { reason = "Invalid asset for attribute validation"; return false; }
    StreamglTFSource source;
    if (!loadGltfModelForStreamAssetBuilder(sourcePath, source, reason)) { return false; }
    std::vector<std::pair<int32_t, int32_t>> sourcePrimitives;
    for (size_t m = 0; m < source.model.meshes.size(); ++m) {
        for (size_t p = 0; p < source.model.meshes[m].primitives.size(); ++p) {
            sourcePrimitives.emplace_back(static_cast<int32_t>(m), static_cast<int32_t>(p));
        }
    }
    using VertexKey = std::array<uint32_t, 12>; // P3 N3 UV2 T4, no padding or material-dependent transforms.
    using Triangle = std::array<uint32_t, 3>;
    const auto triangleKey = [](Triangle t) {
        return std::min({t, Triangle{t[1], t[2], t[0]}, Triangle{t[2], t[0], t[1]}});
    };
    for (const auto& info : asset.primitives()) {
        if (info.renderPrimitiveIndex >= sourcePrimitives.size()) { reason = "Invalid source primitive"; return false; }
        const auto [mesh, primitiveIndex] = sourcePrimitives[info.renderPrimitiveIndex];
        RenderPrimitive primitive;
        const bool referencePrecision = std::any_of(
            asset.pages().begin() + info.pageOffset,
            asset.pages().begin() + info.pageOffset + info.pageCount,
            [](const auto& page) { return page.compressionMode == uint32_t(MeshletStreamPayloadCompression::Reference); });
        if (!loadRenderPrimitiveForStreamAssetBuilder(source, mesh, primitiveIndex, primitive, reason, referencePrecision)) { return false; }
        MeshletStreamAttributeValidation result;
        result.sourcePrimitive = info.renderPrimitiveIndex;
        result.sourceVertices = source.model.accessors[source.model.meshes[mesh].primitives[primitiveIndex].attributes.at("POSITION")].count;
        result.preparedVertices = primitive.positions.size();
        const bool normal = !primitive.normals.empty(), uv = !primitive.texcoords0.empty(), tangent = !primitive.tangents.empty();
        const uint32_t expectedFlags = (normal ? kMeshletStreamPayloadAttributeNormal : 0u) |
            (uv ? kMeshletStreamPayloadAttributeTexcoord0 : 0u) | (tangent ? kMeshletStreamPayloadAttributeTangent : 0u);
        std::map<VertexKey, uint32_t> vertices;
        std::vector<uint32_t> remap(primitive.positions.size());
        for (size_t v = 0; v < primitive.positions.size(); ++v) {
            VertexKey key{};
            std::memcpy(key.data(), &primitive.positions[v].x, 12);
            if (normal) { std::memcpy(key.data() + 3, &primitive.normals[v].x, 12); }
            if (uv) { std::memcpy(key.data() + 6, &primitive.texcoords0[v].x, 8); }
            if (tangent) { std::memcpy(key.data() + 8, &primitive.tangents[v].x, 16); }
            if (referencePrecision) {
                float normalValue[3]{}, tangentValue[4]{};
                if (normal) { std::memcpy(normalValue, key.data() + 3, 12); }
                if (tangent) { std::memcpy(tangentValue, key.data() + 8, 16); }
                canonicalizeMeshletStreamReferenceVertex(nullptr, normal ? normalValue : nullptr,
                    nullptr, tangent ? tangentValue : nullptr);
                if (normal) { std::memcpy(key.data() + 3, normalValue, 12); }
                if (tangent) { std::memcpy(key.data() + 8, tangentValue, 16); }
            }
            remap[v] = vertices.emplace(key, static_cast<uint32_t>(vertices.size())).first->second;
        }
        std::map<Triangle, uint32_t> triangles;
        for (size_t i = 0; i < primitive.indices.size(); i += 3) {
            ++triangles[triangleKey({remap[primitive.indices[i]], remap[primitive.indices[i + 1]], remap[primitive.indices[i + 2]]})];
        }
        const auto fail = [&](const char* message) {
            reason = "Attribute validation primitive " + std::to_string(info.renderPrimitiveIndex) + ": " + message;
            return false;
        };
        for (uint32_t p = info.pageOffset; p < info.pageOffset + info.pageCount; ++p) {
            std::vector<uint8_t> scratch;
            std::span<const uint8_t> bytes;
            if (!decodeMeshletStreamPayloadForDevice(asset.pages()[p], asset.pagePayload(p), scratch, bytes, reason)) { return false; }
            MeshletStreamPayloadHeader header;
            std::memcpy(&header, bytes.data(), sizeof(header));
            constexpr uint32_t mask = kMeshletStreamPayloadAttributeNormal | kMeshletStreamPayloadAttributeTexcoord0 | kMeshletStreamPayloadAttributeTangent;
            if ((header.attributeFlags & mask) != expectedFlags) { return fail("missing or unexpected attribute stream"); }
            const uint32_t positionStride = header.positionFormat == uint32_t(MeshletStreamPayloadFormat::Float32x3) ? 12 : 16;
            result.verticesAllLods += header.vertexCount;
            result.positionBytes += uint64_t(header.vertexCount) * positionStride;
            result.normalBytes += uint64_t(header.vertexCount) * (normal ? 16 : 0);
            result.uvBytes += uint64_t(header.vertexCount) * (uv ? 8 : 0);
            result.tangentBytes += uint64_t(header.vertexCount) * (tangent ? 16 : 0);
            result.triangleBytes += header.triangleIndexCount;
            result.clusterBytes += uint64_t(header.clusterCount) * sizeof(MeshletStreamPayloadCluster);
            std::vector<uint32_t> pageVertices(header.vertexCount);
            for (uint32_t v = 0; v < header.vertexCount; ++v) {
                VertexKey key{};
                std::memcpy(key.data(), bytes.data() + header.positionOffsetBytes + v * positionStride, 12);
                if (normal) { std::memcpy(key.data() + 3, bytes.data() + header.normalOffsetBytes + v * 16, 12); }
                if (uv) { std::memcpy(key.data() + 6, bytes.data() + header.texcoord0OffsetBytes + v * 8, 8); }
                if (tangent) {
                    std::memcpy(key.data() + 8, bytes.data() + header.tangentOffsetBytes + v * 16, 16);
                    float sign; std::memcpy(&sign, &key[11], 4);
                    result.negativeTangentVertices += sign < 0.0f;
                }
                const auto found = vertices.find(key);
                if (found == vertices.end()) { return fail("vertex tuple differs from source POSITION/NORMAL/UV/TANGENT"); }
                pageVertices[v] = found->second;
            }
            if (header.lodLevel != 0) { continue; }
            for (uint32_t c = 0; c < header.clusterCount; ++c) {
                MeshletStreamPayloadCluster cluster;
                std::memcpy(&cluster, bytes.data() + header.clusterOffsetBytes + c * sizeof(cluster), sizeof(cluster));
                const auto* indices = bytes.data() + header.triangleOffsetBytes + cluster.triangleOffset;
                for (uint32_t t = 0; t < cluster.triangleCount; ++t) {
                    const Triangle key = triangleKey({pageVertices[cluster.vertexOffset + indices[t * 3]],
                        pageVertices[cluster.vertexOffset + indices[t * 3 + 1]], pageVertices[cluster.vertexOffset + indices[t * 3 + 2]]});
                    const auto found = triangles.find(key);
                    if (found == triangles.end() || found->second == 0) { return fail("LOD0 triangle tuple or winding differs from source"); }
                    --found->second;
                    ++result.lod0Triangles;
                }
            }
        }
        if (std::any_of(triangles.begin(), triangles.end(), [](const auto& entry) { return entry.second != 0; })) {
            return fail("LOD0 lost source triangles");
        }
        results.push_back(result);
    }
    return true;
}

} // namespace metallic::scene
