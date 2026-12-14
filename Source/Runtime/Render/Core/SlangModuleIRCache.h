#pragma once

#include "SlangShaderCache.h"

#include <cstddef>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {
namespace slang_module_ir_cache {

inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kHeaderSize = 48;
inline constexpr uint64_t kMaximumFileBytes = slang_shader_cache::kMaximumFileBytes;
inline constexpr uint64_t kMaximumMetadataBytes = slang_shader_cache::kMaximumProofBytes;
inline constexpr uint32_t kFlagInMemorySource = 1u;

using Bytes = slang_shader_cache::Bytes;

struct CachedModuleIRPayload {
    bool inMemorySource = false;
    std::string recordedModulePath;
    ShaderNamespaceProof proof;
    std::vector<uint8_t> irBytes;
};

inline Bytes encode(uint64_t moduleKeyHash, bool inMemorySource, const std::string& recordedModulePath,
    const ShaderNamespaceProof& proof, std::span<const uint8_t> irBytes)
{
    if (irBytes.size() < 8 || irBytes.size() > kMaximumFileBytes ||
        recordedModulePath.size() > 32768 || recordedModulePath.find('\0') != std::string::npos ||
        (!inMemorySource && recordedModulePath.empty())) {
        return {};
    }
    auto proofBytes = slang_shader_cache::encodeProof(proof, inMemorySource);
    if (proofBytes.empty()) { return {}; }
    Bytes metadata;
    metadata.reserve(8 + recordedModulePath.size() + proofBytes.size());
    slang_shader_cache::integer(metadata, inMemorySource ? kFlagInMemorySource : 0u, 4);
    slang_shader_cache::text(metadata, recordedModulePath);
    metadata.insert(metadata.end(), proofBytes.begin(), proofBytes.end());
    if (metadata.size() > kMaximumMetadataBytes || metadata.size() + irBytes.size() > kMaximumFileBytes - kHeaderSize) {
        return {};
    }
    Bytes output{'M', 'T', 'L', 'I', 'R', '0', '0', '1'};
    output.reserve(kHeaderSize + metadata.size() + irBytes.size());
    slang_shader_cache::integer(output, kVersion, 4);
    slang_shader_cache::integer(output, kHeaderSize, 4);
    slang_shader_cache::integer(output, moduleKeyHash, 8);
    slang_shader_cache::integer(output, metadata.size(), 8);
    slang_shader_cache::integer(output, irBytes.size(), 8);
    slang_shader_cache::integer(output, 0, 8);
    output.insert(output.end(), metadata.begin(), metadata.end());
    output.insert(output.end(), irBytes.begin(), irBytes.end());
    const auto bodyChecksum = slang_shader_cache::checksum(std::span<const uint8_t>(output).subspan(kHeaderSize));
    for (size_t byte = 0; byte < 8; ++byte) { output[40 + byte] = static_cast<uint8_t>(bodyChecksum >> (byte * 8)); }
    return output;
}

inline bool decode(std::span<const uint8_t> bytes, uint64_t moduleKeyHash,
    const std::function<bool(const ShaderNamespaceProof&, bool, ShaderNamespaceProof&)>& currentProof,
    CachedModuleIRPayload& output)
{
    output = {};
    if (bytes.size() < kHeaderSize || bytes.size() > kMaximumFileBytes || std::memcmp(bytes.data(), "MTLIR001", 8)) {
        return false;
    }
    slang_shader_cache::Cursor cursor{bytes, 8};
    uint64_t version = 0, headerSize = 0, keyHash = 0, metadataSize = 0, irSize = 0, payloadChecksum = 0;
    if (!cursor.integer(version, 4) || version != kVersion ||
        !cursor.integer(headerSize, 4) || headerSize != kHeaderSize ||
        !cursor.integer(keyHash, 8) || keyHash != moduleKeyHash ||
        !cursor.integer(metadataSize, 8) || !metadataSize || metadataSize > kMaximumMetadataBytes ||
        !cursor.integer(irSize, 8) || irSize < 8 ||
        !cursor.integer(payloadChecksum, 8) ||
        metadataSize > bytes.size() - kHeaderSize ||
        irSize != bytes.size() - kHeaderSize - metadataSize ||
        slang_shader_cache::checksum(bytes.subspan(kHeaderSize)) != payloadChecksum) {
        return false;
    }
    const auto metadataSpan = bytes.subspan(kHeaderSize, static_cast<size_t>(metadataSize));
    slang_shader_cache::Cursor meta{metadataSpan};
    uint64_t flags = 0;
    std::string recordedPath;
    if (!meta.integer(flags, 4) || (flags & ~uint64_t(kFlagInMemorySource)) != 0) { return false; }
    const bool inMemorySource = (flags & kFlagInMemorySource) != 0;
    if (!meta.text(recordedPath, inMemorySource) || meta.offset >= metadataSpan.size()) { return false; }
    ShaderNamespaceProof proof, current;
    if (!slang_shader_cache::decodeProof(metadataSpan.subspan(meta.offset), proof, inMemorySource) || !currentProof) {
        return false;
    }
    try {
        if (!currentProof(proof, inMemorySource, current) ||
            !namespaceProofMatches(proof, current, inMemorySource)) {
            return false;
        }
    } catch (...) { return false; }
    output.inMemorySource = inMemorySource;
    output.recordedModulePath = std::move(recordedPath);
    output.proof = std::move(proof);
    output.irBytes.assign(bytes.begin() + kHeaderSize + static_cast<std::ptrdiff_t>(metadataSize), bytes.end());
    return true;
}

} // namespace slang_module_ir_cache
} // namespace metallic::render
