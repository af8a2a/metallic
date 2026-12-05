#pragma once

#include "SlangShaderCache.h"
#include "SlangWarmupPreparedReadback.h"
#include <algorithm>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace metallic::render {

// Complete-batch publisher using the caller's atomic cache writer;
// it does not replace filesystem/rename policy or register testing artifacts.
template<typename Snapshot>
class SlangWarmupCacheTransaction {
public:
    struct Timings {
        uint64_t proofEncodeNanoseconds = 0;
        uint64_t atomicWriteNanoseconds = 0;
        uint64_t fileReadDecodeNanoseconds = 0;
        uint64_t fullSourceValidationNanoseconds = 0;
    };
    using AtomicWrite = std::function<bool(const std::filesystem::path&, std::span<const uint8_t>)>;
    using NormalRegistration = std::function<void(size_t)>;
    struct Item {
        size_t requestIndex = 0;
        uint64_t requestHash = 0;
        std::vector<uint32_t> finalizedSpirv;
        ShaderNamespaceProof sourceProof;
        bool alreadyPersisted = false;
    };

    SlangWarmupCacheTransaction(Snapshot& snapshot, uint64_t compilerProducerIdentity,
        std::filesystem::path cacheDirectory) : snapshot_(snapshot), producerIdentity_(compilerProducerIdentity),
        cacheDirectory_(std::move(cacheDirectory)) {}

    bool stage(Item item, std::string& log)
    {
        if (published_ || failed_ || item.finalizedSpirv.empty() ||
            !isWellFormedNamespaceProof(item.sourceProof) || item.sourceProof.compilerProducerIdentity != producerIdentity_) {
            log = "Invalid warmup cache transaction state or source proof"; return false;
        }
        if (!stagedIndices_.insert(item.requestIndex).second || !stagedHashes_.insert(item.requestHash).second) {
            log = "Duplicate warmup request identity"; failed_ = true; return false;
        }
        items_.push_back(std::move(item));
        return true;
    }

    bool publish(size_t expectedRequestCount, const AtomicWrite& atomicWrite,
        const NormalRegistration& registerNormal, std::string& log)
    {
        if (failed_ || published_ || !expectedRequestCount || items_.size() != expectedRequestCount || !atomicWrite || !registerNormal) {
            log = "Incomplete or invalid complete warmup publication"; return false;
        }
        // All stage results stay private until the complete source epoch has
        // passed. Proof hashes are taken from delivered immutable bytes.
        const auto validateSource = [&] {
            const auto begin = std::chrono::steady_clock::now();
            const bool valid = snapshot_.validate(log);
            timings_.fullSourceValidationNanoseconds += elapsed(begin);
            return valid;
        };
        if (!validateSource()) { return discard(log); }
        const auto encodeStart = std::chrono::steady_clock::now();
        const auto qualify = [&](const ShaderNamespaceProof& cached, ShaderNamespaceProof& current) {
            return snapshot_.qualifyCachedProof(cached, producerIdentity_, current, log);
        };
        const auto qualifyCurrentProof = [&](const ShaderNamespaceProof& proof) {
            ShaderNamespaceProof current;
            try { return qualify(proof, current) && namespaceProofMatches(proof, current); }
            catch (...) { return false; }
        };
        // Proofs are scoped to their root-module sessions. Deduplicate exact
        // closures without expanding them to the complete batch read union.
        std::vector<ShaderNamespaceProof> proofs;
        std::vector<slang_shader_cache::PreparedBatchProof> prepared;
        std::vector<size_t> proofIndices;
        for (const auto& item : items_) {
            const auto found = std::find(proofs.begin(), proofs.end(), item.sourceProof);
            const auto index = static_cast<size_t>(found - proofs.begin());
            if (found == proofs.end()) {
                if (!qualifyCurrentProof(item.sourceProof)) { log = "Pending V3 warmup proof qualification failed"; return discard(log); }
                proofs.push_back(item.sourceProof);
                prepared.emplace_back(item.sourceProof);
                if (!prepared.back().valid()) { log = "Pending V3 warmup proof preparation failed"; return discard(log); }
            }
            proofIndices.push_back(index);
        }
        const auto validateReadbackSource = [&](size_t proofIndex) {
            if constexpr (requires(Snapshot& snapshot, std::string& reason) { snapshot.validateNotifications(reason); }) {
                // Keep per-file live edit detection without rebuilding the
                // same roots/read proof for every persisted envelope.
                try { return snapshot_.validateNotifications(log); }
                catch (...) { return false; }
            } else {
                // Generic snapshots retain their existing qualification gate.
                return qualifyCurrentProof(proofs[proofIndex]);
            }
        };
        std::vector<slang_shader_cache::Bytes> encoded(items_.size());
        bool hasWrites = false;
        for (size_t index = 0; index < items_.size(); ++index) {
            const auto& item = items_[index];
            if (item.alreadyPersisted) { continue; }
            hasWrites = true;
            auto bytes = prepared[proofIndices[index]].encodeItem(item.requestHash, item.finalizedSpirv);
            // The persisted envelope still requires a live source check,
            // checksum, exact known proof, expected SPIR-V and exact bytes.
            // No result or registry registration precedes complete acceptance.
            if (bytes.empty()) { log = "Pending V3 warmup encode failed"; return discard(log); }
            encoded[index] = std::move(bytes);
        }
        timings_.proofEncodeNanoseconds = elapsed(encodeStart);
        if (hasWrites) {
            if (!validateSource()) { return discard(log); }
            for (size_t index = 0; index < items_.size(); ++index) {
                const auto& item = items_[index];
                if (item.alreadyPersisted) { continue; }
                std::ostringstream name;
                name << std::hex << std::setw(16) << std::setfill('0') << item.requestHash << ".spv";
                const auto path = cacheDirectory_ / name.str();
                const auto writeStart = std::chrono::steady_clock::now();
                const bool written = atomicWrite(path, encoded[index]);
                timings_.atomicWriteNanoseconds += elapsed(writeStart);
                if (!written) { log = "Atomic V3 warmup cache persistence failed"; return discard(log); }
                const auto readStart = std::chrono::steady_clock::now();
                std::error_code fileError;
                const auto size = std::filesystem::file_size(path, fileError);
                if (fileError || size != encoded[index].size() || size > slang_shader_cache::kMaximumFileBytes) {
                    log = "Actual V3 warmup file size differs from expected envelope"; return discard(log);
                }
                std::ifstream stream(path, std::ios::binary);
                if (!stream) { log = "Actual V3 warmup file cannot be opened"; return discard(log); }
                slang_shader_cache::Bytes real(static_cast<size_t>(size));
                stream.read(reinterpret_cast<char*>(real.data()), static_cast<std::streamsize>(real.size()));
                if (stream.gcount() != static_cast<std::streamsize>(real.size()) || stream.bad() ||
                    stream.peek() != std::char_traits<char>::eof()) {
                    log = "Actual V3 warmup file short read or trailing bytes"; return discard(log);
                }
                if (stream.bad() || !validateReadbackSource(proofIndices[index]) ||
                    !prepared[proofIndices[index]].readback(real, item.requestHash, item.finalizedSpirv) || real != encoded[index]) {
                    log = "Actual V3 warmup file readback failed"; return discard(log);
                }
                timings_.fileReadDecodeNanoseconds += elapsed(readStart);
            }
            if (!validateSource()) { return discard(log); }
        }
        // The callback is ShaderRegistry's normal identity helper, preserving
        // compilation metrics and genuine cache-hit status for each result.
        for (const auto& item : items_) { registerNormal(item.requestIndex); }
        published_ = true;
        return true;
    }

    bool published() const noexcept { return published_; }
    const Timings& timings() const noexcept { return timings_; }
private:
    static uint64_t elapsed(std::chrono::steady_clock::time_point begin)
    {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
    }
    bool discard(std::string& log)
    {
        failed_ = true; items_.clear();
        // Already persisted V3 files remain individually namespace-qualified;
        // no completed batch/result manifest or registry identities are added.
        // A later real source change cannot hit them with the old namespace.
        if (log.empty()) { log = "Warmup immutable source epoch was rejected"; }
        return false;
    }
    Snapshot& snapshot_;
    uint64_t producerIdentity_;
    std::filesystem::path cacheDirectory_;
    std::vector<Item> items_;
    std::unordered_set<size_t> stagedIndices_;
    std::unordered_set<uint64_t> stagedHashes_;
    bool published_ = false, failed_ = false;
    Timings timings_;
};

} // namespace metallic::render
