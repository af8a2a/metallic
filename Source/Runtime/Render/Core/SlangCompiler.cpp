#include "Runtime/Render/Core/SlangCompilerApi.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "ShaderCompilerBuildIdentity.h"
#include "Runtime/Render/GAPI/ShaderTarget.h"

#include <slang-com-ptr.h>
#include <slang-tag-version.h>
#include <slang.h>
#include <spdlog/spdlog.h>

#ifndef METALLIC_HAS_SPIRV_TOOLS
#define METALLIC_HAS_SPIRV_TOOLS 0
#endif
#if METALLIC_HAS_SPIRV_TOOLS
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <regex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#include "SlangSessionConfig.h"
#include "SlangSnapshotFileSystem.h"
#include "SlangWarmupCacheTransaction.h"
#include "SlangWarmupSchedule.h"
#include "SlangCompilerApi.h"

namespace metallic::render {
using namespace slang_snapshot;
namespace {

// Versioned independently from Slang so malformed or stale cache files fail closed.
constexpr std::array<char, 8> kShaderCacheMagic{'M', 'T', 'L', 'S', 'P', 'V', '0', '1'};
constexpr uint32_t kShaderCacheVersion = 2;
constexpr uint32_t kShaderCacheRequestVersion = 28;
constexpr uint32_t kMaxShaderDependencyCount = 4096;
constexpr uint32_t kMaxShaderDependencyPathSize = 32768;
constexpr uint64_t kMaxShaderCacheFileSize = 512ull * 1024ull * 1024ull;
constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
constexpr uint32_t kSPIRVMagic = 0x07230203u;
constexpr auto kShaderDependencyHashInterval = std::chrono::milliseconds(500);
constexpr auto kShaderDependencyScanInterval = std::chrono::milliseconds(50);

std::atomic<SlangShaderDebugMode> gSlangShaderDebugMode{SlangShaderDebugMode::Disabled};
std::atomic<uint64_t> gSlangDescriptorHeapShaderStrides{0};

Slang::ComPtr<slang::IGlobalSession>& threadSlangGlobalSession()
{
    // Global sessions retain the standard library, not request module IR. Slang
    // requires separate global sessions for independent compiler threads.
    thread_local Slang::ComPtr<slang::IGlobalSession> globalSession;
    return globalSession;
}

struct ShaderDependencyStamp {
    bool exists = false;
    uintmax_t fileSize = 0;
    std::filesystem::file_time_type writeTime{};
    uint64_t contentHash = 0;

    bool operator==(const ShaderDependencyStamp&) const = default;
};

struct ShaderDependencySnapshot {
    std::filesystem::path path;
    ShaderDependencyStamp stamp;
};

struct TrackedShaderDependency {
    std::filesystem::path path;
    ShaderDependencyStamp acceptedStamp;
    ShaderDependencyStamp observedStamp;
    std::chrono::steady_clock::time_point observedSince{};
    std::optional<ShaderDependencyStamp> reportedStamp;
    std::chrono::steady_clock::time_point lastReportedAt{};
    std::chrono::steady_clock::time_point nextContentHashAt{};
};

struct ShaderCacheHeader {
    std::array<char, 8> magic{};
    uint32_t version = 0;
    uint32_t headerSize = 0;
    uint64_t requestHash = 0;
    uint32_t dependencyCount = 0;
    uint32_t reserved = 0;
    uint64_t spirvByteSize = 0;
    uint64_t payloadHash = 0;
};

struct ShaderCacheDependencyHeader {
    uint32_t pathSize = 0;
    uint32_t reserved = 0;
    uint64_t contentHash = 0;
};

static_assert(std::is_trivially_copyable_v<ShaderCacheHeader>);
static_assert(std::is_trivially_copyable_v<ShaderCacheDependencyHeader>);
static_assert(sizeof(ShaderCacheHeader) == 48);
static_assert(sizeof(ShaderCacheDependencyHeader) == 16);

uint64_t hashBytes(uint64_t hash, const void* data, size_t byteSize)
{
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t index = 0; index < byteSize; ++index) {
        hash ^= bytes[index];
        hash *= kFnvPrime;
    }
    return hash;
}

template <typename T>
uint64_t hashValue(uint64_t hash, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    return hashBytes(hash, &value, sizeof(T));
}

uint64_t hashText(uint64_t hash, const char* value)
{
    const char* text = value != nullptr ? value : "";
    const uint64_t length = std::strlen(text);
    hash = hashValue(hash, length);
    return hashBytes(hash, text, static_cast<size_t>(length));
}

std::filesystem::path normalizedAbsolutePath(
    const std::filesystem::path& path,
    const std::filesystem::path& relativeBase = {})
{
    std::error_code pathError;
    std::filesystem::path resolved = path;
    if (resolved.is_relative() && !relativeBase.empty()) {
        resolved = relativeBase / resolved;
    }
    resolved = std::filesystem::absolute(resolved, pathError);
    return pathError ? path.lexically_normal() : resolved.lexically_normal();
}

bool hashFileContents(const std::filesystem::path& path, uint64_t& outHash);

bool sameShaderDependencyMetadata(
    const ShaderDependencyStamp& left,
    const ShaderDependencyStamp& right)
{
    return left.exists == right.exists &&
        left.fileSize == right.fileSize &&
        left.writeTime == right.writeTime;
}

ShaderDependencyStamp shaderDependencyMetadata(const std::filesystem::path& path)
{
    std::error_code fileError;
    const std::filesystem::file_time_type writeTime =
        std::filesystem::last_write_time(path, fileError);
    if (fileError) {
        return {};
    }
    const uintmax_t fileSize = std::filesystem::file_size(path, fileError);
    if (fileError) {
        return {};
    }
    return ShaderDependencyStamp{
        .exists = true,
        .fileSize = fileSize,
        .writeTime = writeTime,
    };
}

ShaderDependencyStamp shaderDependencyStamp(const std::filesystem::path& path)
{
    ShaderDependencyStamp stamp = shaderDependencyMetadata(path);
    if (!stamp.exists || !hashFileContents(path, stamp.contentHash)) {
        return {};
    }
    return stamp;
}

ShaderDependencyStamp currentTrackedDependencyStamp(
    TrackedShaderDependency& tracked,
    std::chrono::steady_clock::time_point now,
    bool forceContentHash)
{
    ShaderDependencyStamp current = shaderDependencyMetadata(tracked.path);
    if (!current.exists) {
        return current;
    }

    const ShaderDependencyStamp* reusable = nullptr;
    if (sameShaderDependencyMetadata(current, tracked.observedStamp)) {
        reusable = &tracked.observedStamp;
    } else if (sameShaderDependencyMetadata(current, tracked.acceptedStamp)) {
        reusable = &tracked.acceptedStamp;
    }

    if (!forceContentHash && reusable != nullptr && now < tracked.nextContentHashAt) {
        current.contentHash = reusable->contentHash;
        return current;
    }
    if (!hashFileContents(tracked.path, current.contentHash)) {
        return {};
    }
    tracked.nextContentHashAt = now + kShaderDependencyHashInterval;
    return current;
}

class ShaderHotReloadTracker {
public:
    ~ShaderHotReloadTracker()
    {
        if (worker_.joinable()) {
            {
                std::scoped_lock lock(mutex_);
                worker_.request_stop();
            }
            wake_.notify_all();
            worker_.join();
        }
    }

    void registerDependencies(std::span<const ShaderDependencySnapshot> dependencies)
    {
        const auto now = std::chrono::steady_clock::now();
        std::scoped_lock lock(mutex_);
        bool added = false;
        for (const ShaderDependencySnapshot& dependency : dependencies) {
            const std::string key = dependency.path.generic_string();
            if (key.empty()) {
                continue;
            }
            auto [iter, inserted] = dependencies_.try_emplace(key);
            if (inserted) {
                iter->second.path = dependency.path;
                iter->second.acceptedStamp = dependency.stamp;
                iter->second.observedStamp = dependency.stamp;
                iter->second.observedSince = now;
                iter->second.nextContentHashAt = now + kShaderDependencyHashInterval;
                added = true;
            }
        }
        if (added) {
            if (!worker_.joinable()) {
                worker_ = std::jthread([this](std::stop_token stop) { scanDependencies(stop); });
            }
            requestScan();
        }
    }

    std::vector<std::string> poll(uint32_t debounceMilliseconds, uint32_t retryMilliseconds)
    {
        std::unique_lock lock(mutex_, std::defer_lock);
        if (debounceMilliseconds == 0) {
            lock.lock();
        } else if (!lock.try_lock()) {
            // Even copying a worker snapshot must not stall the frame thread.
            return {};
        }
        if (debounceMilliseconds_ != debounceMilliseconds || retryMilliseconds_ != retryMilliseconds) {
            debounceMilliseconds_ = debounceMilliseconds;
            retryMilliseconds_ = retryMilliseconds;
            readyChanges_.clear();
            requestScan();
        }
        if (debounceMilliseconds == 0 && !dependencies_.empty()) {
            // Explicit deterministic-test mode: force a fresh background hash
            // scan and wait for it. Interactive callers never take this path.
            const uint64_t requested = ++requestedScan_;
            wake_.notify_all();
            wake_.wait(lock, [&]() { return completedScan_ >= requested; });
        }

        const auto now = std::chrono::steady_clock::now();
        std::vector<std::string> changedFiles;
        changedFiles.reserve(readyChanges_.size());
        for (const auto& [path, stamp] : readyChanges_) {
            TrackedShaderDependency& tracked = dependencies_.at(path);
            tracked.reportedStamp = stamp;
            tracked.lastReportedAt = now;
            changedFiles.push_back(path);
        }
        if (!readyChanges_.empty()) {
            readyChanges_.clear();
            requestScan();
        }
        lock.unlock();
        std::sort(changedFiles.begin(), changedFiles.end());
        return changedFiles;
    }

    void acknowledge()
    {
        std::scoped_lock lock(mutex_);
        for (auto& [path, tracked] : dependencies_) {
            (void)path;
            if (tracked.reportedStamp.has_value()) {
                // Only accept snapshots actually delivered to the caller. A
                // newer background observation may belong to the next reload.
                tracked.acceptedStamp = *tracked.reportedStamp;
                tracked.reportedStamp.reset();
                tracked.nextContentHashAt = {};
            }
        }
        readyChanges_.clear();
        requestScan();
    }

    void reset()
    {
        std::scoped_lock lock(mutex_);
        dependencies_.clear();
        readyChanges_.clear();
        debounceMilliseconds_ = 150;
        retryMilliseconds_ = 1000;
        requestScan();
    }

private:
    // Called under mutex_. Invalidates any scan currently doing file I/O.
    void requestScan()
    {
        ++revision_;
        ++requestedScan_;
        wake_.notify_all();
    }

    void scanDependencies(std::stop_token stop)
    {
        std::unique_lock lock(mutex_);
        while (!stop.stop_requested()) {
            if (dependencies_.empty()) {
                completedScan_ = requestedScan_;
                wake_.notify_all();
                wake_.wait(lock, [&]() { return stop.stop_requested() || !dependencies_.empty(); });
            } else {
                wake_.wait_for(lock, kShaderDependencyScanInterval, [&]() {
                    return stop.stop_requested() || requestedScan_ > completedScan_;
                });
            }
            if (stop.stop_requested()) {
                return;
            }

            const uint64_t revision = revision_;
            const uint64_t requested = requestedScan_;
            const auto debounce = std::chrono::milliseconds(debounceMilliseconds_);
            const auto retry = std::chrono::milliseconds(retryMilliseconds_);
            auto dependencies = dependencies_;
            lock.unlock();

            std::vector<std::pair<std::string, ShaderDependencyStamp>> changes;
            for (auto& [path, tracked] : dependencies) {
                if (stop.stop_requested()) {
                    return;
                }
                const auto now = std::chrono::steady_clock::now();
                const bool pending = tracked.observedStamp != tracked.acceptedStamp &&
                    (!tracked.reportedStamp.has_value() || tracked.observedStamp != *tracked.reportedStamp);
                const ShaderDependencyStamp current = currentTrackedDependencyStamp(
                    tracked, now, debounce.count() == 0 || pending);
                if (current != tracked.observedStamp) {
                    tracked.observedStamp = current;
                    tracked.observedSince = now;
                }
                if (current == tracked.acceptedStamp || now - tracked.observedSince < debounce) {
                    continue;
                }
                if (!tracked.reportedStamp.has_value() || current != *tracked.reportedStamp ||
                    now - tracked.lastReportedAt >= retry) {
                    changes.emplace_back(path, current);
                }
            }

            lock.lock();
            // Registration, delivery, acknowledgement or reset may have
            // changed the state while I/O was in flight. Never overwrite it.
            if (revision != revision_) {
                continue;
            }
            dependencies_ = std::move(dependencies);
            readyChanges_ = std::move(changes);
            completedScan_ = requested;
            wake_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::unordered_map<std::string, TrackedShaderDependency> dependencies_;
    std::vector<std::pair<std::string, ShaderDependencyStamp>> readyChanges_;
    uint32_t debounceMilliseconds_ = 150;
    uint32_t retryMilliseconds_ = 1000;
    uint64_t revision_ = 0;
    uint64_t requestedScan_ = 0;
    uint64_t completedScan_ = 0;
    std::jthread worker_;
};

ShaderHotReloadTracker& shaderHotReloadTracker()
{
    static ShaderHotReloadTracker tracker;
    return tracker;
}

bool snapshotShaderDependencies(
    std::span<const std::filesystem::path> dependencies,
    std::vector<ShaderDependencySnapshot>& outSnapshots)
{
    outSnapshots.clear();
    outSnapshots.reserve(dependencies.size());
    for (const std::filesystem::path& dependency : dependencies) {
        const std::filesystem::path normalized = normalizedAbsolutePath(dependency);
        ShaderDependencyStamp stamp = shaderDependencyStamp(normalized);
        if (!stamp.exists) {
            outSnapshots.clear();
            return false;
        }
        outSnapshots.push_back(ShaderDependencySnapshot{
            .path = normalized,
            .stamp = stamp,
        });
    }
    return true;
}

bool shaderDependencySnapshotsMatch(std::span<const ShaderDependencySnapshot> snapshots)
{
    return std::all_of(
        snapshots.begin(),
        snapshots.end(),
        [](const ShaderDependencySnapshot& snapshot) {
            return shaderDependencyStamp(snapshot.path) == snapshot.stamp;
        });
}

void registerShaderDependencies(std::span<const ShaderDependencySnapshot> dependencies)
{
    shaderHotReloadTracker().registerDependencies(dependencies);
}

void publishShaderDependencies(
    std::span<const ShaderDependencySnapshot> dependencies,
    ShaderCompileResult& outResult)
{
    outResult.dependencies.clear();
    outResult.dependencies.reserve(dependencies.size());
    for (const ShaderDependencySnapshot& dependency : dependencies) {
        outResult.dependencies.push_back(dependency.path.generic_string());
    }
    registerShaderDependencies(dependencies);
}

bool nativeDescriptorHeapEnabled(const SlangShaderDesc& desc)
{
    for (const char* capability : desc.capabilities) {
        if (capability && std::string_view(capability) == "spvDescriptorHeapEXT") {
            return true;
        }
    }
    const char* mode = std::getenv("METALLIC_SLANG_DESCRIPTOR_MODE");
    if (desc.descriptorHeapMode != SlangDescriptorHeapMode::Default) {
        return desc.descriptorHeapMode == SlangDescriptorHeapMode::Native;
    }
    return mode != nullptr && std::string_view(mode) == "native";
}

std::optional<SlangShaderOptimizationLevel> resolveOptimizationLevel(
    const SlangShaderDesc& desc, SlangShaderDebugMode debugMode)
{
    auto level = desc.optimizationLevel;
    if (level == SlangShaderOptimizationLevel::Default) {
        const char* optimizationOverride = std::getenv("METALLIC_SLANG_OPTIMIZATION");
        if (optimizationOverride != nullptr && optimizationOverride[0] != '\0' &&
            std::string_view(optimizationOverride) != "default") {
            const std::string_view value(optimizationOverride);
            if (value == "O0" || value == "o0") { level = SlangShaderOptimizationLevel::O0; }
            else if (value == "O1" || value == "o1") { level = SlangShaderOptimizationLevel::O1; }
            else if (value == "O2" || value == "o2") { level = SlangShaderOptimizationLevel::O2; }
            else if (value == "O3" || value == "o3") { level = SlangShaderOptimizationLevel::O3; }
            else { return std::nullopt; }
        }
        if (level == SlangShaderOptimizationLevel::Default) {
            level = debugMode == SlangShaderDebugMode::ShaderDebug
                ? SlangShaderOptimizationLevel::O0 : SlangShaderOptimizationLevel::O1;
        }
    }
    switch (level) {
    case SlangShaderOptimizationLevel::O0:
    case SlangShaderOptimizationLevel::O1:
    case SlangShaderOptimizationLevel::O2:
    case SlangShaderOptimizationLevel::O3: return level;
    default: return std::nullopt;
    }
}

SlangOptimizationLevel compilerOptimizationLevel(SlangShaderOptimizationLevel level)
{
    switch (level) {
    case SlangShaderOptimizationLevel::O0: return SLANG_OPTIMIZATION_LEVEL_NONE;
    case SlangShaderOptimizationLevel::O2: return SLANG_OPTIMIZATION_LEVEL_HIGH;
    case SlangShaderOptimizationLevel::O3: return SLANG_OPTIMIZATION_LEVEL_MAXIMAL;
    default: return SLANG_OPTIMIZATION_LEVEL_DEFAULT;
    }
}

std::optional<SlangShaderPostprocessMode> resolvePostprocessMode(const SlangShaderDesc& desc)
{
    auto mode = desc.postprocessMode;
    if (mode == SlangShaderPostprocessMode::Default) {
        const char* overrideMode = std::getenv("METALLIC_SPIRV_POSTPROCESS");
        const std::string_view value = overrideMode != nullptr ? overrideMode : "";
        if (value.empty() || value == "default" || value == "none") {
            mode = SlangShaderPostprocessMode::None;
        } else if (value == "dead-branches") {
            mode = SlangShaderPostprocessMode::DeadBranches;
        } else if (value == "slang-dead-branches") {
            mode = SlangShaderPostprocessMode::SlangDeadBranches;
        } else {
            return std::nullopt;
        }
    }
    switch (mode) {
    case SlangShaderPostprocessMode::None:
    case SlangShaderPostprocessMode::DeadBranches:
    case SlangShaderPostprocessMode::SlangDeadBranches: return mode;
    default: return std::nullopt;
    }
}

bool cleanDeadSpirvBranches(std::vector<uint32_t>& code, std::string& diagnostics)
{
#if METALLIC_HAS_SPIRV_TOOLS
    const auto consumer = [&diagnostics](spv_message_level_t, const char*,
        const spv_position_t& position, const char* message) {
        diagnostics += "SPIR-V dead-branch cleanup at position ";
        diagnostics += std::to_string(position.index);
        diagnostics += ": ";
        diagnostics += message != nullptr ? message : "unknown optimizer diagnostic";
        diagnostics += '\n';
    };
    spvtools::ValidatorOptions validatorOptions;
    validatorOptions.SetScalarBlockLayout(true);
    spvtools::OptimizerOptions optimizerOptions;
    optimizerOptions.set_run_validator(true);
    optimizerOptions.set_validator_options(validatorOptions);
    optimizerOptions.set_preserve_bindings(true);
    optimizerOptions.set_preserve_spec_constants(true);
    spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_4);
    optimizer.SetMessageConsumer(consumer);
    optimizer.RegisterPass(spvtools::CreateDeadBranchElimPass());
    optimizer.RegisterPass(spvtools::CreateSimplificationPass());
    std::vector<uint32_t> cleaned;
    if (!optimizer.Run(code.data(), code.size(), &cleaned, optimizerOptions)) {
        diagnostics += "SPIR-V dead-branch cleanup failed; original code was not substituted.\n";
        return false;
    }
    spvtools::SpirvTools validator(SPV_ENV_VULKAN_1_4);
    validator.SetMessageConsumer(consumer);
    if (!validator.Validate(cleaned.data(), cleaned.size(), validatorOptions)) {
        diagnostics += "SPIR-V dead-branch cleanup produced invalid Vulkan code.\n";
        return false;
    }
    code = std::move(cleaned);
    return true;
#else
    (void)code;
    diagnostics += "SPIR-V dead-branch cleanup requires a build with SPIRV-Tools-opt.\n";
    return false;
#endif
}

bool validateSlangCleanedSpirv(const std::vector<uint32_t>& code, std::string& diagnostics)
{
#if METALLIC_HAS_SPIRV_TOOLS
    spvtools::ValidatorOptions validatorOptions;
    validatorOptions.SetScalarBlockLayout(true);
    spvtools::SpirvTools validator(SPV_ENV_VULKAN_1_4);
    validator.SetMessageConsumer([&diagnostics](spv_message_level_t, const char*,
        const spv_position_t& position, const char* message) {
        diagnostics += "Slang downstream SPIR-V cleanup validation at position ";
        diagnostics += std::to_string(position.index);
        diagnostics += ": ";
        diagnostics += message != nullptr ? message : "unknown validator diagnostic";
        diagnostics += '\n';
    });
    if (!validator.Validate(code.data(), code.size(), validatorOptions)) {
        diagnostics += "Slang downstream SPIR-V cleanup produced invalid Vulkan code.\n";
        return false;
    }
    return true;
#else
    (void)code;
    diagnostics += "Slang downstream SPIR-V cleanup requires a build with the SPIRV-Tools validator.\n";
    return false;
#endif
}

template<typename ValueVisitor, typename TextVisitor>
void visitShaderRequestIdentity(const SlangShaderDesc& desc, SlangShaderDebugMode debugMode,
    SlangOptimizationLevel optimizationLevel,
    const ShaderTargetPostprocess& target,
    SlangShaderPostprocessMode postprocessMode, ValueVisitor&& value, TextVisitor&& text)
{
    value(kShaderCacheRequestVersion);
    text(target.id);
    value(target.revision);
    value(static_cast<uint8_t>(sceneWorkingColorSpace()));
    value(static_cast<uint8_t>(nrdColorSpaceMode()));
    text(SLANG_VERSION_NUMERIC);
    value(static_cast<int32_t>(optimizationLevel));
    text("spirv-direct");
    text("slang-default-optimization-passes");
    value(nativeDescriptorHeapEnabled(desc));
    value(desc.descriptorHeapStrides.resource);
    value(desc.descriptorHeapStrides.sampler);
    text(desc.moduleName);
    text(desc.entryPointName);
    text(desc.profileName != nullptr ? desc.profileName : kDefaultSlangProfileName);
    value(static_cast<uint8_t>(debugMode));
    const std::string searchPath = normalizedAbsolutePath(desc.searchPath).generic_string();
    text(searchPath.c_str());
    text(PROJECT_SOURCE_DIR "/Shaders/Modules");
    text(PROJECT_SOURCE_DIR "/Shaders/Interop");
    value(static_cast<uint32_t>(desc.additionalSearchPaths.size()));
    for (uint32_t index = 0; index < desc.additionalSearchPaths.size(); ++index) {
        const std::string additionalSearchPath = normalizedAbsolutePath(
            desc.additionalSearchPaths[index]).generic_string();
        text(additionalSearchPath.c_str());
    }
    value(static_cast<uint32_t>(desc.capabilities.size()));
    for (uint32_t index = 0; index < desc.capabilities.size(); ++index) {
        text(!desc.capabilities.empty() ? desc.capabilities[index] : nullptr);
    }
    value(static_cast<uint32_t>(desc.macroDefines.size()));
    for (uint32_t index = 0; index < desc.macroDefines.size(); ++index) {
        const SlangMacroDefine* macro = !desc.macroDefines.empty()
            ? &desc.macroDefines[index]
            : nullptr;
        text(macro != nullptr ? macro->name : nullptr);
        text(macro != nullptr && macro->value != nullptr ? macro->value : "1");
    }
    // Preserve existing unprocessed cache identities. The enabled policy owns its
    // pass order, validation environment/layout and linked optimizer version.
    if (postprocessMode == SlangShaderPostprocessMode::DeadBranches) {
        text("spirv-dead-branches-then-simplify-vulkan1.4-scalar");
        value(uint32_t(1));
        text(slangShaderPostprocessToolVersion());
    } else if (postprocessMode == SlangShaderPostprocessMode::SlangDeadBranches) {
        text("slang-downstream-spirv-opt-dead-branches-then-simplify-vulkan1.4-scalar");
        value(uint32_t(1));
        text(spGetBuildTagString());
        text(slangShaderPostprocessToolVersion(postprocessMode));
    }
    if (!desc.linkProviders.empty()) {
        text("slang-link-providers-v1");
        value(static_cast<uint32_t>(desc.linkProviders.size()));
        for (const auto& provider : desc.linkProviders) {
            text(provider.moduleName);
            const bool inMemory = provider.sourceCode != nullptr;
            value(inMemory);
            if (inMemory) {
                text(provider.sourcePath != nullptr ? provider.sourcePath : "");
                const std::string_view source(provider.sourceCode);
                const uint64_t digest = provider.contentHash != 0
                    ? provider.contentHash : slangLinkProviderContentHash(source);
                value(static_cast<uint64_t>(source.size()));
                value(digest);
            }
        }
    }
}

uint64_t shaderRequestHash(const SlangShaderDesc& desc, SlangShaderDebugMode debugMode,
    SlangOptimizationLevel optimizationLevel, const ShaderTargetPostprocess& target,
    SlangShaderPostprocessMode postprocessMode)
{
    uint64_t hash = kFnvOffset;
    visitShaderRequestIdentity(desc, debugMode, optimizationLevel, target, postprocessMode,
        [&](const auto& field) { hash = hashValue(hash, field); },
        [&](const char* field) { hash = hashText(hash, field); });
    return hash;
}

std::filesystem::path shaderCacheDirectory(const SlangShaderCacheOptions& cacheOptions)
{
    const auto* configured = std::getenv("METALLIC_SLANG_CACHE_DIRECTORY");
    return cacheOptions.cacheDirectory != nullptr && cacheOptions.cacheDirectory[0] != '\0'
        ? std::filesystem::path(cacheOptions.cacheDirectory)
        : configured && configured[0] ? std::filesystem::path(configured)
        : std::filesystem::path(PROJECT_SOURCE_DIR) / ".cache" / "shaders" / "spirv";
}

std::filesystem::path shaderCachePath(
    const SlangShaderCacheOptions& cacheOptions,
    uint64_t requestHash)
{
    std::array<char, 32> fileName{};
    std::snprintf(
        fileName.data(),
        fileName.size(),
        "%016llx.spv",
        static_cast<unsigned long long>(requestHash));
    return shaderCacheDirectory(cacheOptions) / fileName.data();
}

uint64_t moduleIRCacheHash(const SlangShaderDesc& desc, SlangShaderDebugMode debugMode,
    SlangOptimizationLevel optimizationLevel, const ShaderTargetPostprocess& target,
    SlangShaderPostprocessMode postprocessMode, const char* moduleName, bool inMemory,
    const char* virtualSourcePath, uint64_t sourceByteSize, uint64_t contentHash)
{
    uint64_t hash = kFnvOffset;
    const auto value = [&](const auto& field) { hash = hashValue(hash, field); };
    const auto text = [&](const char* field) { hash = hashText(hash, field); };
    text("slang-module-ir-v1");
    value(uint32_t(1));
    value(kShaderCacheRequestVersion);
    text(target.id);
    value(target.revision);
    value(static_cast<uint8_t>(sceneWorkingColorSpace()));
    value(static_cast<uint8_t>(nrdColorSpaceMode()));
    text(SLANG_VERSION_NUMERIC);
    text(spGetBuildTagString());
    value(static_cast<int32_t>(optimizationLevel));
    text("spirv-direct");
    text("slang-default-optimization-passes");
    value(nativeDescriptorHeapEnabled(desc));
    value(desc.descriptorHeapStrides.resource);
    value(desc.descriptorHeapStrides.sampler);
    text(desc.profileName != nullptr ? desc.profileName : kDefaultSlangProfileName);
    value(static_cast<uint8_t>(debugMode));
    const std::string searchPath = normalizedAbsolutePath(desc.searchPath).generic_string();
    text(searchPath.c_str());
    text(PROJECT_SOURCE_DIR "/Shaders/Modules");
    text(PROJECT_SOURCE_DIR "/Shaders/Interop");
    value(static_cast<uint32_t>(desc.additionalSearchPaths.size()));
    for (uint32_t index = 0; index < desc.additionalSearchPaths.size(); ++index) {
        const std::string additionalSearchPath = normalizedAbsolutePath(
            desc.additionalSearchPaths[index]).generic_string();
        text(additionalSearchPath.c_str());
    }
    value(static_cast<uint32_t>(desc.capabilities.size()));
    for (uint32_t index = 0; index < desc.capabilities.size(); ++index) {
        text(!desc.capabilities.empty() ? desc.capabilities[index] : nullptr);
    }
    value(static_cast<uint32_t>(desc.macroDefines.size()));
    for (uint32_t index = 0; index < desc.macroDefines.size(); ++index) {
        const SlangMacroDefine* macro = !desc.macroDefines.empty()
            ? &desc.macroDefines[index]
            : nullptr;
        text(macro != nullptr ? macro->name : nullptr);
        text(macro != nullptr && macro->value != nullptr ? macro->value : "1");
    }
    if (postprocessMode == SlangShaderPostprocessMode::SlangDeadBranches) {
        text("slang-downstream-spirv-opt-dead-branches-then-simplify-vulkan1.4-scalar");
        value(uint32_t(1));
    }
    text(moduleName);
    value(inMemory);
    if (inMemory) {
        text(virtualSourcePath != nullptr ? virtualSourcePath : "");
        value(sourceByteSize);
        value(contentHash);
    }
    return hash;
}

std::filesystem::path moduleIRCacheDirectory(const SlangShaderCacheOptions& cacheOptions)
{
    return cacheOptions.moduleIRCacheDirectory != nullptr && cacheOptions.moduleIRCacheDirectory[0] != '\0'
        ? std::filesystem::path(cacheOptions.moduleIRCacheDirectory)
        : shaderCacheDirectory(cacheOptions) / "ir";
}

std::filesystem::path moduleIRCachePath(
    const SlangShaderCacheOptions& cacheOptions,
    uint64_t moduleKeyHash)
{
    std::array<char, 32> fileName{};
    std::snprintf(
        fileName.data(),
        fileName.size(),
        "%016llx.mtlir",
        static_cast<unsigned long long>(moduleKeyHash));
    return moduleIRCacheDirectory(cacheOptions) / fileName.data();
}

bool hashFileContents(const std::filesystem::path& path, uint64_t& outHash)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return false;
    }

    uint64_t hash = kFnvOffset;
    std::array<char, 64 * 1024> buffer{};
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize readSize = stream.gcount();
        if (readSize > 0) {
            hash = hashBytes(hash, buffer.data(), static_cast<size_t>(readSize));
        }
    }
    if (!stream.eof()) {
        return false;
    }
    outHash = hash;
    return true;
}

template <typename T>
void appendPayloadValue(std::vector<uint8_t>& payload, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t offset = payload.size();
    payload.resize(offset + sizeof(T));
    std::memcpy(payload.data() + offset, &value, sizeof(T));
}

void appendPayloadBytes(std::vector<uint8_t>& payload, const void* data, size_t byteSize)
{
    const size_t offset = payload.size();
    payload.resize(offset + byteSize);
    if (byteSize > 0) {
        std::memcpy(payload.data() + offset, data, byteSize);
    }
}

bool readPayloadBytes(
    std::span<const uint8_t> payload,
    size_t& offset,
    void* destination,
    size_t byteSize)
{
    if (offset > payload.size() || byteSize > payload.size() - offset) {
        return false;
    }
    if (byteSize > 0) {
        std::memcpy(destination, payload.data() + offset, byteSize);
    }
    offset += byteSize;
    return true;
}

bool loadCachedShader(
    const std::filesystem::path& path,
    uint64_t requestHash,
    std::vector<uint32_t>& outSpirv,
    std::vector<ShaderDependencySnapshot>& outDependencies)
{
    outSpirv.clear();
    outDependencies.clear();
    std::error_code fileError;
    const uint64_t fileSize = std::filesystem::file_size(path, fileError);
    if (fileError || fileSize < sizeof(ShaderCacheHeader) ||
        fileSize > kMaxShaderCacheFileSize || fileSize > std::numeric_limits<size_t>::max()) {
        return false;
    }

    std::vector<uint8_t> fileBytes(static_cast<size_t>(fileSize));
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(
            reinterpret_cast<char*>(fileBytes.data()),
            static_cast<std::streamsize>(fileBytes.size()))) {
        return false;
    }

    ShaderCacheHeader header;
    std::memcpy(&header, fileBytes.data(), sizeof(header));
    if (header.magic != kShaderCacheMagic ||
        header.version != kShaderCacheVersion ||
        header.headerSize != sizeof(ShaderCacheHeader) ||
        header.requestHash != requestHash ||
        header.reserved != 0 ||
        header.dependencyCount == 0 ||
        header.dependencyCount > kMaxShaderDependencyCount ||
        header.spirvByteSize < 5u * sizeof(uint32_t) ||
        (header.spirvByteSize % sizeof(uint32_t)) != 0 ||
        header.spirvByteSize > fileSize - sizeof(ShaderCacheHeader)) {
        return false;
    }

    const std::span<const uint8_t> payload(
        fileBytes.data() + sizeof(ShaderCacheHeader),
        fileBytes.size() - sizeof(ShaderCacheHeader));
    if (hashBytes(kFnvOffset, payload.data(), payload.size()) != header.payloadHash) {
        return false;
    }

    size_t offset = 0;
    std::vector<ShaderDependencySnapshot> dependencies;
    dependencies.reserve(header.dependencyCount);
    for (uint32_t dependencyIndex = 0;
         dependencyIndex < header.dependencyCount;
         ++dependencyIndex) {
        ShaderCacheDependencyHeader dependencyHeader;
        if (!readPayloadBytes(payload, offset, &dependencyHeader, sizeof(dependencyHeader)) ||
            dependencyHeader.reserved != 0 || dependencyHeader.pathSize == 0 ||
            dependencyHeader.pathSize > kMaxShaderDependencyPathSize ||
            dependencyHeader.pathSize > payload.size() - offset) {
            return false;
        }
        std::string dependencyPath(dependencyHeader.pathSize, '\0');
        if (!readPayloadBytes(
                payload,
                offset,
                dependencyPath.data(),
                dependencyPath.size()) ||
            dependencyPath.find('\0') != std::string::npos) {
            return false;
        }
        const std::filesystem::path dependency(dependencyPath);
        ShaderDependencyStamp stamp = shaderDependencyStamp(dependency);
        if (!stamp.exists || stamp.contentHash != dependencyHeader.contentHash) {
            return false;
        }
        dependencies.push_back(ShaderDependencySnapshot{
            .path = dependency,
            .stamp = stamp,
        });
    }

    if (header.spirvByteSize != payload.size() - offset) {
        return false;
    }
    outSpirv.resize(static_cast<size_t>(header.spirvByteSize / sizeof(uint32_t)));
    if (!readPayloadBytes(
            payload,
            offset,
            outSpirv.data(),
            static_cast<size_t>(header.spirvByteSize)) ||
        offset != payload.size() || outSpirv[0] != kSPIRVMagic) {
        outSpirv.clear();
        return false;
    }
    if (!shaderDependencySnapshotsMatch(dependencies)) {
        outSpirv.clear();
        return false;
    }
    outDependencies = std::move(dependencies);
    return true;
}

std::filesystem::path temporaryShaderCachePath(const std::filesystem::path& path)
{
    std::filesystem::path temporary = path;
    temporary += ".tmp.";
    temporary += std::to_string(
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    temporary += ".";
    temporary += std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    return temporary;
}

bool replaceShaderCacheFile(
    const std::filesystem::path& temporary,
    const std::filesystem::path& destination)
{
#if defined(_WIN32)
    return MoveFileExW(
        temporary.c_str(),
        destination.c_str(),
        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE;
#else
    std::error_code renameError;
    std::filesystem::rename(temporary, destination, renameError);
    return !renameError;
#endif
}

std::vector<std::filesystem::path> collectShaderDependencies(
    slang::IModule& module,
    std::span<const std::filesystem::path> searchPaths,
    std::optional<std::string_view> ignoreVirtualPath = std::nullopt)
{
    std::vector<std::filesystem::path> dependencies;
    const SlangInt32 dependencyCount = module.getDependencyFileCount();
    dependencies.reserve(std::max<SlangInt32>(dependencyCount, 0));
    const std::string normalizedIgnored = ignoreVirtualPath
        ? std::filesystem::path(*ignoreVirtualPath).lexically_normal().generic_string()
        : std::string{};
    const std::string ignoredAbsolute = ignoreVirtualPath
        ? normalizedAbsolutePath(std::filesystem::path(*ignoreVirtualPath)).generic_string()
        : std::string{};
    for (SlangInt32 index = 0; index < dependencyCount; ++index) {
        const char* dependency = module.getDependencyFilePath(index);
        if (dependency == nullptr || dependency[0] == '\0') {
            continue;
        }
        if (ignoreVirtualPath &&
            (std::string_view(dependency) == *ignoreVirtualPath ||
                std::filesystem::path(dependency).lexically_normal().generic_string() == normalizedIgnored ||
                normalizedAbsolutePath(std::filesystem::path(dependency)).generic_string() == ignoredAbsolute)) {
            continue;
        }
        std::filesystem::path dependencyPath(dependency);
        if (dependencyPath.is_relative()) {
            for (const std::filesystem::path& searchPath : searchPaths) {
                const std::filesystem::path searchRelative = searchPath / dependencyPath;
                std::error_code existsError;
                if (std::filesystem::exists(searchRelative, existsError) && !existsError) {
                    dependencyPath = searchRelative;
                    break;
                }
            }
        }
        dependencies.push_back(normalizedAbsolutePath(dependencyPath));
    }
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(
        std::unique(dependencies.begin(), dependencies.end()),
        dependencies.end());
    return dependencies;
}

bool saveCachedShader(
    const std::filesystem::path& path,
    uint64_t requestHash,
    std::span<const ShaderDependencySnapshot> dependencies,
    std::span<const uint32_t> spirv)
{
    if (dependencies.empty() || dependencies.size() > kMaxShaderDependencyCount ||
        spirv.size() < 5 || spirv[0] != kSPIRVMagic ||
        spirv.size_bytes() > kMaxShaderCacheFileSize) {
        return false;
    }

    std::vector<uint8_t> payload;
    for (const ShaderDependencySnapshot& dependency : dependencies) {
        const std::string dependencyPath = dependency.path.generic_string();
        if (dependencyPath.empty() || dependencyPath.size() > kMaxShaderDependencyPathSize ||
            !dependency.stamp.exists) {
            return false;
        }
        const ShaderCacheDependencyHeader dependencyHeader{
            .pathSize = static_cast<uint32_t>(dependencyPath.size()),
            .contentHash = dependency.stamp.contentHash,
        };
        appendPayloadValue(payload, dependencyHeader);
        appendPayloadBytes(payload, dependencyPath.data(), dependencyPath.size());
    }
    appendPayloadBytes(payload, spirv.data(), spirv.size_bytes());
    if (payload.size() + sizeof(ShaderCacheHeader) > kMaxShaderCacheFileSize) {
        return false;
    }

    const ShaderCacheHeader header{
        .magic = kShaderCacheMagic,
        .version = kShaderCacheVersion,
        .headerSize = sizeof(ShaderCacheHeader),
        .requestHash = requestHash,
        .dependencyCount = static_cast<uint32_t>(dependencies.size()),
        .spirvByteSize = spirv.size_bytes(),
        .payloadHash = hashBytes(kFnvOffset, payload.data(), payload.size()),
    };

    std::error_code directoryError;
    std::filesystem::create_directories(path.parent_path(), directoryError);
    if (directoryError) {
        return false;
    }

    const std::filesystem::path temporary = temporaryShaderCachePath(path);
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        const bool wrote = stream &&
            static_cast<bool>(stream.write(
                reinterpret_cast<const char*>(&header),
                sizeof(header))) &&
            static_cast<bool>(stream.write(
                reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size())));
        stream.flush();
        if (!wrote || !stream) {
            stream.close();
            std::error_code removeError;
            std::filesystem::remove(temporary, removeError);
            return false;
        }
    }
    if (!replaceShaderCacheFile(temporary, path)) {
        std::error_code removeError;
        std::filesystem::remove(temporary, removeError);
        return false;
    }
    return true;
}

void appendDiagnostics(slang::IBlob* diagnostics, std::string& outDiagnostics)
{
    if (diagnostics == nullptr || diagnostics->getBufferPointer() == nullptr || diagnostics->getBufferSize() == 0) {
        return;
    }

    const char* text = static_cast<const char*>(diagnostics->getBufferPointer());
    size_t size = diagnostics->getBufferSize();
    if (size > 0 && text[size - 1] == '\0') {
        --size;
    }

    outDiagnostics.append(text, size);
}

} // namespace
#include "SlangSessionConfigImpl.inc"
#include "SlangCompileContext.inc"

Result<SlangSourcePreparationMetrics> prepareSlangSourceEpoch(
    std::span<const std::filesystem::path> searchPaths, std::string& log)
{
    const auto started = Clock::now();
    const auto elapsed = [](auto begin) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    };
    log.clear();
    try {
        SlangSourcePreparationMetrics metrics;
        const auto producerStarted = Clock::now();
        const auto producer = compilerProducerSeal();
        metrics.producerAcquireTimeNanoseconds = elapsed(producerStarted);
        const std::vector<fs::path> paths(searchPaths.begin(), searchPaths.end());
        const auto lease = SlangSourceEpochPool::acquire(paths, producer, log);
        if (!lease.epoch) { return makeError(Error::Failure); }
        metrics.sourceEpochAcquireTimeNanoseconds = lease.acquireTimeNanoseconds;
        metrics.sourceEpochCaptureTimeNanoseconds = lease.captureTimeNanoseconds;
        metrics.sourceEpochReused = lease.reused;
        metrics.totalTimeNanoseconds = elapsed(started);
        return metrics;
    } catch (const std::exception& error) {
        log += std::string("[ShaderCacheV3] Source preparation unavailable: ") + error.what() + '\n';
        return makeError(Error::Failure);
    }
}

Result<std::vector<uint8_t>> slangShaderRequestIdentity(const SlangShaderDesc& desc, std::string& log)
{
    auto prepared = prepareSlangRequest(desc, log);
    if (!prepared) { return makeError(prepared.error()); }
    std::vector<uint8_t> identity;
    const auto value = [&](const auto& field) {
        const auto* begin = reinterpret_cast<const uint8_t*>(&field);
        identity.insert(identity.end(), begin, begin + sizeof(field));
    };
    // Serialize exactly the existing request-hash input, including effective
    // policy and normalized paths. Equality compares complete bytes, not hashes.
    const auto text = [&](const char* field) {
        const char* characters = field ? field : "";
        const uint64_t length = std::strlen(characters);
        value(length);
        identity.insert(identity.end(), characters, characters + length);
    };
    visitShaderRequestIdentity((*prepared)->resolvedDesc, (*prepared)->debugMode,
        (*prepared)->optimizationLevel, vulkanSpirvTarget(), *(*prepared)->effectivePostprocess, value, text);
    return identity;
}


void setSlangShaderDebugMode(SlangShaderDebugMode mode) noexcept
{
    gSlangShaderDebugMode.store(mode, std::memory_order_relaxed);
}

SlangShaderDebugMode slangShaderDebugMode() noexcept
{
    return gSlangShaderDebugMode.load(std::memory_order_relaxed);
}

SlangShaderOptimizationLevel slangShaderOptimizationLevel(const SlangShaderDesc& desc) noexcept
{
    return resolveOptimizationLevel(desc, slangShaderDebugMode()).value_or(SlangShaderOptimizationLevel::Default);
}

const char* slangShaderOptimizationLevelName(SlangShaderOptimizationLevel level) noexcept
{
    switch (level) {
    case SlangShaderOptimizationLevel::Default: return "default";
    case SlangShaderOptimizationLevel::O0: return "O0";
    case SlangShaderOptimizationLevel::O1: return "O1";
    case SlangShaderOptimizationLevel::O2: return "O2";
    case SlangShaderOptimizationLevel::O3: return "O3";
    default: return "invalid";
    }
}

SlangShaderPostprocessMode slangShaderPostprocessMode(const SlangShaderDesc& desc) noexcept
{
    return resolvePostprocessMode(desc).value_or(SlangShaderPostprocessMode::Default);
}

const char* slangShaderPostprocessModeName(SlangShaderPostprocessMode mode) noexcept
{
    switch (mode) {
    case SlangShaderPostprocessMode::Default: return "default";
    case SlangShaderPostprocessMode::None: return "none";
    case SlangShaderPostprocessMode::DeadBranches: return "dead-branches";
    case SlangShaderPostprocessMode::SlangDeadBranches: return "slang-dead-branches";
    default: return "invalid";
    }
}

const char* slangShaderPostprocessToolVersion(SlangShaderPostprocessMode mode) noexcept
{
#if METALLIC_HAS_SPIRV_TOOLS
    if (mode == SlangShaderPostprocessMode::SlangDeadBranches) {
        // The linked SPIRV-Tools version identifies our final validator, not
        // Slang's bundled downstream optimizer. Slang owns that implementation.
        static const std::string version = std::string("Slang " SLANG_VERSION_NUMERIC
            " downstream spirv-opt + ") + spvSoftwareVersionDetailsString() + " validator";
        return version.c_str();
    }
    return spvSoftwareVersionDetailsString();
#else
    (void)mode;
    return "unavailable";
#endif
}

bool slangUsesNativeDescriptorHeap(const SlangShaderDesc& desc) noexcept
{
    return nativeDescriptorHeapEnabled(desc);
}

void setSlangDescriptorHeapShaderStrides(DescriptorHeapShaderStrides strides) noexcept
{
    const uint64_t packed = (uint64_t(strides.resource) << 32) | strides.sampler;
    gSlangDescriptorHeapShaderStrides.store(packed, std::memory_order_release);
}

DescriptorHeapShaderStrides slangDescriptorHeapShaderStrides() noexcept
{
    const uint64_t packed = gSlangDescriptorHeapShaderStrides.load(std::memory_order_acquire);
    return {uint32_t(packed >> 32), uint32_t(packed)};
}

std::vector<std::string> pollSlangShaderChanges(
    uint32_t debounceMilliseconds,
    uint32_t retryMilliseconds)
{
    return shaderHotReloadTracker().poll(debounceMilliseconds, retryMilliseconds);
}

void acknowledgeSlangShaderChanges()
{
    shaderHotReloadTracker().acknowledge();
}

void resetSlangShaderHotReloadTracking()
{
    shaderHotReloadTracker().reset();
}

Result<ShaderCompileResult> compileSlangShaderToSpirv(const SlangShaderDesc& desc, std::string& log)
{
    return compileSlangShaderToSpirv(desc, SlangShaderCacheOptions{}, log);
}

bool queryShaderCacheFileStamp(const std::filesystem::path& path, SlangSourceEpochPool::DiskFileStamp& outStamp) noexcept
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data) ||
        (data.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
        return false;
    }
    outStamp.byteSize = (uint64_t(data.nFileSizeHigh) << 32) | uint64_t(data.nFileSizeLow);
    outStamp.writeTime = (uint64_t(data.ftLastWriteTime.dwHighDateTime) << 32) | uint64_t(data.ftLastWriteTime.dwLowDateTime);
    return outStamp.byteSize > 0;
#else
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (error || !std::filesystem::is_regular_file(status)) { return false; }
    const auto size = std::filesystem::file_size(path, error);
    if (error || size == 0) { return false; }
    const auto writeTime = std::filesystem::last_write_time(path, error);
    if (error) { return false; }
    outStamp.byteSize = static_cast<uint64_t>(size);
    outStamp.writeTime = static_cast<uint64_t>(writeTime.time_since_epoch().count());
    return true;
#endif
}

std::vector<std::string> dependencyReadKeys(std::span<const ShaderDependencySnapshot> dependencies)
{
    std::vector<std::string> keys;
    keys.reserve(dependencies.size());
    for (const auto& dep : dependencies) {
        keys.push_back(pathKey(dep.path));
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

struct SlangShaderValidationScope::State {
    struct EpochValidationState {
        bool producerValidated = false;
        std::unordered_set<std::string> validatedReadKeys;
    };

    std::mutex mutex;
    std::map<std::vector<std::string>, std::shared_ptr<SlangSourceEpochPool::Epoch>> epochBySearchPaths;
    std::unordered_map<const SlangSourceEpochPool::Epoch*, EpochValidationState> validatedByEpoch;

    std::shared_ptr<SlangSourceEpochPool::Epoch> findEpoch(const std::vector<std::string>& key)
    {
        std::lock_guard lock(mutex);
        const auto found = epochBySearchPaths.find(key);
        return found != epochBySearchPaths.end() ? found->second : nullptr;
    }

    void storeEpoch(std::vector<std::string> key, std::shared_ptr<SlangSourceEpochPool::Epoch> epoch)
    {
        if (!epoch) { return; }
        std::lock_guard lock(mutex);
        epochBySearchPaths[std::move(key)] = std::move(epoch);
    }

    void invalidateEpoch(const SlangSourceEpochPool::Epoch* epoch)
    {
        if (!epoch) { return; }
        std::lock_guard lock(mutex);
        validatedByEpoch.erase(epoch);
        for (auto it = epochBySearchPaths.begin(); it != epochBySearchPaths.end();) {
            if (it->second.get() == epoch) {
                it = epochBySearchPaths.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool isProducerValidated(const SlangSourceEpochPool::Epoch* epoch)
    {
        std::lock_guard lock(mutex);
        const auto found = validatedByEpoch.find(epoch);
        return found != validatedByEpoch.end() && found->second.producerValidated;
    }

    void markProducerValidated(const SlangSourceEpochPool::Epoch* epoch)
    {
        std::lock_guard lock(mutex);
        validatedByEpoch[epoch].producerValidated = true;
    }

    std::vector<std::string> filterUnvalidatedReadKeys(
        const SlangSourceEpochPool::Epoch* epoch,
        std::span<const std::string> readKeys)
    {
        std::vector<std::string> unvalidated;
        std::lock_guard lock(mutex);
        const auto found = validatedByEpoch.find(epoch);
        if (found == validatedByEpoch.end() || found->second.validatedReadKeys.empty()) {
            unvalidated.assign(readKeys.begin(), readKeys.end());
            return unvalidated;
        }
        const auto& known = found->second.validatedReadKeys;
        for (const auto& key : readKeys) {
            if (!known.contains(key)) {
                unvalidated.push_back(key);
            }
        }
        return unvalidated;
    }

    void markReadKeysValidated(
        const SlangSourceEpochPool::Epoch* epoch,
        std::span<const std::string> readKeys,
        bool markProducer = false)
    {
        std::lock_guard lock(mutex);
        auto& entry = validatedByEpoch[epoch];
        if (markProducer) {
            entry.producerValidated = true;
        }
        for (const auto& key : readKeys) {
            entry.validatedReadKeys.insert(key);
        }
    }
};

thread_local SlangShaderValidationScope::State* gShaderValidationScope = nullptr;

std::vector<std::string> buildValidationSearchKey(
    const std::vector<std::filesystem::path>& normalizedSearchPaths,
    uint64_t producerIdentity)
{
    std::vector<std::string> key;
    key.reserve(normalizedSearchPaths.size() + 2);
    key.push_back(hex(producerIdentity));
    std::error_code cwdError;
    const std::filesystem::path cwd = std::filesystem::current_path(cwdError);
    key.push_back(cwdError ? std::string{} : pathKey(cwd));
    for (const auto& path : normalizedSearchPaths) {
        key.push_back(pathKey(path));
    }
    return key;
}

SlangShaderValidationScope::SlangShaderValidationScope()
    : previous_(gShaderValidationScope)
{
    if (!previous_) {
        state_ = std::make_shared<State>();
        gShaderValidationScope = state_.get();
    }
}

SlangShaderValidationScope::~SlangShaderValidationScope() noexcept
{
    gShaderValidationScope = previous_;
}

SlangShaderValidationScope::ThreadBinding::ThreadBinding(const SlangShaderValidationScope& scope) noexcept
    : previous_(gShaderValidationScope)
{
    gShaderValidationScope = scope.target();
}

SlangShaderValidationScope::ThreadBinding::~ThreadBinding() noexcept
{
    gShaderValidationScope = previous_;
}

Result<ShaderCompileResult> compileSlangShaderToSpirvSnapshotAttempt(
    const SlangShaderDesc& desc,
    const SlangShaderCacheOptions& cacheOptions,
    std::string& log,
    OrdinarySnapshotRetry& retry)
{
    using Clock = std::chrono::steady_clock;
    const auto requestStart = Clock::now();
    const auto elapsed = [](Clock::time_point start) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start).count());
    };
    ShaderCompileResult outResult;
    auto& metrics = outResult.metrics;
    metrics.detailedCompilerPerfRequested = cacheOptions.reportDetailedCompilerPerf;
    log.clear();
    if (cacheOptions.outCacheHit != nullptr) {
        *cacheOptions.outCacheHit = false;
    }

    auto preparedResult = prepareSlangRequest(desc, log);
    if (!preparedResult) { return makeError(preparedResult.error()); }
    auto prepared = std::move(*preparedResult);
    const bool native = prepared->native;
    const auto& resolvedDesc = prepared->resolvedDesc;
    const auto debugMode = prepared->debugMode;
    const auto effectiveOptimization = prepared->effectiveOptimization;
    const auto optimizationLevel = prepared->optimizationLevel;
    const auto effectivePostprocess = prepared->effectivePostprocess;
    const auto& target = vulkanSpirvTarget();
    const auto requestHash = prepared->requestHash;
    SlangSourceEpochPool::Lease ordinaryLease;
    std::unique_ptr<SnapshotCompileContext> ordinaryContext;
    auto* snapshotContext = gWarmupSnapshotCompileContext;
    if (!snapshotContext && !gBypassOrdinarySnapshot) {
        try {
            const auto producerStarted = Clock::now();
            const auto seal = compilerProducerSeal();
            metrics.producerAcquireTimeNanoseconds = elapsed(producerStarted);
            auto planningConfig = OwnedSlangSessionConfig::create(nullptr, prepared->owned.descriptor,
                prepared->sessionPolicy(cacheOptions), nullptr, log);
            // As with an ordinary cache write failure, an unavailable cache
            // permits a fresh compilation without reuse or publication.
            if (seal && planningConfig && prepareWorkingDirectoryCache(cacheOptions,
                    std::span(&planningConfig->normalizedSearchPaths(), 1), log)) {
                auto* validationScope = gShaderValidationScope;
                if (validationScope) {
                    const auto epochAcquireStarted = Clock::now();
                    const auto searchKey = buildValidationSearchKey(planningConfig->normalizedSearchPaths(), seal->identity());
                    if (auto scopedEpoch = validationScope->findEpoch(searchKey)) {
                        std::string notifyReason;
                        if (scopedEpoch->snapshot &&
                            scopedEpoch->snapshot->validateNotifications(notifyReason) &&
                            !scopedEpoch->snapshot->hasUnqualifiedLookups()) {
                            ordinaryLease.epoch = std::move(scopedEpoch);
                            ordinaryLease.reused = true;
                            ordinaryLease.acquireTimeNanoseconds = elapsed(epochAcquireStarted);
                        } else {
                            validationScope->invalidateEpoch(scopedEpoch.get());
                        }
                    }
                    if (!ordinaryLease.epoch) {
                        ordinaryLease = SlangSourceEpochPool::acquire(planningConfig->normalizedSearchPaths(), seal, log);
                        if (ordinaryLease.epoch) {
                            validationScope->storeEpoch(searchKey, ordinaryLease.epoch);
                        }
                    }
                } else {
                    ordinaryLease = SlangSourceEpochPool::acquire(planningConfig->normalizedSearchPaths(), seal, log);
                }
                metrics.sourceEpochAcquireTimeNanoseconds = ordinaryLease.acquireTimeNanoseconds;
                metrics.sourceEpochCaptureTimeNanoseconds = ordinaryLease.captureTimeNanoseconds;
                metrics.sourceEpochReused = ordinaryLease.reused;
                if (ordinaryLease.epoch) {
                    ordinaryContext = std::make_unique<SnapshotCompileContext>(*ordinaryLease.epoch->snapshot, seal, false);
                    ordinaryContext->invocationMetrics = &metrics;
                    ordinaryContext->ordinaryRetry = &retry;
                    snapshotContext = ordinaryContext.get();
                }
            }
        } catch (const std::exception& error) {
            // Unqualified graphs keep ordinary fresh compilation available;
            // they cannot read or write the namespace-qualified positive cache.
            log += std::string("[ShaderCacheV3] Bypass reuse: ") + error.what() + '\n';
        }
    }
    const std::filesystem::path cachePath = shaderCachePath(cacheOptions, requestHash);
    const SlangSourceEpochPool::MemoryCacheKey memoryCacheKey{requestHash, pathKey(cachePath)};
    const std::shared_ptr<SlangSourceEpochPool::Epoch> memoryEpoch = ordinaryLease.epoch
        ? ordinaryLease.epoch
        : (snapshotContext ? snapshotContext->sharedEpoch : nullptr);
    if (cacheOptions.enableDiskCache && memoryEpoch && memoryEpoch->snapshot && memoryEpoch->producer) {
        const auto memoryLookupStart = Clock::now();
        auto cachedEntry = memoryEpoch->findMemoryCache(memoryCacheKey);
        SlangSourceEpochPool::DiskFileStamp currentStamp{};
        const bool stampMatches = cachedEntry && queryShaderCacheFileStamp(cachePath, currentStamp) &&
            currentStamp == cachedEntry->cacheFileStamp;
        const uint64_t memoryLookupNs = elapsed(memoryLookupStart);
        if (cachedEntry && !stampMatches) {
            memoryEpoch->eraseMemoryCache(memoryCacheKey);
            cachedEntry.reset();
        }
        if (cachedEntry) {
            const bool deferredWarmup = snapshotContext && snapshotContext->deferPublication;
            bool validated = false;
            std::string sourceReason;
            if (deferredWarmup) {
                // Warmup batch boundary validates producer + deduplicated union
                // of actual dependency reads once for the entire batch.
                validated = isWellFormedNamespaceProof(cachedEntry->proof) &&
                    snapshotContext->guard(log, SnapshotValidation::Notifications);
            } else {
                auto* validationScope = gShaderValidationScope;
                const auto producerStarted = Clock::now();
                bool producerValid = validationScope && validationScope->isProducerValidated(memoryEpoch.get());
                if (!producerValid) {
                    producerValid = memoryEpoch->producer->validate(log, false);
                    if (producerValid && validationScope) {
                        validationScope->markProducerValidated(memoryEpoch.get());
                    }
                }
                metrics.producerValidationTimeNanoseconds += elapsed(producerStarted);
                if (producerValid) {
                    const auto sourceStarted = Clock::now();
                    if (validationScope) {
                        const auto unvalidatedKeys = validationScope->filterUnvalidatedReadKeys(
                            memoryEpoch.get(), cachedEntry->readKeys);
                        if (unvalidatedKeys.empty()) {
                            validated = memoryEpoch->snapshot->validateNotifications(sourceReason);
                        } else {
                            validated = memoryEpoch->snapshot->validateDependencyReads(unvalidatedKeys, sourceReason);
                            if (validated) {
                                validationScope->markReadKeysValidated(memoryEpoch.get(), unvalidatedKeys);
                            }
                        }
                        if (!validated) {
                            validationScope->invalidateEpoch(memoryEpoch.get());
                        }
                    } else {
                        validated = memoryEpoch->snapshot->validateDependencyReads(cachedEntry->readKeys, sourceReason);
                    }
                    metrics.sourceValidationTimeNanoseconds += elapsed(sourceStarted);
                } else if (validationScope) {
                    validationScope->invalidateEpoch(memoryEpoch.get());
                }
            }
            if (validated) {
                metrics.cacheLookupTimeNanoseconds = memoryLookupNs;
                metrics.cacheHit = true;
                outResult.spirv = cachedEntry->spirv;
                metrics.outputSpirvByteSize = outResult.spirv.size() * sizeof(uint32_t);
                if (cacheOptions.outCacheHit != nullptr) {
                    *cacheOptions.outCacheHit = true;
                }
                const auto dependencyTrackingStart = Clock::now();
                publishShaderDependencies(cachedEntry->dependencies, outResult);
                metrics.dependencyTrackingTimeNanoseconds = elapsed(dependencyTrackingStart);
                if (deferredWarmup) {
                    snapshotContext->stagedProof = &cachedEntry->proof;
                    const bool staged = completeSnapshotInvocation(*snapshotContext, cacheOptions,
                        requestHash, cachePath, outResult, log);
                    snapshotContext->stagedProof = nullptr;
                    if (!staged) {
                        if (cacheOptions.outCacheHit) { *cacheOptions.outCacheHit = false; }
                        return makeError(Error::Failure);
                    }
                }
                outResult.diagnostics = log;
                metrics.totalTimeNanoseconds = elapsed(requestStart);
                const auto cacheHitLogLevel = cacheOptions.logCacheHitsAtInfo ? spdlog::level::info : spdlog::level::debug;
                if (spdlog::should_log(cacheHitLogLevel)) {
                    spdlog::log(cacheHitLogLevel,
                        "[ShaderCache] Loaded {}.{} from '{}' (memoryHit=true, optimization={}, postprocess={}, totalMs={:.3f}, producerMs={:.3f}, sourceMs={:.3f}, epochReused={}, producerAcquireMs={:.3f}, epochAcquireMs={:.3f}, epochCaptureMs={:.3f}, lookupMs={:.3f})",
                        desc.moduleName, desc.entryPointName, cachePath.string(), slangShaderOptimizationLevelName(*effectiveOptimization),
                        slangShaderPostprocessModeName(*effectivePostprocess), double(metrics.totalTimeNanoseconds) / 1e6,
                        double(metrics.producerValidationTimeNanoseconds) / 1e6, double(metrics.sourceValidationTimeNanoseconds) / 1e6,
                        metrics.sourceEpochReused, double(metrics.producerAcquireTimeNanoseconds) / 1e6,
                        double(metrics.sourceEpochAcquireTimeNanoseconds) / 1e6, double(metrics.sourceEpochCaptureTimeNanoseconds) / 1e6,
                        double(metrics.cacheLookupTimeNanoseconds) / 1e6);
                }
                return outResult;
            }
            memoryEpoch->eraseMemoryCache(memoryCacheKey);
            if (!sourceReason.empty()) {
                log += sourceReason + '\n';
                memoryEpoch->snapshot->validateNotifications(retry.notificationFailure);
                if (!retry.notificationFailure.empty()) {
                    return makeError(Error::Failure);
                }
            }
        }
    }
    if (snapshotContext && !snapshotContext->guard(log, SnapshotValidation::Notifications)) { return makeError(Error::Failure); }
    std::vector<ShaderDependencySnapshot> cachedDependencies;
    ShaderNamespaceProof cachedProof;
    const auto cacheLookupStart = Clock::now();
    const bool cacheHit = cacheOptions.enableDiskCache &&
        snapshotContext && loadSnapshotCachedShader(*snapshotContext, cachePath, requestHash, outResult.spirv, cachedDependencies, log, &cachedProof);
    metrics.cacheLookupTimeNanoseconds = cacheOptions.enableDiskCache ? elapsed(cacheLookupStart) : 0;
    metrics.cacheHit = cacheHit;
    if (cacheHit) {
        metrics.outputSpirvByteSize = outResult.spirv.size() * sizeof(uint32_t);
        if (cacheOptions.outCacheHit != nullptr) {
            *cacheOptions.outCacheHit = true;
        }
        const auto dependencyTrackingStart = Clock::now();
        publishShaderDependencies(cachedDependencies, outResult);
        metrics.dependencyTrackingTimeNanoseconds = elapsed(dependencyTrackingStart);
        if (snapshotContext && !completeSnapshotInvocation(*snapshotContext, cacheOptions,
                requestHash, cachePath, outResult, log)) {
            if (cacheOptions.outCacheHit) { *cacheOptions.outCacheHit = false; }
            return makeError(Error::Failure);
        }
        if (memoryEpoch && isWellFormedNamespaceProof(cachedProof)) {
            SlangSourceEpochPool::DiskFileStamp stamp{};
            if (queryShaderCacheFileStamp(cachePath, stamp)) {
                auto entry = std::make_shared<SlangSourceEpochPool::MemoryCacheEntry>();
                entry->spirv = outResult.spirv;
                entry->dependencies = cachedDependencies;
                entry->readKeys = dependencyReadKeys(cachedDependencies);
                entry->proof = std::move(cachedProof);
                entry->cacheFileStamp = stamp;
                if (gShaderValidationScope) {
                    gShaderValidationScope->markReadKeysValidated(memoryEpoch.get(), entry->readKeys, true);
                }
                memoryEpoch->storeMemoryCache(memoryCacheKey, std::move(entry));
            }
        }
        outResult.diagnostics = log;
        metrics.totalTimeNanoseconds = elapsed(requestStart);
        const auto cacheHitLogLevel = cacheOptions.logCacheHitsAtInfo ? spdlog::level::info : spdlog::level::debug;
        if (spdlog::should_log(cacheHitLogLevel)) {
            spdlog::log(cacheHitLogLevel,
                "[ShaderCache] Loaded {}.{} from '{}' (optimization={}, postprocess={}, totalMs={:.3f}, producerMs={:.3f}, sourceMs={:.3f}, epochReused={}, producerAcquireMs={:.3f}, epochAcquireMs={:.3f}, epochCaptureMs={:.3f}, lookupMs={:.3f})",
                desc.moduleName, desc.entryPointName, cachePath.string(), slangShaderOptimizationLevelName(*effectiveOptimization),
                slangShaderPostprocessModeName(*effectivePostprocess), double(metrics.totalTimeNanoseconds) / 1e6,
                double(metrics.producerValidationTimeNanoseconds) / 1e6, double(metrics.sourceValidationTimeNanoseconds) / 1e6,
                metrics.sourceEpochReused, double(metrics.producerAcquireTimeNanoseconds) / 1e6,
                double(metrics.sourceEpochAcquireTimeNanoseconds) / 1e6, double(metrics.sourceEpochCaptureTimeNanoseconds) / 1e6,
                double(metrics.cacheLookupTimeNanoseconds) / 1e6);
        }
        return outResult;
    }

    const auto compileStart = Clock::now();
    metrics.compilerExecuted = true;
    spdlog::info("[Slang] Begin compile {}.{} (debugMode={}, optimization={}, postprocess={})",
        desc.moduleName, desc.entryPointName, static_cast<uint32_t>(debugMode),
        slangShaderOptimizationLevelName(*effectiveOptimization),
        slangShaderPostprocessModeName(*effectivePostprocess));
    auto& globalSession = threadSlangGlobalSession();
    if (globalSession == nullptr &&
        (SLANG_FAILED(slang::createGlobalSession(globalSession.writeRef())) || globalSession == nullptr)) {
        globalSession.setNull();
        return makeError(Error::Failure);
    }
    double compilerSecondsBefore = 0, downstreamSecondsBefore = 0;
    globalSession->getCompilerElapsedTime(&compilerSecondsBefore, &downstreamSecondsBefore);

    auto sessionConfig = OwnedSlangSessionConfig::create(globalSession, desc,
        ResolvedSlangSessionPolicy{debugMode, optimizationLevel, *effectivePostprocess,
            native, resolvedDesc.descriptorHeapStrides, cacheOptions.reportDetailedCompilerPerf},
        snapshotContext ? snapshotContext->fileSystem() : nullptr, log);
    if (!sessionConfig) { return makeError(Error::InvalidArgument); }
    const auto& normalizedSearchPaths = sessionConfig->normalizedSearchPaths();
    const auto& sessionDesc = sessionConfig->desc();

    const auto watchFailedModuleSources = [&](const char* failedModuleName) {
        std::vector<ShaderDependencySnapshot> failedSources;
        const auto watch = [&](const std::filesystem::path& path) {
            const auto normalized = normalizedAbsolutePath(path);
            failedSources.push_back({normalized, shaderDependencyStamp(normalized)});
        };
        if (failedModuleName != nullptr && failedModuleName[0] != '\0') {
            for (const auto& root : normalizedSearchPaths) {
                watch(root / (std::string(failedModuleName) + ".slang"));
            }
        }
        static const std::regex location(
            R"((?:^|\n)(?:([^\r\n(]+)\([0-9]+|[ \t]*-->[ \t]+([^\r\n]+?):[0-9]+:[0-9]+))");
        for (auto match = std::sregex_iterator(log.begin(), log.end(), location);
                match != std::sregex_iterator(); ++match) {
            const std::filesystem::path path((*match)[1].matched ? (*match)[1].str() : (*match)[2].str());
            std::error_code error;
            if (path.is_absolute()) {
                if (std::filesystem::is_regular_file(path, error)) { watch(path); }
            } else {
                for (const auto& root : normalizedSearchPaths) {
                    if (std::filesystem::is_regular_file(root / path, error)) { watch(root / path); }
                }
            }
        }
        registerShaderDependencies(failedSources);
    };

    Slang::ComPtr<slang::ISession> session;
    Slang::ComPtr<slang::IModule> module;
    std::vector<Slang::ComPtr<slang::IModule>> providerModules;
    std::vector<ShaderDependencySnapshot> dependencySnapshots;
    Slang::ComPtr<slang::IBlob> diagnostics;

    struct PendingModuleIRArtifact {
        std::string moduleName;
        std::filesystem::path path;
        std::vector<uint8_t> encoded;
    };
    std::vector<PendingModuleIRArtifact> pendingModuleIRs;
    const bool useModuleIRCache = cacheOptions.enableDiskCache && cacheOptions.enableModuleIRCache &&
        snapshotContext != nullptr;
    const auto loadOrCompileModule = [&](const char* moduleName, bool isInMemory,
                                         const std::string& virtualPath, const char* sourceCode,
                                         uint64_t contentHash, bool allowIRRead,
                                         Slang::ComPtr<slang::IModule>& outModule,
                                         std::vector<ShaderDependencySnapshot>& outDeps,
                                         bool& outIRLoadFailed) -> bool {
        outModule.setNull();
        outDeps.clear();
        outIRLoadFailed = false;
        const uint64_t sourceByteSize = isInMemory ? static_cast<uint64_t>(std::strlen(sourceCode)) : 0u;
        const uint64_t effectiveContentHash = isInMemory
            ? (contentHash != 0 ? contentHash
                                : slangLinkProviderContentHash(std::string_view(sourceCode, static_cast<size_t>(sourceByteSize))))
            : 0u;
        const uint64_t moduleKeyHash = useModuleIRCache
            ? moduleIRCacheHash(resolvedDesc, debugMode, optimizationLevel, target, *effectivePostprocess,
                  moduleName, isInMemory, isInMemory ? virtualPath.c_str() : nullptr, sourceByteSize, effectiveContentHash)
            : 0u;
        const std::filesystem::path irPath = useModuleIRCache ? moduleIRCachePath(cacheOptions, moduleKeyHash) : std::filesystem::path{};

        if (useModuleIRCache && allowIRRead) {
            const auto irLoadStart = Clock::now();
            bool loadedFromIR = false;
            try {
                if (snapshotContext->guard(log, SnapshotValidation::Notifications)) {
                    std::error_code existsError;
                    if (std::filesystem::is_regular_file(irPath, existsError) && !existsError) {
                        const auto fileBytes = read(irPath);
                        slang_module_ir_cache::CachedModuleIRPayload cachedIR;
                        ShaderNamespaceProof currentProof;
                        std::string irReason;
                        const auto qualify = [&](const ShaderNamespaceProof& cachedProof, bool allowEmptyReads,
                                                 ShaderNamespaceProof& qualified) {
                            if (allowEmptyReads != isInMemory) { return false; }
                            if (!snapshotContext->provenance->qualifyCachedProof(
                                    cachedProof, snapshotContext->producer->identity(), qualified, irReason, allowEmptyReads)) {
                                return false;
                            }
                            currentProof = qualified;
                            return true;
                        };
                        if (slang_module_ir_cache::decode(fileBytes, moduleKeyHash, qualify, cachedIR) &&
                            snapshotContext->guard(log, SnapshotValidation::Notifications)) {
                            Slang::ComPtr<ISlangBlob> irBlob(
                                Slang::INIT_ATTACH, new slang_snapshot::Blob(std::move(cachedIR.irBytes)));
                            const std::string loadPath = !cachedIR.recordedModulePath.empty()
                                ? cachedIR.recordedModulePath
                                : (isInMemory ? virtualPath : (std::string(moduleName) + ".slang"));
                            const bool sdkUpToDate = isInMemory ||
                                session->isBinaryModuleUpToDate(loadPath.c_str(), irBlob);
                            if (sdkUpToDate) {
                                Slang::ComPtr<slang::IBlob> irDiagnostics;
                                Slang::ComPtr<slang::IModule> loaded(
                                    session->loadModuleFromIRBlob(moduleName, loadPath.c_str(), irBlob, irDiagnostics.writeRef()));
                                if (loaded != nullptr) {
                                    snapshotContext->provenance->acceptQualifiedProof(currentProof);
                                    std::vector<fs::path> readPaths;
                                    readPaths.reserve(currentProof.actualReads.size());
                                    for (const auto& item : currentProof.actualReads) {
                                        readPaths.push_back(fs::u8path(item.canonicalPath));
                                    }
                                    if (snapshotActualDependencies(*snapshotContext, readPaths, outDeps, isInMemory)) {
                                        outModule = std::move(loaded);
                                        loadedFromIR = true;
                                    }
                                } else {
                                    appendDiagnostics(irDiagnostics, log);
                                    outIRLoadFailed = true;
                                }
                            }
                        }
                    }
                }
            } catch (const std::exception& error) {
                log += std::string("[ModuleIRCache] Bypass IR read for ") + moduleName + ": " + error.what() + '\n';
            }
            metrics.moduleIRLoadTimeNanoseconds += elapsed(irLoadStart);
            if (loadedFromIR) {
                ++metrics.moduleIRCacheHits;
                return true;
            }
            ++metrics.moduleIRCacheMisses;
            if (outIRLoadFailed) { return false; }
        }

        const auto beforeServed = (useModuleIRCache && !snapshotContext->deferPublication)
            ? snapshotContext->provenance->servedKeysSnapshot()
            : std::set<std::string>{};
        diagnostics.setNull();
        const auto moduleLoadStart = Clock::now();
        if (isInMemory) {
            outModule = session->loadModuleFromSourceString(
                moduleName, virtualPath.c_str(), sourceCode, diagnostics.writeRef());
        } else if (snapshotContext && snapshotContext->shareSession) {
            outModule = snapshotContext->loadModule(*session, moduleName, diagnostics.writeRef());
        } else {
            outModule = session->loadModule(moduleName, diagnostics.writeRef());
        }
        metrics.moduleLoadTimeNanoseconds += elapsed(moduleLoadStart);
        appendDiagnostics(diagnostics, log);
        if (outModule == nullptr) {
            if (!isInMemory) { watchFailedModuleSources(moduleName); }
            return false;
        }

        const auto depStart = Clock::now();
        const std::optional<std::string_view> ignoredVirtual = isInMemory
            ? std::optional<std::string_view>(virtualPath)
            : std::nullopt;
        const bool captured = [&] {
            if (snapshotContext) {
                return snapshotModuleDependencies(*snapshotContext, *outModule, outDeps, log, ignoredVirtual, isInMemory);
            }
            const auto dependencies = collectShaderDependencies(*outModule, normalizedSearchPaths, ignoredVirtual);
            return snapshotShaderDependencies(dependencies, outDeps);
        }();
        metrics.dependencyTrackingTimeNanoseconds += elapsed(depStart);
        if (!captured) {
            log += "Could not snapshot every Slang source dependency.\n";
            outModule.setNull();
            return false;
        }

        if (useModuleIRCache && !snapshotContext->deferPublication) {
            const auto irSerializeStart = Clock::now();
            try {
                if (snapshotContext->guard(log, SnapshotValidation::Notifications) &&
                    !snapshotContext->snapshot.covers(irPath) &&
                    !snapshotContext->snapshot.covers(irPath.parent_path())) {
                    Slang::ComPtr<ISlangBlob> serialized;
                    if (SLANG_SUCCEEDED(outModule->serialize(serialized.writeRef())) &&
                        serialized != nullptr && serialized->getBufferPointer() != nullptr &&
                        serialized->getBufferSize() >= 8) {
                        const auto afterServed = snapshotContext->provenance->servedKeysSnapshot();
                        std::vector<std::string> moduleReadKeys;
                        moduleReadKeys.reserve(outDeps.size() + afterServed.size());
                        for (const auto& dep : outDeps) {
                            moduleReadKeys.push_back(pathKey(dep.path));
                        }
                        for (const auto& key : afterServed) {
                            if (!beforeServed.contains(key)) { moduleReadKeys.push_back(key); }
                        }
                        const auto moduleProof = snapshotContext->provenance->moduleSourceProof(
                            snapshotContext->producer->identity(), moduleReadKeys, isInMemory);
                        const char* moduleFilePath = outModule->getFilePath();
                        const std::string recordedPath = (moduleFilePath != nullptr && moduleFilePath[0] != '\0')
                            ? std::string(moduleFilePath)
                            : (isInMemory ? virtualPath : (std::string(moduleName) + ".slang"));
                        const std::span<const uint8_t> irSpan(
                            static_cast<const uint8_t*>(serialized->getBufferPointer()),
                            serialized->getBufferSize());
                        auto encoded = slang_module_ir_cache::encode(
                            moduleKeyHash, isInMemory, recordedPath, moduleProof, irSpan);
                        if (!encoded.empty()) {
                            pendingModuleIRs.push_back({std::string(moduleName), irPath, std::move(encoded)});
                        }
                    }
                }
            } catch (const std::exception& error) {
                log += std::string("[ModuleIRCache] Bypass IR persistence for ") + moduleName + ": " + error.what() + '\n';
            }
            metrics.moduleIRSerializeTimeNanoseconds += elapsed(irSerializeStart);
        }
        return true;
    };

    for (int irAttempt = 0; irAttempt < 2; ++irAttempt) {
        const bool allowIRRead = (irAttempt == 0);
        if (!allowIRRead) {
            metrics.moduleIRCacheHits = 0;
        }
        module.setNull();
        providerModules.clear();
        dependencySnapshots.clear();
        pendingModuleIRs.clear();
        if (!(snapshotContext && snapshotContext->shareSession)) {
            session.setNull();
        }
        const auto setupStart = Clock::now();
        if (snapshotContext && snapshotContext->shareSession) {
            if (!snapshotContext->acquireSession(globalSession, sessionConfig, session, log)) { return makeError(Error::Failure); }
        } else if (SLANG_FAILED(globalSession->createSession(sessionDesc, session.writeRef())) || session == nullptr) {
            return makeError(Error::Failure);
        }
        metrics.compilerSetupTimeNanoseconds += elapsed(setupStart);

        bool irLoadFailed = false;
        std::vector<ShaderDependencySnapshot> primaryDeps;
        if (!loadOrCompileModule(desc.moduleName, false, {}, nullptr, 0, allowIRRead, module, primaryDeps, irLoadFailed)) {
            if (irLoadFailed && allowIRRead) { continue; }
            return makeError(Error::Failure);
        }
        dependencySnapshots.insert(dependencySnapshots.end(), primaryDeps.begin(), primaryDeps.end());

        bool providersLoaded = true;
        providerModules.reserve(resolvedDesc.linkProviders.size());
        for (const auto& provider : resolvedDesc.linkProviders) {
            const bool isInMemory = provider.sourceCode != nullptr;
            const std::string virtualPath = isInMemory
                ? ((provider.sourcePath != nullptr && provider.sourcePath[0] != '\0')
                    ? std::string(provider.sourcePath)
                    : (normalizedSearchPaths.front() / "__metallic_provider__" /
                        (std::string(provider.moduleName) + ".slang")).generic_string())
                : std::string{};
            Slang::ComPtr<slang::IModule> providerModule;
            std::vector<ShaderDependencySnapshot> providerDeps;
            if (!loadOrCompileModule(provider.moduleName, isInMemory, virtualPath, provider.sourceCode,
                    provider.contentHash, allowIRRead, providerModule, providerDeps, irLoadFailed)) {
                providersLoaded = false;
                break;
            }
            providerModules.push_back(std::move(providerModule));
            dependencySnapshots.insert(dependencySnapshots.end(), providerDeps.begin(), providerDeps.end());
        }
        if (!providersLoaded) {
            if (irLoadFailed && allowIRRead) { continue; }
            return makeError(Error::Failure);
        }
        break;
    }

    std::sort(dependencySnapshots.begin(), dependencySnapshots.end(),
        [](const auto& left, const auto& right) { return left.path < right.path; });
    dependencySnapshots.erase(std::unique(dependencySnapshots.begin(), dependencySnapshots.end(),
        [](const auto& left, const auto& right) { return left.path == right.path; }), dependencySnapshots.end());
    // Register the discovered files before later compilation stages. This lets
    // a fix to an included file trigger another attempt even when linking or
    // code generation fails.
    registerShaderDependencies(dependencySnapshots);

    diagnostics.setNull();
    const auto entryPointCompositionStart = Clock::now();
    Slang::ComPtr<slang::IEntryPoint> entryPoint;
    if (SLANG_FAILED(module->findEntryPointByName(desc.entryPointName, entryPoint.writeRef())) || entryPoint == nullptr) {
        log += "Slang entry point not found: ";
        log += desc.entryPointName;
        log += '\n';
        return makeError(Error::Failure);
    }

    std::vector<slang::IComponentType*> componentTypes;
    componentTypes.reserve(2u + providerModules.size());
    componentTypes.push_back(module);
    componentTypes.push_back(entryPoint);
    for (const auto& providerModule : providerModules) {
        componentTypes.push_back(providerModule);
    }
    Slang::ComPtr<slang::IComponentType> program;
    if (SLANG_FAILED(session->createCompositeComponentType(
            componentTypes.data(), static_cast<SlangInt>(componentTypes.size()),
            program.writeRef(), diagnostics.writeRef()))
        || program == nullptr) {
        appendDiagnostics(diagnostics, log);
        return makeError(Error::Failure);
    }
    appendDiagnostics(diagnostics, log);
    metrics.entryPointCompositionTimeNanoseconds = elapsed(entryPointCompositionStart);

    diagnostics.setNull();
    const auto linkStart = Clock::now();
    Slang::ComPtr<slang::IComponentType> linkedProgram;
    if (SLANG_FAILED(program->link(linkedProgram.writeRef(), diagnostics.writeRef())) || linkedProgram == nullptr) {
        appendDiagnostics(diagnostics, log);
        return makeError(Error::Failure);
    }
    appendDiagnostics(diagnostics, log);
    metrics.linkTimeNanoseconds = elapsed(linkStart);

    diagnostics.setNull();
    const auto codeGenerationStart = Clock::now();
    Slang::ComPtr<slang::IBlob> shaderCode;
    if (SLANG_FAILED(linkedProgram->getEntryPointCode(0, 0, shaderCode.writeRef(), diagnostics.writeRef()))
        || shaderCode == nullptr) {
        appendDiagnostics(diagnostics, log);
        return makeError(Error::Failure);
    }
    appendDiagnostics(diagnostics, log);
    metrics.codeGenerationTimeNanoseconds = elapsed(codeGenerationStart);
    double compilerSeconds = 0, downstreamSeconds = 0;
    globalSession->getCompilerElapsedTime(&compilerSeconds, &downstreamSeconds);
    // The SDK counters belong to the reused global session and are cumulative.
    // Report only this request, including after an earlier compilation failed.
    compilerSeconds -= compilerSecondsBefore;
    downstreamSeconds -= downstreamSecondsBefore;
    if (std::isfinite(compilerSecondsBefore) && std::isfinite(downstreamSecondsBefore) &&
        std::isfinite(compilerSeconds) && std::isfinite(downstreamSeconds) &&
        compilerSecondsBefore >= 0 && downstreamSecondsBefore >= 0 &&
        compilerSeconds >= 0 && downstreamSeconds >= 0 &&
        compilerSeconds < double(UINT64_MAX) / 1e9 && downstreamSeconds < double(UINT64_MAX) / 1e9) {
        metrics.compilerReportedTotalTimeNanoseconds = static_cast<uint64_t>(compilerSeconds * 1e9);
        metrics.compilerReportedDownstreamTimeNanoseconds = static_cast<uint64_t>(downstreamSeconds * 1e9);
        metrics.compilerReportedTimingAvailable = compilerSeconds > 0 || downstreamSeconds > 0;
    }

    const size_t byteSize = shaderCode->getBufferSize();
    if (byteSize == 0 || (byteSize % sizeof(uint32_t)) != 0) {
        log += "Slang produced invalid SPIR-V bytecode size.\n";
        return makeError(Error::Failure);
    }

    const auto targetFinalizeStart = Clock::now();
    metrics.rawSpirvByteSize = byteSize;
    outResult.spirv.resize(byteSize / sizeof(uint32_t));
    std::memcpy(outResult.spirv.data(), shaderCode->getBufferPointer(), byteSize);
    std::string normalizationError;
    if (!target.finalizeSpirv(outResult.spirv, normalizationError)) {
        outResult.spirv.clear();
        log += normalizationError + "\n";
        return makeError(Error::Failure);
    }
    metrics.targetFinalizeTimeNanoseconds = elapsed(targetFinalizeStart);
    if (*effectivePostprocess == SlangShaderPostprocessMode::DeadBranches) {
        const auto postprocessStart = Clock::now();
        if (!cleanDeadSpirvBranches(outResult.spirv, log)) {
            outResult.spirv.clear();
            return makeError(Error::Failure);
        }
        metrics.postprocessTimeNanoseconds = elapsed(postprocessStart);
    } else if (*effectivePostprocess == SlangShaderPostprocessMode::SlangDeadBranches) {
        const auto validationStart = Clock::now();
        if (!validateSlangCleanedSpirv(outResult.spirv, log)) {
            outResult.spirv.clear();
            return makeError(Error::Failure);
        }
        metrics.postprocessTimeNanoseconds = elapsed(validationStart);
    }
    metrics.outputSpirvByteSize = outResult.spirv.size() * sizeof(uint32_t);
    const auto dependencyValidationStart = Clock::now();
    if (!(snapshotContext ? snapshotContext->guard(log, SnapshotValidation::Notifications) :
            shaderDependencySnapshotsMatch(dependencySnapshots))) {
        outResult.spirv.clear();
        log +=
            "A Slang source dependency changed during compilation; retry after the save completes.\n";
        return makeError(Error::Failure);
    }
    publishShaderDependencies(dependencySnapshots, outResult);
    metrics.dependencyValidationTimeNanoseconds = elapsed(dependencyValidationStart);
    if (cacheOptions.enableDiskCache && snapshotContext) {
        const auto cacheWriteStart = Clock::now();
        ShaderNamespaceProof persistedProof;
        if (!completeSnapshotInvocation(*snapshotContext, cacheOptions, requestHash, cachePath, outResult, log, &persistedProof)) {
            return makeError(Error::Failure);
        }
        if (!pendingModuleIRs.empty() && !snapshotContext->deferPublication) {
            for (const auto& artifact : pendingModuleIRs) {
                if (!snapshotContext->guard(log, SnapshotValidation::Complete)) {
                    outResult.spirv.clear();
                    return makeError(Error::Failure);
                }
                if (!writeEncodedShaderCache(artifact.path, artifact.encoded)) {
                    log += "[ModuleIRCache] Persistence unavailable for " + artifact.moduleName + '\n';
                }
            }
            if (!snapshotContext->guard(log, SnapshotValidation::Complete)) {
                outResult.spirv.clear();
                return makeError(Error::Failure);
            }
        }
        metrics.cacheWriteTimeNanoseconds = snapshotContext->deferPublication ? 0 : elapsed(cacheWriteStart);
        if (ordinaryLease.epoch && !snapshotContext->deferPublication && isWellFormedNamespaceProof(persistedProof)) {
            SlangSourceEpochPool::DiskFileStamp stamp{};
            if (queryShaderCacheFileStamp(cachePath, stamp)) {
                auto entry = std::make_shared<SlangSourceEpochPool::MemoryCacheEntry>();
                entry->spirv = outResult.spirv;
                entry->dependencies = dependencySnapshots;
                entry->readKeys = dependencyReadKeys(dependencySnapshots);
                entry->proof = std::move(persistedProof);
                entry->cacheFileStamp = stamp;
                ordinaryLease.epoch->storeMemoryCache(memoryCacheKey, std::move(entry));
            }
        }
    }
    if (!cacheOptions.enableDiskCache && snapshotContext &&
        !completeSnapshotInvocation(*snapshotContext, cacheOptions, requestHash, cachePath, outResult, log)) {
        return makeError(Error::Failure);
    }
    spdlog::info("[Slang] End compile {}.{} in {:.2f} ms ({} bytes, rawBytes={}, postprocess={}, postprocessMs={:.3f})",
        desc.moduleName, desc.entryPointName,
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - compileStart).count(), metrics.outputSpirvByteSize,
        metrics.rawSpirvByteSize, slangShaderPostprocessModeName(*effectivePostprocess),
        double(metrics.postprocessTimeNanoseconds) / 1e6);
    outResult.diagnostics = log;
    metrics.totalTimeNanoseconds = elapsed(requestStart);
    return outResult;
}

Result<ShaderCompileResult> compileSlangShaderToSpirv(const SlangShaderDesc& desc,
    const SlangShaderCacheOptions& options, std::string& log)
{
    const auto start = std::chrono::steady_clock::now();
    OrdinarySnapshotRetry retry;
    auto result = compileSlangShaderToSpirvSnapshotAttempt(desc, options, log, retry);
    if (!result && !retry.notificationFailure.empty()) {
        // The pool discards the invalidated epoch before the next acquisition.
        spdlog::warn("[Slang] Retrying {}.{} after {}", desc.moduleName, desc.entryPointName, retry.notificationFailure);
        retry = {};
        result = compileSlangShaderToSpirvSnapshotAttempt(desc, options, log, retry);
    }
    if (!result && retry.unqualified) {
        struct FreshScope {
            FreshScope() { gBypassOrdinarySnapshot = true; }
            ~FreshScope() { gBypassOrdinarySnapshot = false; }
        } scope;
        // Unsupported lookup graphs preserve ordinary compiler behavior using
        // a new fresh ISession, with no namespace-unqualified cache reads/writes.
        result = compileSlangShaderToSpirvSnapshotAttempt(desc, options, log, retry);
    }
    if (result) {
        result->metrics.totalTimeNanoseconds = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
    }
    return result;
}

#include "SlangWarmupBatch.inc"

} // namespace metallic::render
