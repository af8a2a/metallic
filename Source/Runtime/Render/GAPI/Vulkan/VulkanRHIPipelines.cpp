#include "VulkanRHIInternal.h"
#include <json.hpp>

namespace metallic::render {

using namespace detail;
using vulkan::VulkanSyncScope;
using vulkan::resultFromVk;
using vulkan::imageLayout;
using vulkan::toVkPipelineStages;
using vulkan::scopeInfo;

namespace detail {

ShaderModuleImpl::~ShaderModuleImpl()
{
    if (module != VK_NULL_HANDLE) {

        device->functions.vkDestroyShaderModule(device->device, module, nullptr);
        module = VK_NULL_HANDLE;
    }
}


PipelineCacheImpl::~PipelineCacheImpl()
{
    if (device == nullptr || pipelineCache == VK_NULL_HANDLE) {
        return;
    }

    // Registry's device-owned writer has already joined before cache handles
    // are destroyed. Explicit cache owners also finish all accesses first.
    if (saveOnDestroy && !filePath.empty()) {
        const Result<> result = save();
        if (!result) {
            spdlog::warn("Failed to save pipeline cache '{}'", filePath.string());
        }
    }
    device->functions.vkDestroyPipelineCache(device->device, pipelineCache, nullptr);
    pipelineCache = VK_NULL_HANDLE;
}

Result<> PipelineCacheImpl::initialize(DeviceImpl& owningDevice, const PipelineCacheDesc& desc)
{
    device = &owningDevice;
    saveOnDestroy = desc.saveOnDestroy;
    externallySynchronized = desc.externallySynchronized && owningDevice.capabilities.pipelineCreationCacheControl;
    serializeCreation = desc.serializeCreation || externallySynchronized;
    fileIdentity = owningDevice.pipelineCacheFileIdentity;
    if (desc.filePath != nullptr && desc.filePath[0] != '\0') {
        filePath = desc.filePath;
        if (!isPipelineCacheFilePath(filePath)) {
            return makeError(Error::InvalidArgument);
        }
    }

    PipelineCacheFileData fileData;
    PipelineCacheFileLoadStatus fileStatus = PipelineCacheFileLoadStatus::NotFound;
    std::string reason;
    if (!filePath.empty()) {
        constexpr uint64_t kDefaultMaxPipelineCacheBytes = 64ull * 1024 * 1024;
        uint64_t maxCacheBytes = kDefaultMaxPipelineCacheBytes;
        if (const char* value = std::getenv("METALLIC_PSO_CACHE_MAX_BYTES"); value && value[0]) {
            const char* end = value + std::strlen(value);
            uint64_t configuredBytes = 0;
            const auto parsed = std::from_chars(value, end, configuredBytes);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                maxCacheBytes = 0;
                spdlog::warn("Ignoring invalid METALLIC_PSO_CACHE_MAX_BYTES; expected an unsigned byte count (0 disables rebuilding)");
            } else {
                maxCacheBytes = configuredBytes;
            }
        }
        std::error_code sizeError;
        const auto fileBytes = maxCacheBytes != 0
            ? std::filesystem::file_size(filePath, sizeError) : 0;
        if (maxCacheBytes != 0 && !sizeError && fileBytes > maxCacheBytes) {
            // Start a genuinely empty native generation. Removing application
            // hashes or merging the old blob cannot evict opaque driver entries.
            // Leave the old file intact until save() atomically replaces it.
            spdlog::info(
                "Rebuilding oversized pipeline cache '{}' ({} bytes > {} byte limit); starting empty may require cold PSO compilation; old file retained until a successful save",
                filePath.string(), fileBytes, maxCacheBytes);
        } else {
            fileStatus = loadPipelineCacheFile(filePath, fileIdentity, fileData, reason);
        }
    }
    switch (fileStatus) {
    case PipelineCacheFileLoadStatus::NotFound:
        stats.loadStatus = PipelineCacheLoadStatus::NotFound;
        break;
    case PipelineCacheFileLoadStatus::Loaded:
        stats.loadStatus = PipelineCacheLoadStatus::Loaded;
        break;
    case PipelineCacheFileLoadStatus::Invalid:
        stats.loadStatus = PipelineCacheLoadStatus::Invalid;
        break;
    case PipelineCacheFileLoadStatus::Incompatible:
        stats.loadStatus = PipelineCacheLoadStatus::Incompatible;
        break;
    }

    VkPipelineCacheCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .flags = externallySynchronized ? VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT : VkPipelineCacheCreateFlags{0},
        .initialDataSize = fileStatus == PipelineCacheFileLoadStatus::Loaded
            ? fileData.backendData.size()
            : 0,
        .pInitialData = fileStatus == PipelineCacheFileLoadStatus::Loaded &&
                !fileData.backendData.empty()
            ? fileData.backendData.data()
            : nullptr,
    };
    VkResult vkResult = device->functions.vkCreatePipelineCache(
        owningDevice.device,
        &createInfo,
        nullptr,
        &pipelineCache);
    if (vkResult != VK_SUCCESS && createInfo.initialDataSize > 0) {
        stats.loadStatus = PipelineCacheLoadStatus::Incompatible;
        fileData = {};
        createInfo.initialDataSize = 0;
        createInfo.pInitialData = nullptr;
        vkResult = device->functions.vkCreatePipelineCache(
            owningDevice.device,
            &createInfo,
            nullptr,
            &pipelineCache);
    }
    if (vkResult != VK_SUCCESS) {
        return resultFromVk(vkResult);
    }

    if (stats.loadStatus == PipelineCacheLoadStatus::Loaded) {
        storedPsoHashes.insert(fileData.psoHashes.begin(), fileData.psoHashes.end());
        stats.storedPsoCount = storedPsoHashes.size();
        stats.backendDataSize = fileData.backendData.size();
        spdlog::info(
            "Loaded pipeline cache '{}' with {} PSO hashes and {} backend bytes",
            filePath.string(),
            stats.storedPsoCount,
            stats.backendDataSize);
    } else if (!filePath.empty() &&
               stats.loadStatus != PipelineCacheLoadStatus::NotFound) {
        spdlog::warn(
            "Ignored pipeline cache '{}': {}",
            filePath.string(),
            reason.empty() ? "native cache data is incompatible" : reason);
    }
    return {};
}

Result<> PipelineCacheImpl::save()
{
    // Serialize file replacement without holding the metadata mutex during
    // driver extraction, checksum calculation or durable I/O.
    std::lock_guard saveLock(saveMutex);
    if (device == nullptr || pipelineCache == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }
    if (filePath.empty()) {
        return {};
    }
    const auto begin = std::chrono::steady_clock::now();
    uint64_t revision = 0;
    std::vector<uint64_t> hashes;
    {
        std::lock_guard lock(metadataMutex);
        if (stats.dirtyRevision == stats.persistedRevision) {
            return {};
        }
        revision = stats.dirtyRevision;
        hashes.reserve(storedPsoHashes.size() + sessionPsoHashes.size());
        hashes.insert(hashes.end(), storedPsoHashes.begin(), storedPsoHashes.end());
        hashes.insert(hashes.end(), sessionPsoHashes.begin(), sessionPsoHashes.end());
        stats.saveInProgress = true;
    }

    struct SaveAttempt {
        PipelineCacheImpl& cache;
        bool completed = false;
        ~SaveAttempt()
        {
            if (!completed) {
                std::lock_guard lock(cache.metadataMutex);
                ++cache.stats.saveFailureCount;
                cache.stats.saveInProgress = false;
            }
        }
    } attempt{*this};
    const auto nanoseconds = [](auto duration) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
    };
    const auto extractBegin = std::chrono::steady_clock::now();
    // Snapshot hashes BEFORE extraction so they never describe a later PSO
    // that is missing from the extracted blob. Extra native entries are safe.
    // Externally-synchronized caches require host synchronization around
    // vkGetPipelineCacheData; release before ~SaveAttempt or disk I/O.
    std::vector<uint8_t> backendData;
    {
        std::unique_lock<std::mutex> externalSyncLock;
        if (externallySynchronized) {
            externalSyncLock = std::unique_lock(metadataMutex);
        }
        size_t byteSize = 0;
        VkResult vkResult = device->functions.vkGetPipelineCacheData(
            device->device,
            pipelineCache,
            &byteSize,
            nullptr);
        if (vkResult != VK_SUCCESS) {
            return resultFromVk(vkResult);
        }

        backendData.resize(byteSize);
        constexpr uint32_t kMaxExtractAttempts = 3;
        for (uint32_t retry = 0; retry < kMaxExtractAttempts; ++retry) {
            size_t writtenSize = backendData.size();
            vkResult = device->functions.vkGetPipelineCacheData(
                device->device,
                pipelineCache,
                &writtenSize,
                backendData.empty() ? nullptr : backendData.data());
            if (vkResult == VK_SUCCESS) {
                backendData.resize(writtenSize);
                break;
            }
            if (vkResult != VK_INCOMPLETE) {
                return resultFromVk(vkResult);
            }
            if (retry + 1 == kMaxExtractAttempts) {
                // A successful size query is not a successful data extraction.
                // Leave the revision pending if concurrent cache growth exhausted
                // retries instead of persisting a truncated/unfilled buffer.
                return resultFromVk(VK_INCOMPLETE);
            }

            byteSize = 0;
            vkResult = device->functions.vkGetPipelineCacheData(
                device->device,
                pipelineCache,
                &byteSize,
                nullptr);
            if (vkResult != VK_SUCCESS) {
                return resultFromVk(vkResult);
            }
            backendData.resize(byteSize);
        }
        if (vkResult != VK_SUCCESS) {
            return resultFromVk(vkResult);
        }
    }

    const auto extractEnd = std::chrono::steady_clock::now();
    const auto writeBegin = extractEnd;
    std::string reason;
    if (!savePipelineCacheFile(filePath, fileIdentity, hashes, backendData, reason)) {
        spdlog::warn("Failed to write pipeline cache '{}': {}", filePath.string(), reason);
        return makeError(Error::Failure);
    }

    const auto writeEnd = std::chrono::steady_clock::now();
    uint64_t storedCount = 0;
    const uint64_t extractNs = nanoseconds(extractEnd - extractBegin);
    const uint64_t writeNs = nanoseconds(writeEnd - writeBegin);
    uint64_t saveNs = 0;
    {
        std::lock_guard lock(metadataMutex);
        storedPsoHashes.insert(hashes.begin(), hashes.end());
        storedCount = stats.storedPsoCount = storedPsoHashes.size();
        stats.backendDataSize = backendData.size();
        stats.persistedRevision = revision;
        ++stats.saveCount;
        stats.lastExtractTimeNanoseconds = extractNs;
        stats.lastWriteTimeNanoseconds = writeNs;
        saveNs = stats.lastSaveTimeNanoseconds = nanoseconds(std::chrono::steady_clock::now() - begin);
        stats.saveInProgress = false;
        attempt.completed = true;
    }
    spdlog::info(
        "Saved pipeline cache '{}' with {} PSO hashes and {} backend bytes (revision={}, extractMs={:.3f}, writeMs={:.3f}, totalMs={:.3f})",
        filePath.string(),
        storedCount,
        backendData.size(),
        revision,
        static_cast<double>(extractNs) / 1'000'000.0,
        static_cast<double>(writeNs) / 1'000'000.0,
        static_cast<double>(saveNs) / 1'000'000.0);
    return {};
}

bool PipelineCacheImpl::recordPsoLocked(uint64_t psoHash, const VkPipelineCreationFeedback& feedback,
    uint64_t nativeCreateNs, uint64_t cacheLockWaitNs)
{
    const bool firstInSession = !sessionPsoHashes.contains(psoHash);
    const bool cacheHit = storedPsoHashes.contains(psoHash) ||
        sessionPsoHashes.contains(psoHash);
    sessionPsoHashes.insert(psoHash);
    stats.sessionPsoCount = sessionPsoHashes.size();
    if (cacheHit) {
        ++stats.hitCount;
    } else {
        ++stats.missCount;
    }
    const bool feedbackValid = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0;
    const bool nativeHit = feedbackValid &&
        (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0;
    if (!feedbackValid) {
        ++stats.unknownFeedbackCount;
    } else if (nativeHit) {
        ++stats.nativeHitCount;
    } else {
        ++stats.nativeMissCount;
    }
    stats.lastNativeCreateTimeNanoseconds = nativeCreateNs;
    stats.lastDriverDurationNanoseconds = feedbackValid ? feedback.duration : 0;
    stats.lastCacheLockWaitTimeNanoseconds = cacheLockWaitNs;
    // A stored application identity does not imply a readily usable native
    // pipeline. Persist newly generated backend state even on a hash hit.
    // Without feedback, refresh each identity once per session conservatively.
    if (!cacheHit || (feedbackValid ? !nativeHit : firstInSession)) {
        ++stats.dirtyRevision;
    }
    return cacheHit;
}


} // namespace detail

METALLIC_RHI_HANDLE_DEFINITIONS(ShaderModule)

uint64_t ShaderModule::contentHash() const
{
    return impl_ != nullptr ? impl_->contentHash : 0;
}

uint64_t ShaderModule::inputSpirvHash() const
{
    return impl_ != nullptr ? impl_->inputSpirvFnv1a64 : 0;
}

METALLIC_RHI_HANDLE_DEFINITIONS(PipelineCache)

PipelineCacheStats PipelineCache::stats() const
{
    if (impl_ == nullptr) {
        return {};
    }
    std::lock_guard lock(impl_->metadataMutex);
    return impl_->stats;
}

Result<> PipelineCache::save()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    return impl_->save();
}

Result<> PipelineCache::merge(std::span<PipelineCache* const> sources)
{
    if (impl_ == nullptr || impl_->device == nullptr || impl_->pipelineCache == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }
    if (sources.empty()) { return {}; }
    if (sources.size() > std::numeric_limits<uint32_t>::max()) {
        return makeError(Error::InvalidArgument);
    }
    std::vector<VkPipelineCache> nativeSources;
    std::unordered_set<uint64_t> mergedHashes;
    nativeSources.reserve(sources.size());
    for (const auto* source : sources) {
        if (source == nullptr || source->impl_ == nullptr || source->impl_.get() == impl_.get() ||
            source->impl_->device != impl_->device || source->impl_->pipelineCache == VK_NULL_HANDLE) {
            return makeError(Error::InvalidArgument);
        }
        nativeSources.push_back(source->impl_->pipelineCache);
        std::lock_guard sourceLock(source->impl_->metadataMutex);
        mergedHashes.insert(source->impl_->storedPsoHashes.begin(), source->impl_->storedPsoHashes.end());
        mergedHashes.insert(source->impl_->sessionPsoHashes.begin(), source->impl_->sessionPsoHashes.end());
    }
    // The caller quiesces participating caches. Unlike native creation with
    // flags=0, vkMergePipelineCaches requires destination host synchronization.
    std::scoped_lock destinationLock(impl_->saveMutex, impl_->metadataMutex);
    const VkResult result = impl_->device->functions.vkMergePipelineCaches(impl_->device->device,
        impl_->pipelineCache, static_cast<uint32_t>(nativeSources.size()), nativeSources.data());
    if (result != VK_SUCCESS) { return resultFromVk(result); }
    // Merged identities are known before this destination creates them. Keep
    // its per-session creation counts separate from the sources' histories.
    impl_->storedPsoHashes.insert(mergedHashes.begin(), mergedHashes.end());
    impl_->stats.storedPsoCount = impl_->storedPsoHashes.size();
    ++impl_->stats.dirtyRevision;
    return {};
}

const void* PreparedExecution::deviceIdentity() const
{
    return rayTracing_ ? rayTracing_->device : compute_ ? compute_->device : graphics_ ? graphics_->device : shaders_ ? shaders_->device : nullptr;
}

PreparedExecution RayTracingPipeline::execution() const
{
    PreparedExecution result;
    result.rayTracing_ = impl_;
    return result;
}

PreparedExecution ComputePipeline::execution() const
{
    PreparedExecution result; result.compute_ = impl_; return result;
}

PreparedExecution GraphicsPipeline::execution() const
{
    PreparedExecution result; result.graphics_ = impl_; return result;
}

PreparedExecution GraphicsShaderObjectProgram::execution(const RasterExecutionState& state) const
{
    PreparedExecution result; result.shaders_ = impl_; result.raster_ = state; return result;
}

ShaderObjectCacheStats GraphicsShaderObjectProgram::cacheStats() const
{
    return impl_ ? impl_->cacheStats : ShaderObjectCacheStats{};
}

const char* GraphicsShaderObjectProgram::binaryCacheFilePath() const
{
    return impl_ ? impl_->binaryCacheFilePath.c_str() : "";
}

METALLIC_RHI_HANDLE_DEFINITIONS(GraphicsPipeline)

GraphicsPipeline::GraphicsPipeline(std::shared_ptr<detail::GraphicsPipelineImpl> impl)
    : impl_(std::move(impl))
{
}

namespace detail {
GraphicsPipelineImpl::~GraphicsPipelineImpl()
{
    if (device != nullptr) {
        if (pipeline != VK_NULL_HANDLE) {
            device->functions.vkDestroyPipeline(device->device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (layout != VK_NULL_HANDLE) {
            device->functions.vkDestroyPipelineLayout(device->device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
    }
}
} // namespace detail

uint64_t GraphicsPipeline::psoHash() const
{
    return impl_ != nullptr ? impl_->psoHash : 0;
}

bool GraphicsPipeline::pipelineCacheHit() const
{
    return impl_ != nullptr && impl_->pipelineCacheHit;
}

PipelineCreationStats GraphicsPipeline::creationStats() const
{
    return impl_ != nullptr ? acquisitionStats_.value_or(impl_->creationStats) : PipelineCreationStats{};
}

METALLIC_RHI_HANDLE_DEFINITIONS(ComputePipeline)

ComputePipeline::ComputePipeline(std::shared_ptr<detail::ComputePipelineImpl> impl)
    : impl_(std::move(impl))
{
}

namespace detail {
ComputePipelineImpl::~ComputePipelineImpl()
{
    if (device != nullptr) {
        if (shaderObject != VK_NULL_HANDLE) {
            device->functions.vkDestroyShaderEXT(device->device, shaderObject, nullptr);
            shaderObject = VK_NULL_HANDLE;
        }
        if (pipeline != VK_NULL_HANDLE) {
            device->functions.vkDestroyPipeline(device->device, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
        }
        if (layout != VK_NULL_HANDLE) {
            device->functions.vkDestroyPipelineLayout(device->device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
    }
}
} // namespace detail

uint64_t ComputePipeline::psoHash() const
{
    return impl_ != nullptr ? impl_->psoHash : 0;
}

bool ComputePipeline::pipelineCacheHit() const
{
    return impl_ != nullptr && impl_->pipelineCacheHit;
}

PipelineCreationStats ComputePipeline::creationStats() const
{
    return impl_ != nullptr ? acquisitionStats_.value_or(impl_->creationStats) : PipelineCreationStats{};
}

METALLIC_RHI_HANDLE_DEFINITIONS(RayTracingPipeline)

RayTracingPipeline::RayTracingPipeline(std::shared_ptr<detail::RayTracingPipelineImpl> impl)
    : impl_(std::move(impl))
{
}

namespace detail {
RayTracingPipelineImpl::~RayTracingPipelineImpl()
{
    if (device != nullptr) {
        if (pipeline != VK_NULL_HANDLE) { device->functions.vkDestroyPipeline(device->device, pipeline, nullptr); }
        if (layout != VK_NULL_HANDLE) { device->functions.vkDestroyPipelineLayout(device->device, layout, nullptr); }
    }
}
} // namespace detail

uint64_t RayTracingPipeline::psoHash() const
{
    return impl_ ? impl_->psoHash : 0;
}

bool RayTracingPipeline::pipelineCacheHit() const
{
    return impl_ && impl_->pipelineCacheHit;
}

PipelineCreationStats RayTracingPipeline::creationStats() const
{
    return impl_ ? acquisitionStats_.value_or(impl_->creationStats) : PipelineCreationStats{};
}

METALLIC_RHI_HANDLE_DEFINITIONS(GraphicsShaderObjectProgram)

namespace detail {
GraphicsShaderObjectProgramImpl::~GraphicsShaderObjectProgramImpl()
{
    if (device != nullptr) {
        if (vertexShader != VK_NULL_HANDLE) {
            device->functions.vkDestroyShaderEXT(device->device, vertexShader, nullptr);
            vertexShader = VK_NULL_HANDLE;
        }
        if (fragmentShader != VK_NULL_HANDLE) {
            device->functions.vkDestroyShaderEXT(device->device, fragmentShader, nullptr);
            fragmentShader = VK_NULL_HANDLE;
        }
    }
}
} // namespace detail


Result<std::unique_ptr<ShaderModule>> Device::createShaderModule(const ShaderModuleDesc& desc)
{
    if (impl_ == nullptr || desc.spirv.size() < 5 || desc.spirv[0] != 0x07230203u) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t wordCount = desc.spirv.size_bytes() / sizeof(uint32_t);
    for (uint64_t offset = 5; offset < wordCount;) {
        const uint32_t count = desc.spirv.data()[offset] >> 16;
        if (count == 0 || count > wordCount - offset) { return makeError(Error::InvalidArgument); }
        // OpCapability DescriptorHeapEXT requires the native untyped-pointer path.
        if ((desc.spirv.data()[offset] & 0xffffu) == 17 && count == 2 && desc.spirv.data()[offset + 1] == 5128 &&
            (!impl_->bindlessDescriptorHeapEnabled || !impl_->shaderUntypedPointersEnabled)) {
            return makeError(Error::Unsupported);
        }
        offset += count;
    }


    std::string strideDiagnostics;
    if (!vulkan::validateNativeDescriptorHeapStrides(desc.spirv,
            {static_cast<uint32_t>(impl_->descriptorHeapWriter.resourceDescriptorStride()),
             static_cast<uint32_t>(impl_->descriptorHeapWriter.samplerDescriptorSize())}, strideDiagnostics)) {
        spdlog::error("Shader '{}' rejected: {}", desc.debugName ? desc.debugName : "<unnamed>", strideDiagnostics);
        return makeError(Error::InvalidArgument);
    }
    const ShaderModuleDesc& deviceDesc = desc;
    VkShaderModuleCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = deviceDesc.spirv.size_bytes(),
        .pCode = deviceDesc.spirv.data(),
    };

    VkShaderModule module = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateShaderModule(impl_->device, &createInfo, nullptr, &module);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }
    vulkan::toolingHooks().shaderBinary(deviceDesc.spirv.data(), deviceDesc.spirv.size_bytes());
    if (desc.debugName != nullptr && desc.debugName[0] != '\0' &&
        impl_->setDebugUtilsObjectName != nullptr) {
        const VkDebugUtilsObjectNameInfoEXT nameInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = VK_OBJECT_TYPE_SHADER_MODULE,
            .objectHandle = reinterpret_cast<uint64_t>(module),
            .pObjectName = desc.debugName,
        };
        impl_->setDebugUtilsObjectName(impl_->device, &nameInfo);
    }

    auto shaderImpl = std::make_unique<detail::ShaderModuleImpl>();
    shaderImpl->device = impl_.get();
    shaderImpl->hasDescriptorBindings = spirvHasDescriptorBindings(deviceDesc.spirv.data(), deviceDesc.spirv.size_bytes());
    shaderImpl->module = module;
    shaderImpl->deviceSpirv.assign(deviceDesc.spirv.begin(), deviceDesc.spirv.end());
    shaderImpl->contentHash = detail::shaderContentHash(deviceDesc);
    shaderImpl->inputSpirvFnv1a64 = detail::hashBytes(detail::kFnvOffset,
        desc.spirv.data(), desc.spirv.size_bytes());
    const char* replayCode = std::getenv("METALLIC_WORK_CONTROL_REPLAY");
    if (replayCode && std::strcmp(replayCode, "1") == 0) {
        const auto* input = reinterpret_cast<const uint8_t*>(desc.spirv.data());
        const auto* actual = reinterpret_cast<const uint8_t*>(deviceDesc.spirv.data());
        shaderImpl->replayInputSpirv.assign(input, input + desc.spirv.size_bytes());
        shaderImpl->replayDeviceSpirv.assign(actual, actual + deviceDesc.spirv.size_bytes());
    }
    shaderImpl->diagnosticName = desc.debugName ? desc.debugName : "";
    if (impl_->pipelineExecutableStatistics) {
        shaderImpl->deviceSpirvFnv1a64 = detail::hashBytes(detail::kFnvOffset,
            deviceDesc.spirv.data(), deviceDesc.spirv.size_bytes());
    }
    return std::unique_ptr<ShaderModule>(new ShaderModule(std::move(shaderImpl)));
}

Result<std::unique_ptr<PipelineCache>> Device::createPipelineCache(const PipelineCacheDesc& desc)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }


    auto cacheImpl = std::make_unique<detail::PipelineCacheImpl>();
    Result<> result = cacheImpl->initialize(*impl_, desc);
    if (!result) {
        return std::unexpected(result.error());
    }
    return std::unique_ptr<PipelineCache>(new PipelineCache(std::move(cacheImpl)));
}

bool Device::validShaderStage(const ShaderStageDesc& stage) const
{
    return impl_ && stage.module && stage.module->impl_ && stage.module->impl_->device == impl_.get() &&
        stage.entryPoint && stage.entryPoint[0] != '\0';
}

namespace {

enum class IndirectBinding { Pipeline, ShaderObject };

bool supportsIndirectBinding(const detail::DeviceImpl& device, VkShaderStageFlags stages, IndirectBinding binding)
{
    const auto& properties = device.physicalProperties.generatedCommands;
    const VkShaderStageFlags supported = binding == IndirectBinding::Pipeline
        ? properties.supportedIndirectCommandsShaderStagesPipelineBinding
        : properties.supportedIndirectCommandsShaderStagesShaderBinding;
    return device.capabilities.deviceGeneratedCommands && (supported & stages) == stages;
}

std::array<VkDescriptorSetAndBindingMappingEXT, 3> defaultHeapMappings(const DescriptorHeapWriter& writer)
{
    std::array<VkDescriptorSetAndBindingMappingEXT, 3> bindlessMappings{};
    auto makeHeapMapping = [](uint32_t binding, VkSpirvResourceTypeFlagsEXT resourceMask, uint32_t stride) {
        VkDescriptorSetAndBindingMappingEXT mapping{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
            .descriptorSet = 0,
            .firstBinding = binding,
            .bindingCount = 1,
            .resourceMask = resourceMask,
            .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
        };
        mapping.sourceData.constantOffset.heapOffset = 0;
        mapping.sourceData.constantOffset.heapArrayStride = stride;
        mapping.sourceData.constantOffset.samplerHeapOffset = 0;
        mapping.sourceData.constantOffset.samplerHeapArrayStride = stride;
        return mapping;
    };

    bindlessMappings[0] = makeHeapMapping(
        0,
        VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT,
        static_cast<uint32_t>(writer.samplerDescriptorSize()));
    bindlessMappings[1] = makeHeapMapping(
        2,
        VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT |
            VK_SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT_EXT |
            VK_SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT_EXT,
        static_cast<uint32_t>(writer.resourceDescriptorStride()));
    bindlessMappings[2] = makeHeapMapping(
        2,
        VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT |
            VK_SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT_EXT |
            VK_SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT_EXT,
        static_cast<uint32_t>(writer.resourceDescriptorStride()));
    return bindlessMappings;
}

uint64_t pipelineElapsedNanoseconds(std::chrono::steady_clock::time_point begin)
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count());
}

struct PipelineCreationFeedback {
    VkPipelineCreationFeedback ownedFeedback{};
    VkPipelineCreationFeedbackCreateInfo ownedInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
        .pPipelineCreationFeedback = &ownedFeedback,
    };
    const VkPipelineCreationFeedback* observedFeedback = &ownedFeedback;

    void attach(const void*& next)
    {
        // External native callers may already request feedback. Keep their
        // complete chain and output buffers instead of adding a duplicate.
        for (auto* structure = static_cast<const VkBaseInStructure*>(next);
             structure != nullptr; structure = structure->pNext) {
            if (structure->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
                const auto* existing = reinterpret_cast<const VkPipelineCreationFeedbackCreateInfo*>(structure);
                if (existing->pPipelineCreationFeedback != nullptr) {
                    observedFeedback = existing->pPipelineCreationFeedback;
                }
                return;
            }
        }
        ownedInfo.pNext = next;
        next = &ownedInfo;
    }
};

template<class CreateInfo, class NativeCreate>
VkResult createPipelineWithFeedback(const CreateInfo& suppliedInfo, detail::PipelineCacheImpl* cache,
    uint64_t psoHash, const char* kind, const std::string& shaderName, const char* entryPoint,
    bool& metadataHit, PipelineCreationStats& creationStats, NativeCreate&& nativeCreate)
{
    CreateInfo info = suppliedInfo;
    PipelineCreationFeedback feedback;
    feedback.attach(info.pNext);
    uint64_t cacheLockWaitNs = 0;
    metadataHit = false;
    std::unique_lock<std::mutex> creationLock;
    if (cache != nullptr) {
        const auto lockBegin = std::chrono::steady_clock::now();
        creationLock = std::unique_lock(cache->metadataMutex);
        cacheLockWaitNs = pipelineElapsedNanoseconds(lockBegin);
        metadataHit = cache->storedPsoHashes.contains(psoHash) || cache->sessionPsoHashes.contains(psoHash);
        if (!cache->serializeCreation) { creationLock.unlock(); }
    }
    const std::string cachePath = cache != nullptr ? cache->filePath.string() : "<none>";
    const char* entry = entryPoint != nullptr ? entryPoint : "<none>";
    spdlog::info("[PipelineCreate] Begin kind={} pso={:016x} cache='{}' shader='{}' entry={} metadataHit={} cacheLockWaitMs={:.3f}",
        kind, psoHash, cachePath, shaderName, entry, metadataHit,
        static_cast<double>(cacheLockWaitNs) / 1'000'000.0);

    // Exclude diagnostic formatting, cache locking and statistics queries from
    // the host duration of the native creation call itself.
    const auto begin = std::chrono::steady_clock::now();
    const VkResult result = nativeCreate(info);
    const uint64_t nativeCreateNs = pipelineElapsedNanoseconds(begin);
    const auto& observed = *feedback.observedFeedback;
    const bool feedbackValid = result == VK_SUCCESS &&
        (observed.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0;
    const bool nativeHit = feedbackValid &&
        (observed.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0;
    if (result == VK_SUCCESS && cache != nullptr) {
        if (!creationLock.owns_lock()) {
            const auto lockBegin = std::chrono::steady_clock::now();
            creationLock.lock();
            cacheLockWaitNs += pipelineElapsedNanoseconds(lockBegin);
        }
        metadataHit = cache->recordPsoLocked(psoHash, observed, nativeCreateNs, cacheLockWaitNs);
    }
    if (creationLock.owns_lock()) { creationLock.unlock(); }
    creationStats = PipelineCreationStats{
        .nativeCreateTimeNanoseconds = nativeCreateNs,
        .driverDurationNanoseconds = feedbackValid ? observed.duration : 0,
        .cacheLockWaitTimeNanoseconds = cacheLockWaitNs,
        .feedbackValid = feedbackValid,
        .nativeCacheHit = nativeHit,
    };
    // Driver duration is undefined when VALID is clear; do not read it then.
    const std::string driverMs = feedbackValid
        ? fmt::format("{:.3f}", static_cast<double>(observed.duration) / 1'000'000.0)
        : "unknown";
    spdlog::info("[PipelineCreate] End kind={} pso={:016x} cache='{}' shader='{}' entry={} result={} nativeMs={:.3f} driverMs={} cacheLockWaitMs={:.3f} feedbackValid={} nativeHit={} metadataHit={}",
        kind, psoHash, cachePath, shaderName, entry, static_cast<int>(result),
        static_cast<double>(nativeCreateNs) / 1'000'000.0, driverMs,
        static_cast<double>(cacheLockWaitNs) / 1'000'000.0, feedbackValid,
        feedbackValid ? (nativeHit ? "true" : "false") : "unknown", metadataHit);
    return result;
}

// Cache ownership and the native handle are immutable after initialization.
// Flags are zero, so Vulkan synchronizes native cache access internally.
Result<> validatePipelineCache(
    const detail::DeviceImpl& device, bool requested, detail::PipelineCacheImpl* cache)
{
    if (!requested) { return {}; }
    if (cache == nullptr || cache->device != &device || cache->pipelineCache == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }
    return {};
}

Result<> validateBindlessStagePushData(
    const detail::ShaderModuleImpl& shader,
    const char* entryPoint,
    uint32_t hostPushDataSize,
    const char* pipelineKind)
{
    std::string diagnostics;
    if (!vulkan::validateBindlessPushDataSize(
            shader.deviceSpirv,
            entryPoint,
            hostPushDataSize,
            diagnostics)) {
        spdlog::error(
            "Bindless {} pipeline rejected for shader '{}' (entry '{}'): {}",
            pipelineKind,
            shader.diagnosticName.empty() ? "<unnamed>" : shader.diagnosticName,
            entryPoint != nullptr ? entryPoint : "<null>",
            diagnostics);
        return makeError(Error::InvalidArgument);
    }
    return {};
}

Result<> validateBindlessStageMaxPushData(
    const detail::ShaderModuleImpl& shader,
    const char* entryPoint,
    uint64_t maxPushDataSize,
    const char* pipelineKind)
{
    uint32_t requiredBytes = 0;
    std::string diagnostics;
    if (!vulkan::inspectSpirvPushConstantSize(
            shader.deviceSpirv,
            entryPoint,
            requiredBytes,
            diagnostics)) {
        spdlog::error(
            "Bindless {} pipeline rejected for shader '{}' (entry '{}'): {}",
            pipelineKind,
            shader.diagnosticName.empty() ? "<unnamed>" : shader.diagnosticName,
            entryPoint != nullptr ? entryPoint : "<null>",
            diagnostics);
        return makeError(Error::InvalidArgument);
    }
    if (requiredBytes > maxPushDataSize) {
        spdlog::error(
            "Bindless {} pipeline rejected for shader '{}' (entry '{}'): "
            "SPIR-V PushConstant block requires {} bytes, exceeding device maxPushDataSize ({} bytes)",
            pipelineKind,
            shader.diagnosticName.empty() ? "<unnamed>" : shader.diagnosticName,
            entryPoint != nullptr ? entryPoint : "<null>",
            requiredBytes,
            maxPushDataSize);
        return makeError(Error::Unsupported);
    }
    return {};
}

template<class PipelineImpl>
Result<std::unique_ptr<PipelineImpl>> createPipelineOwner(detail::DeviceImpl& device, bool usesBindlessHeap)
{
    auto pipeline = std::make_unique<PipelineImpl>();
    pipeline->device = &device;
    pipeline->usesBindlessHeap = usesBindlessHeap;
    if (!usesBindlessHeap) {
        const VkPipelineLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        const VkResult result = device.functions.vkCreatePipelineLayout(
            device.device, &layoutInfo, nullptr, &pipeline->layout);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
    }
    // The Impl owns layout and pipeline throughout creation, including every early return.
    return pipeline;
}

} // namespace

Result<> Device::validateGraphicsPipelineDesc(const GraphicsPipelineDesc& desc) const
{
    // This bounded API currently exposes specialization for compute only.
    // Existing graphics calls remain empty; never silently ignore new values.
    for (const auto* stage : {&desc.vertexShader, &desc.taskShader, &desc.meshShader, &desc.fragmentShader}) {
        if (!stage->specializationConstants.empty()) { return makeError(Error::InvalidArgument); }
    }
    const bool usesTaskShader = desc.taskShader.module != nullptr;
    const bool usesMeshShader = desc.meshShader.module != nullptr;
    const bool usesVertexShader = desc.vertexShader.module != nullptr;
    if (impl_ == nullptr ||
        usesMeshShader == usesVertexShader ||
        (usesTaskShader && !usesMeshShader) ||
        !validShaderStage(desc.fragmentShader)) {
        return makeError(Error::InvalidArgument);
    }
    if (usesVertexShader && !validShaderStage(desc.vertexShader)) {
        return makeError(Error::InvalidArgument);
    }
    if (usesTaskShader && !validShaderStage(desc.taskShader)) {
        return makeError(Error::InvalidArgument);
    }
    if (usesMeshShader && !validShaderStage(desc.meshShader)) {
        return makeError(Error::InvalidArgument);
    }

    if (desc.indirectBindable && !supportsIndirectBinding(*impl_,
        (usesMeshShader ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT) | VK_SHADER_STAGE_FRAGMENT_BIT | (usesTaskShader ? VK_SHADER_STAGE_TASK_BIT_EXT : 0), IndirectBinding::Pipeline)) {
        return makeError(Error::Unsupported);
    }
    if (usesMeshShader && !impl_->capabilities.meshShader) {
        return makeError(Error::Unsupported);
    }
    if (usesTaskShader && !impl_->capabilities.taskShader) {
        return makeError(Error::Unsupported);
    }
    const bool configuresTaskSubgroups =
        desc.taskRequiredSubgroupSize != 0 ||
        desc.taskRequireFullSubgroups;
    if (configuresTaskSubgroups && !usesTaskShader) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.taskRequireFullSubgroups &&
        desc.taskRequiredSubgroupSize == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.taskRequiredSubgroupSize != 0 &&
        (desc.taskRequiredSubgroupSize &
            (desc.taskRequiredSubgroupSize - 1u)) != 0) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.taskRequiredSubgroupSize != 0 &&
        (!impl_->capabilities.subgroupSizeControl ||
         !impl_->capabilities.taskShaderSubgroupSizeControl ||
         desc.taskRequiredSubgroupSize <
             impl_->capabilities.minSubgroupSize ||
         desc.taskRequiredSubgroupSize >
             impl_->capabilities.maxSubgroupSize)) {
        return makeError(Error::Unsupported);
    }
    if (desc.taskRequireFullSubgroups &&
        !impl_->capabilities.computeFullSubgroups) {
        return makeError(Error::Unsupported);
    }
    if (desc.usesBindlessHeap) {
        if (!impl_->capabilities.bindlessDescriptorHeap) {
            return makeError(Error::Unsupported);
        }
        const uint64_t maxPushDataSize = impl_->descriptorHeapWriter.maxPushDataSize();
        for (const ShaderStageDesc* stage : {&desc.vertexShader, &desc.taskShader, &desc.meshShader, &desc.fragmentShader}) {
            if (stage->module == nullptr) { continue; }
            if (auto pushCheck = validateBindlessStageMaxPushData(
                    *stage->module->impl_, stage->entryPoint, maxPushDataSize, "graphics"); !pushCheck) {
                return pushCheck;
            }
        }
    }
    if (desc.failOnCompileRequired && !impl_->capabilities.pipelineCreationCacheControl) {
        return makeError(Error::Unsupported);
    }
    const uint32_t colorCount = desc.colorAttachmentCount;
    if (colorCount > desc.colorFormats.size()) { return makeError(Error::InvalidArgument); }
    for (uint32_t index = 0; index < colorCount; ++index) {
        if (toVkFormat(desc.colorFormats[index]) == VK_FORMAT_UNDEFINED ||
            aspectForFormat(desc.colorFormats[index]) != VK_IMAGE_ASPECT_COLOR_BIT) {
            return makeError(Error::InvalidArgument);
        }
        const auto& att = desc.colorBlend.attachments[index];
        if (!isValidBlendFactor(att.srcColorBlendFactor) ||
            !isValidBlendFactor(att.dstColorBlendFactor) ||
            !isValidBlendOp(att.colorBlendOp) ||
            !isValidBlendFactor(att.srcAlphaBlendFactor) ||
            !isValidBlendFactor(att.dstAlphaBlendFactor) ||
            !isValidBlendOp(att.alphaBlendOp) ||
            (static_cast<uint8_t>(att.colorWriteMask) & ~static_cast<uint8_t>(ColorWriteMaskBits::All)) != 0) {
            return makeError(Error::InvalidArgument);
        }
        if (att.blendEnable && isIntegerColorFormat(desc.colorFormats[index])) {
            return makeError(Error::InvalidArgument);
        }
        if (index > 0 && att != desc.colorBlend.attachments[0] && !impl_->capabilities.independentBlend) {
            return makeError(Error::Unsupported);
        }
    }
    if (colorCount > impl_->physicalProperties.core.limits.maxColorAttachments) { return makeError(Error::Unsupported); }
    const bool hasColorFormat = colorCount != 0;
    const bool hasDepthStencilFormat = desc.depthStencilFormat != Format::Unknown;
    if (!hasColorFormat && !hasDepthStencilFormat) {
        return makeError(Error::InvalidArgument);
    }
    if ((desc.depthStencil.depthTestEnable || desc.depthStencil.depthWriteEnable) && !hasDepthStencilFormat) {
        return makeError(Error::InvalidArgument);
    }

    detail::PipelineCacheImpl* pipelineCache =
        desc.pipelineCache != nullptr ? desc.pipelineCache->impl_.get() : nullptr;
    if (auto validation = validatePipelineCache(*impl_, desc.pipelineCache != nullptr, pipelineCache); !validation) {
        return std::unexpected(validation.error());
    }
    return {};
}

Result<std::unique_ptr<GraphicsPipeline>> Device::createGraphicsPipeline(
    const GraphicsPipelineDesc& desc, PipelineCreationStats* creationStats)
{
    if (creationStats != nullptr) { *creationStats = {}; }
    if (auto validation = validateGraphicsPipelineDesc(desc); !validation) {
        return std::unexpected(validation.error());
    }
    const bool usesTaskShader = desc.taskShader.module != nullptr;
    const bool usesMeshShader = desc.meshShader.module != nullptr;
    const bool configuresTaskSubgroups =
        desc.taskRequiredSubgroupSize != 0 || desc.taskRequireFullSubgroups;
    const uint32_t colorCount = desc.colorAttachmentCount;
    const bool hasDepthStencilFormat = desc.depthStencilFormat != Format::Unknown;
    detail::PipelineCacheImpl* pipelineCache =
        desc.pipelineCache != nullptr ? desc.pipelineCache->impl_.get() : nullptr;
    const uint64_t psoHash = detail::graphicsPipelineStateHash(desc);

    const char* vertexEntryPoint = desc.vertexShader.entryPoint;
    const char* taskEntryPoint = desc.taskShader.entryPoint;
    const char* meshEntryPoint = desc.meshShader.entryPoint;
    const char* fragmentEntryPoint = desc.fragmentShader.entryPoint;
    std::vector<VkPipelineShaderStageCreateInfo> stages;
    stages.reserve(usesTaskShader ? 3u : 2u);
    size_t taskStageIndex = std::numeric_limits<size_t>::max();
    VkShaderStageFlags graphicsShaderStages = VK_SHADER_STAGE_FRAGMENT_BIT;
    if (usesMeshShader) {
#ifdef VK_EXT_mesh_shader
        if (usesTaskShader) {
            taskStageIndex = stages.size();
            stages.push_back(VkPipelineShaderStageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
                .module = desc.taskShader.module->impl_->module,
                .pName = taskEntryPoint,
            });
            graphicsShaderStages |= VK_SHADER_STAGE_TASK_BIT_EXT;
        }
        stages.push_back(VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
            .module = desc.meshShader.module->impl_->module,
            .pName = meshEntryPoint,
        });
        graphicsShaderStages |= VK_SHADER_STAGE_MESH_BIT_EXT;
#else
        return makeError(Error::Unsupported);
#endif
    } else {
        stages.push_back(VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = desc.vertexShader.module->impl_->module,
            .pName = vertexEntryPoint,
        });
        graphicsShaderStages |= VK_SHADER_STAGE_VERTEX_BIT;
    }
    stages.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
        .module = desc.fragmentShader.module->impl_->module,
        .pName = fragmentEntryPoint,
    });
    std::array<VkDescriptorSetAndBindingMappingEXT, 3> bindlessMappings{};
    VkShaderDescriptorSetAndBindingMappingInfoEXT bindlessMappingInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
    };
    if (desc.usesBindlessHeap) {
        bindlessMappings = defaultHeapMappings(impl_->descriptorHeapWriter);
        bindlessMappingInfo.mappingCount = static_cast<uint32_t>(bindlessMappings.size());
        bindlessMappingInfo.pMappings = bindlessMappings.data();
        for (VkPipelineShaderStageCreateInfo& stage : stages) {
            for (const ShaderModule* shader : {desc.vertexShader.module, desc.taskShader.module, desc.meshShader.module, desc.fragmentShader.module}) {
                if (shader != nullptr && shader->impl_->module == stage.module && shader->impl_->hasDescriptorBindings) {
                    stage.pNext = &bindlessMappingInfo;
                }
            }
        }
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo taskSubgroupSizeInfo{
        .sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = desc.taskRequiredSubgroupSize,
    };
    if (configuresTaskSubgroups) {
        if (taskStageIndex >= stages.size()) {
            return makeError(Error::InvalidArgument);
        }
        VkPipelineShaderStageCreateInfo& taskStage = stages[taskStageIndex];
        if (desc.taskRequireFullSubgroups) {
            taskStage.flags |=
                VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        if (desc.taskRequiredSubgroupSize != 0) {
            taskSubgroupSizeInfo.pNext = taskStage.pNext;
            taskStage.pNext = &taskSubgroupSizeInfo;
        }
    }

    VkPipelineVertexInputStateCreateInfo vertexInput{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = toVkPrimitiveTopology(desc.topology),
    };
    VkPipelineViewportStateCreateInfo viewportState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    VkPipelineRasterizationStateCreateInfo rasterizationState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = toVkCullMode(desc.rasterization.cullMode),
        .frontFace = toVkFrontFace(desc.rasterization.frontFace),
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo multisampleState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo depthStencilState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = desc.depthStencil.depthTestEnable ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = desc.depthStencil.depthWriteEnable ? VK_TRUE : VK_FALSE,
        .depthCompareOp = toVkCompareOp(desc.depthStencil.depthCompareOp),
    };
    std::array<VkPipelineColorBlendAttachmentState, GraphicsPipelineDesc::kMaxColorAttachments> colorBlendAttachments{};
    for (uint32_t index = 0; index < colorCount; ++index) {
        colorBlendAttachments[index] = toVkColorBlendAttachment(desc.colorBlend.attachments[index]);
    }
    VkPipelineColorBlendStateCreateInfo colorBlendState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = colorCount,
        .pAttachments = colorBlendAttachments.data(),
        .blendConstants = {
            desc.colorBlend.blendConstants[0],
            desc.colorBlend.blendConstants[1],
            desc.colorBlend.blendConstants[2],
            desc.colorBlend.blendConstants[3],
        },
    };
    std::array<VkDynamicState, 2> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dynamicState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data(),
    };

    auto owner = createPipelineOwner<detail::GraphicsPipelineImpl>(*impl_, desc.usesBindlessHeap);
    if (!owner) { return std::unexpected(owner.error()); }
    auto pipelineImpl = std::move(*owner);
    const VkPipelineLayout layout = pipelineImpl->layout;
    VkResult result = VK_SUCCESS;

    std::array<VkFormat, GraphicsPipelineDesc::kMaxColorAttachments> colorFormats{};
    for (uint32_t index = 0; index < colorCount; ++index) { colorFormats[index] = toVkFormat(desc.colorFormats[index]); }
    const VkFormat depthStencilFormat = toVkFormat(desc.depthStencilFormat);
    VkPipelineRenderingCreateInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = colorCount,
        .pColorAttachmentFormats = colorFormats.data(),
        .depthAttachmentFormat = depthStencilFormat,
    };
    VkPipelineCreateFlags2CreateInfo bindlessPipelineFlags{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .pNext = &renderingInfo,
        .flags = (desc.usesBindlessHeap ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT : 0) |
            (desc.indirectBindable ? VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT : 0) |
            (desc.disableOptimization ? VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT : 0) |
            (desc.failOnCompileRequired ? VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT : 0),
    };
    VkGraphicsPipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = (desc.usesBindlessHeap || desc.indirectBindable || desc.disableOptimization || desc.failOnCompileRequired) ? static_cast<const void*>(&bindlessPipelineFlags) :
            static_cast<const void*>(&renderingInfo),
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = usesMeshShader ? nullptr : &vertexInput,
        .pInputAssemblyState = usesMeshShader ? nullptr : &inputAssembly,
        .pViewportState = &viewportState,
        .pRasterizationState = &rasterizationState,
        .pMultisampleState = &multisampleState,
        .pDepthStencilState = hasDepthStencilFormat ? &depthStencilState : nullptr,
        .pColorBlendState = &colorBlendState,
        .pDynamicState = &dynamicState,
        .layout = layout,
    };

    VkPipeline& pipeline = pipelineImpl->pipeline;
    const ShaderModule* primaryShader = usesMeshShader ? desc.meshShader.module : desc.vertexShader.module;
    result = createPipelineWithFeedback(pipelineInfo, pipelineCache, psoHash, "graphics",
        primaryShader->impl_->diagnosticName, usesMeshShader ? meshEntryPoint : vertexEntryPoint,
        pipelineImpl->pipelineCacheHit, pipelineImpl->creationStats, [&](const VkGraphicsPipelineCreateInfo& info) {
            return impl_->functions.vkCreateGraphicsPipelines(
                impl_->device,
                pipelineCache != nullptr ? pipelineCache->pipelineCache : VK_NULL_HANDLE,
                1,
                &info,
                nullptr,
                &pipeline);
        });
    if (creationStats != nullptr) { *creationStats = pipelineImpl->creationStats; }
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    pipelineImpl->psoHash = psoHash;
    return std::unique_ptr<GraphicsPipeline>(new GraphicsPipeline(std::move(pipelineImpl)));
}

Result<> Device::validateComputePipelineDesc(const ComputePipelineDesc& desc) const
{
    if (impl_ == nullptr ||
        !validShaderStage(desc.computeShader)) {
        return makeError(Error::InvalidArgument);
    }
    std::string specializationError;
    if (!detail::validateShaderSpecializationModule(desc.computeShader.module->impl_->deviceSpirv,
        desc.computeShader.specializationConstants, specializationError)) {
        return makeError(Error::InvalidArgument);
    }
    // Preflight the same bounded full-value envelope used by both binary
    // backends; no compatibility-key truncation or hash-only value admission.
    if (desc.backend != ComputePipelineBackend::Pipeline && !desc.computeShader.specializationConstants.empty()) {
        try {
            constexpr size_t maximumDriverKeySize =
#if defined(VK_KHR_pipeline_binary)
                std::max<size_t>(2 * VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR, VK_UUID_SIZE + sizeof(uint32_t));
#else
                VK_UUID_SIZE + sizeof(uint32_t);
#endif
            const std::vector<uint8_t> maximumDriverKey(maximumDriverKeySize);
            (void)detail::specializationCompatibilityKey(maximumDriverKey, desc.computeShader.specializationConstants);
        } catch (const std::invalid_argument&) { return makeError(Error::InvalidArgument); }
    }
    if (desc.backend > ComputePipelineBackend::PipelineBinary ||
        (desc.backend != ComputePipelineBackend::Pipeline && desc.pipelineCache != nullptr) ||
        (desc.backend == ComputePipelineBackend::ShaderObject && desc.disableOptimization)) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.backend == ComputePipelineBackend::ShaderObject &&
        (!impl_->capabilities.shaderObject || !impl_->functions.vkCreateShadersEXT || !impl_->functions.vkCmdBindShadersEXT)) {
        return makeError(Error::Unsupported);
    }
    if (desc.backend == ComputePipelineBackend::PipelineBinary && !impl_->pipelineBinaryEnabled) {
        return makeError(Error::Unsupported);
    }
    if (desc.failOnCompileRequired &&
        (!impl_->capabilities.pipelineCreationCacheControl || desc.backend == ComputePipelineBackend::ShaderObject)) {
        return makeError(Error::Unsupported);
    }
    // The pipeline execution-set API accepts VkPipeline only. Compute shader
    // objects require a separate shader execution-set API and are not exposed here.
    if (desc.backend == ComputePipelineBackend::ShaderObject && desc.indirectBindable) {
        return makeError(Error::Unsupported);
    }

    if (desc.indirectBindable && !supportsIndirectBinding(*impl_,
        VK_SHADER_STAGE_COMPUTE_BIT, IndirectBinding::Pipeline)) {
        return makeError(Error::Unsupported);
    }
    if ((desc.bindlessUserPushDataSize & 3u) != 0u ||
        (!desc.usesBindlessHeap && desc.bindlessUserPushDataSize != 0u)) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.usesBindlessHeap) {
        if (!impl_->capabilities.bindlessDescriptorHeap) {
            return makeError(Error::Unsupported);
        }
        const VkDeviceSize requiredPushDataSize =
            desc.bindlessUserPushDataSize;
        if (impl_->descriptorHeapWriter.maxPushDataSize() < requiredPushDataSize) {
            return makeError(Error::Unsupported);
        }
        if (auto pushCheck = validateBindlessStagePushData(
                *desc.computeShader.module->impl_, desc.computeShader.entryPoint, desc.bindlessUserPushDataSize, "compute");
            !pushCheck) {
            return pushCheck;
        }
    }

    detail::PipelineCacheImpl* pipelineCache =
        desc.pipelineCache != nullptr ? desc.pipelineCache->impl_.get() : nullptr;
    if (auto validation = validatePipelineCache(*impl_, desc.pipelineCache != nullptr, pipelineCache); !validation) {
        return std::unexpected(validation.error());
    }
    return {};
}

namespace {
// These are diagnostics of a captured executable, not a native cache format.
// Preserve the driver's bytes and descriptions without assuming they are ISA.
template <typename T, typename Query>
VkResult queryExecutableArray(std::vector<T>& values, VkStructureType type, Query&& query)
{
    constexpr uint32_t kMaxEntries = 256;
    for (int attempt = 0; attempt < 3; ++attempt) {
        uint32_t count = 0;
        VkResult result = query(&count, nullptr);
        if (result != VK_SUCCESS && result != VK_INCOMPLETE) { return result; }
        if (count > kMaxEntries) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
        values.assign(count, T{});
        for (auto& value : values) { value.sType = type; }
        if (count == 0) { return VK_SUCCESS; }
        result = query(&count, values.data());
        if (result == VK_SUCCESS && count <= values.size()) {
            values.resize(count);
            return result;
        }
        if (result == VK_SUCCESS) { result = VK_INCOMPLETE; }
        if (result != VK_INCOMPLETE) { return result; }
    }
    values.clear();
    return VK_INCOMPLETE;
}

void captureComputeExecutable(detail::DeviceImpl& device, VkPipeline pipeline, uint64_t psoHash,
    const detail::ShaderModuleImpl& shader, const char* entry)
{
    if (device.pipelineExecutableDirectory.empty()) { return; }
    // File I/O and queries deliberately happen after the native creation timer.
    try {
        using Json = nlohmann::json;
        static std::atomic<uint64_t> sequence = 0;
        const auto begin = std::chrono::steady_clock::now();
        const auto root = std::filesystem::path(device.pipelineExecutableDirectory);
        std::filesystem::create_directories(root);
        std::filesystem::path directory;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            auto candidate = root / (std::to_string(psoHash) + "-" + std::to_string(stamp) + "-" +
                std::to_string(sequence.fetch_add(1)));
            if (std::filesystem::create_directory(candidate)) { directory = std::move(candidate); break; }
        }
        if (directory.empty()) { throw std::runtime_error("Cannot allocate a unique pipeline capture directory"); }
        const auto& core = device.physicalProperties.core;
        Json report{{"schema_version", 1}, {"pso_hash", psoHash}, {"shader", shader.diagnosticName},
            {"entry_point", entry}, {"input_spirv_fnv1a64", shader.inputSpirvFnv1a64},
            {"device_spirv_fnv1a64", shader.deviceSpirvFnv1a64},
            {"device", {{"name", core.deviceName}, {"vendor_id", core.vendorID}, {"device_id", core.deviceID},
                {"driver_version", core.driverVersion}, {"api_version", core.apiVersion},
                {"pipeline_cache_uuid", std::vector<uint8_t>(core.pipelineCacheUUID, core.pipelineCacheUUID + VK_UUID_SIZE)}}},
            {"capture_statistics", device.pipelineExecutableStatistics},
            {"capture_internal_representations", device.pipelineExecutableStatistics},
            {"scope", "Opt-in captured Compute Pipeline; driver representations are implementation-dependent. Query/export time is outside native_create_ms. Capture flags may change compilation; do not pool timings with ordinary pipelines."},
            {"executables", Json::array()}};
        const auto& functions = device.functions;
        const bool available = device.pipelineExecutableStatistics && functions.vkGetPipelineExecutablePropertiesKHR &&
            functions.vkGetPipelineExecutableStatisticsKHR && functions.vkGetPipelineExecutableInternalRepresentationsKHR;
        report["status"] = available ? "queried" : "unsupported";
        size_t exportedBytes = 0;
        constexpr size_t kMaxCaptureBytes = 256u * 1024u * 1024u;
        if (available) {
            VkPipelineInfoKHR info{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
            std::vector<VkPipelineExecutablePropertiesKHR> properties;
            const auto result = queryExecutableArray(properties, VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
                [&](uint32_t* count, VkPipelineExecutablePropertiesKHR* values) {
                    return functions.vkGetPipelineExecutablePropertiesKHR(device.device, &info, count, values);
                });
            report["properties_result"] = int(result);
            if (result != VK_SUCCESS) { report["status"] = "query_failed"; }
            for (uint32_t index = 0; result == VK_SUCCESS && index < properties.size(); ++index) {
                const auto& property = properties[index];
                VkPipelineExecutableInfoKHR executable{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                    .pipeline = pipeline, .executableIndex = index};
                Json item{{"index", index}, {"name", property.name}, {"description", property.description},
                    {"stages", property.stages}, {"subgroup_size", property.subgroupSize},
                    {"statistics", Json::array()}, {"representations", Json::array()}};
                std::vector<VkPipelineExecutableStatisticKHR> statistics;
                const auto statResult = queryExecutableArray(statistics, VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR,
                    [&](uint32_t* count, VkPipelineExecutableStatisticKHR* values) {
                        return functions.vkGetPipelineExecutableStatisticsKHR(device.device, &executable, count, values);
                    });
                item["statistics_result"] = int(statResult);
                for (const auto& stat : statistics) {
                    if (statResult != VK_SUCCESS) { break; }
                    Json value{{"name", stat.name}, {"description", stat.description}, {"format", int(stat.format)}};
                    switch (stat.format) {
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: value["value"] = bool(stat.value.b32); break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: value["value"] = stat.value.i64; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: value["value"] = stat.value.u64; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: value["value"] = stat.value.f64; break;
                    default: value["value"] = nullptr; break;
                    }
                    item["statistics"].push_back(std::move(value));
                }
                VkResult representationResult = VK_INCOMPLETE;
                std::vector<VkPipelineExecutableInternalRepresentationKHR> representations;
                std::vector<std::vector<uint8_t>> buffers;
                for (int attempt = 0; attempt < 3; ++attempt) {
                    representationResult = queryExecutableArray(representations,
                        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR,
                        [&](uint32_t* count, VkPipelineExecutableInternalRepresentationKHR* values) {
                            return functions.vkGetPipelineExecutableInternalRepresentationsKHR(device.device, &executable, count, values);
                        });
                    if (representationResult != VK_SUCCESS || representations.empty()) { break; }
                    size_t pendingBytes = 0;
                    bool oversized = false;
                    for (const auto& representation : representations) {
                        if (representation.dataSize > kMaxCaptureBytes - exportedBytes - pendingBytes) { oversized = true; break; }
                        pendingBytes += representation.dataSize;
                    }
                    if (oversized) { representationResult = VK_ERROR_OUT_OF_HOST_MEMORY; break; }
                    buffers.clear();
                    buffers.resize(representations.size());
                    for (size_t i = 0; i < representations.size(); ++i) {
                        buffers[i].resize(representations[i].dataSize);
                        representations[i].pData = buffers[i].empty() ? nullptr : buffers[i].data();
                    }
                    uint32_t count = static_cast<uint32_t>(representations.size());
                    representationResult = functions.vkGetPipelineExecutableInternalRepresentationsKHR(device.device, &executable,
                        &count, representations.data());
                    if (representationResult == VK_SUCCESS && count <= representations.size()) {
                        representations.resize(count);
                        for (size_t i = 0; i < representations.size(); ++i) {
                            if (representations[i].dataSize > buffers[i].size()) { representationResult = VK_INCOMPLETE; break; }
                        }
                        if (representationResult == VK_SUCCESS) { break; }
                    }
                    if (representationResult == VK_SUCCESS) { representationResult = VK_INCOMPLETE; }
                    if (representationResult != VK_INCOMPLETE) { break; }
                }
                item["representations_result"] = int(representationResult);
                if (representationResult == VK_SUCCESS) {
                    for (size_t i = 0; i < representations.size(); ++i) {
                        const auto& representation = representations[i];
                        const auto fileName = std::to_string(index) + "-" + std::to_string(i) +
                            (representation.isText ? ".txt" : ".bin");
                        std::ofstream stream(directory / fileName, std::ios::binary | std::ios::trunc);
                        if (representation.dataSize) {
                            stream.write(reinterpret_cast<const char*>(buffers[i].data()), static_cast<std::streamsize>(representation.dataSize));
                        }
                        stream.close();
                        if (!stream) { throw std::runtime_error("Cannot export pipeline internal representation"); }
                        exportedBytes += representation.dataSize;
                        item["representations"].push_back({{"name", representation.name}, {"description", representation.description},
                            {"is_text", bool(representation.isText)}, {"bytes", representation.dataSize}, {"file", fileName}});
                    }
                }
                report["executables"].push_back(std::move(item));
            }
        }
        report["exported_bytes"] = exportedBytes;
        report["query_export_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        std::ofstream stream(directory / "manifest.json", std::ios::trunc);
        stream << report.dump(2) << '\n';
        stream.close();
        if (!stream) { throw std::runtime_error("Cannot write pipeline executable manifest"); }
        spdlog::info("[PipelineExecutable] manifest='{}' exportedBytes={}", (directory / "manifest.json").string(), exportedBytes);
    } catch (const std::exception& error) {
        spdlog::warn("[PipelineExecutable] export failed: {}", error.what());
    }
}

struct VulkanSpecialization {
    static_assert(sizeof(VkBool32) == sizeof(uint32_t));
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> words;
    VkSpecializationInfo info{};

    explicit VulkanSpecialization(std::span<const ShaderSpecializationConstant> values)
    {
        const auto canonical = detail::canonicalShaderSpecializationConstants(values);
        entries.reserve(canonical.size());
        words.reserve(canonical.size());
        for (const auto& value : canonical) {
            entries.push_back({value.id, static_cast<uint32_t>(words.size() * sizeof(uint32_t)), sizeof(uint32_t)});
            words.push_back(value.bits);
        }
        info.mapEntryCount = static_cast<uint32_t>(entries.size());
        info.pMapEntries = entries.data();
        info.dataSize = words.size() * sizeof(uint32_t);
        info.pData = words.data();
    }

    const VkSpecializationInfo* get() const { return entries.empty() ? nullptr : &info; }
};

Result<> createComputeShaderObject(detail::DeviceImpl& device, const ComputePipelineDesc& desc,
    const detail::ShaderModuleImpl& shader, detail::ComputePipelineImpl& owner);
VkResult createComputePipelineBinary(detail::DeviceImpl& device, const ComputePipelineDesc& desc,
    const VkComputePipelineCreateInfo& suppliedInfo, VkPipelineCreateFlags2CreateInfo flags,
    const detail::ShaderModuleImpl& shader, detail::ComputePipelineImpl& owner);
} // namespace

Result<> Device::validateRayTracingPipelineDesc(const RayTracingPipelineDesc& desc) const
{
    if (!impl_) { return makeError(Error::InvalidArgument); }
    const std::array stages{&desc.rayGenerationShader, &desc.missShader, &desc.closestHitShader, &desc.anyHitShader};
    // SPIR-V execution models RayGenerationKHR, MissKHR, ClosestHitKHR, AnyHitKHR.
    constexpr std::array<uint32_t, 4> executionModels{5313, 5317, 5316, 5315};
    for (size_t index = 0; index < stages.size(); ++index) {
        const auto& stage = *stages[index];
        if (!validShaderStage(stage) || (index != 0 && !stage.specializationConstants.empty())) {
            return makeError(Error::InvalidArgument);
        }
        const auto& code = stage.module->impl_->deviceSpirv;
        bool entryFound = false;
        for (size_t offset = 5; offset < code.size();) {
            const uint32_t count = code[offset] >> 16;
            if (!count || count > code.size() - offset) { return makeError(Error::InvalidArgument); }
            if ((code[offset] & 0xffffu) == 15 && count >= 4 && code[offset + 1] == executionModels[index]) {
                const char* name = reinterpret_cast<const char*>(code.data() + offset + 3);
                const auto* end = static_cast<const char*>(std::memchr(name, 0, (count - 3) * sizeof(uint32_t)));
                entryFound |= end && std::string_view(name, static_cast<size_t>(end - name)) == stage.entryPoint;
            }
            offset += count;
        }
        std::string error;
        if (!entryFound || !detail::validateShaderSpecializationModule(code, stage.specializationConstants, error)) {
            return makeError(Error::InvalidArgument);
        }
    }
    if (!impl_->capabilities.rayTracingPipeline || !impl_->functions.vkCreateRayTracingPipelinesKHR ||
        !impl_->functions.vkGetRayTracingShaderGroupHandlesKHR || !impl_->functions.vkCmdTraceRaysKHR ||
        (desc.enableInvocationReorder && !impl_->capabilities.rayTracingInvocationReorder) ||
        (desc.clusterAccelerationStructure && !impl_->capabilities.clusterAccelerationStructure)) {
        return makeError(Error::Unsupported);
    }
    if (!desc.maxRecursionDepth || desc.maxRecursionDepth > impl_->physicalProperties.rayTracingPipeline.maxRayRecursionDepth ||
        (desc.bindlessUserPushDataSize & 3u) || (!desc.usesBindlessHeap && desc.bindlessUserPushDataSize)) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.usesBindlessHeap) {
        if (!impl_->capabilities.bindlessDescriptorHeap ||
            desc.bindlessUserPushDataSize > impl_->descriptorHeapWriter.maxPushDataSize()) {
            return makeError(Error::Unsupported);
        }
        for (const ShaderStageDesc* stage : stages) {
            if (auto pushCheck = validateBindlessStagePushData(
                    *stage->module->impl_, stage->entryPoint, desc.bindlessUserPushDataSize, "ray-tracing");
                !pushCheck) {
                return pushCheck;
            }
        }
    }
    if (auto layout = vulkan::fixedRayTracingSBTLayout(impl_->physicalProperties.rayTracingPipeline); !layout) {
        return makeError(layout.error());
    }
    return validatePipelineCache(*impl_, desc.pipelineCache != nullptr, desc.pipelineCache ? desc.pipelineCache->impl_.get() : nullptr);
}

Result<std::unique_ptr<RayTracingPipeline>> Device::createRayTracingPipeline(
    const RayTracingPipelineDesc& desc, PipelineCreationStats* creationStats)
{
    if (creationStats) { *creationStats = {}; }
    if (auto valid = validateRayTracingPipelineDesc(desc); !valid) { return makeError(valid.error()); }
    const auto& properties = impl_->physicalProperties.rayTracingPipeline;
    const auto sbtLayout = *vulkan::fixedRayTracingSBTLayout(properties);
    auto owner = createPipelineOwner<detail::RayTracingPipelineImpl>(*impl_, desc.usesBindlessHeap);
    if (!owner) { return makeError(owner.error()); }
    auto pipeline = std::move(*owner);
    pipeline->psoHash = detail::rayTracingPipelineStateHash(desc);
    const std::array shaderStages{&desc.rayGenerationShader, &desc.missShader, &desc.closestHitShader, &desc.anyHitShader};
    constexpr std::array<VkShaderStageFlagBits, 4> stageBits{
        VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR};
    std::array<VulkanSpecialization, 4> specialization{
        VulkanSpecialization(desc.rayGenerationShader.specializationConstants), VulkanSpecialization(desc.missShader.specializationConstants),
        VulkanSpecialization(desc.closestHitShader.specializationConstants), VulkanSpecialization(desc.anyHitShader.specializationConstants)};
    const auto mappings = defaultHeapMappings(impl_->descriptorHeapWriter);
    const VkShaderDescriptorSetAndBindingMappingInfoEXT mappingInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
        .mappingCount = static_cast<uint32_t>(mappings.size()), .pMappings = mappings.data(),
    };
    std::array<VkPipelineShaderStageCreateInfo, 4> stages{};
    for (size_t index = 0; index < stages.size(); ++index) {
        const auto& stage = *shaderStages[index];
        stages[index] = VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = desc.usesBindlessHeap && stage.module->impl_->hasDescriptorBindings ? &mappingInfo : nullptr,
            .stage = stageBits[index], .module = stage.module->impl_->module,
            .pName = stage.entryPoint, .pSpecializationInfo = specialization[index].get(),
        };
    }
    const std::array groups{
        VkRayTracingShaderGroupCreateInfoKHR{.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, .generalShader = 0,
            .closestHitShader = VK_SHADER_UNUSED_KHR, .anyHitShader = VK_SHADER_UNUSED_KHR, .intersectionShader = VK_SHADER_UNUSED_KHR},
        VkRayTracingShaderGroupCreateInfoKHR{.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, .generalShader = 1,
            .closestHitShader = VK_SHADER_UNUSED_KHR, .anyHitShader = VK_SHADER_UNUSED_KHR, .intersectionShader = VK_SHADER_UNUSED_KHR},
        VkRayTracingShaderGroupCreateInfoKHR{.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, .generalShader = VK_SHADER_UNUSED_KHR,
            .closestHitShader = 2, .anyHitShader = 3, .intersectionShader = VK_SHADER_UNUSED_KHR},
    };
    VkPipelineCreateFlags2CreateInfo flags{.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = (desc.usesBindlessHeap ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT : 0) |
            (desc.disableOptimization ? VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT : 0)
#ifdef VK_NV_ray_tracing_linear_swept_spheres
            | (impl_->capabilities.rayTracingLinearSweptSpheres
                ? VK_PIPELINE_CREATE_2_RAY_TRACING_ALLOW_SPHERES_AND_LINEAR_SWEPT_SPHERES_BIT_NV
                : 0)
#endif
    };
    VkRayTracingPipelineCreateInfoKHR info{.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
        .pNext = &flags, .stageCount = static_cast<uint32_t>(stages.size()), .pStages = stages.data(),
        .groupCount = static_cast<uint32_t>(groups.size()), .pGroups = groups.data(),
        .maxPipelineRayRecursionDepth = desc.maxRecursionDepth, .layout = pipeline->layout};
#ifdef VK_NV_cluster_acceleration_structure
    VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV cluster{
        .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV,
        .allowClusterAccelerationStructure = VK_TRUE};
    if (desc.clusterAccelerationStructure) { flags.pNext = &cluster; }
#endif
    auto* cache = desc.pipelineCache ? desc.pipelineCache->impl_.get() : nullptr;
    const VkResult result = createPipelineWithFeedback(info, cache, pipeline->psoHash, "ray_tracing",
        desc.rayGenerationShader.module->impl_->diagnosticName, desc.rayGenerationShader.entryPoint,
        pipeline->pipelineCacheHit, pipeline->creationStats, [&](const VkRayTracingPipelineCreateInfoKHR& nativeInfo) {
            return impl_->functions.vkCreateRayTracingPipelinesKHR(impl_->device, VK_NULL_HANDLE,
                cache ? cache->pipelineCache : VK_NULL_HANDLE, 1, &nativeInfo, nullptr, &pipeline->pipeline);
        });
    if (creationStats) { *creationStats = pipeline->creationStats; }
    if (result != VK_SUCCESS) { return makeError(resultFromVk(result).error()); }

    // Native PSO timing ends above. Immutable SBT creation and host upload are
    // deliberately excluded; ownership is retained with the native pipeline.
    std::vector<uint8_t> handles(size_t(properties.shaderGroupHandleSize) * groups.size());
    const VkResult handleResult = impl_->functions.vkGetRayTracingShaderGroupHandlesKHR(
        impl_->device, pipeline->pipeline, 0, static_cast<uint32_t>(groups.size()), handles.size(), handles.data());
    if (handleResult != VK_SUCCESS) { return makeError(resultFromVk(handleResult).error()); }
    auto buffer = createBuffer({.size = sbtLayout.allocationSize,
        .usage = BufferUsageBits::ShaderBindingTable | BufferUsageBits::ShaderDeviceAddress,
        .memoryLocation = MemoryLocation::HostUpload, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
    if (!buffer) { return makeError(buffer.error()); }
    pipeline->shaderBindingTable = std::move(*buffer);
    auto& sbt = *pipeline->shaderBindingTable;
    const auto offset = sbtLayout.offset(sbt.deviceAddress());
    if (!offset) { return makeError(offset.error()); }
    auto* mapped = static_cast<uint8_t*>(sbt.map());
    if (!mapped) { return makeError(Error::OutOfMemory); }
    std::memset(mapped, 0, static_cast<size_t>(sbtLayout.allocationSize));
    for (size_t index = 0; index < groups.size(); ++index) {
        std::memcpy(mapped + *offset + index * sbtLayout.stride,
            handles.data() + index * properties.shaderGroupHandleSize, properties.shaderGroupHandleSize);
    }
    const auto flushResult = vmaFlushAllocation(impl_->allocator, sbt.impl_->allocation, 0, VK_WHOLE_SIZE);
    sbt.unmap();
    if (flushResult != VK_SUCCESS) { return makeError(resultFromVk(flushResult).error()); }
    const uint64_t address = sbt.deviceAddress() + *offset;
    pipeline->rayGenerationRegion = {address, sbtLayout.stride, sbtLayout.stride};
    pipeline->missRegion = {address + sbtLayout.stride, sbtLayout.stride, sbtLayout.stride};
    pipeline->hitRegion = {address + 2 * sbtLayout.stride, sbtLayout.stride, sbtLayout.stride};
    return std::unique_ptr<RayTracingPipeline>(new RayTracingPipeline(std::move(pipeline)));
}

Result<std::unique_ptr<ComputePipeline>> Device::createComputePipeline(
    const ComputePipelineDesc& desc, PipelineCreationStats* creationStats)
{
    if (creationStats != nullptr) { *creationStats = {}; }
    if (auto validation = validateComputePipelineDesc(desc); !validation) {
        return std::unexpected(validation.error());
    }
    detail::PipelineCacheImpl* pipelineCache =
        desc.pipelineCache != nullptr ? desc.pipelineCache->impl_.get() : nullptr;
    const uint64_t psoHash = detail::computePipelineStateHash(desc);

    const char* computeEntryPoint = desc.computeShader.entryPoint;
    const VulkanSpecialization specialization(desc.computeShader.specializationConstants);
    VkPipelineShaderStageCreateInfo stage{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = desc.computeShader.module->impl_->module,
        .pName = computeEntryPoint,
        .pSpecializationInfo = specialization.get(),
    };

    std::vector<VkDescriptorSetAndBindingMappingEXT> bindlessMappings;
    VkShaderDescriptorSetAndBindingMappingInfoEXT bindlessMappingInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
    };
    if (desc.usesBindlessHeap && desc.computeShader.module->impl_->hasDescriptorBindings) {
        const auto defaults = defaultHeapMappings(impl_->descriptorHeapWriter);
        bindlessMappings.assign(defaults.begin(), defaults.end());
        bindlessMappingInfo.mappingCount = static_cast<uint32_t>(bindlessMappings.size());
        bindlessMappingInfo.pMappings = bindlessMappings.data();
        stage.pNext = &bindlessMappingInfo;
    }

    auto owner = createPipelineOwner<detail::ComputePipelineImpl>(*impl_, desc.usesBindlessHeap);
    if (!owner) { return std::unexpected(owner.error()); }
    auto pipelineImpl = std::move(*owner);
    pipelineImpl->psoHash = psoHash;
    pipelineImpl->replayInputSpirv = desc.computeShader.module->impl_->replayInputSpirv;
    pipelineImpl->replayDeviceSpirv = desc.computeShader.module->impl_->replayDeviceSpirv;
    spdlog::info("[ComputeCreatePolicy] backend={} disableOptimization={} pso={:016x}",
        static_cast<uint32_t>(desc.backend), desc.disableOptimization, psoHash);
    if (desc.backend == ComputePipelineBackend::ShaderObject) {
        auto created = createComputeShaderObject(*impl_, desc, *desc.computeShader.module->impl_, *pipelineImpl);
        if (creationStats) { *creationStats = pipelineImpl->creationStats; }
        if (!created) { return std::unexpected(created.error()); }
        return std::unique_ptr<ComputePipeline>(new ComputePipeline(std::move(pipelineImpl)));
    }
    const VkPipelineLayout layout = pipelineImpl->layout;
    VkResult result = VK_SUCCESS;

    VkPipelineCreateFlags2CreateInfo bindlessPipelineFlags{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = (desc.usesBindlessHeap ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT : 0) |
            (desc.indirectBindable ? VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT : 0) |
            (desc.disableOptimization ? VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT : 0) |
            (desc.failOnCompileRequired ? VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT : 0),
    };
    VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = (desc.usesBindlessHeap || desc.indirectBindable || desc.disableOptimization || desc.failOnCompileRequired) ? static_cast<const void*>(&bindlessPipelineFlags) : nullptr,
        .stage = stage,
        .layout = layout,
    };

#if defined(VK_KHR_pipeline_binary)
    if (impl_->logPipelineKeys) {
        VkPipelineBinaryKeyKHR globalKey{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        VkPipelineBinaryKeyKHR pipelineKey{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        VkPipelineCreateInfoKHR keyInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
            .pNext = &pipelineInfo,
        };
        VkResult keyResult = impl_->functions.vkGetPipelineKeyKHR != nullptr
            ? impl_->functions.vkGetPipelineKeyKHR(impl_->device, nullptr, &globalKey)
            : VK_ERROR_EXTENSION_NOT_PRESENT;
        if (keyResult == VK_SUCCESS) {
            keyResult = impl_->functions.vkGetPipelineKeyKHR(impl_->device, &keyInfo, &pipelineKey);
        }
        if (keyResult != VK_SUCCESS || globalKey.keySize == 0 || pipelineKey.keySize == 0 ||
            globalKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR ||
            pipelineKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
            spdlog::error("Pipeline key diagnostic failed: VkResult={}, globalSize={}, pipelineSize={}.",
                static_cast<int>(keyResult), globalKey.keySize, pipelineKey.keySize);
            return makeError(keyResult != VK_SUCCESS ? resultFromVk(keyResult).error() : Error::Failure);
        }
        const auto keyHex = [](const VkPipelineBinaryKeyKHR& key) {
            constexpr char digits[] = "0123456789abcdef";
            std::string text;
            text.reserve(key.keySize * 2);
            for (uint32_t index = 0; index < key.keySize; ++index) {
                text.push_back(digits[key.key[index] >> 4]);
                text.push_back(digits[key.key[index] & 0xf]);
            }
            return text;
        };
        spdlog::info("Vulkan pipeline keys: SPIRV=0x{:016x}, PSO=0x{:016x}, SO={}, global={}, pipeline={}.",
            desc.computeShader.module->impl_->contentHash, psoHash, impl_->capabilities.shaderObject,
            keyHex(globalKey), keyHex(pipelineKey));
    }
#endif

    if (impl_->pipelineExecutableStatistics) {
        if (pipelineInfo.pNext != nullptr) {
            bindlessPipelineFlags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR;
            if (!impl_->pipelineExecutableDirectory.empty()) {
                bindlessPipelineFlags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
            }
        } else {
            pipelineInfo.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            if (!impl_->pipelineExecutableDirectory.empty()) {
                pipelineInfo.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
            }
        }
    }
    VkPipeline& pipeline = pipelineImpl->pipeline;
    if (desc.backend == ComputePipelineBackend::PipelineBinary) {
        result = createComputePipelineBinary(*impl_, desc, pipelineInfo, bindlessPipelineFlags,
            *desc.computeShader.module->impl_, *pipelineImpl);
    } else {
        result = createPipelineWithFeedback(pipelineInfo, pipelineCache, psoHash, "compute",
        desc.computeShader.module->impl_->diagnosticName, computeEntryPoint,
        pipelineImpl->pipelineCacheHit, pipelineImpl->creationStats, [&](const VkComputePipelineCreateInfo& info) {
            return impl_->functions.vkCreateComputePipelines(
                impl_->device,
                pipelineCache != nullptr ? pipelineCache->pipelineCache : VK_NULL_HANDLE,
                1,
                &info,
                nullptr,
                &pipeline);
        });
    }
    if (creationStats != nullptr) { *creationStats = pipelineImpl->creationStats; }
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    if (impl_->pipelineExecutableStatistics && impl_->functions.vkGetPipelineExecutablePropertiesKHR && impl_->functions.vkGetPipelineExecutableStatisticsKHR) {
        // The cache key includes metadata and may hash rewritten OMM SPIR-V.
        // Keep both byte fingerprints to join the caller's binding evidence.
        const auto& shader = *desc.computeShader.module->impl_;
        spdlog::info("[PipelineStatisticsBinding] cacheKey={:016x} inputSpirvFnv1a64={} deviceSpirvFnv1a64={} shader={} entry={}",
            shader.contentHash, shader.inputSpirvFnv1a64, shader.deviceSpirvFnv1a64, shader.diagnosticName, stage.pName);
        VkPipelineInfoKHR info{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
        std::vector<VkPipelineExecutablePropertiesKHR> executables;
        VkResult query = queryExecutableArray(executables, VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
            [&](uint32_t* count, VkPipelineExecutablePropertiesKHR* values) {
                return impl_->functions.vkGetPipelineExecutablePropertiesKHR(impl_->device, &info, count, values);
            });
        if (query != VK_SUCCESS) { spdlog::warn("[PipelineStatistics] properties unavailable: {}", int(query)); }
        for (uint32_t i = 0; query == VK_SUCCESS && i < executables.size(); ++i) {
            VkPipelineExecutableInfoKHR executable{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = i};
            std::vector<VkPipelineExecutableStatisticKHR> stats;
            VkResult statQuery = queryExecutableArray(stats, VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR,
                [&](uint32_t* count, VkPipelineExecutableStatisticKHR* values) {
                    return impl_->functions.vkGetPipelineExecutableStatisticsKHR(impl_->device, &executable, count, values);
                });
            if (statQuery != VK_SUCCESS) { spdlog::warn("[PipelineStatistics] statistics unavailable: {}", int(statQuery)); continue; }
            for (uint32_t j = 0; j < stats.size(); ++j) {
                const auto& stat = stats[j];
                std::string value;
                switch (stat.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: value = stat.value.b32 ? "true" : "false"; break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: value = std::to_string(stat.value.i64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: value = std::to_string(stat.value.u64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: value = std::to_string(stat.value.f64); break;
                default: value = "unavailable"; break;
                }
                spdlog::info("[PipelineStatistics] entry={} spirv={:016x} executable={} subgroup={} {}={} ({})",
                    stage.pName, desc.computeShader.module->impl_->contentHash, executables[i].name, executables[i].subgroupSize,
                    stat.name, value, stat.description);
            }
        }
    }
    captureComputeExecutable(*impl_, pipeline, psoHash, *desc.computeShader.module->impl_, stage.pName);
    pipelineImpl->replayInputSpirv = desc.computeShader.module->impl_->replayInputSpirv;
    pipelineImpl->replayDeviceSpirv = desc.computeShader.module->impl_->replayDeviceSpirv;
    pipelineImpl->psoHash = psoHash;
    return std::unique_ptr<ComputePipeline>(new ComputePipeline(std::move(pipelineImpl)));
}

namespace {

// Both the binary import and export APIs require 16-byte aligned buffers.
struct alignas(16) ShaderBinaryBlock {
    std::array<uint8_t, 16> bytes;
};
using AlignedShaderBinary = std::vector<ShaderBinaryBlock>;
constexpr size_t kMaxShaderBinarySize = 64u * 1024u * 1024u;

uint64_t shaderObjectProgramHash(const GraphicsShaderObjectProgramDesc& desc,
    const std::array<VkShaderCreateInfoEXT, 2>& infos,
    std::span<const VkDescriptorSetAndBindingMappingEXT> mappings)
{
    uint64_t hash = detail::kFnvOffset;
    auto bytes = [&hash](const void* data, size_t size) {
        hash = detail::hashBytes(hash, data, size);
    };
    auto value = [&bytes](uint64_t number) { bytes(&number, sizeof(number)); };
    // Increment when implicit layouts, push ranges or specialization change.
    value(0x534f424a00000001ull);
    value(desc.vertexShader.module->contentHash());
    value(desc.fragmentShader.module->contentHash());
    value(desc.usesBindlessHeap);
    value(desc.bindlessUserPushDataSize);
    for (const auto& info : infos) {
        value(info.flags); value(info.stage); value(info.nextStage);
        const size_t length = std::strlen(info.pName);
        value(length); bytes(info.pName, length);
        // No layouts/push ranges/specialization are currently supplied.
        value(info.setLayoutCount); value(info.pushConstantRangeCount);
        value(info.pNext != nullptr);
    }
    value(mappings.size());
    for (const auto& mapping : mappings) {
        value(mapping.descriptorSet); value(mapping.firstBinding); value(mapping.bindingCount);
        value(mapping.resourceMask); value(mapping.source);
        value(mapping.sourceData.constantOffset.heapOffset);
        value(mapping.sourceData.constantOffset.heapArrayStride);
        value(mapping.sourceData.constantOffset.samplerHeapOffset);
        value(mapping.sourceData.constantOffset.samplerHeapArrayStride);
    }
    return hash;
}

bool exportShaderObjectBinary(detail::DeviceImpl& device, VkShaderEXT shader,
    std::vector<uint8_t>& binary)
{
    if (!device.functions.vkGetShaderBinaryDataEXT) { return false; }
    for (uint32_t attempt = 0; attempt < 3; ++attempt) {
        size_t size = 0;
        VkResult result = device.functions.vkGetShaderBinaryDataEXT(device.device, shader, &size, nullptr);
        if (result != VK_SUCCESS || size == 0 || size > kMaxShaderBinarySize) { return false; }
        AlignedShaderBinary storage((size + 15) / 16);
        result = device.functions.vkGetShaderBinaryDataEXT(device.device, shader, &size, storage.data());
        if (result == VK_INCOMPLETE) { continue; }
        if (result != VK_SUCCESS || size == 0 || size > storage.size() * sizeof(ShaderBinaryBlock)) { return false; }
        const auto* data = reinterpret_cast<const uint8_t*>(storage.data());
        binary.assign(data, data + size);
        return true;
    }
    return false;
}

std::filesystem::path nativeBinaryPath(const ComputePipelineDesc& desc,
    const detail::NativeBinaryCacheData& identity)
{
    if (!desc.nativeBinaryCacheDirectory || !desc.nativeBinaryCacheDirectory[0]) { return {}; }
    const uint64_t compatibilityHash = detail::hashBytes(detail::kFnvOffset,
        identity.compatibilityKey.data(), identity.compatibilityKey.size());
    return std::filesystem::path(desc.nativeBinaryCacheDirectory) /
        fmt::format("{:016x}", compatibilityHash) /
        fmt::format("{:016x}.{}", identity.programHash, identity.kind == 1 ? "computeshaderbin" : "pipelinebin");
}

Result<> createComputeShaderObject(detail::DeviceImpl& device, const ComputePipelineDesc& desc,
    const detail::ShaderModuleImpl& shader, detail::ComputePipelineImpl& owner)
{
    auto& stats = owner.creationStats;
    stats.computeBackend = ComputePipelineBackend::ShaderObject;
    const auto mappings = defaultHeapMappings(device.descriptorHeapWriter);
    const VkShaderDescriptorSetAndBindingMappingInfoEXT mappingInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
        .mappingCount = static_cast<uint32_t>(mappings.size()), .pMappings = mappings.data(),
    };
    const VulkanSpecialization specialization(desc.computeShader.specializationConstants);
    VkShaderCreateInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
        .pNext = desc.usesBindlessHeap && shader.hasDescriptorBindings ? &mappingInfo : nullptr,
        .flags = desc.usesBindlessHeap ? VkShaderCreateFlagsEXT{VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT} : VkShaderCreateFlagsEXT{0},
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
        .codeSize = shader.deviceSpirv.size() * sizeof(uint32_t),
        .pCode = shader.deviceSpirv.data(), .pName = desc.computeShader.entryPoint,
        .pSpecializationInfo = specialization.get(),
    };
    detail::NativeBinaryCacheData identity{.programHash = owner.psoHash, .kind = 1};
    const auto& properties = device.physicalProperties.shaderObject;
    identity.compatibilityKey.assign(std::begin(properties.shaderBinaryUUID), std::end(properties.shaderBinaryUUID));
    const auto* version = reinterpret_cast<const uint8_t*>(&properties.shaderBinaryVersion);
    identity.compatibilityKey.insert(identity.compatibilityKey.end(), version, version + sizeof(properties.shaderBinaryVersion));
    if (!desc.computeShader.specializationConstants.empty()) {
        identity.compatibilityKey = detail::specializationCompatibilityKey(identity.compatibilityKey,
            desc.computeShader.specializationConstants);
    }
    const auto path = nativeBinaryPath(desc, identity);
    auto maybePruneNativeBinaryDir = [&](const std::filesystem::path& savedPath) {
        static std::atomic<uint64_t> saveCounter{0};
        if ((saveCounter.fetch_add(1, std::memory_order_relaxed) & 31u) != 31u) { return; }
        constexpr uint64_t kDefaultMaxNativeBinaryCacheBytes = 512ull * 1024 * 1024;
        uint64_t maxBytes = kDefaultMaxNativeBinaryCacheBytes;
        if (const char* env = std::getenv("METALLIC_NATIVE_BINARY_CACHE_MAX_BYTES"); env && env[0]) {
            uint64_t configured = 0;
            const char* end = env + std::strlen(env);
            const auto parsed = std::from_chars(env, end, configured);
            if (parsed.ec == std::errc{} && parsed.ptr == end) { maxBytes = configured; }
        }
        if (maxBytes != 0 && desc.nativeBinaryCacheDirectory && desc.nativeBinaryCacheDirectory[0]) {
            (void)detail::pruneNativeBinaryCacheDirectory(desc.nativeBinaryCacheDirectory, maxBytes, savedPath);
        }
    };
    auto create = [&](const VkShaderCreateInfoEXT& supplied) {
        const auto begin = std::chrono::steady_clock::now();
        const VkResult result = device.functions.vkCreateShadersEXT(device.device, 1, &supplied, nullptr, &owner.shaderObject);
        stats.nativeCreateTimeNanoseconds += pipelineElapsedNanoseconds(begin);
        if (result != VK_SUCCESS && owner.shaderObject != VK_NULL_HANDLE) {
            device.functions.vkDestroyShaderEXT(device.device, owner.shaderObject, nullptr);
            owner.shaderObject = VK_NULL_HANDLE;
        }
        return result;
    };
    if (!path.empty()) {
        const auto begin = std::chrono::steady_clock::now();
        detail::NativeBinaryCacheData loaded;
        std::string reason;
        const auto load = detail::loadNativeBinaryCacheFile(path, identity, loaded, reason);
        stats.nativeBinaryImportTimeNanoseconds += pipelineElapsedNanoseconds(begin);
        if (load == detail::NativeBinaryCacheLoadStatus::Loaded && loaded.entries.size() == 1) {
            const auto& bytes = loaded.entries[0].data;
            AlignedShaderBinary storage((bytes.size() + 15) / 16);
            std::memcpy(storage.data(), bytes.data(), bytes.size());
            auto binaryInfo = info;
            binaryInfo.pNext = nullptr; // Descriptor mappings are baked into BINARY.
            binaryInfo.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
            binaryInfo.codeSize = bytes.size(); binaryInfo.pCode = storage.data();
            const VkResult result = create(binaryInfo);
            if (result == VK_SUCCESS) {
                stats.nativeBinaryCacheHit = true;
                stats.nativeBinaryPersisted = true;
                stats.nativeBinaryDataSize = bytes.size();
            } else {
                stats.nativeBinaryDriverRejected = true;
                spdlog::warn("[ComputeShaderBinary] Driver rejected {}: {}; rebuilding SPIR-V", path.string(), static_cast<int>(result));
            }
        } else if (load != detail::NativeBinaryCacheLoadStatus::NotFound) {
            spdlog::warn("[ComputeShaderBinary] Ignoring {}: {}", path.string(), reason);
        }
    }
    if (!stats.nativeBinaryCacheHit) {
        const VkResult result = create(info);
        if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
        if (!path.empty()) {
            const auto begin = std::chrono::steady_clock::now();
            auto data = identity;
            data.entries.resize(1);
            std::string reason;
            if (exportShaderObjectBinary(device, owner.shaderObject, data.entries[0].data)) {
                stats.nativeBinaryDataSize = data.entries[0].data.size();
                {
                    std::lock_guard saveLock(device.shaderObjectCacheMutexes[owner.psoHash % device.shaderObjectCacheMutexes.size()]);
                    stats.nativeBinaryPersisted = detail::saveNativeBinaryCacheFile(path, data, reason);
                }
                if (stats.nativeBinaryPersisted) { maybePruneNativeBinaryDir(path); }
            }
            stats.nativeBinaryExportTimeNanoseconds = pipelineElapsedNanoseconds(begin);
            if (!stats.nativeBinaryPersisted) { spdlog::warn("[ComputeShaderBinary] Export unavailable for {}: {}", path.string(), reason); }
        }
    }
    spdlog::info("[ComputeShaderBinary] pso={:016x} binaryHit={} persisted={} bytes={} nativeMs={:.3f}",
        owner.psoHash, stats.nativeBinaryCacheHit, stats.nativeBinaryPersisted, stats.nativeBinaryDataSize,
        static_cast<double>(stats.nativeCreateTimeNanoseconds) / 1'000'000.0);
    vulkan::toolingHooks().shaderBinary(shader.deviceSpirv.data(), shader.deviceSpirv.size() * sizeof(uint32_t));
    return {};
}

#if defined(VK_KHR_pipeline_binary)
struct PipelineBinaryHandles {
    detail::DeviceImpl& device;
    std::vector<VkPipelineBinaryKHR> handles;
    ~PipelineBinaryHandles()
    {
        for (auto handle : handles) {
            if (handle != VK_NULL_HANDLE) { device.functions.vkDestroyPipelineBinaryKHR(device.device, handle, nullptr); }
        }
    }
};

VkResult obtainPipelineBinaries(detail::DeviceImpl& device, const VkPipelineBinaryCreateInfoKHR& info,
    PipelineBinaryHandles& binaries)
{
    VkPipelineBinaryHandlesInfoKHR output{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    VkResult result = device.functions.vkCreatePipelineBinariesKHR(device.device, &info, nullptr, &output);
    if (result != VK_SUCCESS || output.pipelineBinaryCount == 0 || output.pipelineBinaryCount > 64) {
        return result == VK_SUCCESS ? VK_ERROR_UNKNOWN : result;
    }
    binaries.handles.resize(output.pipelineBinaryCount, VK_NULL_HANDLE);
    output.pPipelineBinaries = binaries.handles.data();
    return device.functions.vkCreatePipelineBinariesKHR(device.device, &info, nullptr, &output);
}
#endif

VkResult createComputePipelineBinary(detail::DeviceImpl& device, const ComputePipelineDesc& desc,
    const VkComputePipelineCreateInfo& suppliedInfo, VkPipelineCreateFlags2CreateInfo flags,
    const detail::ShaderModuleImpl& shader, detail::ComputePipelineImpl& owner)
{
#if defined(VK_KHR_pipeline_binary)
    // flags2 overrides the legacy flags member. Preserve diagnostics requested
    // through that member before normalizing this experiment to flags2.
    flags.flags |= suppliedInfo.flags;
    flags.pNext = nullptr;
    VkComputePipelineCreateInfo info = suppliedInfo;
    info.pNext = &flags;
    VkPipelineBinaryKeyKHR globalKey{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    VkResult result = device.functions.vkGetPipelineKeyKHR(device.device, nullptr, &globalKey);
    if (result != VK_SUCCESS || globalKey.keySize == 0 || globalKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
        return result == VK_SUCCESS ? VK_ERROR_UNKNOWN : result;
    }
    VkPipelineBinaryKeyKHR pipelineKey{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    const VkPipelineCreateInfoKHR keyInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR, .pNext = &info};
    result = device.functions.vkGetPipelineKeyKHR(device.device, &keyInfo, &pipelineKey);
    if (result != VK_SUCCESS || pipelineKey.keySize == 0 || pipelineKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
        return result == VK_SUCCESS ? VK_ERROR_UNKNOWN : result;
    }
    detail::NativeBinaryCacheData identity{.compatibilityKey = {globalKey.key, globalKey.key + globalKey.keySize},
        .programHash = owner.psoHash, .kind = 2};
    // Driver keys cover the complete effective creation state, including
    // optional statistics flags and descriptor mapping ABI.
    identity.compatibilityKey.insert(identity.compatibilityKey.end(), pipelineKey.key, pipelineKey.key + pipelineKey.keySize);
    if (!desc.computeShader.specializationConstants.empty()) {
        identity.compatibilityKey = detail::specializationCompatibilityKey(identity.compatibilityKey,
            desc.computeShader.specializationConstants);
    }
    const auto path = nativeBinaryPath(desc, identity);
    PipelineCreationStats binaryStats{.computeBackend = ComputePipelineBackend::PipelineBinary};
    auto create = [&](VkComputePipelineCreateInfo info, const char* kind) {
        PipelineCreationStats measured;
        bool ignoredHit = false;
        const VkResult created = createPipelineWithFeedback(info, nullptr, owner.psoHash, kind,
            shader.diagnosticName, desc.computeShader.entryPoint, ignoredHit, measured,
            [&](const VkComputePipelineCreateInfo& nativeInfo) {
                return device.functions.vkCreateComputePipelines(device.device, VK_NULL_HANDLE, 1,
                    &nativeInfo, nullptr, &owner.pipeline);
            });
        binaryStats.nativeCreateTimeNanoseconds += measured.nativeCreateTimeNanoseconds;
        binaryStats.driverDurationNanoseconds = measured.driverDurationNanoseconds;
        binaryStats.feedbackValid = measured.feedbackValid;
        if (created != VK_SUCCESS && owner.pipeline != VK_NULL_HANDLE) {
            device.functions.vkDestroyPipeline(device.device, owner.pipeline, nullptr);
            owner.pipeline = VK_NULL_HANDLE;
        }
        return created;
    };
    if (!path.empty()) {
        const auto begin = std::chrono::steady_clock::now();
        detail::NativeBinaryCacheData loaded;
        std::string reason;
        const auto load = detail::loadNativeBinaryCacheFile(path, identity, loaded, reason);
        if (load == detail::NativeBinaryCacheLoadStatus::Loaded) {
            std::vector<VkPipelineBinaryKeyKHR> keys;
            std::vector<VkPipelineBinaryDataKHR> data;
            bool valid = true;
            for (const auto& entry : loaded.entries) {
                if (entry.key.empty() || entry.key.size() > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) { valid = false; break; }
                VkPipelineBinaryKeyKHR key{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
                    .keySize = static_cast<uint32_t>(entry.key.size())};
                std::copy(entry.key.begin(), entry.key.end(), key.key);
                keys.push_back(key);
                data.push_back({.dataSize = entry.data.size(), .pData = const_cast<uint8_t*>(entry.data.data())});
            }
            PipelineBinaryHandles binaries{device};
            if (valid) {
                const VkPipelineBinaryKeysAndDataKHR keyData{.binaryCount = static_cast<uint32_t>(keys.size()),
                    .pPipelineBinaryKeys = keys.data(), .pPipelineBinaryData = data.data()};
                const VkPipelineBinaryCreateInfoKHR importInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
                    .pKeysAndDataInfo = &keyData};
                result = obtainPipelineBinaries(device, importInfo, binaries);
                binaryStats.nativeBinaryImportTimeNanoseconds = pipelineElapsedNanoseconds(begin);
                if (result == VK_SUCCESS) {
                    const VkPipelineBinaryInfoKHR binaryInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
                        .pNext = &flags, .binaryCount = static_cast<uint32_t>(binaries.handles.size()),
                        .pPipelineBinaries = binaries.handles.data()};
                    info.pNext = &binaryInfo;
                    result = create(info, "compute-binary-import");
                    info.pNext = &flags;
                    if (result == VK_SUCCESS) {
                        binaryStats.nativeBinaryCacheHit = true;
                        binaryStats.nativeBinaryPersisted = true;
                        for (const auto& entry : loaded.entries) { binaryStats.nativeBinaryDataSize += entry.data.size(); }
                        // Preserve valid driver-duration feedback while keeping
                        // native-binary hits separate from VkPipelineCache hits.
                    }
                }
                if (result != VK_SUCCESS) { binaryStats.nativeBinaryDriverRejected = true; }
            } else { spdlog::warn("[ComputePipelineBinary] Invalid key sizes in {}", path.string()); }
        } else if (load != detail::NativeBinaryCacheLoadStatus::NotFound) {
            spdlog::warn("[ComputePipelineBinary] Ignoring {}: {}", path.string(), reason);
        }
        if (!binaryStats.nativeBinaryImportTimeNanoseconds) {
            binaryStats.nativeBinaryImportTimeNanoseconds = pipelineElapsedNanoseconds(begin);
        }
    }
    if (!binaryStats.nativeBinaryCacheHit) {
        if (!path.empty()) { flags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR; }
        result = create(info, "compute-binary-source");
        if (result == VK_SUCCESS && !path.empty()) {
            const auto begin = std::chrono::steady_clock::now();
            PipelineBinaryHandles binaries{device};
            const VkPipelineBinaryCreateInfoKHR exportInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
                .pipeline = owner.pipeline};
            const VkResult exported = obtainPipelineBinaries(device, exportInfo, binaries);
            auto saved = identity;
            std::string reason;
            bool valid = exported == VK_SUCCESS;
            for (auto handle : binaries.handles) {
                if (!valid) { break; }
                const VkPipelineBinaryDataInfoKHR query{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
                    .pipelineBinary = handle};
                VkPipelineBinaryKeyKHR key{.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
                size_t size = 0;
                VkResult queried = device.functions.vkGetPipelineBinaryDataKHR(device.device, &query, &key, &size, nullptr);
                if (queried != VK_SUCCESS || !size || size > kMaxShaderBinarySize || !key.keySize ||
                    key.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) { valid = false; break; }
                detail::NativeBinaryCacheEntry entry;
                entry.data.resize(size);
                queried = device.functions.vkGetPipelineBinaryDataKHR(device.device, &query, &key, &size, entry.data.data());
                if (queried != VK_SUCCESS || size > entry.data.size()) { valid = false; break; }
                entry.data.resize(size); entry.key.assign(key.key, key.key + key.keySize);
                binaryStats.nativeBinaryDataSize += size;
                saved.entries.push_back(std::move(entry));
            }
            if (valid) {
                {
                    std::lock_guard saveLock(device.shaderObjectCacheMutexes[owner.psoHash % device.shaderObjectCacheMutexes.size()]);
                    binaryStats.nativeBinaryPersisted = detail::saveNativeBinaryCacheFile(path, saved, reason);
                }
                if (binaryStats.nativeBinaryPersisted) {
                    static std::atomic<uint64_t> saveCounter{0};
                    if ((saveCounter.fetch_add(1, std::memory_order_relaxed) & 31u) == 31u) {
                        constexpr uint64_t kDefaultMaxNativeBinaryCacheBytes = 512ull * 1024 * 1024;
                        uint64_t maxBytes = kDefaultMaxNativeBinaryCacheBytes;
                        if (const char* env = std::getenv("METALLIC_NATIVE_BINARY_CACHE_MAX_BYTES"); env && env[0]) {
                            uint64_t configured = 0;
                            const char* end = env + std::strlen(env);
                            const auto parsed = std::from_chars(env, end, configured);
                            if (parsed.ec == std::errc{} && parsed.ptr == end) { maxBytes = configured; }
                        }
                        if (maxBytes != 0 && desc.nativeBinaryCacheDirectory && desc.nativeBinaryCacheDirectory[0]) {
                            (void)detail::pruneNativeBinaryCacheDirectory(desc.nativeBinaryCacheDirectory, maxBytes, path);
                        }
                    }
                }
            }
            const VkReleaseCapturedPipelineDataInfoKHR release{
                .sType = VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR, .pipeline = owner.pipeline};
            const VkResult released = device.functions.vkReleaseCapturedPipelineDataKHR(device.device, &release, nullptr);
            binaryStats.nativeBinaryExportTimeNanoseconds = pipelineElapsedNanoseconds(begin);
            if (!binaryStats.nativeBinaryPersisted || released != VK_SUCCESS) {
                spdlog::warn("[ComputePipelineBinary] Export={} release={} path={} reason={}",
                    binaryStats.nativeBinaryPersisted, static_cast<int>(released), path.string(), reason);
            }
        }
    }
    owner.creationStats = binaryStats;
    spdlog::info("[ComputePipelineBinary] pso={:016x} binaryHit={} persisted={} bytes={} importMs={:.3f} exportMs={:.3f}",
        owner.psoHash, binaryStats.nativeBinaryCacheHit, binaryStats.nativeBinaryPersisted, binaryStats.nativeBinaryDataSize,
        static_cast<double>(binaryStats.nativeBinaryImportTimeNanoseconds) / 1'000'000.0,
        static_cast<double>(binaryStats.nativeBinaryExportTimeNanoseconds) / 1'000'000.0);
    return result;
#else
    return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
}

} // namespace

Result<std::unique_ptr<GraphicsShaderObjectProgram>> Device::createGraphicsShaderObjectProgram(
    const GraphicsShaderObjectProgramDesc& desc)
{
    if (!desc.vertexShader.specializationConstants.empty() || !desc.fragmentShader.specializationConstants.empty()) {
        return makeError(Error::InvalidArgument);
    }
    if (!validShaderStage(desc.vertexShader) || !validShaderStage(desc.fragmentShader)) {
        return makeError(Error::InvalidArgument);
    }

    if (desc.indirectBindable && !supportsIndirectBinding(*impl_,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, IndirectBinding::ShaderObject)) {
        return makeError(Error::Unsupported);
    }
    if (!impl_->capabilities.shaderObject) {
        return makeError(Error::Unsupported);
    }
    if ((desc.bindlessUserPushDataSize & 3u) != 0u ||
        (!desc.usesBindlessHeap && desc.bindlessUserPushDataSize != 0u)) {
        return makeError(Error::InvalidArgument);
    }
    if (desc.usesBindlessHeap) {
        if (!impl_->capabilities.bindlessDescriptorHeap) {
            return makeError(Error::Unsupported);
        }
        const VkDeviceSize requiredPushDataSize =
            desc.bindlessUserPushDataSize;
        if (impl_->descriptorHeapWriter.maxPushDataSize() < requiredPushDataSize) {
            return makeError(Error::Unsupported);
        }
        for (const ShaderStageDesc* stage : {&desc.vertexShader, &desc.fragmentShader}) {
            if (auto pushCheck = validateBindlessStagePushData(
                    *stage->module->impl_, stage->entryPoint, desc.bindlessUserPushDataSize, "graphics-shader-object");
                !pushCheck) {
                return std::unexpected(pushCheck.error());
            }
        }
    }

    std::array<VkDescriptorSetAndBindingMappingEXT, 3> bindlessMappings{};
    VkShaderDescriptorSetAndBindingMappingInfoEXT bindlessMappingInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
    };
    if (desc.usesBindlessHeap) {
        bindlessMappings = defaultHeapMappings(impl_->descriptorHeapWriter);
        bindlessMappingInfo.mappingCount = static_cast<uint32_t>(bindlessMappings.size());
        bindlessMappingInfo.pMappings = bindlessMappings.data();
    }

    const auto& vertex = *desc.vertexShader.module->impl_;
    const auto& fragment = *desc.fragmentShader.module->impl_;
    const VkShaderCreateFlagsEXT shaderFlags =
        VK_SHADER_CREATE_LINK_STAGE_BIT_EXT |
        (desc.usesBindlessHeap ? VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT : 0) |
        (desc.indirectBindable ? VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT : 0);
    std::array<VkShaderCreateInfoEXT, 2> shaderInfos{
        VkShaderCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
            .pNext = desc.usesBindlessHeap && vertex.hasDescriptorBindings
                ? static_cast<const void*>(&bindlessMappingInfo) : nullptr,
            .flags = shaderFlags,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .nextStage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
            .codeSize = static_cast<size_t>(vertex.deviceSpirv.size() * sizeof(uint32_t)),
            .pCode = vertex.deviceSpirv.data(),
            .pName = desc.vertexShader.entryPoint,
        },
        VkShaderCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
            .pNext = desc.usesBindlessHeap && fragment.hasDescriptorBindings
                ? static_cast<const void*>(&bindlessMappingInfo) : nullptr,
            .flags = shaderFlags,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .nextStage = 0,
            .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
            .codeSize = static_cast<size_t>(fragment.deviceSpirv.size() * sizeof(uint32_t)),
            .pCode = fragment.deviceSpirv.data(),
            .pName = desc.fragmentShader.entryPoint,
        },
    };

    std::array<VkShaderEXT, 2> shaders{
        VK_NULL_HANDLE,
        VK_NULL_HANDLE,
    };
    ShaderObjectCacheStats stats;
    stats.programHash = shaderObjectProgramHash(desc, shaderInfos,
        desc.usesBindlessHeap ? std::span<const VkDescriptorSetAndBindingMappingEXT>(bindlessMappings) :
            std::span<const VkDescriptorSetAndBindingMappingEXT>{});
    detail::ShaderObjectCacheFileIdentity identity{.binaryVersion = impl_->physicalProperties.shaderObject.shaderBinaryVersion,
        .programHash = stats.programHash};
    std::copy_n(impl_->physicalProperties.shaderObject.shaderBinaryUUID, identity.binaryUUID.size(), identity.binaryUUID.begin());
    std::filesystem::path cachePath;
    std::unique_lock<std::mutex> cacheLock;
    if (desc.binaryCacheDirectory && desc.binaryCacheDirectory[0]) {
        std::string uuid;
        for (const uint8_t byte : identity.binaryUUID) { uuid += fmt::format("{:02x}", byte); }
        cachePath = std::filesystem::path(desc.binaryCacheDirectory) / uuid /
            fmt::format("{:016x}.shaderbin", stats.programHash);
        cacheLock = std::unique_lock(impl_->shaderObjectCacheMutexes[stats.programHash % impl_->shaderObjectCacheMutexes.size()]);
    }
    auto destroyShaders = [&] {
        for (VkShaderEXT shader : shaders) {
            if (shader != VK_NULL_HANDLE) {
                impl_->functions.vkDestroyShaderEXT(impl_->device, shader, nullptr);
            }
        }
        shaders.fill(VK_NULL_HANDLE);
    };
    auto createShaders = [&](const auto& infos) {
        const auto begin = std::chrono::steady_clock::now();
        const VkResult result = impl_->functions.vkCreateShadersEXT(impl_->device,
            static_cast<uint32_t>(infos.size()), infos.data(), nullptr, shaders.data());
        stats.creationTimeNanoseconds += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
        return result;
    };
    if (!cachePath.empty()) {
        detail::ShaderObjectCacheFileData cached;
        std::string reason;
        const auto status = detail::loadShaderObjectCacheFile(cachePath, identity, cached, reason);
        stats.loadStatus = static_cast<PipelineCacheLoadStatus>(status);
        if (status == detail::ShaderObjectCacheFileLoadStatus::Loaded) {
            auto binaryInfos = shaderInfos;
            std::array<AlignedShaderBinary, 2> storage;
            for (size_t i = 0; i < storage.size(); ++i) {
                storage[i].resize((cached.binaries[i].size() + 15) / 16);
                std::memcpy(storage[i].data(), cached.binaries[i].data(), cached.binaries[i].size());
                binaryInfos[i].codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
                binaryInfos[i].codeSize = cached.binaries[i].size();
                binaryInfos[i].pCode = storage[i].data();
                // Descriptor mappings are baked into the exported binary.
                binaryInfos[i].pNext = nullptr;
            }
            const VkResult result = createShaders(binaryInfos);
            if (result == VK_SUCCESS) {
                stats.binaryCacheHit = true;
                stats.persisted = true;
                stats.binaryDataSize = cached.binaries[0].size() + cached.binaries[1].size();
            } else {
                destroyShaders();
                stats.driverRejected = true;
                spdlog::warn("[ShaderObjectCache] Driver rejected {} (VkResult {}); rebuilding from SPIR-V", cachePath.string(), static_cast<int>(result));
            }
        } else if (status != detail::ShaderObjectCacheFileLoadStatus::NotFound) {
            spdlog::warn("[ShaderObjectCache] Ignoring {}: {}", cachePath.string(), reason);
        }
    }
    if (!stats.binaryCacheHit) {
        const VkResult result = createShaders(shaderInfos);
        if (result != VK_SUCCESS) {
            destroyShaders();
            return std::unexpected(resultFromVk(result).error());
        }
        if (!cachePath.empty()) {
            detail::ShaderObjectCacheFileData data;
            if (exportShaderObjectBinary(*impl_, shaders[0], data.binaries[0]) &&
                exportShaderObjectBinary(*impl_, shaders[1], data.binaries[1])) {
                stats.binaryDataSize = data.binaries[0].size() + data.binaries[1].size();
                std::string reason;
                stats.persisted = detail::saveShaderObjectCacheFile(cachePath, identity, data, reason);
                if (!stats.persisted) { spdlog::warn("[ShaderObjectCache] Could not save {}: {}", cachePath.string(), reason); }
            } else {
                spdlog::warn("[ShaderObjectCache] Could not export both stages for {}; current shader remains usable", cachePath.string());
            }
        }
    }
    vulkan::toolingHooks().shaderBinary(vertex.deviceSpirv.data(), vertex.deviceSpirv.size() * sizeof(uint32_t));
    vulkan::toolingHooks().shaderBinary(fragment.deviceSpirv.data(), fragment.deviceSpirv.size() * sizeof(uint32_t));

    auto programImpl = std::make_unique<detail::GraphicsShaderObjectProgramImpl>();
    programImpl->device = impl_.get();
    programImpl->vertexShader = shaders[0];
    programImpl->fragmentShader = shaders[1];
    programImpl->usesBindlessHeap = desc.usesBindlessHeap;
    programImpl->cacheStats = stats;
    programImpl->binaryCacheFilePath = cachePath.string();
    return std::unique_ptr<GraphicsShaderObjectProgram>(new GraphicsShaderObjectProgram(std::move(programImpl)));
}


namespace detail {

Result<> createCachedGraphicsPipelineImpl(PipelineCacheImpl& impl, const VkGraphicsPipelineCreateInfo& info,
    uint64_t stateHash, VkPipeline& pipeline)
{
    VkPipeline candidate = VK_NULL_HANDLE;
    bool metadataHit = false;
    PipelineCreationStats creationStats;
    const char* entry = info.stageCount != 0 && info.pStages != nullptr ? info.pStages[0].pName : nullptr;
    const VkResult result = createPipelineWithFeedback(info, &impl, stateHash, "external-graphics",
        "<external>", entry, metadataHit, creationStats, [&](const VkGraphicsPipelineCreateInfo& suppliedInfo) {
            return impl.device->functions.vkCreateGraphicsPipelines(
                impl.device->device, impl.pipelineCache, 1, &suppliedInfo, nullptr, &candidate);
        });
    if (result != VK_SUCCESS) {
        if (candidate) { impl.device->functions.vkDestroyPipeline(impl.device->device, candidate, nullptr); }
        return resultFromVk(result);
    }
    pipeline = candidate;
    return {};
}

} // namespace detail

} // namespace metallic::render
