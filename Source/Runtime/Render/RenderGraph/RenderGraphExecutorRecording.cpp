#include "Runtime/Render/RenderGraph/RenderGraphExecutorInternal.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/RenderGraph/RenderGraphGPULabels.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace metallic::render {

using namespace detail;

size_t RenderGraphExecutor::Impl::queueContextIndex(QueueType type)
{
    switch (type) {
    case QueueType::Graphics:
        return 0;
    case QueueType::Compute:
        return 1;
    case QueueType::Copy:
        return 2;
    }

    return 0;
}

Result<> RenderGraphExecutor::Impl::waitForSubmittedWork(uint64_t timeoutNanoseconds)
{
    if (hasResourceAliases() && std::any_of(externalCompletions.begin(),
            externalCompletions.end(), [](const auto& point) { return point.isCancelled(); })) {
        isCompiled = false;
    }
    profiling::CPUPhase phase("drain.externalWait");
    const auto begin = std::chrono::steady_clock::now();
    auto remaining = [&]() {
        if (timeoutNanoseconds == UINT64_MAX) { return UINT64_MAX; }
        const auto elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - begin).count());
        return timeoutNanoseconds - std::min(timeoutNanoseconds, elapsed);
    };
    for (const GPUCompletionPoint& completion : externalCompletions) {
        Result<> result = completion.wait(remaining());
        if (!result) { return result; }
    }
    externalCompletions.clear();
    phase.next("drain.slotWait");
    for (const auto& slot : submissionSlots) {
        Result<> result = slot->frame.wait(remaining());
        if (!result) { return result; }
    }
    // Descriptor heap reserved ranges remain associated with executable
    // command buffers even after GPU completion. Drop completed recordings
    // before recompile/scene refresh can recycle their heap addresses.
    phase.next("drain.releaseCommands");
    for (const auto& slot : submissionSlots) {
        slot->commandBuffers.clear();
        for (auto& contexts : slot->recordingContexts) {
            for (auto& context : contexts) {
                auto result = context->reset();
                if (!result) { return result; }
            }
        }
    }
    hasSubmittedWork = false;
    // Also flush the last frames at shutdown/recompile; no additional wait
    // is introduced beyond the caller's existing completion wait above.
    phase.next("drain.resolveTimings");
    (void)resolveGpuTimings();
    // Completion alone does not release retained scene/stream owners. A
    // graph switch must retire them before allocating the replacement graph,
    // rather than waiting for begin() on a slot the new graph may never reach.
    phase.next("drain.releaseResources");
    for (const auto& slot : submissionSlots) {
        Result<> result = slot->frame.reset();
        if (!result) { return result; }
    }
    // Release per-frame provider/temporal publication owners (e.g. retired
    // MeshletStreamRuntime / ScenePathTraceResources) once submitted work is
    // drained so same-graph scene refreshes do not retain the old stream.
    clearFrameTransientState();
    // Host completion proves GPU work retired, NOT that prior writes are
    // visible to other queues. Prune active entries while preserving
    // cross-queue writer/layout visibility and #60 queue ownership frontiers.
    crossFrameTracker.pruneCompleted();
    versionPoolDeferredReleases.collect();
    return {};
}

uint32_t RenderGraphExecutor::Impl::timingQueueIndex() const
{
    const auto type = recordingQueue ? recordingQueue->type() : QueueType::Graphics;
    return type == QueueType::Compute ? 1u : type == QueueType::Copy ? 2u : 0u;
}

void RenderGraphExecutor::Impl::initializeGpuTiming(Device& graphDevice)
{
    profilingGeneration = nextProfilingGeneration.fetch_add(1, std::memory_order_relaxed);
    gpuTimingSlots = {};
    completedGpuExecutionStats.clear();
    activeGpuTimingSlot = nullptr;
    nextGpuTimingSlot = 0;
    activeGpuTimingValid = false;
    if (executionList.empty() || !graphDevice.capabilities().timestampQueries) { return; }
    // Every node can record up to 256 nested profile sections (512 timestamp queries).
    // Reserve full per-node section capacity across all nodes so multi-arm graphs
    // (such as multi-light VSM profiling matrices) do not exhaust a single shared
    // sequential query pool while keeping the 256-section per-node limit intact.
    // Only written intervals are resolved; unused reserved queries stay unwritten.
    const uint64_t perSlot = (executionList.size() + 1ull) * 2ull + 512ull * executionList.size();
    if (perSlot * kGPUTimingSlotCount > UINT32_MAX) { return; }
    constexpr std::array types{QueueType::Graphics, QueueType::Compute, QueueType::Copy};
    // A pool belongs to one completion generation. Separate native pools
    // keep host reset independent of commands using another frame's slots.
    for (auto& slot : gpuTimingSlots) {
        slot.queryCount = uint32_t(perSlot);
        for (uint32_t i = 0; i < types.size(); ++i) {
            auto* queue = graphDevice.getQueue(types[i]);
            if (!queue || queue->timestampValidBits() == 0) { continue; }
            const auto result = graphDevice.createTimestampQueryPool(*queue,
                {.queryCount = uint32_t(perSlot)}).transform([&](auto rhiValue) { slot.queryPools[i] = std::move(rhiValue); });
            if (!result) { slot.queryPools[i].reset(); }
        }
    }
}

RenderGraphExecutor::Impl::TimerRef RenderGraphExecutor::Impl::beginInterval(CommandBuffer& commands)
{
    if (!activeGpuTimingSlot || !activeGpuTimingValid) { return {}; }
    auto& slot = *activeGpuTimingSlot;
    const uint32_t queue = timingQueueIndex();
    auto* pool = slot.queryPools[queue].get();
    if (!pool) { return {}; }
    auto& used = slot.used[queue];
    if (used + 2 > slot.queryCount) { lastExecutionStats.profilingOverflow = true; return {}; }
    TimerRef timer{queue, used};
    used += 2;
    if (!commands.writeTimestamp(*pool, slot.firstQuery + timer.begin, PipelineStageBits::BottomOfPipe)) {
        activeGpuTimingValid = false; return {};
    }
    return timer;
}

void RenderGraphExecutor::Impl::endInterval(CommandBuffer& commands, TimerRef timer)
{
    if (!activeGpuTimingSlot || !activeGpuTimingValid || timer.queue == UINT32_MAX) { return; }
    if (!commands.writeTimestamp(*activeGpuTimingSlot->queryPools[timer.queue],
        activeGpuTimingSlot->firstQuery + timer.begin + 1, PipelineStageBits::BottomOfPipe)) {
        activeGpuTimingValid = false;
    }
}

Result<> RenderGraphExecutor::Impl::resolveGpuTimings()
{
    std::array<GPUTimingSlot*, kGPUTimingSlotCount> ordered;
    for (size_t i = 0; i < ordered.size(); ++i) { ordered[i] = &gpuTimingSlots[i]; }
    std::sort(ordered.begin(), ordered.end(), [](const auto* a, const auto* b) { return a->stats.executionId < b->stats.executionId; });
    for (auto* entry : ordered) {
        auto& slot = *entry;
        if (!slot.pending) { continue; }
        if (slot.completion.isCancelled()) {
            slot.pending = false; slot.stats = {}; slot.profile = {}; continue;
        }
        if (!slot.completion.valid() || !slot.completion.isComplete()) { break; }
        std::array<std::vector<TimestampQueryResult>, 3> values;
        bool ready = true;
        for (uint32_t q = 0; q < values.size(); ++q) {
            if (!slot.used[q]) { continue; }
            values[q].resize(slot.used[q]);
            const auto result = slot.queryPools[q]->readResults(slot.firstQuery, {values[q].data(), slot.used[q]});
            if (!result) { return result; }
        }
        const auto intervalReady = [&](TimerRef timer) {
            return timer.queue == UINT32_MAX ||
                (values[timer.queue][timer.begin].available && values[timer.queue][timer.begin + 1].available);
        };
        ready &= intervalReady(slot.frameTimer);
        for (auto timer : slot.nodeTimers) { ready &= intervalReady(timer); }
        for (const auto& sections : slot.sectionTimers) {
            for (auto timer : sections) { ready &= intervalReady(timer); }
        }
        if (!ready) { break; }
        slot.stats.gpuTimingIntervalsUsed = {};
        const auto resolve = [&](TimerRef timer, double& ms, bool& available) {
            if (timer.queue == UINT32_MAX) { return; }
            const auto& data = values[timer.queue];
            ms = slot.queryPools[timer.queue]->durationMilliseconds(data[timer.begin].value, data[timer.begin + 1].value);
            available = true;
            if (timer.queue < slot.stats.gpuTimingIntervalsUsed.size()) {
                ++slot.stats.gpuTimingIntervalsUsed[timer.queue];
            }
        };
        resolve(slot.frameTimer, slot.stats.gpuMilliseconds, slot.stats.gpuTimingAvailable);
        for (size_t n = 0; n < slot.stats.nodes.size(); ++n) {
            auto& node = slot.stats.nodes[n];
            resolve(slot.nodeTimers[n], node.gpuMilliseconds, node.gpuTimingAvailable);
            for (size_t i = 0; i < node.sections.size(); ++i) {
                resolve(slot.sectionTimers[n][i], node.sections[i].gpuMilliseconds, node.sections[i].gpuTimingAvailable);
            }
        }
        // Preserve the existing Tracy graphics envelope; never mix queue clocks
        // or misrepresent concurrent compute intervals as serialized graphics zones.
        if (slot.frameTimer.queue == 0 && std::all_of(slot.nodeTimers.begin(), slot.nodeTimers.end(),
            [](auto timer) { return timer.queue == 0; })) {
            std::vector<TimestampQueryResult> tracy{values[0][slot.frameTimer.begin], values[0][slot.frameTimer.begin + 1]};
            for (auto timer : slot.nodeTimers) {
                tracy.push_back(values[0][timer.begin]); tracy.push_back(values[0][timer.begin + 1]);
            }
            tracyGpuProfiler.publish(slot.profile, tracy, device->capabilities().timestampPeriodNanoseconds);
        }
        if (auto* trace = profiling::CPUPhaseTrace::active;
            trace && trace->gpuSpans.size() < profiling::CPUPhaseTrace::kMaxFrames && slot.frameTimer.queue == 0) {
            GPUClockCalibration calibration;
            const auto before = profiling::CPUPhaseTrace::Clock::now();
            const auto* queue = device->getQueue(QueueType::Graphics);
            const auto calibrated = queue ? queue->calibrateTimestamps().transform([&](auto rhiValue) { calibration = std::move(rhiValue); }) : makeError(Error::Unsupported);
            const auto after = profiling::CPUPhaseTrace::Clock::now();
            if (calibrated) {
                trace->gpuSpans.push_back({slot.stats.executionId, values[0][slot.frameTimer.begin].value, values[0][slot.frameTimer.begin + 1].value,
                    calibration.gpuTimestamp, device->capabilities().timestampPeriodNanoseconds,
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(before + (after - before) / 2 - trace->origin).count()),
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(after - before).count()), calibration.maxDeviationNanoseconds});
            }
        }
        slot.profile = {};
        completedGpuExecutionStats.push_back(std::move(slot.stats));
        slot.stats = {}; slot.pending = false;
    }
    return {};
}

void RenderGraphExecutor::Impl::beginGpuTiming(CommandBuffer& commands)
{
    activeGpuTimingSlot = nullptr; activeGpuTimingValid = false;
    // Raw external recording exposes no GPU completion. Queue acceptance
    // and query availability cannot distinguish an unexecuted reset from
    // a previous query generation, so retain CPU scopes without timestamps.
    if (!metallic::render::RenderFrameContext::from(commands) ||
        !metallic::render::RenderFrameContext::from(commands)->completion().valid()) { return; }
    const auto resolved = resolveGpuTimings();
    if (!resolved) { return; }
    bool hasGraphicsPool = false;
    for (uint32_t offset = 0; offset < kGPUTimingSlotCount; ++offset) {
        const uint32_t index = (nextGpuTimingSlot + offset) % kGPUTimingSlotCount;
        auto& slot = gpuTimingSlots[index];
        hasGraphicsPool |= slot.queryPools[0] != nullptr;
        // Invalid samples can still belong to accepted GPU work. Pending
        // only describes result collection, never permission to reset.
        if (slot.pending || !slot.completion.isComplete() || !slot.queryPools[0]) { continue; }
        slot.stats = {}; slot.profile = {}; slot.used = {};
        slot.nodeTimers.clear(); slot.sectionTimers.clear();
        activeGpuTimingSlot = &slot; activeGpuTimingValid = true;
        slot.completion = metallic::render::RenderFrameContext::from(commands)->completion();
        // Reuse only after the previous completion generation has retired.
        // Host reset allows transfer timestamps without a graphics dependency.
        for (const auto& pool : slot.queryPools) {
            if (pool && !pool->reset(slot.firstQuery, slot.queryCount)) {
                activeGpuTimingValid = false;
            }
        }
        slot.frameTimer = beginInterval(commands);
        if (auto* queue = device->getQueue(QueueType::Graphics)) { tracyGpuProfiler.beginFrame(*queue, slot.profile); }
        nextGpuTimingSlot = (index + 1) % kGPUTimingSlotCount;
        return;
    }
    if (hasGraphicsPool) {
        lastExecutionStats.profilingOverflow = true;
        spdlog::warn(
            "[RenderGraph] All {} GPU timing slots are busy; omitting GPU timestamps for execution {}",
            kGPUTimingSlotCount,
            lastExecutionStats.executionId);
    }
}

void RenderGraphExecutor::Impl::finishGpuTiming(CommandBuffer& commands, bool completed)
{
    if (!activeGpuTimingSlot) { return; }
    endInterval(commands, activeGpuTimingSlot->frameTimer);
    tracyGpuProfiler.endFrame(activeGpuTimingSlot->profile);
    if (completed && activeGpuTimingValid) {
        activeGpuTimingSlot->stats = lastExecutionStats;
        activeGpuTimingSlot->pending = true;
    } else {
        activeGpuTimingSlot->stats = {}; activeGpuTimingSlot->profile = {}; activeGpuTimingSlot->pending = false;
    }
    activeGpuTimingSlot = nullptr; activeGpuTimingValid = false;
}

Result<> RenderGraphExecutor::Impl::prepareCommandPool(SubmissionSlot& slot, QueueType type, Queue& queue, CommandPool*& out)
{
    QueueCommandContext& context = slot.queues[queueContextIndex(type)];
    if (context.queue != &queue || context.commandPool == nullptr) {
        context.commandPool.reset();
        Result<> result = device->createCommandPool(queue).transform([&](auto rhiValue) { context.commandPool = std::move(rhiValue); });
        if (!result) { return result; }
        context.queue = &queue;
    }
    out = context.commandPool.get();
    return out != nullptr ? Result<>{} : makeError(Error::Failure);
}

std::string RenderGraphExecutor::Impl::makeTemporalFieldMapKey(
    std::string_view nodeName,
    RenderGraphFieldVisibility visibility,
    std::string_view fieldName)
{
    std::string key;
    key.reserve(nodeName.size() + fieldName.size() + 6);
    key.append(nodeName);
    key.append(visibility == RenderGraphFieldVisibility::Input ? ".in." : ".out.");
    key.append(fieldName);
    return key;
}

QueueAccessBits RenderGraphExecutor::Impl::queueAccessBitForQueue(QueueType type)
{
    switch (type) {
    case QueueType::Graphics: return QueueAccessBits::Graphics;
    case QueueType::Compute: return QueueAccessBits::Compute;
    case QueueType::Copy: return QueueAccessBits::Copy;
    }
    return QueueAccessBits::None;
}

QueueAccessBits RenderGraphExecutor::Impl::resourceQueueAccessBits(const RenderGraphResource& resource)
{
    if (resource.type == RenderGraphResourceType::Texture2D && resource.texture != nullptr) {
        return resource.texture->desc().queueAccess;
    }
    if (resource.type == RenderGraphResourceType::Buffer && resource.buffer != nullptr) {
        return resource.buffer->desc().queueAccess;
    }
    if (resource.type == RenderGraphResourceType::AccelerationStructure) {
        // Acceleration structures allocate concurrent Graphics | Compute backing
        // storage (VulkanRHIRayTracing.cpp) and do not participate in exclusive QFOT.
        return QueueAccessBits::Graphics | QueueAccessBits::Compute;
    }
    return QueueAccessBits::None;
}

bool RenderGraphExecutor::Impl::isExclusiveQueueOwnership(const RenderGraphResource& resource)
{
    if (resource.type == RenderGraphResourceType::AccelerationStructure) {
        return false;
    }
    const QueueAccessBits access = resourceQueueAccessBits(resource);
    const uint32_t bits =
        (hasFlag(access, QueueAccessBits::Graphics) ? 1u : 0u) +
        (hasFlag(access, QueueAccessBits::Compute) ? 1u : 0u) +
        (hasFlag(access, QueueAccessBits::Copy) ? 1u : 0u);
    return bits <= 1u;
}

uint64_t RenderGraphExecutor::Impl::backingAllocationIdFor(const RenderGraphResource& resource)
{
    if (resource.type == RenderGraphResourceType::Texture2D && resource.texture != nullptr) {
        const auto mem = resource.texture->memoryInfo();
        return mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
    }
    if (resource.type == RenderGraphResourceType::Buffer && resource.buffer != nullptr) {
        const auto mem = resource.buffer->memoryInfo();
        return mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
    }
    if (resource.type == RenderGraphResourceType::AccelerationStructure) {
        return resource.logicalResourceId;
    }
    return 0;
}

Result<> RenderGraphExecutor::Impl::acquireVersionPoolBackings(uint64_t frameIndex, RenderFrameContext* frame)
{
    crossFrameTracker.pruneCompleted();
    versionPoolDeferredReleases.collect();
    for (auto& [name, slot] : resources) {
        (void)name;
        if (!slot.versionPoolEligible || slot.aliasTransient) { continue; }
        if (slot.resource.type == RenderGraphResourceType::Texture2D) {
            const TextureViewDesc viewDesc{
                .format = slot.resource.desc.format,
                .range = {.baseMip = 0, .mipCount = slot.resource.desc.mipCount,
                    .baseLayer = 0, .layerCount = slot.resource.desc.layerCount},
            };
            auto acquired = versionPool.acquireTexture(
                *device, slot.versionPoolLogicalId, slot.resource.desc, viewDesc,
                frameIndex, crossFrameTracker, versionPoolDeferredReleases);
            if (!acquired) { return makeError(acquired.error()); }
            slot.poolOwner = acquired->owner;
            slot.allocationGeneration = acquired->allocationGeneration;
            slot.physicalVersionCount = acquired->physicalVersionCount;
            slot.extraPhysicalVersion = acquired->extraVersion;
            slot.resource.texture = acquired->texture;
            slot.resource.view = acquired->view;
            slot.resource.state = acquired->state;
            if (frame != nullptr && acquired->owner) { frame->retain(acquired->owner); }
        } else if (slot.resource.type == RenderGraphResourceType::Buffer) {
            auto acquired = versionPool.acquireBuffer(
                *device, slot.versionPoolLogicalId, slot.resource.bufferDesc, nullptr,
                frameIndex, crossFrameTracker, versionPoolDeferredReleases);
            if (!acquired) { return makeError(acquired.error()); }
            slot.poolOwner = acquired->owner;
            slot.allocationGeneration = acquired->allocationGeneration;
            slot.physicalVersionCount = acquired->physicalVersionCount;
            slot.extraPhysicalVersion = acquired->extraVersion;
            slot.resource.buffer = acquired->buffer;
            slot.resource.bufferView = acquired->view;
            slot.resource.state = acquired->state;
            if (frame != nullptr && acquired->owner) { frame->retain(acquired->owner); }
        }
    }
    const auto poolStats = versionPool.stats();
    const uint64_t currentVram = textureMemory.backingBytes + bufferMemory.backingBytes + poolStats.extraVersionBytes;
    peakManagedVramBytes = std::max(peakManagedVramBytes, std::max(currentVram, poolStats.peakManagedBytes));
    return {};
}

Result<> RenderGraphExecutor::Impl::prepareTemporalResources(uint64_t frameIndex, RenderFrameContext* frame, std::string& log)
{
    (void)frameIndex;
    frameTemporalEntries.clear();
    frameTemporalFieldMap.clear();
    frameTemporalByResource.clear();

    struct AggregatedTemporalKey {
        HistoryResourceManager* manager = nullptr;
        std::string historyKey;
        bool operator==(const AggregatedTemporalKey& other) const = default;
    };
    struct AggregatedTemporalKeyHash {
        size_t operator()(const AggregatedTemporalKey& key) const noexcept
        {
            const size_t h1 = std::hash<const void*>{}(key.manager);
            const size_t h2 = std::hash<std::string>{}(key.historyKey);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
        }
    };
    struct AggregatedTemporalDesc {
        RenderGraphResourceType resourceType = RenderGraphResourceType::Texture2D;
        std::string firstFieldName;
        TextureDesc texDesc{};
        BufferDesc bufDesc{};
    };
    struct ActiveTemporalField {
        const CompiledNode* node = nullptr;
        const RenderGraphField* field = nullptr;
        HistoryResourceManager* manager = nullptr;
        std::string historyKey;
        std::string fieldMapKey;
    };

    std::unordered_map<AggregatedTemporalKey, AggregatedTemporalDesc, AggregatedTemporalKeyHash> aggregated;
    std::vector<AggregatedTemporalKey> aggregatedOrder;
    std::vector<ActiveTemporalField> activeFields;

    // Pass 1: evaluate allocation predicates, validate frame offsets against
    // actual ring capacity, merge read/write usages per logical key, and reject
    // incompatible descriptors before calling ensureTexture/ensureBuffer once.
    for (const CompiledNode& node : executionList) {
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (!field.isTemporal()) { continue; }
            HistoryResourceManager* manager = field.temporal.graphOwnedHistory
                ? &graphHistoryResources
                : historyResources;
            const std::string historyKey = field.temporal.perPassScope
                ? makeRenderGraphFieldName(node.name, field.temporal.key)
                : field.temporal.key;
            const std::string fieldFullName = makeRenderGraphFieldName(node.name, field.name);

            if (!node.pass->shouldAllocateTemporalField(node.effectiveProperties, field.name)) {
                if (!field.optional) {
                    log = "Non-optional temporal field '" + fieldFullName +
                        "' refused allocation via shouldAllocateTemporalField()";
                    return makeError(Error::InvalidArgument);
                }
                if (manager != nullptr && manager->hasRecord(historyKey)) {
                    manager->invalidate(historyKey);
                }
                continue;
            }

            if (manager == nullptr) {
                if (!field.optional) {
                    log = "Temporal field '" + fieldFullName + "' requires a HistoryResourceManager";
                    return makeError(Error::InvalidArgument);
                }
                continue;
            }

            if (field.temporal.access == RenderGraphTemporalAccess::WriteCurrent &&
                field.temporal.frameOffset != 0) {
                log = "Temporal write field '" + fieldFullName + "' must use frameOffset 0";
                return makeError(Error::InvalidArgument);
            }
            if (field.temporal.access == RenderGraphTemporalAccess::ReadPrevious &&
                field.temporal.frameOffset >= 0) {
                log = "Temporal read field '" + fieldFullName + "' must use a negative frameOffset";
                return makeError(Error::InvalidArgument);
            }
            if (!manager->isValidFrameOffset(field.temporal.frameOffset)) {
                log = "Temporal field '" + fieldFullName + "' frameOffset " +
                    std::to_string(field.temporal.frameOffset) + " is out of range for " +
                    std::to_string(manager->slotCount()) + " history slots";
                return makeError(Error::InvalidArgument);
            }

            AggregatedTemporalKey key{.manager = manager, .historyKey = historyKey};
            if (field.resourceType == RenderGraphResourceType::Texture2D) {
                TextureUsageBits usage = textureUsageForField(field);
                if (usage == TextureUsageBits::None) {
                    usage = TextureUsageBits::Sampled;
                }
                usage = addTextureUsage(usage, TextureUsageBits::TransferSource);
                const Format format = resolveFormat(field.format, defaultFormat);
                const TextureDesc texDesc{
                    .type = field.textureType,
                    .usage = usage,
                    .format = format,
                    .width = field.width != 0 ? field.width : node.executionWidth,
                    .height = field.height != 0 ? field.height : node.executionHeight,
                    .depth = field.depth,
                    .mipCount = 1,
                    .layerCount = field.layerCount,
                    .memoryLocation = MemoryLocation::Device,
                    .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                };
                auto [iter, inserted] = aggregated.try_emplace(key);
                if (inserted) {
                    iter->second = AggregatedTemporalDesc{
                        .resourceType = RenderGraphResourceType::Texture2D,
                        .firstFieldName = fieldFullName,
                        .texDesc = texDesc,
                    };
                    aggregatedOrder.push_back(key);
                } else {
                    auto& existing = iter->second;
                    if (existing.resourceType != RenderGraphResourceType::Texture2D ||
                        existing.texDesc.type != texDesc.type ||
                        existing.texDesc.format != texDesc.format ||
                        existing.texDesc.width != texDesc.width ||
                        existing.texDesc.height != texDesc.height ||
                        existing.texDesc.depth != texDesc.depth ||
                        existing.texDesc.layerCount != texDesc.layerCount) {
                        log = "Temporal key '" + historyKey + "' has incompatible texture descriptors between '" +
                            existing.firstFieldName + "' and '" + fieldFullName + "'";
                        return makeError(Error::InvalidArgument);
                    }
                    existing.texDesc.usage = addTextureUsage(existing.texDesc.usage, texDesc.usage);
                }
            } else if (field.resourceType == RenderGraphResourceType::Buffer) {
                BufferUsageBits usage = bufferUsageForField(field);
                if (usage == BufferUsageBits::None) {
                    usage = BufferUsageBits::Storage;
                }
                usage = addBufferUsage(usage, BufferUsageBits::TransferSource);
                usage = addBufferUsage(usage, BufferUsageBits::TransferDestination);
                const BufferDesc bufDesc{
                    .size = field.size,
                    .structureStride = field.structureStride,
                    .usage = usage,
                    .memoryLocation = field.memoryLocation,
                    .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                };
                auto [iter, inserted] = aggregated.try_emplace(key);
                if (inserted) {
                    iter->second = AggregatedTemporalDesc{
                        .resourceType = RenderGraphResourceType::Buffer,
                        .firstFieldName = fieldFullName,
                        .bufDesc = bufDesc,
                    };
                    aggregatedOrder.push_back(key);
                } else {
                    auto& existing = iter->second;
                    if (existing.resourceType != RenderGraphResourceType::Buffer ||
                        existing.bufDesc.size != bufDesc.size ||
                        existing.bufDesc.structureStride != bufDesc.structureStride ||
                        existing.bufDesc.memoryLocation != bufDesc.memoryLocation) {
                        log = "Temporal key '" + historyKey + "' has incompatible buffer descriptors between '" +
                            existing.firstFieldName + "' and '" + fieldFullName + "'";
                        return makeError(Error::InvalidArgument);
                    }
                    existing.bufDesc.usage = addBufferUsage(existing.bufDesc.usage, bufDesc.usage);
                }
            } else {
                log = "Unsupported temporal resource type on '" + fieldFullName + "'";
                return makeError(Error::InvalidArgument);
            }

            activeFields.push_back(ActiveTemporalField{
                .node = &node,
                .field = &field,
                .manager = manager,
                .historyKey = historyKey,
                .fieldMapKey = makeTemporalFieldMapKey(node.name, field.visibility, field.name),
            });
        }
    }

    // Ensure physical ring allocations exactly once per unique (manager, historyKey).
    for (const auto& key : aggregatedOrder) {
        const auto& desc = aggregated.at(key);
        if (desc.resourceType == RenderGraphResourceType::Texture2D) {
            Result<> ensured = key.manager->ensureTexture(
                key.historyKey, desc.texDesc, TextureViewDesc{.format = desc.texDesc.format});
            if (!ensured) {
                log = "Failed to ensure temporal texture '" + key.historyKey + "'";
                return ensured;
            }
        } else if (desc.resourceType == RenderGraphResourceType::Buffer) {
            Result<> ensured = key.manager->ensureBuffer(key.historyKey, desc.bufDesc);
            if (!ensured) {
                log = "Failed to ensure temporal buffer '" + key.historyKey + "'";
                return ensured;
            }
        }
    }

    // Pass 2: resolve slot references and write-origin version IDs.
    std::unordered_map<std::string, TemporalResourceEntry*> dedupSlots;
    for (const auto& active : activeFields) {
        const RenderGraphField& field = *active.field;
        HistoryResourceManager* manager = active.manager;
        const std::string& historyKey = active.historyKey;
        const auto slotIndex = manager->slotIndexForOffset(field.temporal.frameOffset);
        if (!slotIndex) { return makeError(Error::InvalidArgument); }

        if (field.resourceType == RenderGraphResourceType::Texture2D) {
            const HistoryTextureRef ref = manager->textureAtOffset(historyKey, field.temporal.frameOffset);
            if (ref.texture == nullptr || ref.view == nullptr) { return makeError(Error::InvalidArgument); }
            if (frame != nullptr && ref.owner) { frame->retain(ref.owner); }
            const std::string dedupKey = std::to_string(reinterpret_cast<uintptr_t>(manager)) + ":" +
                historyKey + ":" + std::to_string(ref.backingAllocationId);
            TemporalResourceEntry* entry = nullptr;
            if (auto found = dedupSlots.find(dedupKey); found != dedupSlots.end()) {
                entry = found->second;
            } else {
                const LogicalResourceId logicalId = makeLogicalResourceId("render.temporal", historyKey);
                const uint64_t versionNum = field.temporal.access == RenderGraphTemporalAccess::ReadPrevious
                    ? (ref.valid ? ref.version : 0ull)
                    : ((ref.valid && ref.version != 0) ? ref.version : manager->peekNextVersion(historyKey));
                frameTemporalEntries.push_back(TemporalResourceEntry{
                    .manager = manager,
                    .historyKey = historyKey,
                    .frameOffset = field.temporal.frameOffset,
                    .slotIndex = slotIndex,
                    .backingAllocationId = ref.backingAllocationId,
                    .allocationGeneration = ref.allocationGeneration,
                    .invalidationRevision = manager->invalidationRevision(),
                    .physicalVersionCount = manager->slotCount(),
                    .valid = ref.valid,
                    .logicalId = logicalId,
                    .version = ResourceVersionId{
                        .logicalId = logicalId,
                        .version = versionNum,
                        .contentRevision = manager->invalidationRevision(),
                        .allocationGeneration = ref.allocationGeneration,
                    },
                    .owner = ref.owner,
                    .resource = RenderGraphResource{
                        .type = RenderGraphResourceType::Texture2D,
                        .texture = ref.texture,
                        .view = ref.view,
                        .desc = ref.desc != nullptr ? *ref.desc : ref.texture->desc(),
                        .colorEncoding = field.colorEncoding,
                        .logicalResourceId = logicalId.value,
                        .state = ref.state,
                    },
                });
                entry = &frameTemporalEntries.back();
                dedupSlots.emplace(dedupKey, entry);
                frameTemporalByResource.emplace(&entry->resource, entry);
            }
            frameTemporalFieldMap.emplace(active.fieldMapKey, entry);
        } else if (field.resourceType == RenderGraphResourceType::Buffer) {
            const HistoryBufferRef ref = manager->bufferAtOffset(historyKey, field.temporal.frameOffset);
            if (ref.buffer == nullptr) { return makeError(Error::InvalidArgument); }
            if (frame != nullptr && ref.owner) { frame->retain(ref.owner); }
            const std::string dedupKey = std::to_string(reinterpret_cast<uintptr_t>(manager)) + ":" +
                historyKey + ":" + std::to_string(ref.backingAllocationId);
            TemporalResourceEntry* entry = nullptr;
            if (auto found = dedupSlots.find(dedupKey); found != dedupSlots.end()) {
                entry = found->second;
            } else {
                const LogicalResourceId logicalId = makeLogicalResourceId("render.temporal", historyKey);
                const uint64_t versionNum = field.temporal.access == RenderGraphTemporalAccess::ReadPrevious
                    ? (ref.valid ? ref.version : 0ull)
                    : ((ref.valid && ref.version != 0) ? ref.version : manager->peekNextVersion(historyKey));
                frameTemporalEntries.push_back(TemporalResourceEntry{
                    .manager = manager,
                    .historyKey = historyKey,
                    .frameOffset = field.temporal.frameOffset,
                    .slotIndex = slotIndex,
                    .backingAllocationId = ref.backingAllocationId,
                    .allocationGeneration = ref.allocationGeneration,
                    .invalidationRevision = manager->invalidationRevision(),
                    .physicalVersionCount = manager->slotCount(),
                    .valid = ref.valid,
                    .logicalId = logicalId,
                    .version = ResourceVersionId{
                        .logicalId = logicalId,
                        .version = versionNum,
                        .contentRevision = manager->invalidationRevision(),
                        .allocationGeneration = ref.allocationGeneration,
                    },
                    .owner = ref.owner,
                    .resource = RenderGraphResource{
                        .type = RenderGraphResourceType::Buffer,
                        .buffer = ref.buffer,
                        .bufferView = ref.view,
                        .bufferDesc = ref.desc != nullptr ? *ref.desc : ref.buffer->desc(),
                        .logicalResourceId = logicalId.value,
                        .state = ref.state,
                        .debugLayout = field.debugLayout,
                    },
                });
                entry = &frameTemporalEntries.back();
                dedupSlots.emplace(dedupKey, entry);
                frameTemporalByResource.emplace(&entry->resource, entry);
            }
            frameTemporalFieldMap.emplace(active.fieldMapKey, entry);
        }
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::collectTemporalPublications(
    CommandBuffer& commands,
    const RenderGraphExecutionContext& context,
    const CompiledNode& node,
    std::vector<PendingTemporalPublication>& out) const
{
    for (const auto& binding : context.bindings_) {
        if (!binding.temporal || binding.resource == nullptr) { continue; }
        const RenderGraphField* field = node.reflection.findField(binding.fieldName, binding.visibility);
        if (field == nullptr || !field->isTemporal()) { continue; }
        const auto found = frameTemporalFieldMap.find(
            makeTemporalFieldMapKey(node.name, field->visibility, field->name));
        if (found == frameTemporalFieldMap.end() || found->second == nullptr || found->second->manager == nullptr) {
            continue;
        }
        const TemporalResourceEntry& entry = *found->second;
        if (entry.owner != nullptr) {
            if (auto retained = commands.retainResource(entry.owner); !retained) {
                return retained;
            }
        }
        const bool written = field->temporal.access == RenderGraphTemporalAccess::WriteCurrent &&
            binding.temporalWritten;
        const ResourceState state = binding.resource->state != ResourceState::Undefined
            ? binding.resource->state
            : stateForAccess(field->access);
        out.push_back(PendingTemporalPublication{
            .manager = entry.manager,
            .historyKey = entry.historyKey,
            .frameOffset = field->temporal.frameOffset,
            .slotIndex = entry.slotIndex,
            .expectedGeneration = entry.allocationGeneration,
            .type = entry.resource.type,
            .state = state,
            .markValid = written,
            .owner = entry.owner,
        });
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::commitTemporalPublications(std::span<const PendingTemporalPublication> publications)
{
    for (const auto& pub : publications) {
        if (pub.manager == nullptr || pub.state == ResourceState::Undefined) { continue; }
        Result<> committed;
        if (pub.type == RenderGraphResourceType::Texture2D) {
            committed = pub.manager->commitAcceptedTextureStateAtOffset(
                pub.historyKey, pub.frameOffset, pub.state, pub.markValid, pub.expectedGeneration, pub.slotIndex);
        } else if (pub.type == RenderGraphResourceType::Buffer) {
            committed = pub.manager->commitAcceptedBufferStateAtOffset(
                pub.historyKey, pub.frameOffset, pub.state, pub.markValid, pub.expectedGeneration, pub.slotIndex);
        }
        if (!committed) { return committed; }
    }
    return {};
}

RenderGraphResource* RenderGraphExecutor::Impl::fieldResource(const CompiledNode& node, const RenderGraphField& field)
{
    if (field.isTemporal()) {
        const auto found = frameTemporalFieldMap.find(
            makeTemporalFieldMapKey(node.name, field.visibility, field.name));
        return found == frameTemporalFieldMap.end() ? nullptr : &found->second->resource;
    }
    const std::string name = makeRenderGraphFieldName(node.name, field.name);
    if (field.visibility == RenderGraphFieldVisibility::Output) { return resource(name); }
    const auto alias = inputAliases.find(name);
    return alias == inputAliases.end() ? nullptr : resource(alias->second);
}

GraphAccessResource RenderGraphExecutor::Impl::accessInitialState(const RenderGraphResource& resource)
{
    // Incoming completion waits cover prior queues. Keep a conservative local
    // scope as well: the external-command API does not expose queue identity,
    // and the last reader alone does not describe visibility of earlier writes.
    GraphAccessResource initial{
        .type = resource.type,
        .state = resource.state,
        .scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .exclusiveQueueOwnership = isExclusiveQueueOwnership(resource),
        .initialQueueFamily = resource.ownerQueue ? resource.ownerQueue->queueFamilyIdentity() : UINT32_MAX,
    };
    if (resource.type == RenderGraphResourceType::Buffer) {
        initial.bufferSize = resource.bufferDesc.size;
    } else if (resource.type == RenderGraphResourceType::Texture2D) {
        initial.mipCount = std::max(1u, resource.desc.mipCount);
        initial.layerCount = std::max(1u, resource.desc.layerCount);
        initial.aspects = defaultTextureAspectsForFormat(resource.desc.format);
    }
    return initial;
}

uint32_t RenderGraphExecutor::Impl::captureQueue(Queue* queue)
{
    if (!activeExecutionCapture || !queue) { return UINT32_MAX; }
    const auto found = std::find_if(captureQueues.begin(), captureQueues.end(),
        [&](Queue* previous) { return previous->sameQueue(*queue); });
    const uint32_t id = uint32_t(found - captureQueues.begin());
    if (found == captureQueues.end()) {
        captureQueues.push_back(queue);
        activeExecutionCapture->queues.push_back({id, queue->type()});
    }
    return id;
}

void RenderGraphExecutor::Impl::beginExecutionCapture(uint64_t frameIndex, bool external,
    std::span<Queue* const> queues, std::span<const uint32_t> passQueues)
{
    if (!executionCaptureEnabled) { return; }
    activeExecutionCapture = std::make_shared<RenderGraphExecutionSnapshot>();
    auto& capture = *activeExecutionCapture;
    capture.executionId = frameIndex;
    capture.graphGeneration = profilingGeneration;
    capture.graphName = captureGraphName;
    capture.externalRecording = external;
    capture.status = RenderGraphExecutionSnapshotStatus::Recording;
    capture.textureMemory = textureMemory;
    capture.bufferMemory = bufferMemory;
    capturedExternalSubmission.reset();
    capturedImports.clear();
    capturedImports.resize(executionList.size());
    captureQueues.clear();
    for (auto* queue : queues) { captureQueue(queue); }
    std::vector<uint64_t> ids;
    ids.reserve(accessResources.size());
    const auto poolStats = versionPool.stats();
    capture.memoryPolicy = compileOptions.memoryPolicy;
    capture.maxFramesInFlight = uint32_t(submissionSlots.size());
    capture.extraVersionCount = poolStats.extraVersionCount;
    capture.extraVersionBytes = poolStats.extraVersionBytes;
    const uint64_t managedBytes = textureMemory.backingBytes + bufferMemory.backingBytes + poolStats.extraVersionBytes;
    peakManagedVramBytes = std::max(peakManagedVramBytes, managedBytes);
    capture.graphManagedVramBytes = managedBytes;
    capture.peakManagedVramBytes = peakManagedVramBytes;
    if (device != nullptr) {
        const DeviceMemoryBudget budget = device->memoryBudget();
        capture.deviceTrackedVramBytes = budget.trackedDeviceLocalBytes;
        peakDeviceTrackedVramBytes = std::max({peakDeviceTrackedVramBytes, budget.trackedDeviceLocalBytes, budget.peakTrackedDeviceLocalBytes});
        capture.peakDeviceTrackedVramBytes = peakDeviceTrackedVramBytes;
        if (budget.driverBudget && budget.primaryDeviceLocalHeap < budget.heaps.size()) {
            capture.driverDeviceVramAvailable = true;
            capture.driverDeviceVramBytes = budget.heaps[budget.primaryDeviceLocalHeap].usageBytes;
            peakDriverDeviceVramBytes = std::max(peakDriverDeviceVramBytes, capture.driverDeviceVramBytes);
            capture.peakDriverDeviceVramBytes = peakDriverDeviceVramBytes;
        }
    }
    std::unordered_map<uint64_t, uint64_t> providerBackingBytes;
    std::unordered_map<uint64_t, uint64_t> historyBackingBytes;
    for (const auto* source : accessResources) {
        auto& resource = capture.resources.emplace_back();
        resource.type = source->type;
        resource.textureDesc = source->desc;
        resource.bufferDesc = source->bufferDesc;
        const auto temporalIter = frameTemporalByResource.find(source);
        const auto providerIter = frameProviderByResource.find(source);
        const bool isTemporalResource = temporalIter != frameTemporalByResource.end();
        const bool isProviderResource = providerIter != frameProviderByResource.end();
        resource.ownership = isProviderResource
            ? providerIter->second.publication.ownership
            : (isTemporalResource
                ? RenderGraphResourceOwnership::TemporalOwned
                : RenderGraphResourceOwnership::GraphOwned);
        if (source->type == RenderGraphResourceType::AccelerationStructure) {
            if (source->accelerationStructure) {
                resource.memory = source->accelerationStructure->memoryInfo();
                resource.accelerationStructureDesc = source->accelerationStructure->desc();
            }
            resource.id = source->logicalResourceId;
        } else {
            resource.memory = source->type == RenderGraphResourceType::Buffer
                ? source->buffer->memoryInfo() : source->texture->memoryInfo();
            resource.id = resource.memory.allocationId;
        }
        ids.push_back(resource.id);
        if (isProviderResource) {
            const auto& meta = providerIter->second;
            const auto& pub = meta.publication;
            resource.name = pub.logicalId.ownerDomain.empty()
                ? pub.logicalId.name
                : (pub.logicalId.ownerDomain + "." + pub.logicalId.name);
            resource.producerName = meta.producerName.empty() ? pub.logicalId.ownerDomain : meta.producerName;
            resource.consumerNames = meta.consumerNames;
            resource.logicalResourceId = pub.logicalId.value;
            resource.versionId = pub.version.version;
            resource.contentRevision = pub.version.contentRevision;
            resource.allocationGeneration = pub.version.allocationGeneration != 0
                ? pub.version.allocationGeneration : resource.id;
            resource.physicalVersionCount = 1;
            const uint64_t backingId = resource.memory.backingAllocationId != 0
                ? resource.memory.backingAllocationId : resource.id;
            const uint64_t backingSize = resource.memory.backingSizeBytes != 0
                ? resource.memory.backingSizeBytes
                : (resource.memory.sizeBytes != 0 ? resource.memory.sizeBytes : pub.sizeBytes);
            if (backingId != 0) {
                providerBackingBytes[backingId] = std::max(providerBackingBytes[backingId], backingSize);
            }
        } else {
            for (const auto& node : executionList) {
                for (const auto& field : node.reflection.fields()) {
                    if (fieldResource(node, field) != source) { continue; }
                    const auto name = makeRenderGraphFieldName(node.name, field.name);
                    const bool ambiguous = std::count_if(node.reflection.fields().begin(), node.reflection.fields().end(),
                        [&](const auto& candidate) { return candidate.name == field.name; }) > 1;
                    resource.aliases.push_back(ambiguous ? makeRenderGraphFieldName(node.name,
                        (field.visibility == RenderGraphFieldVisibility::Input ? "input." : "output.") + field.name) : name);
                    if (field.visibility == RenderGraphFieldVisibility::Output) {
                        if (!outputAliases.contains(name)) {
                            resource.name = name;
                            resource.producerName = node.name;
                        }
                    } else if (!isFieldUnused(node.name, field.visibility, field.name) &&
                        std::find(resource.consumerNames.begin(), resource.consumerNames.end(), node.name) ==
                        resource.consumerNames.end()) {
                        resource.consumerNames.push_back(node.name);
                    }
                }
            }
            if (isTemporalResource) {
                const auto& t = *temporalIter->second;
                if (resource.name.empty()) { resource.name = "temporal." + t.historyKey; }
                resource.logicalResourceId = t.logicalId.value;
                resource.contentRevision = t.version.contentRevision;
                resource.allocationGeneration = t.allocationGeneration;
                resource.versionId = t.version.version;
                resource.physicalVersionCount = t.physicalVersionCount;
                const uint64_t backingId = resource.memory.backingAllocationId != 0
                    ? resource.memory.backingAllocationId : resource.id;
                const uint64_t backingSize = resource.memory.backingSizeBytes != 0
                    ? resource.memory.backingSizeBytes : resource.memory.sizeBytes;
                if (backingId != 0) {
                    historyBackingBytes[backingId] = std::max(historyBackingBytes[backingId], backingSize);
                }
            } else {
                if (!resource.name.empty()) {
                    resource.logicalResourceId = makeLogicalResourceId("render.graph", resource.name).value;
                    if (const auto slotIter = resources.find(resource.name); slotIter != resources.end()) {
                        resource.allocationGeneration = slotIter->second.allocationGeneration != 0
                            ? slotIter->second.allocationGeneration : resource.id;
                        resource.physicalVersionCount = slotIter->second.physicalVersionCount;
                        resource.extraPhysicalVersion = slotIter->second.extraPhysicalVersion;
                    } else {
                        resource.allocationGeneration = resource.id;
                    }
                } else {
                    resource.allocationGeneration = resource.id;
                }
                resource.versionId = frameIndex + 1;
                resource.contentRevision = frameIndex + 1;
            }
        }
    }
    for (const auto& [backingId, bytes] : providerBackingBytes) { capture.providerManagedVramBytes += bytes; }
    for (const auto& [backingId, bytes] : historyBackingBytes) { capture.historyManagedVramBytes += bytes; }
    capture.passes.reserve(executionList.size());
    for (size_t index = 0; index < executionList.size(); ++index) {
        const auto& node = executionList[index];
        auto& pass = capture.passes.emplace_back();
        pass.id = node.id;
        pass.name = node.name;
        pass.type = node.type;
        pass.kind = node.kind;
        pass.logicalQueue = node.queueType;
        pass.actualQueueId = external ? UINT32_MAX : passQueues[index];
        const size_t planIndex = accessPlanPassOffset + index;
        captureGraphAccessBoundary(accessPlan.passes[planIndex], ids, pass.uses, pass.barriers);
        for (const auto& field : node.reflection.fields()) {
            if (isFieldUnused(node.name, field.visibility, field.name)) { continue; }
            const auto* resource = fieldResource(node, field);
            if (!resource) { continue; }
            const auto found = std::find(accessResources.begin(), accessResources.end(), resource);
            if (found == accessResources.end()) { continue; }
            const auto id = ids[size_t(found - accessResources.begin())];
            for (auto& use : pass.uses) {
                if (use.resourceId != id) { continue; }
                captureGraphDeclaredAccess(use, field.access);
                for (const auto& internal : field.internalAccesses) { captureGraphDeclaredAccess(use, internal.access); }
            }
        }
        for (size_t predecessor : accessPlan.passes[planIndex].predecessors) {
            if (predecessor >= accessPlanPassOffset) {
                pass.predecessors.push_back(executionList[predecessor - accessPlanPassOffset].id);
            }
        }
    }
}

void RenderGraphExecutor::Impl::finishExecutionCapture(RenderGraphExecutionSnapshotStatus status, bool success,
    GPUCompletionPoint completion)
{
    if (!activeExecutionCapture) { return; }
    auto& capture = *activeExecutionCapture;
    for (const auto* source : accessResources) {
        if (source->type != RenderGraphResourceType::AccelerationStructure || !source->accelerationStructure) { continue; }
        for (auto& resource : capture.resources) {
            if (resource.id == source->logicalResourceId) {
                resource.memory = source->accelerationStructure->memoryInfo();
                resource.accelerationStructureDesc = source->accelerationStructure->desc();
            }
        }
    }
    for (auto& imports : capturedImports) {
        for (auto& resource : imports) {
            const auto found = std::find_if(capture.resources.begin(), capture.resources.end(),
                [&](const auto& existing) { return existing.id == resource.id; });
            if (found == capture.resources.end()) { capture.resources.push_back(std::move(resource)); }
            else {
                for (auto& alias : resource.aliases) {
                    if (std::find(found->aliases.begin(), found->aliases.end(), alias) == found->aliases.end()) {
                        found->aliases.push_back(std::move(alias));
                    }
                }
            }
        }
    }
    capture.status = status;
    capture.success = success;
    capturedCompletion = std::move(completion);
    capturedExecution = std::move(activeExecutionCapture);
    capturedImports.clear();
    captureQueues.clear();
}

Result<> RenderGraphExecutor::Impl::buildAccessPlan(
    std::span<const uint32_t> queues,
    const FrameProviderPlan* providerPlan,
    std::span<const uint32_t> providerQueues,
    std::span<Queue* const> nativeQueues)
{
    if (queues.size() != executionList.size()) { return makeError(Error::InvalidArgument); }
    const size_t producerCount = providerPlan != nullptr ? providerPlan->producerWorks.size() : 0;
    if (producerCount != 0 && !providerQueues.empty() && providerQueues.size() != producerCount) {
        return makeError(Error::InvalidArgument);
    }
    accessPlanQueues.assign(nativeQueues.begin(), nativeQueues.end());
    // Builders may replace their public AS wrapper between frames. Logical
    // slots preserve GPU hazard state while publishing this frame's result.
    for (auto& [name, slot] : resources) {
        if (slot.resource.type == RenderGraphResourceType::AccelerationStructure) {
            slot.resource.accelerationStructure = nullptr;
        }
    }
    frameProviderResources.clear();
    frameProviderByResource.clear();

    std::vector<GraphAccessResource> initial;
    std::vector<RenderGraphResource*> resolved;
    std::vector<GraphAccessBinding> bindings;
    std::unordered_map<RenderGraphResource*, size_t> identities;
    std::unordered_map<const void*, size_t> providerNativeIdentities;
    std::vector<GraphAccessPass> passes;
    std::unordered_set<RenderGraphResource*> transientAllocations;
    for (auto& [name, slot] : resources) {
        if (slot.aliasTransient) { transientAllocations.insert(&slot.resource); }
    }

    const auto registerProviderPublication = [&](
        const ExternalResourcePublication& pub,
        std::string_view producerName,
        std::string_view consumerName,
        bool producedThisFrame) -> Result<size_t> {
        const void* nativeKey = nullptr;
        if (pub.type == RenderGraphResourceType::Texture2D && pub.texture != nullptr) {
            nativeKey = pub.texture;
        } else if (pub.type == RenderGraphResourceType::Buffer && pub.buffer != nullptr) {
            nativeKey = pub.buffer;
        } else {
            return makeError(Error::InvalidArgument);
        }
        if (auto found = providerNativeIdentities.find(nativeKey); found != providerNativeIdentities.end()) {
            auto& meta = frameProviderByResource.at(resolved[found->second]);
            if (!producerName.empty() && meta.producerName.empty()) {
                meta.producerName = std::string(producerName);
            }
            if (!consumerName.empty() &&
                std::find(meta.consumerNames.begin(), meta.consumerNames.end(), consumerName) == meta.consumerNames.end()) {
                meta.consumerNames.push_back(std::string(consumerName));
            }
            if (pub.version.version > meta.publication.version.version) {
                meta.publication.version = pub.version;
            }
            return found->second;
        }
        RenderGraphResource res{};
        res.type = pub.type;
        res.logicalResourceId = pub.logicalId.value;
        res.state = pub.finalState != ResourceState::Undefined ? pub.finalState : ResourceState::ShaderRead;
        if (pub.type == RenderGraphResourceType::Texture2D) {
            res.texture = pub.texture;
            res.view = pub.textureView;
            res.desc = pub.texture->desc();
        } else {
            res.buffer = pub.buffer;
            res.bufferView = pub.bufferView;
            res.bufferDesc = pub.buffer->desc();
        }
        frameProviderResources.push_back(res);
        RenderGraphResource* allocation = &frameProviderResources.back();
        auto binding = bindGraphAccessResource(*allocation);
        if (!binding) { return makeError(binding.error()); }
        const size_t id = resolved.size();
        identities.emplace(allocation, id);
        providerNativeIdentities.emplace(nativeKey, id);
        resolved.push_back(allocation);
        bindings.push_back(std::move(*binding));
        GraphAccessResource initState = accessInitialState(*allocation);
        if (producedThisFrame) {
            initState.boundarySynchronized = true;
            initState.scope = {};
        }
        initial.push_back(initState);
        ProviderResourceCaptureMeta meta{
            .publication = pub,
            .producerName = !producerName.empty() ? std::string(producerName) : pub.logicalId.ownerDomain,
            .consumerNames = {},
        };
        if (!consumerName.empty()) {
            meta.consumerNames.push_back(std::string(consumerName));
        }
        frameProviderByResource.emplace(allocation, std::move(meta));
        return id;
    };

    passes.reserve(producerCount + executionList.size());
    if (providerPlan != nullptr) {
        for (size_t prodIndex = 0; prodIndex < producerCount; ++prodIndex) {
            const auto& work = providerPlan->producerWorks[prodIndex];
            auto& pass = passes.emplace_back();
            pass.queue = prodIndex < providerQueues.size() ? providerQueues[prodIndex] : 0u;
            if (pass.queue < nativeQueues.size() && nativeQueues[pass.queue] != nullptr) {
                pass.queueFamily = nativeQueues[pass.queue]->queueFamilyIdentity();
                pass.queueType = nativeQueues[pass.queue]->type();
            } else {
                pass.queueFamily = pass.queue;
                pass.queueType = work.preferredQueue;
            }
            for (const auto& pub : work.publications) {
                if (pub.type == RenderGraphResourceType::Texture2D && pub.texture == nullptr) { continue; }
                if (pub.type == RenderGraphResourceType::Buffer && pub.buffer == nullptr) { continue; }
                if (pub.type != RenderGraphResourceType::Texture2D && pub.type != RenderGraphResourceType::Buffer) { continue; }
                auto resIdx = registerProviderPublication(
                    pub,
                    pub.writtenByProducer ? std::string_view(work.debugName) : std::string_view{},
                    {},
                    pub.writtenByProducer);
                if (!resIdx) { return makeError(resIdx.error()); }
                const ResourceState targetState = pub.finalState != ResourceState::Undefined
                    ? pub.finalState : ResourceState::ShaderRead;
                const SyncScope scope = pub.writtenByProducer
                    ? SyncScope{PipelineStageBits::AllCommands, AccessBits::MemoryWrite}
                    : SyncScope{PipelineStageBits::AllCommands, AccessBits::ShaderRead};
                pass.uses.push_back({*resIdx, targetState, scope, pub.writtenByProducer});
            }
        }
    }

    for (size_t i = 0; i < executionList.size(); ++i) {
        const auto& node = executionList[i];
        auto& pass = passes.emplace_back();
        pass.queue = queues[i];
        if (pass.queue < nativeQueues.size() && nativeQueues[pass.queue] != nullptr) {
            pass.queueFamily = nativeQueues[pass.queue]->queueFamilyIdentity();
            pass.queueType = nativeQueues[pass.queue]->type();
        } else {
            pass.queueFamily = pass.queue;
            pass.queueType = node.queueType;
        }
        for (const auto& field : node.reflection.fields()) {
            if (isFieldUnused(node.name, field.visibility, field.name)) { continue; }
            auto* allocation = fieldResource(node, field);
            if (!allocation) { continue; }
            // An optional AS output has no physical accesses on devices
            // without AS support. Do not carry a fictitious build write to
            // the next frame and emit a stage the device cannot execute.
            if (allocation->type == RenderGraphResourceType::AccelerationStructure &&
                !device->capabilities().rayTracingAccelerationStructure) {
                if (!field.optional) { return makeError(Error::Unsupported); }
                continue;
            }
            // Graph-owned slots are canonical allocation identities for this
            // compile generation. Every input alias resolves to the same slot.
            const auto [entry, inserted] = identities.try_emplace(allocation, resolved.size());
            if (inserted) {
                auto binding = bindGraphAccessResource(*allocation);
                if (!binding) { return makeError(binding.error()); }
                resolved.push_back(allocation);
                bindings.push_back(std::move(*binding));
                initial.push_back(accessInitialState(*allocation));
                if (transientAllocations.contains(allocation)) {
                    // Each distinct resource begins a fresh lifetime every
                    // execution. Its previous contents belong to the slot's
                    // prior occupant and must be discarded.
                    initial.back().state = ResourceState::Undefined;
                    initial.back().scope = {};
                    initial.back().initialQueueFamily = UINT32_MAX;
                    initial.back().requireInitialization = true;
                }
            }
            pass.uses.push_back({
                .resource = entry->second,
                .state = stateForAccess(field.access),
                .scope = fieldAccessScope(field, node.kind),
                .writes = fieldAccessWrites(field),
                .bufferRange = field.bufferRange,
                .textureRange = field.textureRange,
                .overwrites = field.initialization != RenderGraphInitialization::Unknown,
            });
        }
        if (providerPlan != nullptr && i < providerPlan->passTrackedPublications.size()) {
            for (const auto& tracked : providerPlan->passTrackedPublications[i]) {
                if (tracked.publicationIndex >= providerPlan->trackedPublications.size()) { continue; }
                const auto& pub = providerPlan->trackedPublications[tracked.publicationIndex];
                if (pub.type == RenderGraphResourceType::Texture2D && pub.texture == nullptr) { continue; }
                if (pub.type == RenderGraphResourceType::Buffer && pub.buffer == nullptr) { continue; }
                if (pub.type != RenderGraphResourceType::Texture2D && pub.type != RenderGraphResourceType::Buffer) { continue; }
                auto resIdx = registerProviderPublication(pub, {}, node.name, false);
                if (!resIdx) { return makeError(resIdx.error()); }
                const RenderGraphResourceAccess access = pub.type == RenderGraphResourceType::Texture2D
                    ? (tracked.writes ? RenderGraphResourceAccess::TextureStorageReadWrite
                                      : RenderGraphResourceAccess::TextureSampleRead)
                    : (tracked.writes ? RenderGraphResourceAccess::BufferStorageReadWrite
                                      : RenderGraphResourceAccess::BufferShaderRead);
                const ResourceState targetState = tracked.writes
                    ? ResourceState::General
                    : (pub.finalState != ResourceState::Undefined ? pub.finalState : ResourceState::ShaderRead);
                pass.uses.push_back({*resIdx, targetState,
                    scopeForGraphAccess(access, node.kind), tracked.writes});
            }
        }
    }
    auto planned = buildGraphAccessPlan(initial, passes);
    if (!planned) {
        spdlog::error("[RenderGraph] Conflicting or invalid pass resource access declarations");
        return makeError(planned.error());
    }
    if (hasResourceAliases()) {
        const auto applyAliasPlan = [&](const GraphResourceAliasPlan& plan,
            const std::vector<std::string>& names) -> Result<> {
            const auto appendPredecessor = [&](size_t pass, size_t predecessor) {
                auto& predecessors = planned->passes[pass].predecessors;
                if (std::find(predecessors.begin(), predecessors.end(), predecessor) == predecessors.end()) {
                    predecessors.push_back(predecessor);
                }
            };
            // Preserve every semantic edge used by the lifetime proof,
            // including read/read edges without a logical resource hazard.
            for (const auto& edge : plan.safetyDependencies) {
                appendPredecessor(producerCount + edge.successor, producerCount + edge.predecessor);
            }
            for (const auto& handoff : plan.handoffs) {
                if (!handoff.activationPasses.empty()) {
                    for (size_t activationPass : handoff.activationPasses) {
                        for (size_t predecessor : handoff.predecessors) {
                            appendPredecessor(producerCount + activationPass, producerCount + predecessor);
                        }
                    }
                } else {
                    for (size_t predecessor : handoff.predecessors) {
                        appendPredecessor(producerCount + handoff.activationPass, producerCount + predecessor);
                    }
                }
            }
            const SyncScope aliasScope{PipelineStageBits::AllCommands,
                AccessBits::MemoryRead | AccessBits::MemoryWrite};
            for (const auto& slot : plan.slots) {
                if (slot.resources.size() < 2) { continue; }
                for (size_t member : slot.resources) {
                    auto* resource = &resources.at(names[member]).resource;
                    const size_t identity = identities.at(resource);
                    std::vector<size_t> activationPasses;
                    for (const auto& handoff : plan.handoffs) {
                        if (handoff.afterResource != member) { continue; }
                        if (!handoff.activationPasses.empty()) {
                            for (size_t passIndex : handoff.activationPasses) {
                                activationPasses.push_back(producerCount + passIndex);
                            }
                        } else {
                            activationPasses.push_back(producerCount + handoff.activationPass);
                        }
                    }
                    if (activationPasses.empty()) {
                        const auto activation = std::find_if(passes.begin() + static_cast<std::ptrdiff_t>(producerCount),
                            passes.end(), [&](const auto& pass) {
                                return std::any_of(pass.uses.begin(), pass.uses.end(), [&](const auto& use) {
                                    return use.resource == identity;
                                });
                            });
                        if (activation == passes.end()) { return makeError(Error::InvalidArgument); }
                        activationPasses.push_back(size_t(activation - passes.begin()));
                    }
                    std::sort(activationPasses.begin(), activationPasses.end());
                    activationPasses.erase(
                        std::unique(activationPasses.begin(), activationPasses.end()),
                        activationPasses.end());

                    if (resource->type == RenderGraphResourceType::Texture2D) {
                        for (size_t passIdx = producerCount; passIdx < planned->passes.size(); ++passIdx) {
                            for (auto& barrier : planned->passes[passIdx].barriers) {
                                if (barrier.resource == identity && barrier.before == ResourceState::Undefined) {
                                    // Discard transitions on every subresource must follow
                                    // the previous physical occupant's accesses as well.
                                    barrier.beforeScope = aliasScope;
                                }
                            }
                        }
                    }
                    // Buffers have no discard layout; this physical dependency
                    // orders all previous occupants before full initialization.
                    for (size_t actPass : activationPasses) {
                        auto& barriers = planned->passes[actPass].barriers;
                        const bool alreadyInserted = std::any_of(barriers.begin(), barriers.end(),
                            [&](const GraphAccessBarrier& barrier) {
                                return barrier.resource == identity && barrier.memoryAliasing;
                            });
                        if (!alreadyInserted) {
                            barriers.insert(barriers.begin(), GraphAccessBarrier{.resource = identity,
                                .beforeScope = aliasScope, .afterScope = aliasScope, .memoryAliasing = true});
                        }
                    }
                }
            }
            return {};
        };
        auto applied = applyAliasPlan(textureAliasPlan, textureAliasNames);
        if (!applied) { return applied; }
        applied = applyAliasPlan(bufferAliasPlan, bufferAliasNames);
        if (!applied) { return applied; }
        for (auto& pass : planned->passes) {
            std::sort(pass.predecessors.begin(), pass.predecessors.end());
        }
    }
    accessPlan = std::move(*planned);
    accessPlanPassOffset = producerCount;
    accessResources = std::move(resolved);
    accessBindings = std::move(bindings);
    return {};
}

Result<> RenderGraphExecutor::Impl::applyProviderProducerReadBarriers(CommandBuffer& commands, size_t producerIndex) const
{
    if (producerIndex >= accessPlanPassOffset || producerIndex >= accessPlan.passes.size()) {
        return {};
    }
    const auto& fullPass = accessPlan.passes[producerIndex];
    GraphAccessPassPlan readOnlyPass;
    std::unordered_set<size_t> readResources;
    for (const auto& use : fullPass.uses) {
        if (!use.writes) {
            readOnlyPass.uses.push_back(use);
            readResources.insert(use.resource);
        }
    }
    for (const auto& barrier : fullPass.barriers) {
        if (readResources.contains(barrier.resource)) {
            readOnlyPass.barriers.push_back(barrier);
        }
    }
    if (readOnlyPass.uses.empty() && readOnlyPass.barriers.empty()) {
        return {};
    }
    return recordGraphAccessBarriers(commands, readOnlyPass, accessBindings, accessPlanQueues);
}

Result<> RenderGraphExecutor::Impl::applyProviderProducerPostBarriers(CommandBuffer& commands, size_t producerIndex) const
{
    if (producerIndex >= accessPlanPassOffset || producerIndex >= accessPlan.passes.size()) {
        return {};
    }
    return recordGraphAccessPostBarriers(commands, accessPlan.passes[producerIndex], accessBindings, accessPlanQueues);
}

Result<> RenderGraphExecutor::Impl::applyAccessPlan(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<RenderGraphResource* const> resolved, std::span<const GraphAccessBinding> bindings,
    std::span<Queue* const> queues, Queue* activeQueue)
{
    for (const auto& use : pass.uses) {
        if (use.resource >= resolved.size() || !resolved[use.resource]) {
            return makeError(Error::InvalidArgument);
        }
    }
    auto result = recordGraphAccessBarriers(commands, pass, bindings, queues);
    if (!result) { return result; }
    for (const auto& use : pass.uses) {
        auto& resource = *resolved[use.resource];
        resource.state = use.state;
        if (activeQueue != nullptr && isExclusiveQueueOwnership(resource)) {
            resource.ownerQueue = activeQueue;
        }
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::applyAccessPlanPostBarriers(CommandBuffer& commands, const GraphAccessPassPlan& pass,
    std::span<const GraphAccessBinding> bindings, std::span<Queue* const> queues)
{
    return recordGraphAccessPostBarriers(commands, pass, bindings, queues);
}

Result<> RenderGraphExecutor::Impl::transition(CommandBuffer& commands, RenderGraphResource& resource,
    ResourceState state, RenderGraphResourceAccess access)
{
    SyncScope scope = scopeForGraphAccess(access, RenderGraphPassKind::Unsafe);
    bool writes = accessWrites(access);
    // External consumers also use states that have no graph field spelling.
    // Preserve their destination access instead of treating None as a read.
    switch (state) {
    case ResourceState::IndirectArgument:
        scope = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
        break;
    case ResourceState::DecompressionSource:
        scope = {PipelineStageBits::MemoryDecompression, AccessBits::DecompressionRead};
        break;
    case ResourceState::DecompressionDestination:
        scope = {PipelineStageBits::MemoryDecompression, AccessBits::DecompressionWrite};
        writes = true;
        break;
    default:
        break;
    }
    const std::array initial{accessInitialState(resource)};
    const std::array passes{GraphAccessPass{.uses = {{0, state, scope, writes}}}};
    auto planned = buildGraphAccessPlan(initial, passes);
    if (!planned) { return makeError(planned.error()); }
    auto binding = bindGraphAccessResource(resource);
    if (!binding) { return makeError(binding.error()); }
    const std::array resolved{&resource};
    const std::array bindings{std::move(*binding)};
    return applyAccessPlan(commands, planned->passes.front(), resolved, bindings);
}

Result<> RenderGraphExecutor::Impl::prepareNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
    RenderGraphProperties& executionProperties, std::unique_ptr<RenderGraphExecutionContext>& prepared,
    std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile,
    std::vector<RenderGraphResource>* snapshots)
{
    profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
    std::vector<RenderGraphExecutionContext::Binding> bindings;
    const size_t passIndex = size_t(&node - executionList.data());
    CPUProfileScope phase(recordingProfile, "Apply access plan");
    const auto beforeSync = activeExecutionCapture ? commandBuffer.synchronizationStats() : SynchronizationStats{};
    auto synchronized = applyAccessPlan(commandBuffer, accessPlan.passes[accessPlanPassOffset + passIndex],
        accessResources, accessBindings, accessPlanQueues, recordingQueue);
    if (!synchronized) { return synchronized; }
    if (activeExecutionCapture) {
        activeExecutionCapture->passes[passIndex].synchronization =
            synchronizationDelta(beforeSync, commandBuffer.synchronizationStats());
    }

    phase.next("Build resource bindings");
    for (const RenderGraphField& field : node.reflection.fields()) {
        const std::string localName = field.name;
        RenderGraphResource* resource = fieldResource(node, field);
        const bool isOutput = field.visibility == RenderGraphFieldVisibility::Output;
        const std::string fullName = isOutput ? makeRenderGraphFieldName(node.name, field.name) : std::string{};
        const bool isPassThrough = isOutput && !field.isTemporal() && outputAliases.contains(fullName);
        const bool isConsumed = isOutput && (field.isTemporal() ||
            consumedOutputs.contains(std::string(canonicalResourceName(fullName))));
        const bool isGraphConsumed = isOutput && (field.isTemporal() ||
            graphConsumedOutputs.contains(std::string(canonicalResourceName(fullName))));
        const bool needsProcedural = !isOutput ||
            field.resourceType != RenderGraphResourceType::AccelerationStructure ||
            proceduralAccelerationStructureOutputs.contains(std::string(canonicalResourceName(fullName)));
        RenderGraphExecutionContext::Binding binding{
            .fieldName = localName,
            .resource = resource,
            .visibility = field.visibility,
            .bindlessAccess = field.bindlessAccess,
            .scope = fieldAccessScope(field, node.kind),
            .internalLayouts = fieldChangesLayout(field),
            .outputConsumed = isConsumed,
            .outputGraphConsumed = isGraphConsumed,
            .passThrough = isPassThrough,
            .outputNeedsProceduralPrimitives = needsProcedural,
            .bindlessHandle = resource != nullptr
                ? resource->bindlessHandle
                : BindlessHandle{},
            .sampledImageBindlessHandle = resource != nullptr
                ? resource->sampledImageBindlessHandle
                : BindlessHandle{},
        };
        if (field.isTemporal()) {
            binding.temporal = true;
            const auto found = frameTemporalFieldMap.find(
                makeTemporalFieldMapKey(node.name, field.visibility, field.name));
            if (found != frameTemporalFieldMap.end() && found->second != nullptr) {
                binding.temporalValid = found->second->valid;
                binding.temporalInvalidationRevision = found->second->invalidationRevision;
                binding.logicalId = found->second->logicalId;
                binding.version = found->second->version;
            }
        }
        bindings.push_back(std::move(binding));
    }

    if (resourceRegistry != nullptr && usesBindlessResource(node)) {
        phase.next("Bind resource registry");
        if (auto commandResult = resourceRegistry->bind(commandBuffer, bindlessLeases); !commandResult) { return commandResult; }
    }

    phase.next("Build execution context");
    StreamerSubsystem* upload = streamerSubsystem();
    const bool usesView = frameViewBuffer != nullptr && !node.sceneBinding.localView;
    executionProperties = node.effectiveProperties;
    if (usesView) {
        // Compatibility adapter for passes still using the packed camera ABI.
        // Authored node properties remain untouched; RenderView is authoritative.
        executionProperties["camera"] = frameCameraProperties;
        executionProperties["temporalJitter"] = frameView.frame[2] != 0;
    }
    prepared.reset(new RenderGraphExecutionContext(
        commandBuffer,
        frameIndex,
        node.executionWidth,
        node.executionHeight,
        node.name,
        executionProperties,
        std::move(bindings),
        historyResources,
        graphHistoryResources,
        upload != nullptr ? upload->streamer() : nullptr,
        node.sceneBinding.source != nullptr ? node.sceneBinding.source : runtimeScene,
        world,
        subsystemHost));
    auto& context = *prepared;
    context.displayWidth_ = width;
    context.displayHeight_ = height;
    if (activeExecutionCapture) {
        context.executionCapture_ = &activeExecutionCapture->passes[passIndex];
        context.capturedImports_ = &capturedImports[passIndex];
    }
    context.preparedScene_ = node.preparedScene;
    context.preparationWorkerLimit_ = preparationWorkerLimit;
    context.preparationBatchWorkload_ = preparationBatchWorkload;
    context.workerIntervals_ = workerIntervals;
    context.viewConstants_ = usesView ? &frameView : nullptr;
    context.viewConstantsBuffer_ = usesView ? frameViewBuffer : nullptr;
    context.debugObserver_ = debugObserver;
    context.debugPassId_ = node.id;
    context.resourceSnapshot_ = passIndex < activePassSnapshots.size() ? activePassSnapshots[passIndex] : nullptr;
    if (passIndex < activePassHostBarrier.size() && activePassHostBarrier[passIndex]) {
        commandBuffer.hostWriteBarrier();
    }
    node.pass->prepareResourceMetadata(context);
    if (snapshots) {
        snapshots->reserve(context.bindings_.size());
        std::unordered_map<RenderGraphResource*, RenderGraphResource*> copies;
        for (auto& binding : context.bindings_) {
            if (!binding.resource) { continue; }
            if (binding.resource->type == RenderGraphResourceType::AccelerationStructure) { continue; }
            auto [entry, inserted] = copies.try_emplace(binding.resource);
            if (inserted) {
                snapshots->push_back(*binding.resource);
                entry->second = &snapshots->back();
            }
            binding.resource = entry->second;
        }
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::prepareRecording(
    NodeRecording& recording,
    CommandBuffer& commands,
    CompiledNode& node,
    uint64_t frameIndex,
    std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile)
{
    CPUProfileScope setup(recordingProfile, recordingProfile ? "Set up pass / " + node.name : std::string{});
    recording.node = &node;
    recording.stats = {.id = node.id, .name = node.name, .type = node.type, .queue = recordingQueue->type()};
    auto result = prepareNode(commands, node, frameIndex, recording.properties, recording.context,
        workerIntervals, recordingProfile, &recording.resources);
    if (!result) { return result; }
    CPUProfileScope timing(recordingProfile, "Initialize pass timing");
    if (activeGpuTimingSlot && activeGpuTimingValid) {
        auto& slot = *activeGpuTimingSlot;
        const uint32_t queue = timingQueueIndex();
        constexpr uint32_t queries = 2 * (256 + 1);
        if (slot.queryPools[queue] && slot.used[queue] + queries <= slot.queryCount) {
            recording.queryPool = slot.queryPools[queue].get();
            recording.queueIndex = queue;
            recording.firstQuery = slot.firstQuery;
            recording.nextQuery = slot.used[queue];
            slot.used[queue] += queries;
            recording.endQuery = slot.used[queue];
        } else if (slot.queryPools[queue]) { recording.profilingOverflow = true; }
        recording.profile.active = slot.profile.active;
    }
    recording.passTimer = recording.beginInterval(commands);
    timing.end();
    setup.end();
    const auto begin = std::chrono::steady_clock::now();
    {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
        result = node.pass->prepareExecution(*recording.context);
    }
    const RenderGraphCPUInterval interval{begin, RenderGraphLogClock::now()};
    recording.stats.cpuMilliseconds = interval.milliseconds();
    if (workerIntervals) { recording.stats.cpuPrepareInterval = interval; }
    return result;
}

Result<> RenderGraphExecutor::Impl::recordNode(NodeRecording& recording, bool captureCPUIntervals)
{
    auto& context = *recording.context;
    auto& commands = context.commandBuffer();
    auto& stats = recording.stats;
    const std::string marker = passProfileMarkerName(stats.name, stats.type);
    METALLIC_TRACY_CPU_SCOPE(marker.c_str());
    const profiling::NsightProfileRange passMarker(profiling::NsightDomain::Render, marker.c_str(),
        profiling::NsightCategory::RenderPass, stats.id, profiling::nsightColorFromName(stats.type));
    RenderGraphGPULabels<CommandBuffer> labels(marker, debugLabelColorFromArgb(profiling::nsightColorFromName(stats.type)));
    labels.resume(commands);
    tracyGpuProfiler.beginZone(recording.profile, marker);
    context.beginProfile_ = [&](CommandBuffer& buffer, std::string_view name, uint32_t parent) {
        if (stats.sections.size() >= 256) { recording.profilingOverflow = true; return UINT32_MAX; }
        const auto index = uint32_t(stats.sections.size());
        stats.sections.push_back({.name = std::string(name), .parent = parent, .queue = stats.queue});
        labels.begin(name, debugLabelColorFromArgb(profiling::nsightColorFromName(name)));
        recording.sectionTimers.push_back(recording.beginInterval(buffer));
        return index;
    };
    context.endProfile_ = [&](CommandBuffer& buffer, uint32_t index, RenderGraphCPUInterval interval) {
        auto& section = stats.sections[index];
        section.cpuMilliseconds = interval.milliseconds();
        section.cpuInterval = interval;
        recording.endInterval(buffer, recording.sectionTimers[index]);
        labels.end();
    };
    context.cpuProfile_ = [&](std::span<const RenderGraphProfileSection> samples, uint32_t parent) {
        if (stats.sections.size() + samples.size() > 256) { recording.profilingOverflow = true; return; }
        const uint32_t base = uint32_t(stats.sections.size());
        for (uint32_t i = 0; i < samples.size(); ++i) {
            auto section = samples[i];
            section.parent = section.parent < i ? base + section.parent : parent;
            section.cpuOnly = true;
            section.gpuTimingAvailable = false;
            section.gpuMilliseconds = 0;
            stats.sections.push_back(std::move(section));
            recording.sectionTimers.push_back({});
        }
    };
    context.streamingProfile_ = [&](SceneStreamingProfile sample) { recording.streaming.push_back(std::move(sample)); };
    const auto begin = std::chrono::steady_clock::now();
    {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::workerExecuteNs);
        ScopedShaderDependencyCapture executeCapture(recording.node->shaderDependencies.get());
        recording.result = recording.node->pass->execute(context);
    }
    const RenderGraphCPUInterval interval{begin, RenderGraphLogClock::now()};
    stats.cpuMilliseconds += interval.milliseconds();
    if (captureCPUIntervals) { stats.cpuExecuteInterval = interval; }
    if (recording.result) {
        recording.result = collectTemporalPublications(commands, context, *recording.node, recording.temporalPublications);
    }
    if (recording.result) {
        const size_t passIndex = size_t(recording.node - executionList.data());
        const auto beforePostSync = context.executionCapture_ ? commands.synchronizationStats() : SynchronizationStats{};
        recording.result = applyAccessPlanPostBarriers(commands,
            accessPlan.passes[accessPlanPassOffset + passIndex], accessBindings, accessPlanQueues);
        if (recording.result && context.executionCapture_) {
            const auto delta = synchronizationDelta(beforePostSync, commands.synchronizationStats());
            context.executionCapture_->synchronization.calls += delta.calls;
            context.executionCapture_->synchronization.memoryBarriers += delta.memoryBarriers;
            context.executionCapture_->synchronization.imageTransitions += delta.imageTransitions;
            context.executionCapture_->synchronization.coalescedResources += delta.coalescedResources;
        }
    }
    tracyGpuProfiler.endZone(recording.profile);
    if (recording.result) { recording.endInterval(commands, recording.passTimer); }
    labels.suspend();
    if (recording.result) { recording.result = commands.end(); }
    if (context.executionCapture_) { context.executionCapture_->recorded = recording.result.has_value(); }
    return recording.result;
}

void RenderGraphExecutor::Impl::mergeRecording(NodeRecording& recording)
{
    lastExecutionStats.profilingOverflow |= recording.profilingOverflow;
    if (recording.context) { lastExecutionStats.preparationTaskCount += recording.context->preparationTaskCount_; }
    activeGpuTimingValid &= recording.timingValid;
    if (activeGpuTimingSlot) {
        activeGpuTimingSlot->nodeTimers.push_back(recording.passTimer);
        activeGpuTimingSlot->sectionTimers.push_back(std::move(recording.sectionTimers));
        for (auto& zone : recording.profile.zones) { activeGpuTimingSlot->profile.zones.push_back(std::move(zone)); }
    }
    for (auto& sample : recording.streaming) { lastExecutionStats.streaming.push_back(std::move(sample)); }
    if (!recording.result) {
        spdlog::error("[RenderGraph] Parallel recording of '{}' failed: {}", recording.stats.name, resultToString(recording.result));
    }
    lastExecutionStats.nodes.push_back(std::move(recording.stats));
}

Result<> RenderGraphExecutor::Impl::executeNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
    const RenderGraphExecutionContext::ParallelRecorder& parallel,
    std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile,
    std::vector<PendingTemporalPublication>* outTemporalPublications,
    MeshletStreamRuntime::RequestReadbackSubmission* submitReadback)
{
    CPUProfileScope setup(recordingProfile, recordingProfile ? "Set up pass / " + node.name : std::string{});
    RenderGraphProperties executionProperties;
    std::unique_ptr<RenderGraphExecutionContext> prepared;
    auto preparation = prepareNode(commandBuffer, node, frameIndex, executionProperties, prepared, workerIntervals, recordingProfile);
    if (!preparation) { return preparation; }
    CPUProfileScope timing(recordingProfile, "Initialize pass timing");
    auto& context = *prepared;
    StreamerSubsystem* upload = streamerSubsystem();
    const std::string markerName = passProfileMarkerName(node.name, node.type);
    METALLIC_TRACY_CPU_SCOPE(markerName.c_str());
    const uint32_t markerColor = profiling::nsightColorFromName(node.type);
    const profiling::NsightProfileRange passMarker(
        profiling::NsightDomain::Render,
        markerName.c_str(),
        profiling::NsightCategory::RenderPass,
        node.id,
        markerColor);
    const size_t nodeIndex = lastExecutionStats.nodes.size();
    lastExecutionStats.nodes.push_back({.id = node.id, .name = node.name, .type = node.type,
        .queue = recordingQueue ? recordingQueue->type() : QueueType::Graphics});
    // Timestamp scopes may span the graphics producer/join. Recreate balanced
    // label ranges on each branch so Nsight sees the work and its ancestry
    // on the queue that executes it.
    RenderGraphGPULabels<CommandBuffer> labels(markerName, debugLabelColorFromArgb(markerColor));
    labels.resume(commandBuffer);
    if (parallel) {
        context.parallelRecorder_ = [&](RenderGraphExecutionContext& current,
            const RenderGraphExecutionContext::CommandRecorder& compute,
            const RenderGraphExecutionContext::CommandRecorder& graphics) -> Result<> {
            labels.suspend();
            const auto branch = [&](CommandBuffer& commands,
                const RenderGraphExecutionContext::CommandRecorder& record) {
                labels.resume(commands);
                const Result<> result = record(commands);
                labels.suspend();
                return result;
            };
            const Result<> result = parallel(current,
                [&](CommandBuffer& commands) { return branch(commands, compute); },
                [&](CommandBuffer& commands) { return branch(commands, graphics); });
            // A failed fork may leave current pointing at an ended producer.
            // Outer RAII scopes must not emit timestamps into that recording.
            if (!result) { activeGpuTimingValid = false; }
            if (result) {
                labels.resume(current.commandBuffer());
            }
            return result;
        };
    }
    const TimerRef passTimer = beginInterval(commandBuffer);
    if (activeGpuTimingSlot) {
        activeGpuTimingSlot->nodeTimers.push_back(passTimer);
        activeGpuTimingSlot->sectionTimers.emplace_back();
        tracyGpuProfiler.beginZone(activeGpuTimingSlot->profile, markerName);
    }
    context.beginProfile_ = [&, nodeIndex](CommandBuffer& commands, std::string_view name, uint32_t parent) {
        auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
        if (sections.size() >= 256) { lastExecutionStats.profilingOverflow = true; return UINT32_MAX; }
        const uint32_t index = uint32_t(sections.size());
        sections.push_back({.name = std::string(name), .parent = parent,
            .queue = recordingQueue ? recordingQueue->type() : QueueType::Graphics});
        labels.begin(name, debugLabelColorFromArgb(profiling::nsightColorFromName(name)));
        const TimerRef timer = beginInterval(commands);
        if (activeGpuTimingSlot) { activeGpuTimingSlot->sectionTimers[nodeIndex].push_back(timer); }
        return index;
    };
    context.endProfile_ = [&, nodeIndex](CommandBuffer& commands, uint32_t index, RenderGraphCPUInterval interval) {
        auto& section = lastExecutionStats.nodes[nodeIndex].sections[index];
        section.cpuMilliseconds = interval.milliseconds();
        section.cpuInterval = interval;
        if (activeGpuTimingSlot) { endInterval(commands, activeGpuTimingSlot->sectionTimers[nodeIndex][index]); }
        // On fork failure the producer has ended and its labels are already
        // closed; only unwind logical scopes while the pass returns its error.
        labels.end();
    };
    context.cpuProfile_ = [&, nodeIndex](std::span<const RenderGraphProfileSection> samples, uint32_t parent) {
        auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
        if (sections.size() + samples.size() > 256) { lastExecutionStats.profilingOverflow = true; return; }
        const uint32_t base = uint32_t(sections.size());
        for (uint32_t i = 0; i < samples.size(); ++i) {
            auto section = samples[i];
            section.parent = section.parent < i ? base + section.parent : parent;
            section.cpuOnly = true;
            section.gpuTimingAvailable = false;
            section.gpuMilliseconds = 0;
            sections.push_back(std::move(section));
            // Keep indices aligned without allocating a GPU timestamp pair.
            if (activeGpuTimingSlot) { activeGpuTimingSlot->sectionTimers[nodeIndex].push_back({}); }
        }
    };
    context.streamingProfile_ = [&](SceneStreamingProfile sample) { lastExecutionStats.streaming.push_back(std::move(sample)); };
    timing.end();
    setup.end();
    const auto cpuBegin = std::chrono::steady_clock::now();
    const auto featureReservation = firstFeatureReservations.find(node.name);
    const bool firstFeature = featureReservation != firstFeatureReservations.end() && bool(featureReservation->second);
    if (firstFeature) { device->logMemoryBudget("before first external feature"); }
    std::string streamingLog;
    std::string_view activePhase = "execute";
    size_t phaseSectionCount = lastExecutionStats.nodes[nodeIndex].sections.size();
    const auto beginPhase = [&](std::string_view phase) {
        activePhase = phase;
        phaseSectionCount = lastExecutionStats.nodes[nodeIndex].sections.size();
    };
    Result<> result;
    if (upload && node.preparedScene) {
        beginPhase("Streamer prepare");
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::scenePrepareNs);
        auto scope = context.profileScope("Streamer prepare");
        MeshletStreamFrameDesc view;
        view.freezeRasterSnapshot = context.properties().value("benchmarkFreezeStreaming", false);
        view.freezeSourceResidency = context.properties().value("benchmarkFreezeResidency", false);
        view.benchmarkDemandTraversal = context.properties().value("benchmarkDemandTraversal", false);
        view.diagnosticBlasResetEpoch = context.properties().value("benchmarkBlasResetEpoch", 0u);
        view.diagnosticBlasStorageBytes = context.properties().value("benchmarkBlasStorageBytes", 0u);
        result = upload->recordSceneBegin(*node.preparedScene, node.sceneRequirements, context, view, streamingLog);
    }
    const bool sceneReady = !node.preparedScene || node.preparedScene->ready;
    if (result && sceneReady) {
        beginPhase("prepareExecution");
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
        const auto begin = workerIntervals ? RenderGraphLogClock::now() : RenderGraphLogClock::time_point{};
        result = node.pass->prepareExecution(context);
        if (workerIntervals) {
            lastExecutionStats.nodes[nodeIndex].cpuPrepareInterval = RenderGraphCPUInterval{begin, RenderGraphLogClock::now()};
        }
    }
    if (result && sceneReady && upload && node.preparedScene && node.preparedScene->geometry) {
        beginPhase("Streamer traversal");
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::scenePrepareNs);
        MeshletStreamFrameDesc view;
        node.pass->describeSceneView(context, view);
        result = upload->recordSceneTraversal(*node.preparedScene, context, view,
            [&](std::string_view point) { node.pass->sceneTraversalCheckpoint(context, point); });
    }
    if (result && sceneReady) {
        beginPhase("execute");
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::serialExecuteNs);
        const auto begin = workerIntervals ? RenderGraphLogClock::now() : RenderGraphLogClock::time_point{};
        {
            ScopedShaderDependencyCapture executeCapture(node.shaderDependencies.get());
            result = node.pass->execute(context);
        }
        if (result && outTemporalPublications != nullptr) {
            beginPhase("temporalPublications");
            result = collectTemporalPublications(context.commandBuffer(), context, node, *outTemporalPublications);
        }
        if (workerIntervals) {
            lastExecutionStats.nodes[nodeIndex].cpuExecuteInterval = RenderGraphCPUInterval{begin, RenderGraphLogClock::now()};
        }
    }
    if (result && sceneReady && upload && node.preparedScene) {
        beginPhase("Streamer end");
        result = upload->recordSceneEnd(*node.preparedScene, context, submitReadback);
    }
    if (firstFeature) {
        firstFeatureReservations.erase(featureReservation);
        device->logMemoryBudget("after first external feature");
    }
    if (!result) {
        const auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
        const std::string_view location = sections.size() > phaseSectionCount
            ? std::string_view(sections.back().name) : activePhase;
        spdlog::error("[RenderGraph] Pass '{}' ({}) failed in '{}': {}", node.name, node.type,
            location, resultToString(result));
        if (!streamingLog.empty()) { spdlog::error("[Streamer] {}", streamingLog); }
    }
    if (result && upload != nullptr) {
        auto scope = context.profileScope("Upload flush");
        result = upload->flush(context.commandBuffer());
    }
    if (result) {
        const size_t passIndex = size_t(&node - executionList.data());
        const auto beforePostSync = context.executionCapture_
            ? context.commandBuffer().synchronizationStats()
            : SynchronizationStats{};
        result = applyAccessPlanPostBarriers(context.commandBuffer(),
            accessPlan.passes[accessPlanPassOffset + passIndex], accessBindings, accessPlanQueues);
        if (result && context.executionCapture_) {
            const auto delta = synchronizationDelta(beforePostSync, context.commandBuffer().synchronizationStats());
            context.executionCapture_->synchronization.calls += delta.calls;
            context.executionCapture_->synchronization.memoryBarriers += delta.memoryBarriers;
            context.executionCapture_->synchronization.imageTransitions += delta.imageTransitions;
            context.executionCapture_->synchronization.coalescedResources += delta.coalescedResources;
        }
    }
    lastExecutionStats.preparationTaskCount += context.preparationTaskCount_;
    const RenderGraphCPUInterval interval{cpuBegin, RenderGraphLogClock::now()};
    lastExecutionStats.nodes[nodeIndex].cpuMilliseconds = interval.milliseconds();
    lastExecutionStats.nodes[nodeIndex].cpuInterval = interval;
    if (activeGpuTimingSlot) { tracyGpuProfiler.endZone(activeGpuTimingSlot->profile); }
    if (result) { endInterval(context.commandBuffer(), passTimer); }
    labels.suspend();
    if (result && debugObserver && !context.debugAfterPassPublished_) { context.debugCheckpoint("AfterPass"); }
    if (context.executionCapture_) { context.executionCapture_->recorded = result.has_value(); }
    return result;
}

} // namespace metallic::render
