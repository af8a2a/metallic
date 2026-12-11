#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Profiling/CPUProfile.h"

#include "Runtime/Render/Core/HistoryResources.h"

#include <algorithm>
#include <utility>

namespace metallic::render {

struct RenderSubsystemHost::Record {
    RenderSubsystemRegistration registration;
    std::unique_ptr<IRenderSubsystem> instance;
    std::shared_ptr<ShaderHotReloadDependencyTracker> shaderDependencies =
        std::make_shared<ShaderHotReloadDependencyTracker>();
    bool activating = false;
};

RenderSubsystemHost::RenderSubsystemHost() = default;

RenderSubsystemHost::~RenderSubsystemHost()
{
    shutdown();
}

bool RenderSubsystemHost::registerSubsystem(
    RenderSubsystemRegistration registration,
    std::string& log)
{
    if (registration.id.empty() || !registration.factory) {
        log = "Render subsystem registration requires a non-empty id and factory";
        return false;
    }
    if (records_.contains(registration.id)) {
        log = "Render subsystem '" + registration.id + "' is already registered";
        return false;
    }
    for (const std::string& dependency : registration.dependencies) {
        if (dependency.empty() || dependency == registration.id) {
            log = "Render subsystem '" + registration.id + "' has an invalid dependency";
            return false;
        }
    }

    const std::string id = registration.id;
    auto record = std::make_unique<Record>();
    record->registration = std::move(registration);
    records_.emplace(id, std::move(record));
    return true;
}

Result<> RenderSubsystemHost::initialize(Device& device, uint32_t frameSlotCount, std::string& log)
{
    if (frameSlotCount == 0) {
        log = "RenderSubsystemHost frameSlotCount must be non-zero";
        return makeError(Error::InvalidArgument);
    }
    if (device_ != nullptr && device_ != &device) {
        log = "RenderSubsystemHost cannot be rebound to another Device without shutdown";
        return makeError(Error::InvalidArgument);
    }
    device_ = &device;
    frameSlotCount_ = frameSlotCount;
    retiredByFrameSlot_.resize(frameSlotCount_);
    return {};
}

Result<> RenderSubsystemHost::activate(RenderSubsystemId id, std::string& log)
{
    const RenderSubsystemId ids[] = {id};
    return activate(ids, log);
}

Result<> RenderSubsystemHost::activate(std::span<const RenderSubsystemId> ids, std::string& log)
{
    if (device_ == nullptr) {
        log = "RenderSubsystemHost must be initialized before activation";
        return makeError(Error::InvalidArgument);
    }
    for (RenderSubsystemId id : ids) {
        std::vector<std::string> stack;
        Result<> result = activateRecursive(std::string(id), stack, log);
        if (!result) {
            return result;
        }
    }
    return {};
}

Result<> RenderSubsystemHost::activateRecursive(
    const std::string& id,
    std::vector<std::string>& stack,
    std::string& log)
{
    auto iter = records_.find(id);
    if (iter == records_.end()) {
        log = "Render subsystem dependency is not registered: '" + id + "'";
        return makeError(Error::InvalidArgument);
    }
    Record& record = *iter->second;
    if (record.instance != nullptr) {
        return {};
    }
    if (record.activating) {
        auto cycleBegin = std::find(stack.begin(), stack.end(), id);
        log = "Render subsystem dependency cycle: ";
        for (auto cycleIter = cycleBegin; cycleIter != stack.end(); ++cycleIter) {
            if (cycleIter != cycleBegin) {
                log += " -> ";
            }
            log += *cycleIter;
        }
        log += " -> " + id;
        return makeError(Error::InvalidArgument);
    }

    record.activating = true;
    stack.push_back(id);
    for (const std::string& dependency : record.registration.dependencies) {
        Result<> result = activateRecursive(dependency, stack, log);
        if (!result) {
            stack.pop_back();
            record.activating = false;
            return result;
        }
    }
    stack.pop_back();
    record.activating = false;

    std::unique_ptr<IRenderSubsystem> instance = record.registration.factory();
    if (instance == nullptr) {
        log = "Render subsystem factory returned null for '" + id + "'";
        return makeError(Error::Failure);
    }
    record.shaderDependencies->clear();
    Result<> result;
    {
        ScopedShaderDependencyCapture capture(record.shaderDependencies.get());
        result = instance->initialize(RenderSubsystemInitContext{*device_, *this}, log);
    }
    if (!result) {
        log = "Render subsystem '" + id + "' initialization failed: " + log;
        return result;
    }
    instance->onWorldChanged(world_);
    record.instance = std::move(instance);
    activeOrder_.push_back(id);
    return {};
}

void RenderSubsystemHost::setWorld(RenderWorld* world)
{
    if (world_ == world) {
        return;
    }
    world_ = world;
    hasWorldFrameTime_ = false;
    for (const std::string& id : activeOrder_) {
        records_.at(id)->instance->onWorldChanged(world_);
    }
}

Result<> RenderSubsystemHost::beginFrame(
    uint64_t frameIndex,
    uint32_t frameSlot,
    HistoryResourceManager* historyResources,
    std::string& log,
    RenderFrameContext* frameResources,
    CPUProfileRecorder* profiler)
{
    if (device_ == nullptr || frameActive_ || frameSlot >= frameSlotCount_) {
        log = "RenderSubsystemHost beginFrame received invalid frame state";
        return makeError(Error::InvalidArgument);
    }
    if (frameResources != nullptr &&
        (!frameResources->recording() || frameResources->slotIndex() != frameSlot)) {
        log = "RenderSubsystemHost requires a recording frame with the same slot";
        return makeError(Error::InvalidArgument);
    }
    if (std::any_of(pendingTransactions_.begin(), pendingTransactions_.end(),
            [](const auto& transaction) { return !transaction->resolved(); })) {
        log = "Previous subsystem recording must be submitted or cancelled before beginFrame";
        return makeError(Error::InvalidArgument);
    }
    CPUProfileScope phaseProfile(profiler, "Subsystems / Begin frame");
    deferredReleases_.collect();
    std::erase_if(pendingCompletions_, [](const auto& point) { return point.isComplete(); });
    retiredByFrameSlot_[frameSlot].clear();
    frameResources_ = frameResources;
    if (frameResources_ != nullptr) {
        const auto& completion = frameResources_->completion();
        if (std::none_of(pendingCompletions_.begin(), pendingCompletions_.end(),
                [&](const auto& point) { return point.sameSubmission(completion); })) {
            pendingCompletions_.push_back(completion);
        }
    }
    frameIndex_ = frameIndex;
    frameSlot_ = frameSlot;
    historyResources_ = historyResources;
    frameActive_ = true;
    begunSubsystemCount_ = 0;
    preGraphOrder_.clear();
    const auto worldFrameTime = std::chrono::steady_clock::now();
    if (world_ != nullptr && hasWorldFrameTime_) {
        const double elapsed = std::chrono::duration<double>(worldFrameTime - lastWorldFrameTime_).count();
        world_->advanceWorldEnvironment(fixedEnvironmentStepSeconds_.value_or(elapsed));
    }
    lastWorldFrameTime_ = worldFrameTime;
    hasWorldFrameTime_ = true;
    bool sunLightingOnly = false;
    lastChanges_ = world_ != nullptr ? world_->consumeChanges(&sunLightingOnly) : RenderChangeBits::None;

    const RenderSubsystemFrameContext context = frameContext(nullptr, nullptr);
    for (const std::string& id : activeOrder_) {
        RenderChangeBits subsystemChanges = RenderChangeBits::None;
        CPUProfileScope hookProfile(profiler, id);
        auto& record = *records_.at(id);
        ScopedShaderDependencyCapture capture(record.shaderDependencies.get());
        Result<> result = record.instance->beginFrame(context, subsystemChanges, log);
        hookProfile.end();
        ++begunSubsystemCount_;
        lastChanges_ |= subsystemChanges;
        sunLightingOnly &= !hasRenderChange(subsystemChanges,
            RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory);
        if (!result) {
            log = "Render subsystem '" + id + "' beginFrame failed: " + log;
            phaseProfile.end();
            endFrame(profiler);
            return result;
        }
    }
    if (historyResources_ != nullptr) {
        if (hasRenderChange(lastChanges_, RenderChangeBits::InvalidateTemporalHistory)) {
            const auto lightingOnly = RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
            const auto geometryOnly = RenderChangeBits::Geometry | RenderChangeBits::InvalidateTemporalHistory;
            auto reason = HistoryInvalidationReason::Discontinuity;
            if (lastChanges_ == lightingOnly) {
                reason = sunLightingOnly ? HistoryInvalidationReason::SunLightingChange : HistoryInvalidationReason::LightingChange;
            }
            if (lastChanges_ == geometryOnly) { reason = HistoryInvalidationReason::GeometryMotion; }
            historyResources_->invalidateAll(reason);
        }
    }
    return {};
}

bool RenderSubsystemHost::dependencyClosure(
    std::span<const RenderSubsystemId> ids,
    std::vector<std::string>& outIds,
    std::string& log) const
{
    std::unordered_map<std::string, bool> included;
    std::function<bool(const std::string&)> include = [&](const std::string& id) {
        const auto iter = records_.find(id);
        if (iter == records_.end() || iter->second->instance == nullptr) {
            log = "Render subsystem is not active: '" + id + "'";
            return false;
        }
        if (included[id]) {
            return true;
        }
        for (const std::string& dependency : iter->second->registration.dependencies) {
            if (!include(dependency)) {
                return false;
            }
        }
        included[id] = true;
        return true;
    };
    for (RenderSubsystemId id : ids) {
        if (!include(std::string(id))) {
            return false;
        }
    }
    for (const std::string& id : activeOrder_) {
        if (included[id]) {
            outIds.push_back(id);
        }
    }
    return true;
}

Result<> RenderSubsystemHost::recordPreGraph(
    CommandBuffer& commandBuffer,
    Streamer* streamer,
    std::span<const RenderSubsystemId> requiredSubsystems,
    std::string& log,
    CPUProfileRecorder* profiler)
{
    if (!frameActive_) {
        log = "RenderSubsystemHost recordPreGraph requires an active frame";
        return makeError(Error::InvalidArgument);
    }
    CPUProfileScope phaseProfile(profiler, "Subsystems / Pre-graph");
    std::vector<std::string> closure;
    if (!dependencyClosure(requiredSubsystems, closure, log)) {
        return makeError(Error::InvalidArgument);
    }
    preGraphOrder_.clear();
    const RenderSubsystemFrameContext context = frameContext(&commandBuffer, streamer);
    for (const std::string& id : closure) {
        CPUProfileScope hookProfile(profiler, id);
        auto& record = *records_.at(id);
        ScopedShaderDependencyCapture capture(record.shaderDependencies.get());
        Result<> result = record.instance->recordPreGraph(context, log);
        hookProfile.end();
        preGraphOrder_.push_back(id);
        if (!result) {
            log = "Render subsystem '" + id + "' recordPreGraph failed: " + log;
            return result;
        }
    }
    return {};
}

Result<> RenderSubsystemHost::recordPostGraph(
    CommandBuffer& commandBuffer,
    Streamer* streamer,
    std::span<const RenderSubsystemId> requiredSubsystems,
    std::string& log,
    CPUProfileRecorder* profiler)
{
    if (!frameActive_) {
        log = "RenderSubsystemHost recordPostGraph requires an active frame";
        return makeError(Error::InvalidArgument);
    }
    CPUProfileScope phaseProfile(profiler, "Subsystems / Post-graph");
    (void)requiredSubsystems;
    const RenderSubsystemFrameContext context = frameContext(&commandBuffer, streamer);
    Result<> firstFailure;
    std::string failures;
    for (auto iter = preGraphOrder_.rbegin(); iter != preGraphOrder_.rend(); ++iter) {
        std::string hookLog;
        CPUProfileScope hookProfile(profiler, *iter);
        auto& record = *records_.at(*iter);
        ScopedShaderDependencyCapture capture(record.shaderDependencies.get());
        Result<> result = record.instance->recordPostGraph(context, hookLog);
        hookProfile.end();
        if (!result) {
            if (firstFailure) {
                firstFailure = result;
            }
            if (!failures.empty()) {
                failures += '\n';
            }
            failures += "Render subsystem '" + *iter + "' recordPostGraph failed: " + hookLog;
        }
    }
    preGraphOrder_.clear();
    if (!firstFailure) {
        log = std::move(failures);
    }
    return firstFailure;
}

std::vector<std::string> RenderSubsystemHost::debugSubsystemIds(std::span<const RenderSubsystemId> requiredSubsystems) const
{
    std::vector<std::string> ids;
    std::string log;
    if (!dependencyClosure(requiredSubsystems, ids, log)) { ids.clear(); }
    return ids;
}

void RenderSubsystemHost::publishDebugResources(CommandBuffer& commands, Streamer* streamer,
    std::span<const RenderSubsystemId> requiredSubsystems, IRenderDebugObserver& observer)
{
    if (!frameActive_) { return; }
    const auto context = frameContext(&commands, streamer);
    for (const auto& id : debugSubsystemIds(requiredSubsystems)) {
        std::vector<DebugResourceBinding> bindings;
        records_.at(id)->instance->appendDebugBindings(context, bindings);
        for (auto& binding : bindings) {
            binding.metadata["subsystem"] = id;
            binding.metadata["resourceName"] = binding.id;
            binding.id = "subsystem." + id + "." + binding.id;
        }
        observer.boundary(commands, "AfterGraph", UINT32_MAX, "subsystem." + id, bindings, debug::DebugValue::object());
    }
}

Result<> RenderSubsystemHost::reloadShaders(std::string& log)
{
    return reloadShaders({}, log);
}

bool RenderSubsystemHost::hasDirtyShaders(const std::unordered_set<std::string>& normalizedChangedFiles) const
{
    if (normalizedChangedFiles.empty()) { return !activeOrder_.empty(); }
    for (const std::string& id : activeOrder_) {
        const auto iter = records_.find(id);
        if (iter != records_.end() && iter->second->shaderDependencies &&
            iter->second->shaderDependencies->intersects(normalizedChangedFiles)) {
            return true;
        }
    }
    return false;
}

std::vector<std::shared_ptr<const ShaderHotReloadDependencyTracker>> RenderSubsystemHost::shaderDependencyTrackers() const
{
    std::vector<std::shared_ptr<const ShaderHotReloadDependencyTracker>> result;
    result.reserve(activeOrder_.size());
    for (const std::string& id : activeOrder_) {
        const auto iter = records_.find(id);
        if (iter != records_.end() && iter->second->shaderDependencies) {
            result.push_back(iter->second->shaderDependencies);
        }
    }
    return result;
}

Result<> RenderSubsystemHost::reloadShaders(std::span<const std::string> changedFiles, std::string& log)
{
    log.clear();
    if (device_ == nullptr || frameActive_) {
        log = "RenderSubsystemHost shader reload requires an initialized host outside a frame";
        return makeError(Error::InvalidArgument);
    }

    std::unordered_set<std::string> normalizedChanged;
    normalizedChanged.reserve(changedFiles.size());
    for (const std::string& path : changedFiles) {
        if (!path.empty()) { normalizedChanged.insert(normalizeHotReloadDependencyPath(path)); }
    }
    const bool filterByChanges = !normalizedChanged.empty();

    struct PendingSubsystemReload {
        Record* record = nullptr;
        std::unique_ptr<RenderSubsystemShaderReload> reload;
        std::shared_ptr<ShaderHotReloadDependencyTracker> nextDependencies;
    };
    std::vector<PendingSubsystemReload> preparedReloads;
    preparedReloads.reserve(activeOrder_.size());
    for (const std::string& id : activeOrder_) {
        Record& record = *records_.at(id);
        if (filterByChanges &&
            (!record.shaderDependencies || !record.shaderDependencies->intersects(normalizedChanged))) {
            continue;
        }
        std::string subsystemLog;
        std::unique_ptr<RenderSubsystemShaderReload> preparedReload;
        auto nextDependencies = std::make_shared<ShaderHotReloadDependencyTracker>();
        Result<> result;
        {
            ScopedShaderDependencyCapture capture(nextDependencies.get());
            result = record.instance->prepareShaderReload(RenderSubsystemInitContext{*device_, *this}, subsystemLog)
                .transform([&](auto value) { preparedReload = std::move(value); });
        }
        if (!result) {
            log = "Render subsystem '" + id + "' shader reload failed";
            if (!subsystemLog.empty()) {
                log += ": " + subsystemLog;
            }
            return result;
        }
        if (!subsystemLog.empty()) {
            if (!log.empty()) {
                log += '\n';
            }
            log += "Render subsystem '" + id + "': " + subsystemLog;
        }
        if (preparedReload != nullptr) {
            preparedReloads.push_back({&record, std::move(preparedReload), std::move(nextDependencies)});
        }
    }
    for (auto& pending : preparedReloads) {
        pending.reload->commit();
        if (pending.nextDependencies && !pending.nextDependencies->normalizedDependencies.empty()) {
            pending.record->shaderDependencies = std::move(pending.nextDependencies);
        }
    }
    return {};
}

void RenderSubsystemHost::endFrame(CPUProfileRecorder* profiler)
{
    profiling::CPUPhase phase("subsystems.endFrame");
    if (!frameActive_) {
        return;
    }
    CPUProfileScope phaseProfile(profiler, "Subsystems / End frame");
    const RenderSubsystemFrameContext context = frameContext(nullptr, nullptr);
    for (size_t index = begunSubsystemCount_; index > 0; --index) {
        const auto& id = activeOrder_[index - 1];
        CPUProfileScope hookProfile(profiler, id);
        records_.at(id)->instance->endFrame(context);
    }
    preGraphOrder_.clear();
    begunSubsystemCount_ = 0;
    historyResources_ = nullptr;
    frameActive_ = false;
    frameResources_ = nullptr;
}

void RenderSubsystemHost::shutdown()
{
    // Resolve callbacks while their subsystem owners are still alive.
    for (auto iter = pendingTransactions_.rbegin(); iter != pendingTransactions_.rend(); ++iter) {
        (*iter)->cancel();
    }
    pendingTransactions_.clear();
    endFrame();
    for (const auto& completion : pendingCompletions_) {
        (void)completion.wait();
    }
    (void)deferredReleases_.drain();
    pendingCompletions_.clear();
    for (auto iter = activeOrder_.rbegin(); iter != activeOrder_.rend(); ++iter) {
        Record& record = *records_.at(*iter);
        record.instance->shutdown();
        record.instance.reset();
    }
    activeOrder_.clear();
    preGraphOrder_.clear();
    retiredByFrameSlot_.clear();
    device_ = nullptr;
    world_ = nullptr;
    hasWorldFrameTime_ = false;
    frameSlotCount_ = 0;
    lastChanges_ = RenderChangeBits::None;
}

IRenderSubsystem* RenderSubsystemHost::get(RenderSubsystemId id)
{
    const auto iter = records_.find(std::string(id));
    return iter == records_.end() ? nullptr : iter->second->instance.get();
}

const IRenderSubsystem* RenderSubsystemHost::get(RenderSubsystemId id) const
{
    const auto iter = records_.find(std::string(id));
    return iter == records_.end() ? nullptr : iter->second->instance.get();
}

bool RenderSubsystemHost::isRegistered(RenderSubsystemId id) const
{
    return records_.contains(std::string(id));
}

bool RenderSubsystemHost::isActive(RenderSubsystemId id) const
{
    return get(id) != nullptr;
}

Result<std::shared_ptr<SubmissionTransaction>> RenderSubsystemHost::deferSubmission(
    CommandBuffer& commandBuffer, std::function<void()> submitted, std::function<void()> cancelled)
{
    std::erase_if(pendingTransactions_, [](const auto& transaction) { return transaction->resolved(); });
    auto transaction = std::make_shared<SubmissionTransaction>(std::move(submitted), std::move(cancelled));
    Result<> result = commandBuffer.addSubmissionTransaction(transaction);
    if (!result) { return makeError(result.error()); }
    pendingTransactions_.push_back(transaction);
    return transaction;
}

void RenderSubsystemHost::retire(std::shared_ptr<void> resource)
{
    if (resource == nullptr) {
        return;
    }
    // A replacement recorded in slot 1 may be cancelled while slot 0 still uses
    // the old generation. Keep a reference for every outstanding recording.
    for (const auto& completion : pendingCompletions_) {
        deferredReleases_.retire(completion, resource);
    }
    if (frameResources_ != nullptr) { return; }
    if (!frameActive_ || frameSlot_ >= retiredByFrameSlot_.size()) {
        return;
    }
    retiredByFrameSlot_[frameSlot_].push_back(std::move(resource));
}

RenderSubsystemFrameContext RenderSubsystemHost::frameContext(
    CommandBuffer* commandBuffer,
    Streamer* streamer) const
{
    return RenderSubsystemFrameContext{
        .device = *device_,
        .host = const_cast<RenderSubsystemHost&>(*this),
        .world = world_,
        .historyResources = historyResources_,
        .streamer = streamer,
        .commandBuffer = commandBuffer,
        .frameIndex = frameIndex_,
        .frameSlot = frameSlot_,
        .frameResources = frameResources_,
    };
}

} // namespace metallic::render
