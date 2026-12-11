#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Subsystem/RenderChangeBits.h"

#include <any>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metallic::render {

struct CPUProfileRecorder;
class HistoryResourceManager;
class RenderSubsystemHost;
class RenderWorld;
class Streamer;
class IRenderDebugObserver;
struct DebugResourceBinding;
struct ShaderHotReloadDependencyTracker;

using RenderSubsystemId = std::string_view;

struct RenderSubsystemInitContext {
    Device& device;
    RenderSubsystemHost& host;
};

struct RenderSubsystemFrameContext {
    Device& device;
    RenderSubsystemHost& host;
    RenderWorld* world = nullptr;
    HistoryResourceManager* historyResources = nullptr;
    Streamer* streamer = nullptr;
    CommandBuffer* commandBuffer = nullptr;
    uint64_t frameIndex = 0;
    uint32_t frameSlot = 0;
    RenderFrameContext* frameResources = nullptr;
};

class RenderSubsystemShaderReload {
public:
    virtual ~RenderSubsystemShaderReload() = default;
    virtual void commit() noexcept = 0;
};

class IRenderSubsystem {
public:
    virtual ~IRenderSubsystem() = default;

    virtual Result<> initialize(const RenderSubsystemInitContext&, std::string&) { return {}; }
    virtual void onWorldChanged(RenderWorld*) {}
    virtual Result<> beginFrame(
        const RenderSubsystemFrameContext&,
        RenderChangeBits&,
        std::string&)
    {
        return {};
    }
    virtual Result<> recordPreGraph(const RenderSubsystemFrameContext&, std::string&) { return {}; }
    virtual Result<> recordPostGraph(const RenderSubsystemFrameContext&, std::string&) { return {}; }
    // Called after all post-graph hooks on the joined graph command stream, only
    // when inspection is enabled. Publish local names and the owner's exact state;
    // pointers are borrowed for this callback and never retained by the UI.
    virtual void appendDebugBindings(const RenderSubsystemFrameContext&, std::vector<DebugResourceBinding>&) {}
    [[nodiscard]] virtual Result<std::unique_ptr<RenderSubsystemShaderReload>> prepareShaderReload(
        const RenderSubsystemInitContext&,
        std::string&)
    {
        return nullptr;
    }
    virtual void endFrame(const RenderSubsystemFrameContext&) {}
    virtual void shutdown() {}
};

using RenderSubsystemFactory = std::function<std::unique_ptr<IRenderSubsystem>()>;

struct RenderSubsystemRegistration {
    std::string id;
    std::vector<std::string> dependencies;
    RenderSubsystemFactory factory;
};

class RenderSubsystemHost {
public:
    RenderSubsystemHost();
    ~RenderSubsystemHost();

    RenderSubsystemHost(const RenderSubsystemHost&) = delete;
    RenderSubsystemHost& operator=(const RenderSubsystemHost&) = delete;
    RenderSubsystemHost(RenderSubsystemHost&&) noexcept = delete;
    RenderSubsystemHost& operator=(RenderSubsystemHost&&) noexcept = delete;

    bool registerSubsystem(RenderSubsystemRegistration registration, std::string& log);

    template <typename T>
    bool registerSubsystem(std::span<const RenderSubsystemId> dependencies, std::string& log)
    {
        RenderSubsystemRegistration registration;
        registration.id = std::string(T::kSubsystemId);
        registration.dependencies.reserve(dependencies.size());
        for (RenderSubsystemId dependency : dependencies) {
            registration.dependencies.emplace_back(dependency);
        }
        registration.factory = []() { return std::make_unique<T>(); };
        return registerSubsystem(std::move(registration), log);
    }

    template <typename T>
    bool registerSubsystem(std::string& log)
    {
        return registerSubsystem<T>({}, log);
    }

    template <typename T>
    bool configure(typename T::Desc desc, std::string& log)
    {
        const std::string id(T::kSubsystemId);
        if (isActive(id)) {
            log = "Render subsystem '" + id + "' is already active";
            return false;
        }
        configurations_[id] = std::move(desc);
        return true;
    }

    template <typename T>
    const typename T::Desc* configuration() const
    {
        const auto iter = configurations_.find(std::string(T::kSubsystemId));
        if (iter == configurations_.end()) {
            return nullptr;
        }
        return std::any_cast<typename T::Desc>(&iter->second);
    }

    Result<> initialize(Device& device, uint32_t frameSlotCount, std::string& log);
    Result<> activate(std::span<const RenderSubsystemId> ids, std::string& log);
    Result<> activate(RenderSubsystemId id, std::string& log);
    void setWorld(RenderWorld* world);
    void setFixedEnvironmentStepSeconds(double seconds) { fixedEnvironmentStepSeconds_ = seconds; }

    // The previous CPU recording must have been submitted or cancelled; its GPU
    // completion may still be pending in another slot.
    Result<> beginFrame(
        uint64_t frameIndex,
        uint32_t frameSlot,
        HistoryResourceManager* historyResources,
        std::string& log,
        RenderFrameContext* frameResources = nullptr,
        CPUProfileRecorder* profiler = nullptr);
    Result<> recordPreGraph(
        CommandBuffer& commandBuffer,
        Streamer* streamer,
        std::span<const RenderSubsystemId> requiredSubsystems,
        std::string& log,
        CPUProfileRecorder* profiler = nullptr);
    Result<> recordPostGraph(
        CommandBuffer& commandBuffer,
        Streamer* streamer,
        std::span<const RenderSubsystemId> requiredSubsystems,
        std::string& log,
        CPUProfileRecorder* profiler = nullptr);
    Result<> reloadShaders(std::string& log);
    Result<> reloadShaders(std::span<const std::string> changedFiles, std::string& log);
    [[nodiscard]] bool hasDirtyShaders(const std::unordered_set<std::string>& normalizedChangedFiles) const;
    [[nodiscard]] std::vector<std::shared_ptr<const ShaderHotReloadDependencyTracker>> shaderDependencyTrackers() const;
    std::vector<std::string> debugSubsystemIds(std::span<const RenderSubsystemId> requiredSubsystems) const;
    void publishDebugResources(CommandBuffer& commands, Streamer* streamer,
        std::span<const RenderSubsystemId> requiredSubsystems, IRenderDebugObserver& observer);
    void endFrame(CPUProfileRecorder* profiler = nullptr);
    void shutdown();

    IRenderSubsystem* get(RenderSubsystemId id);
    const IRenderSubsystem* get(RenderSubsystemId id) const;

    template <typename T>
    T* get()
    {
        return dynamic_cast<T*>(get(T::kSubsystemId));
    }

    template <typename T>
    const T* get() const
    {
        return dynamic_cast<const T*>(get(T::kSubsystemId));
    }

    bool isRegistered(RenderSubsystemId id) const;
    bool isActive(RenderSubsystemId id) const;
    RenderChangeBits lastChanges() const { return lastChanges_; }
    Device* device() const { return device_; }
    RenderWorld* world() const { return world_; }
    uint32_t frameSlotCount() const { return frameSlotCount_; }

    void retire(std::shared_ptr<void> resource);
    // Register before publishing state. endFrame only closes CPU recording;
    // Queue::submit commits, and frame/pool cancellation rolls back in reverse order.
    [[nodiscard]] Result<std::shared_ptr<SubmissionTransaction>> deferSubmission(
        CommandBuffer& commandBuffer, std::function<void()> submitted, std::function<void()> cancelled);

private:
    struct Record;

    std::chrono::steady_clock::time_point lastWorldFrameTime_{};
    std::optional<double> fixedEnvironmentStepSeconds_;
    bool hasWorldFrameTime_ = false;

    Result<> activateRecursive(const std::string& id, std::vector<std::string>& stack, std::string& log);
    bool dependencyClosure(
        std::span<const RenderSubsystemId> ids,
        std::vector<std::string>& outIds,
        std::string& log) const;
    RenderSubsystemFrameContext frameContext(CommandBuffer* commandBuffer, Streamer* streamer) const;

    std::unordered_map<std::string, std::unique_ptr<Record>> records_;
    std::unordered_map<std::string, std::any> configurations_;
    std::vector<std::string> activeOrder_;
    std::vector<std::string> preGraphOrder_;
    std::vector<std::vector<std::shared_ptr<void>>> retiredByFrameSlot_;
    std::vector<std::shared_ptr<SubmissionTransaction>> pendingTransactions_;
    DeferredReleaseQueue deferredReleases_;
    std::vector<GPUCompletionPoint> pendingCompletions_;
    RenderFrameContext* frameResources_ = nullptr;
    Device* device_ = nullptr;
    RenderWorld* world_ = nullptr;
    HistoryResourceManager* historyResources_ = nullptr;
    uint64_t frameIndex_ = 0;
    uint32_t frameSlot_ = 0;
    uint32_t frameSlotCount_ = 0;
    RenderChangeBits lastChanges_ = RenderChangeBits::None;
    size_t begunSubsystemCount_ = 0;
    bool frameActive_ = false;
};

} // namespace metallic::render
