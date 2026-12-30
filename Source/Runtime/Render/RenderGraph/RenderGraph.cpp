#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraphInternal.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Task/TaskSystem.h"
#include "Runtime/IO/DocumentFile.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace metallic::render {

bool renderGraphUsesLocalView(const RenderGraphProperties& properties)
{
    return properties.value("viewBinding",
        properties.value("sceneBinding", "world") == "asset" ? "local" : "global") == "local";
}

namespace {

struct RenderGraphPassRegistryEntry {
    std::string description;
    RenderGraphPassFactory factory;
    RenderGraphSceneDependency sceneDependency;
};

std::unordered_map<std::string, RenderGraphPassRegistryEntry>& passRegistry()
{
    static std::unordered_map<std::string, RenderGraphPassRegistryEntry> registry;
    return registry;
}

void normalizeSavedPassType(std::string& type)
{
    static constexpr std::pair<std::string_view, std::string_view> kLegacyPassTypes[] = {
        {"GPUDrivenPreviewPass", "VisibilityBufferPass"},
        {"SceneRtxdiPass", "SceneRTXDIPass"},
        {"RtxdiConfidencePass", "RTXDIConfidencePass"},
        {"RtxdiCompositePass", "RTXDICompositePass"},
        {"RtxcrMaterialSamplePass", "RTXCRMaterialSamplePass"},
        {"NrdDenoisePass", "NRDDenoisePass"},
        {"StreamlineDlssSrPass", "StreamlineDLSSSRPass"},
        {"StreamlineDlssRrPass", "StreamlineDLSSRRPass"},
        {"DlssNrPass", "DLSSNRPass"},
    };
    for (const auto& [legacy, canonical] : kLegacyPassTypes) {
        if (type == legacy) {
            // Honor custom registrations while retaining the existing visibility
            // pass migration, which always resolves to its canonical type.
            if (legacy != "GPUDrivenPreviewPass" && passRegistry().contains(type)) {
                return;
            }
            type = canonical;
            return;
        }
    }
}

void normalizeCameraDepthProperties(RenderGraphProperties& properties)
{
    if (!properties.is_object()) { return; }
    const auto camera = properties.find("camera");
    if (camera != properties.end() && camera->is_object()) { camera->erase("reversedZ"); }
}

void normalizeNodeDepthProperties(std::string_view type, RenderGraphProperties& properties)
{
    normalizeCameraDepthProperties(properties);
    if (properties.is_object() && (type == "DLSSNRPass" || type == "DlssNrPass")) {
        properties.erase("depthInverted");
    }
}

const RenderGraphProperties* findNestedProperty(
    const RenderGraphProperties& properties,
    std::string_view key)
{
    if (!properties.is_object() || key.empty()) {
        return nullptr;
    }

    const RenderGraphProperties* current = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(
            begin,
            dot == std::string_view::npos ? std::string_view::npos : dot - begin));
        if (part.empty() || !current->is_object()) {
            return nullptr;
        }
        const auto iter = current->find(part);
        if (iter == current->end()) {
            return nullptr;
        }
        current = &(*iter);
        if (dot == std::string_view::npos) {
            return current;
        }
        begin = dot + 1;
    }
    return nullptr;
}

const RenderGraphProperties& effectiveRuntimeSettingValue(
    const RenderGraphNode& node,
    const RenderGraphProperties& runtimeProperties,
    const RenderGraphRuntimeSetting& setting)
{
    if (const RenderGraphProperties* value = findNestedProperty(runtimeProperties, setting.key)) {
        return *value;
    }
    if (const RenderGraphProperties* value = findNestedProperty(node.properties, setting.key)) {
        return *value;
    }
    return setting.defaultValue;
}

bool runtimePropertiesRequireGraphRebuild(
    const RenderGraphNode& node,
    const RenderGraphProperties& newRuntimeProperties)
{
    std::unique_ptr<RenderGraphPass> pass = createRenderGraphPass(node.type);
    if (pass == nullptr) {
        return false;
    }
    pass->setProperties(node.properties);
    for (const RenderGraphRuntimeSetting& setting : pass->runtimeSettings()) {
        if (!setting.rebuildGraph) {
            continue;
        }
        const RenderGraphProperties& oldValue =
            effectiveRuntimeSettingValue(node, node.runtimeProperties, setting);
        const RenderGraphProperties& newValue =
            effectiveRuntimeSettingValue(node, newRuntimeProperties, setting);
        if (oldValue != newValue) {
            return true;
        }
    }
    return false;
}

bool setNestedProperty(
    RenderGraphProperties& properties,
    std::string_view key,
    RenderGraphProperties value)
{
    if (key.empty()) {
        return false;
    }
    if (!properties.is_object()) {
        properties = RenderGraphProperties::object();
    }

    RenderGraphProperties* object = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(
            begin,
            dot == std::string_view::npos ? std::string_view::npos : dot - begin));
        if (part.empty()) {
            return false;
        }
        if (dot == std::string_view::npos) {
            (*object)[part] = std::move(value);
            return true;
        }

        RenderGraphProperties& child = (*object)[part];
        if (!child.is_object()) {
            child = RenderGraphProperties::object();
        }
        object = &child;
        begin = dot + 1;
    }
    return false;
}

} // namespace

using namespace detail;
RenderGraphField& RenderGraphField::texture2D(uint32_t newWidth, uint32_t newHeight)
{
    resourceType = RenderGraphResourceType::Texture2D;
    textureType = TextureType::Texture2D;
    depth = 1;
    layerCount = 1;
    width = newWidth;
    height = newHeight;
    if (!accessMatchesResourceType(access, resourceType) || access == RenderGraphResourceAccess::None) {
        access = visibility == RenderGraphFieldVisibility::Input
            ? RenderGraphResourceAccess::TextureSampleRead
            : RenderGraphResourceAccess::TextureColorWrite;
    }
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::texture3D(uint32_t newWidth, uint32_t newHeight, uint32_t newDepth)
{
    texture2D(newWidth, newHeight);
    textureType = TextureType::Texture3D;
    depth = newDepth;
    matchOutputExtent = false;
    return *this;
}

RenderGraphField& RenderGraphField::buffer(uint64_t newSize, uint32_t newStructureStride)
{
    resourceType = RenderGraphResourceType::Buffer;
    size = newSize;
    structureStride = newStructureStride;
    if (!accessMatchesResourceType(access, resourceType) || access == RenderGraphResourceAccess::None) {
        access = visibility == RenderGraphFieldVisibility::Input
            ? RenderGraphResourceAccess::BufferShaderRead
            : RenderGraphResourceAccess::BufferStorageReadWrite;
    }
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::bufferLayout(std::string layout)
{
    debugLayout = std::move(layout);
    return *this;
}

RenderGraphField& RenderGraphField::setOptional(bool value)
{
    optional = value;
    return *this;
}

RenderGraphField& RenderGraphField::transient(RenderGraphInitialization initialization)
{
    lifetime = RenderGraphResourceLifetime::Transient;
    this->initialization = initialization;
    return *this;
}

RenderGraphField& RenderGraphField::temporalRead(std::string key, int32_t frameOffset, bool graphOwned, bool perPassScope)
{
    temporal.key = std::move(key);
    temporal.frameOffset = frameOffset;
    temporal.access = RenderGraphTemporalAccess::ReadPrevious;
    temporal.graphOwnedHistory = graphOwned;
    temporal.perPassScope = perPassScope;
    return *this;
}

RenderGraphField& RenderGraphField::temporalWrite(std::string key, bool graphOwned, bool perPassScope)
{
    temporal.key = std::move(key);
    temporal.frameOffset = 0;
    temporal.access = RenderGraphTemporalAccess::WriteCurrent;
    temporal.graphOwnedHistory = graphOwned;
    temporal.perPassScope = perPassScope;
    return *this;
}

RenderGraphField& RenderGraphField::accelerationStructure()
{
    resourceType = RenderGraphResourceType::AccelerationStructure;
    bindlessAccess = RenderGraphBindlessAccess::None;
    format = Format::Unknown;
    if (!accessMatchesResourceType(access, resourceType) || access == RenderGraphResourceAccess::None) {
        access = visibility == RenderGraphFieldVisibility::Input
            ? RenderGraphResourceAccess::AccelerationStructureShaderRead
            : RenderGraphResourceAccess::AccelerationStructureBuildWrite;
    }
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::accelerationStructureRead()
{
    resourceType = RenderGraphResourceType::AccelerationStructure;
    access = RenderGraphResourceAccess::AccelerationStructureShaderRead;
    return accelerationStructure();
}

RenderGraphField& RenderGraphField::buildRead()
{
    resourceType = RenderGraphResourceType::AccelerationStructure;
    access = RenderGraphResourceAccess::AccelerationStructureBuildRead;
    return accelerationStructure();
}

RenderGraphField& RenderGraphField::buildWrite()
{
    resourceType = RenderGraphResourceType::AccelerationStructure;
    access = RenderGraphResourceAccess::AccelerationStructureBuildWrite;
    return accelerationStructure();
}

RenderGraphField& RenderGraphField::buildReadWrite()
{
    resourceType = RenderGraphResourceType::AccelerationStructure;
    access = RenderGraphResourceAccess::AccelerationStructureBuildReadWrite;
    return accelerationStructure();
}

RenderGraphField& RenderGraphField::sampledRead()
{
    resourceType = RenderGraphResourceType::Texture2D;
    access = RenderGraphResourceAccess::TextureSampleRead;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::colorWrite()
{
    resourceType = RenderGraphResourceType::Texture2D;
    access = RenderGraphResourceAccess::TextureColorWrite;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::depthStencilWrite()
{
    resourceType = RenderGraphResourceType::Texture2D;
    access = RenderGraphResourceAccess::TextureDepthStencilWrite;
    applyAccessDefaults(*this);
    format = Format::D32Sfloat;
    return *this;
}

RenderGraphField& RenderGraphField::stageAccess(RenderGraphResourceAccess access, RenderGraphPassKind kind)
{
    internalAccesses.push_back({access, kind});
    usage = addTextureUsage(usage, textureUsageForAccess(access));
    bufferUsage = addBufferUsage(bufferUsage, bufferUsageForAccess(access));
    return *this;
}

RenderGraphField& RenderGraphField::storageRead()
{
    access = resourceType == RenderGraphResourceType::Buffer
        ? RenderGraphResourceAccess::BufferStorageRead
        : RenderGraphResourceAccess::TextureStorageRead;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::storageWrite()
{
    access = resourceType == RenderGraphResourceType::Buffer
        ? RenderGraphResourceAccess::BufferStorageWrite
        : RenderGraphResourceAccess::TextureStorageWrite;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::storageReadWrite()
{
    access = resourceType == RenderGraphResourceType::Buffer
        ? RenderGraphResourceAccess::BufferStorageReadWrite
        : RenderGraphResourceAccess::TextureStorageReadWrite;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::transferRead()
{
    access = resourceType == RenderGraphResourceType::Buffer
        ? RenderGraphResourceAccess::BufferTransferRead
        : RenderGraphResourceAccess::TextureTransferRead;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::transferWrite()
{
    access = resourceType == RenderGraphResourceType::Buffer
        ? RenderGraphResourceAccess::BufferTransferWrite
        : RenderGraphResourceAccess::TextureTransferWrite;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::shaderRead()
{
    resourceType = RenderGraphResourceType::Buffer;
    access = RenderGraphResourceAccess::BufferShaderRead;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::constantRead()
{
    resourceType = RenderGraphResourceType::Buffer;
    access = RenderGraphResourceAccess::BufferConstantRead;
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::bindlessSampledImage()
{
    resourceType = RenderGraphResourceType::Texture2D;
    bindlessAccess = RenderGraphBindlessAccess::SampledImage;
    if (!accessMatchesResourceType(access, resourceType) || access == RenderGraphResourceAccess::None) {
        access = RenderGraphResourceAccess::TextureSampleRead;
    }
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::bindlessBuffer()
{
    resourceType = RenderGraphResourceType::Buffer;
    bindlessAccess = RenderGraphBindlessAccess::Buffer;
    if (!accessMatchesResourceType(access, resourceType) || access == RenderGraphResourceAccess::None) {
        access = visibility == RenderGraphFieldVisibility::Input
            ? RenderGraphResourceAccess::BufferShaderRead
            : RenderGraphResourceAccess::BufferStorageReadWrite;
    }
    applyAccessDefaults(*this);
    return *this;
}

RenderGraphField& RenderGraphField::hostReadback()
{
    memoryLocation = MemoryLocation::HostReadback;
    return *this;
}

RenderGraphField& RenderPassReflection::addInput(std::string name, std::string description)
{
    return addTextureInput(std::move(name), std::move(description));
}

RenderGraphField& RenderPassReflection::addBindlessSampledInput(std::string name, std::string description)
{
    return addTextureInput(std::move(name), std::move(description)).bindlessSampledImage().sampledRead();
}

RenderGraphField& RenderPassReflection::addOutput(std::string name, std::string description)
{
    return addTextureOutput(std::move(name), std::move(description));
}

RenderGraphField& RenderPassReflection::addTextureInput(std::string name, std::string description)
{
    fields_.push_back(RenderGraphField{
        .name = std::move(name),
        .description = std::move(description),
        .visibility = RenderGraphFieldVisibility::Input,
        .resourceType = RenderGraphResourceType::Texture2D,
        .access = RenderGraphResourceAccess::TextureSampleRead,
        .bindlessAccess = RenderGraphBindlessAccess::None,
        .format = Format::RGBA8Unorm,
        .usage = TextureUsageBits::Sampled,
        .bufferUsage = BufferUsageBits::None,
        .bufferViewType = BufferViewType::Raw,
        .state = ResourceState::ShaderRead,
    });
    return fields_.back();
}

RenderGraphField& RenderPassReflection::addTextureOutput(std::string name, std::string description)
{
    fields_.push_back(RenderGraphField{
        .name = std::move(name),
        .description = std::move(description),
        .visibility = RenderGraphFieldVisibility::Output,
        .resourceType = RenderGraphResourceType::Texture2D,
        .access = RenderGraphResourceAccess::TextureColorWrite,
        .bindlessAccess = RenderGraphBindlessAccess::None,
        .format = Format::RGBA8Unorm,
        .usage = TextureUsageBits::ColorAttachment,
        .bufferUsage = BufferUsageBits::None,
        .bufferViewType = BufferViewType::Raw,
        .state = ResourceState::ColorAttachment,
    });
    return fields_.back();
}

RenderGraphField& RenderPassReflection::addBufferInput(std::string name, std::string description)
{
    fields_.push_back(RenderGraphField{
        .name = std::move(name),
        .description = std::move(description),
        .visibility = RenderGraphFieldVisibility::Input,
        .resourceType = RenderGraphResourceType::Buffer,
        .access = RenderGraphResourceAccess::BufferShaderRead,
        .bindlessAccess = RenderGraphBindlessAccess::None,
        .format = Format::Unknown,
        .usage = TextureUsageBits::None,
        .bufferUsage = BufferUsageBits::Storage,
        .bufferViewType = BufferViewType::Raw,
        .state = ResourceState::ShaderRead,
    });
    return fields_.back();
}

RenderGraphField& RenderPassReflection::addBufferOutput(std::string name, std::string description)
{
    fields_.push_back(RenderGraphField{
        .name = std::move(name),
        .description = std::move(description),
        .visibility = RenderGraphFieldVisibility::Output,
        .resourceType = RenderGraphResourceType::Buffer,
        .access = RenderGraphResourceAccess::BufferStorageReadWrite,
        .bindlessAccess = RenderGraphBindlessAccess::None,
        .format = Format::Unknown,
        .usage = TextureUsageBits::None,
        .bufferUsage = BufferUsageBits::Storage,
        .bufferViewType = BufferViewType::ReadWriteRaw,
        .state = ResourceState::General,
    });
    return fields_.back();
}

RenderGraphField& RenderPassReflection::addAccelerationStructureInput(std::string name, std::string description)
{
    return addTextureInput(std::move(name), std::move(description)).accelerationStructure();
}

RenderGraphField& RenderPassReflection::addAccelerationStructureOutput(std::string name, std::string description)
{
    return addTextureOutput(std::move(name), std::move(description)).accelerationStructure();
}

const RenderGraphField* RenderPassReflection::findField(
    std::string_view name,
    RenderGraphFieldVisibility visibility) const
{
    const auto iter = std::find_if(
        fields_.begin(),
        fields_.end(),
        [name, visibility](const RenderGraphField& field) {
            return field.visibility == visibility && field.name == name;
        });
    return iter == fields_.end() ? nullptr : &(*iter);
}

const char* renderGraphPassKindName(RenderGraphPassKind kind)
{
    switch (kind) {
    case RenderGraphPassKind::Raster:
        return "Raster";
    case RenderGraphPassKind::Compute:
        return "Compute";
    case RenderGraphPassKind::RayTracing:
        return "RayTracing";
    case RenderGraphPassKind::Unsafe:
        return "Unsafe";
    }

    return "Unknown";
}

RenderGraphPassKind RenderGraphPass::kind() const
{
    return RenderGraphPassKind::Unsafe;
}

QueueType RenderGraphPass::queueType() const
{
    switch (kind()) {
    case RenderGraphPassKind::Compute:
    case RenderGraphPassKind::RayTracing:
        return QueueType::Compute;
    case RenderGraphPassKind::Raster:
    case RenderGraphPassKind::Unsafe:
        return QueueType::Graphics;
    }

    return QueueType::Graphics;
}

std::span<const RenderSubsystemId> RenderGraphPass::requiredSubsystems() const
{
    return {};
}

std::vector<RenderGraphRuntimeSetting> RenderGraphPass::runtimeSettings() const
{
    return {};
}

Result<> RenderGraphPass::prepare(const RenderGraphCompileContext&, std::string&)
{
    return {};
}

Result<> RenderGraphPass::compile(const RenderGraphCompileContext&, std::string&)
{
    return {};
}

RenderGraphPassKind RasterPass::kind() const
{
    return RenderGraphPassKind::Raster;
}

QueueType RasterPass::queueType() const
{
    return QueueType::Graphics;
}

RenderGraphPassKind ComputePass::kind() const
{
    return RenderGraphPassKind::Compute;
}

QueueType ComputePass::queueType() const
{
    return QueueType::Compute;
}

RenderGraphPassKind UnsafePass::kind() const
{
    return RenderGraphPassKind::Unsafe;
}

QueueType UnsafePass::queueType() const
{
    return QueueType::Graphics;
}

Result<> RenderGraphExecutionContext::parallelCompute(const CommandRecorder& compute, const CommandRecorder& graphics)
{
    if ((computeStagesActive_ && !stagesAllowParallel_) || !compute || !graphics) {
        return makeError(Error::InvalidArgument);
    }
    if (parallelRecorder_) { return parallelRecorder_(*this, compute, graphics); }
    Result<> result = compute(commandBuffer());
    return result ? graphics(commandBuffer()) : result;
}

void detail::appendWorkerIntervals(std::vector<RenderGraphWorkerInterval>& intervals, task::TaskGraphSnapshot& joined)
{
    for (auto& node : joined.nodes) {
        if (node.startTime != task::TaskClock::time_point{} && node.finishTime > node.startTime) {
            intervals.push_back({std::move(node.desc.name), node.workerThreadId, node.startTime, node.finishTime});
        }
    }
}

Result<> RenderGraphExecutionContext::prepareJoined(std::span<const RenderPreparationTask> tasks)
{
    for (const auto& item : tasks) {
        if (!item.prepare) { return makeError(Error::InvalidArgument); }
    }
    if (tasks.empty()) { return {}; }
    const auto system = task::detail::tryAcquireTaskSystem();
    const uint32_t workers = system && !task::isInsideTaskCallback() && !debugObserver_
        ? std::max(1u, std::min(system->workerCount(), preparationWorkerLimit_)) : 1u;
    std::vector<Result<>> results(tasks.size(), makeError(Error::Failure));
    std::vector<RenderGraphProfileSection> samples(tasks.size());
    const bool threadDiagnostics = properties().value("benchmarkCPUThreadDiagnostics", false);
    CPUProfileRecorder joinRecorder;
    joinRecorder.threadDiagnostics = threadDiagnostics;
    const auto run = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const auto threadBegin = threadDiagnostics ? sampleCPUThread() : CPUThreadSample{};
            const auto start = std::chrono::steady_clock::now();
            try { results[i] = tasks[i].prepare(); }
            catch (...) { results[i] = makeError(Error::Failure); }
            samples[i].name = tasks[i].name;
            samples[i].cpuOnly = true;
            samples[i].cpuMilliseconds = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (threadDiagnostics) {
                samples[i].cpuThreadProfile = std::make_shared<CPUThreadProfile>(cpuThreadProfile(threadBegin, sampleCPUThread()));
                samples[i].cpuWork = {{"preparationWorkers", workers}, {"declaredTaskWorkload", tasks[i].workload}};
            }
        }
    };
    bool complete = true;
    size_t next = 0;
    while (next < tasks.size()) {
        std::vector<std::pair<size_t, size_t>> batches;
        while (next < tasks.size() && batches.size() < workers) {
            const size_t begin = next++;
            uint64_t workload = std::max(1u, tasks[begin].workload);
            while (next < tasks.size() && workload + std::max(1u, tasks[next].workload) <=
                std::max(1u, preparationBatchWorkload_)) { workload += std::max(1u, tasks[next++].workload); }
            batches.emplace_back(begin, next);
        }
        if (batches.size() == 1) { run(batches.front().first, batches.front().second); }
        else {
            task::TaskGraph graph("Prepare " + passName_);
            for (const auto [begin, end] : batches) {
                graph.addTask({.name = tasks[begin].name, .category = "Render preparation"},
                    [&, begin, end] { run(begin, end); });
            }
            auto submitted = system->submit(std::move(graph));
            if (!submitted) { complete = false; break; }
            preparationTaskCount_ += uint32_t(batches.size());
            CPUProfileScope joinScope(threadDiagnostics ? &joinRecorder : nullptr, "Preparation join wait");
            joinScope.work("submittedBatches", batches.size());
            auto joined = submitted->wait();
            joinScope.end();
            if (workerIntervals_ && joined) { detail::appendWorkerIntervals(*workerIntervals_, *joined); }
            if (!joined || joined->status != task::TaskGraphStatus::Succeeded) { complete = false; break; }
        }
    }
    // Profiling publication has the same owner as the pass; jobs only fill local slots.
    publishCpuProfile(samples);
    if (!joinRecorder.sections.empty()) { publishCpuProfile(joinRecorder.sections); }
    if (!complete) { return makeError(Error::Failure); }
    for (const auto& result : results) { if (!result) { return result; } }
    return {};
}

RenderGraphExecutionContext::ProfileScope::ProfileScope(
    RenderGraphExecutionContext& context, std::string_view name, CommandBuffer* commands)
    : context_(&context), commands_(commands), parent_(context.profileParent_)
{
    next(name);
}

RenderGraphExecutionContext::ProfileScope::~ProfileScope() { end(); }

RenderGraphExecutionContext::ProfileScope::ProfileScope(ProfileScope&& other) noexcept
    : context_(std::exchange(other.context_, nullptr)), commands_(other.commands_),
      index_(other.index_), parent_(other.parent_), begin_(other.begin_) {}

RenderGraphExecutionContext::ProfileScope& RenderGraphExecutionContext::ProfileScope::operator=(ProfileScope&& other) noexcept
{
    if (this != &other) {
        end();
        context_ = std::exchange(other.context_, nullptr);
        commands_ = other.commands_; index_ = other.index_; parent_ = other.parent_; begin_ = other.begin_;
    }
    return *this;
}

void RenderGraphExecutionContext::ProfileScope::end()
{
    if (!context_ || index_ == UINT32_MAX) { return; }
    const RenderGraphCPUInterval interval{begin_, std::chrono::steady_clock::now()};
    context_->endProfile_(commands_ ? *commands_ : context_->commandBuffer(), index_, interval);
    context_->profileParent_ = parent_;
    index_ = UINT32_MAX;
}

void RenderGraphExecutionContext::ProfileScope::next(std::string_view name)
{
    end();
    if (!context_ || !context_->beginProfile_) { return; }
    index_ = context_->beginProfile_(commands_ ? *commands_ : context_->commandBuffer(), name, parent_);
    if (index_ != UINT32_MAX) { context_->profileParent_ = index_; }
    begin_ = std::chrono::steady_clock::now();
}

bool RenderGraphExecutionContext::detailedDebugSnapshots() const
{
    return debugObserver_ && debugObserver_->detailedSnapshots();
}

void RenderGraphExecutionContext::debugTextureCheckpoint(std::string_view name, std::string_view fieldName,
    const RenderGraphProperties& values)
{
    if (!debugObserver_) { return; }
    const auto* resource = output(fieldName);
    const DebugResourceBinding binding{.id = passName_ + "." + std::string(fieldName), .texture = resource->texture,
        .state = resource->state, .metadata = {{"visibility", "output"}}};
    debugCheckpoint(name, {&binding, 1}, values);
}

void RenderGraphExecutionContext::debugCheckpoint(std::string_view name,
    std::span<const DebugResourceBinding> privateResources, const RenderGraphProperties& values)
{
    if (!debugObserver_) { return; }
    std::vector<DebugResourceBinding> resources(privateResources.begin(), privateResources.end());
    if (name == "AfterPass") {
        debugAfterPassPublished_ = true;
        for (const auto& binding : bindings_) {
            auto* resource = binding.resource;
            if (!resource) { continue; }
            resources.push_back({.id = passName_ + "." + binding.fieldName, .buffer = resource->buffer,
                .texture = resource->texture, .state = resource->state,
                .layout = resource->debugLayout.empty() ? "raw" : resource->debugLayout,
                .metadata = {{"visibility", binding.visibility == RenderGraphFieldVisibility::Input ? "input" : "output"}}});
        }
    }
    debugObserver_->boundary(*commandBuffer_, name, debugPassId_, passName_, resources, values);
}

TextureHandle::TextureHandle(RenderGraphResource* resource)
    : resource_(resource)
{
}

bool TextureHandle::valid() const
{
    return resource_ != nullptr &&
        resource_->type == RenderGraphResourceType::Texture2D &&
        resource_->texture != nullptr &&
        resource_->view != nullptr;
}

Texture* TextureHandle::texture() const
{
    return valid() ? resource_->texture : nullptr;
}

TextureView* TextureHandle::view() const
{
    return valid() ? resource_->view : nullptr;
}

const TextureDesc& TextureHandle::desc() const
{
    static const TextureDesc kEmptyDesc;
    return valid() ? resource_->desc : kEmptyDesc;
}

const BindlessHandle& TextureHandle::bindlessHandle() const
{
    static const BindlessHandle kEmptyHandle;
    return resource_ != nullptr ? resource_->bindlessHandle : kEmptyHandle;
}

BufferHandle::BufferHandle(RenderGraphResource* resource)
    : resource_(resource)
{
}

bool BufferHandle::valid() const
{
    return resource_ != nullptr &&
        resource_->type == RenderGraphResourceType::Buffer &&
        resource_->buffer != nullptr;
}

Buffer* BufferHandle::buffer() const
{
    return valid() ? resource_->buffer : nullptr;
}

BufferView* BufferHandle::view() const
{
    return valid() ? resource_->bufferView : nullptr;
}

const BufferDesc& BufferHandle::desc() const
{
    static const BufferDesc kEmptyDesc;
    return valid() ? resource_->bufferDesc : kEmptyDesc;
}

const BufferViewDesc& BufferHandle::viewDesc() const
{
    static const BufferViewDesc kEmptyDesc;
    return valid() ? resource_->bufferViewDesc : kEmptyDesc;
}

const BindlessHandle& BufferHandle::bindlessHandle() const
{
    static const BindlessHandle kEmptyHandle;
    return resource_ != nullptr ? resource_->bindlessHandle : kEmptyHandle;
}

RenderGraphExecutionContext::RenderGraphExecutionContext(
    CommandBuffer& commandBuffer,
    uint64_t frameIndex,
    uint32_t width,
    uint32_t height,
    std::string passName,
    const RenderGraphProperties& properties,
    std::vector<Binding> bindings,
    HistoryResourceManager* historyResources,
    HistoryResourceManager& graphHistoryResources,
    Streamer* streamer,
    const scene::Scene* runtimeScene,
    RenderWorld* world,
    RenderSubsystemHost* subsystems)
    : commandBuffer_(&commandBuffer)
    , frameIndex_(frameIndex)
    , width_(width)
    , height_(height)
    , passName_(std::move(passName))
    , properties_(properties)
    , bindings_(std::move(bindings))
    , historyResources_(historyResources)
    , graphHistoryResources_(graphHistoryResources)
    , streamer_(streamer)
    , runtimeScene_(runtimeScene)
    , world_(world)
    , subsystems_(subsystems)
{
}

RenderGraphResource* RenderGraphExecutionContext::resource(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.fieldName == fieldName;
        });
    return iter == bindings_.end() ? nullptr : iter->resource;
}

RenderGraphResource* RenderGraphExecutionContext::input(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Input &&
                binding.fieldName == fieldName;
        });
    return iter == bindings_.end() ? nullptr : iter->resource;
}

RenderGraphResource* RenderGraphExecutionContext::output(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Output &&
                binding.fieldName == fieldName;
        });
    return iter == bindings_.end() ? nullptr : iter->resource;
}

bool RenderGraphExecutionContext::isOutputConsumed(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Output &&
                binding.fieldName == fieldName;
        });
    return iter != bindings_.end() && iter->outputConsumed;
}

bool RenderGraphExecutionContext::isOutputGraphConsumed(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Output &&
                binding.fieldName == fieldName;
        });
    return iter != bindings_.end() && iter->outputGraphConsumed;
}

bool RenderGraphExecutionContext::isOutputPassThrough(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Output &&
                binding.fieldName == fieldName;
        });
    return iter != bindings_.end() && iter->passThrough;
}

bool RenderGraphExecutionContext::accelerationStructureNeedsProceduralPrimitives(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Output &&
                binding.fieldName == fieldName;
        });
    return iter == bindings_.end() || iter->outputNeedsProceduralPrimitives;
}

TextureHandle RenderGraphExecutionContext::texture(std::string_view fieldName) const
{
    RenderGraphResource* found = resource(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Texture2D
        ? TextureHandle(found)
        : TextureHandle();
}

TextureHandle RenderGraphExecutionContext::inputTexture(std::string_view fieldName) const
{
    RenderGraphResource* found = input(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Texture2D
        ? TextureHandle(found)
        : TextureHandle();
}

TextureHandle RenderGraphExecutionContext::outputTexture(std::string_view fieldName) const
{
    RenderGraphResource* found = output(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Texture2D
        ? TextureHandle(found)
        : TextureHandle();
}

BufferHandle RenderGraphExecutionContext::buffer(std::string_view fieldName) const
{
    RenderGraphResource* found = resource(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Buffer
        ? BufferHandle(found)
        : BufferHandle();
}

BufferHandle RenderGraphExecutionContext::inputBuffer(std::string_view fieldName) const
{
    RenderGraphResource* found = input(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Buffer
        ? BufferHandle(found)
        : BufferHandle();
}

BufferHandle RenderGraphExecutionContext::outputBuffer(std::string_view fieldName) const
{
    RenderGraphResource* found = output(fieldName);
    return found != nullptr && found->type == RenderGraphResourceType::Buffer
        ? BufferHandle(found)
        : BufferHandle();
}

TemporalResourceBinding RenderGraphExecutionContext::temporalTexture(std::string_view fieldName) const
{
    const auto iter = std::find_if(bindings_.begin(), bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.temporal && binding.fieldName == fieldName;
        });
    if (iter == bindings_.end() || iter->resource == nullptr ||
        iter->resource->type != RenderGraphResourceType::Texture2D) {
        return {};
    }
    return TemporalResourceBinding{
        .logicalId = iter->logicalId,
        .version = iter->version,
        .texture = TextureHandle(iter->resource),
        .valid = iter->temporalValid,
        .invalidationRevision = iter->temporalInvalidationRevision,
    };
}

TemporalResourceBinding RenderGraphExecutionContext::temporalBuffer(std::string_view fieldName) const
{
    const auto iter = std::find_if(bindings_.begin(), bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.temporal && binding.fieldName == fieldName;
        });
    if (iter == bindings_.end() || iter->resource == nullptr ||
        iter->resource->type != RenderGraphResourceType::Buffer) {
        return {};
    }
    return TemporalResourceBinding{
        .logicalId = iter->logicalId,
        .version = iter->version,
        .buffer = BufferHandle(iter->resource),
        .valid = iter->temporalValid,
        .invalidationRevision = iter->temporalInvalidationRevision,
    };
}

bool RenderGraphExecutionContext::temporalValid(std::string_view fieldName) const
{
    const auto iter = std::find_if(bindings_.begin(), bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.temporal && binding.fieldName == fieldName;
        });
    return iter != bindings_.end() && iter->temporalValid;
}

void RenderGraphExecutionContext::setTemporalWritten(std::string_view fieldName, bool written)
{
    for (Binding& binding : bindings_) {
        if (binding.temporal &&
            binding.visibility == RenderGraphFieldVisibility::Output &&
            binding.fieldName == fieldName) {
            binding.temporalWritten = written;
        }
    }
}

RayTracingAccelerationStructure* RenderGraphExecutionContext::inputAccelerationStructure(std::string_view fieldName) const
{
    const auto* found = input(fieldName);
    return found && found->type == RenderGraphResourceType::AccelerationStructure ? found->accelerationStructure : nullptr;
}

RayTracingAccelerationStructure* RenderGraphExecutionContext::outputAccelerationStructure(std::string_view fieldName) const
{
    const auto* found = output(fieldName);
    return found && found->type == RenderGraphResourceType::AccelerationStructure ? found->accelerationStructure : nullptr;
}

Result<> RenderGraphExecutionContext::publishAccelerationStructure(std::string_view fieldName,
    RayTracingAccelerationStructure* accelerationStructure)
{
    auto* found = output(fieldName);
    if (!found || found->type != RenderGraphResourceType::AccelerationStructure || !commandBuffer().recording()) {
        return makeError(Error::InvalidArgument);
    }
    if (accelerationStructure) {
        if (!accelerationStructure->valid() || accelerationStructure->deviceIdentity() != commandBuffer().deviceIdentity()) {
            return makeError(Error::InvalidArgument);
        }
        auto retained = commandBuffer().retainResource(accelerationStructure->retainAllocation());
        if (!retained) { return retained; }
    }
    found->accelerationStructure = accelerationStructure;
    return {};
}

const BindlessHandle* RenderGraphExecutionContext::bindlessResource(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.fieldName == fieldName;
        });
    if (iter == bindings_.end() ||
        iter->bindlessAccess == RenderGraphBindlessAccess::None ||
        !iter->bindlessHandle.valid()) {
        return nullptr;
    }
    return &iter->bindlessHandle;
}

const BindlessHandle* RenderGraphExecutionContext::bindlessInput(std::string_view fieldName) const
{
    const auto iter = std::find_if(
        bindings_.begin(),
        bindings_.end(),
        [fieldName](const Binding& binding) {
            return binding.visibility == RenderGraphFieldVisibility::Input &&
                binding.fieldName == fieldName;
        });
    if (iter == bindings_.end() ||
        iter->bindlessAccess == RenderGraphBindlessAccess::None ||
        !iter->bindlessHandle.valid()) {
        return nullptr;
    }
    return &iter->bindlessHandle;
}

bool registerRenderGraphPassType(
    std::string type,
    std::string description,
    RenderGraphPassFactory factory)
{
    if (type.empty() || !factory) {
        return false;
    }
    const auto pass = factory();
    const auto sceneDependency = pass != nullptr ? pass->sceneDependency() : RenderGraphSceneDependency{};
    passRegistry()[std::move(type)] = RenderGraphPassRegistryEntry{
        .description = std::move(description),
        .factory = std::move(factory),
        .sceneDependency = sceneDependency,
    };
    return true;
}

std::unique_ptr<RenderGraphPass> createRenderGraphPass(std::string_view type)
{
    registerBuiltInRenderGraphPasses();
    const auto iter = passRegistry().find(std::string(type));
    if (iter == passRegistry().end() || !iter->second.factory) {
        return {};
    }
    return iter->second.factory();
}

RenderGraphSceneDependency renderGraphPassSceneDependency(std::string_view type)
{
    registerBuiltInRenderGraphPasses();
    const auto iter = passRegistry().find(std::string(type));
    return iter != passRegistry().end() ? iter->second.sceneDependency : RenderGraphSceneDependency{};
}

std::vector<RenderGraphPassInfo> listRenderGraphPassTypes()
{
    registerBuiltInRenderGraphPasses();
    std::vector<RenderGraphPassInfo> passTypes;
    passTypes.reserve(passRegistry().size());
    for (const auto& [type, entry] : passRegistry()) {
        std::unique_ptr<RenderGraphPass> pass = entry.factory ? entry.factory() : nullptr;
        passTypes.push_back(RenderGraphPassInfo{
            .type = type,
            .description = entry.description,
            .kind = pass != nullptr ? pass->kind() : RenderGraphPassKind::Unsafe,
            .queueType = pass != nullptr ? pass->queueType() : QueueType::Graphics,
        });
    }
    std::sort(
        passTypes.begin(),
        passTypes.end(),
        [](const RenderGraphPassInfo& lhs, const RenderGraphPassInfo& rhs) {
            return lhs.type < rhs.type;
        });
    return passTypes;
}

RenderGraph::RenderGraph()
{
    registerBuiltInRenderGraphPasses();
}

void RenderGraph::setName(std::string name)
{
    if (name.empty()) {
        name = "RenderGraph";
    }
    if (name_ != name) {
        name_ = std::move(name);
        markDirty();
    }
}

void RenderGraph::setViewProperties(RenderGraphProperties properties)
{
    normalizeCameraDepthProperties(properties);
    if (viewProperties_ != properties) {
        viewProperties_ = std::move(properties);
        markDirty();
    }
}

const RenderGraphNode* RenderGraph::findNode(std::string_view name) const
{
    return findNodeByName(nodes_, name);
}

RenderGraphNode* RenderGraph::findNode(std::string_view name)
{
    return const_cast<RenderGraphNode*>(static_cast<const RenderGraph*>(this)->findNode(name));
}

const RenderGraphNode* RenderGraph::findNode(uint32_t id) const
{
    const auto iter = std::find_if(
        nodes_.begin(),
        nodes_.end(),
        [id](const RenderGraphNode& node) {
            return node.id == id;
        });
    return iter == nodes_.end() ? nullptr : &(*iter);
}

RenderGraphNode* RenderGraph::findNode(uint32_t id)
{
    return const_cast<RenderGraphNode*>(static_cast<const RenderGraph*>(this)->findNode(id));
}

const RenderGraphEdge* RenderGraph::findEdge(uint32_t id) const
{
    const auto iter = std::find_if(
        edges_.begin(),
        edges_.end(),
        [id](const RenderGraphEdge& edge) {
            return edge.id == id;
        });
    return iter == edges_.end() ? nullptr : &(*iter);
}

RenderGraphNode* RenderGraph::addNode(
    std::string type,
    std::string name,
    RenderGraphProperties properties,
    float uiX,
    float uiY)
{
    if (type.empty() || name.empty() || nodeNameExists(nodes_, name)) {
        return nullptr;
    }
    normalizeNodeDepthProperties(type, properties);
    nodes_.push_back(RenderGraphNode{
        .id = nextNodeId_++,
        .name = std::move(name),
        .type = std::move(type),
        .properties = std::move(properties),
        .uiX = uiX,
        .uiY = uiY,
    });
    markDirty();
    return &nodes_.back();
}

bool RenderGraph::removeNode(uint32_t id)
{
    const RenderGraphNode* node = findNode(id);
    if (node == nullptr) {
        return false;
    }
    const std::string nodeName = node->name;
    nodes_.erase(
        std::remove_if(
            nodes_.begin(),
            nodes_.end(),
            [id](const RenderGraphNode& candidate) { return candidate.id == id; }),
        nodes_.end());
    edges_.erase(
        std::remove_if(
            edges_.begin(),
            edges_.end(),
            [&nodeName](const RenderGraphEdge& edge) {
                return edge.srcPass == nodeName || edge.dstPass == nodeName;
            }),
        edges_.end());
    outputs_.erase(
        std::remove_if(
            outputs_.begin(),
            outputs_.end(),
            [&nodeName](const RenderGraphOutput& output) {
                return output.passName == nodeName;
            }),
        outputs_.end());
    markDirty();
    return true;
}

bool RenderGraph::renameNode(uint32_t id, std::string newName)
{
    if (newName.empty() || nodeNameExists(nodes_, newName, id)) {
        return false;
    }
    RenderGraphNode* node = findNode(id);
    if (node == nullptr || node->name == newName) {
        return node != nullptr;
    }
    const std::string oldName = node->name;
    node->name = std::move(newName);
    for (RenderGraphEdge& edge : edges_) {
        if (edge.srcPass == oldName) {
            edge.srcPass = node->name;
        }
        if (edge.dstPass == oldName) {
            edge.dstPass = node->name;
        }
    }
    for (RenderGraphOutput& output : outputs_) {
        if (output.passName == oldName) {
            output.passName = node->name;
        }
    }
    markDirty();
    return true;
}

bool RenderGraph::setNodeProperties(uint32_t id, RenderGraphProperties properties)
{
    RenderGraphNode* node = findNode(id);
    if (node == nullptr) {
        return false;
    }
    normalizeNodeDepthProperties(node->type, properties);
    node->properties = std::move(properties);
    markDirty();
    return true;
}

bool RenderGraph::setNodeRuntimeProperties(uint32_t id, RenderGraphProperties properties)
{
    RenderGraphNode* node = findNode(id);
    if (node == nullptr) {
        return false;
    }
    normalizeNodeDepthProperties(node->type, properties);
    const bool rebuildGraph = runtimePropertiesRequireGraphRebuild(*node, properties);
    node->runtimeProperties = std::move(properties);
    if (rebuildGraph) {
        markDirty();
    }
    return true;
}

bool RenderGraph::setNodeRuntimeProperty(uint32_t id, std::string key, RenderGraphProperties value)
{
    RenderGraphNode* node = findNode(id);
    if (node == nullptr || key.empty()) {
        return false;
    }
    RenderGraphProperties updatedProperties = node->runtimeProperties;
    if (!setNestedProperty(updatedProperties, key, std::move(value))) {
        return false;
    }
    return setNodeRuntimeProperties(id, std::move(updatedProperties));
}

bool RenderGraph::setNodePosition(uint32_t id, float uiX, float uiY)
{
    RenderGraphNode* node = findNode(id);
    if (node == nullptr) {
        return false;
    }
    if (node->uiX == uiX && node->uiY == uiY) {
        return true;
    }
    node->uiX = uiX;
    node->uiY = uiY;
    return true;
}

RenderGraphEdge* RenderGraph::addEdge(std::string src, std::string dst)
{
    std::string srcPass;
    std::string srcField;
    std::string dstPass;
    std::string dstField;
    if (!splitRenderGraphFieldName(src, srcPass, srcField) ||
        !splitRenderGraphFieldName(dst, dstPass, dstField)) {
        return nullptr;
    }

    const auto exists = std::any_of(
        edges_.begin(),
        edges_.end(),
        [&](const RenderGraphEdge& edge) {
            return edge.srcPass == srcPass &&
                edge.srcField == srcField &&
                edge.dstPass == dstPass &&
                edge.dstField == dstField;
        });
    if (exists) {
        return nullptr;
    }

    edges_.push_back(RenderGraphEdge{
        .id = nextEdgeId_++,
        .srcPass = std::move(srcPass),
        .srcField = std::move(srcField),
        .dstPass = std::move(dstPass),
        .dstField = std::move(dstField),
    });
    markDirty();
    return &edges_.back();
}

bool RenderGraph::removeEdge(uint32_t id)
{
    const auto oldSize = edges_.size();
    edges_.erase(
        std::remove_if(
            edges_.begin(),
            edges_.end(),
            [id](const RenderGraphEdge& edge) { return edge.id == id; }),
        edges_.end());
    if (edges_.size() == oldSize) {
        return false;
    }
    markDirty();
    return true;
}

bool RenderGraph::markOutput(std::string output)
{
    std::string passName;
    std::string fieldName;
    if (!splitRenderGraphFieldName(output, passName, fieldName)) {
        return false;
    }
    const auto exists = std::any_of(
        outputs_.begin(),
        outputs_.end(),
        [&](const RenderGraphOutput& candidate) {
            return candidate.passName == passName && candidate.fieldName == fieldName;
        });
    if (exists) {
        return true;
    }
    outputs_.push_back(RenderGraphOutput{
        .passName = std::move(passName),
        .fieldName = std::move(fieldName),
    });
    markDirty();
    return true;
}

bool RenderGraph::unmarkOutput(std::string output)
{
    std::string passName;
    std::string fieldName;
    if (!splitRenderGraphFieldName(output, passName, fieldName)) {
        return false;
    }
    const auto oldSize = outputs_.size();
    outputs_.erase(
        std::remove_if(
            outputs_.begin(),
            outputs_.end(),
            [&](const RenderGraphOutput& candidate) {
                return candidate.passName == passName && candidate.fieldName == fieldName;
            }),
        outputs_.end());
    if (outputs_.size() == oldSize) {
        return false;
    }
    markDirty();
    return true;
}

void RenderGraph::clearOutputs()
{
    if (!outputs_.empty()) {
        outputs_.clear();
        markDirty();
    }
}

bool RenderGraph::validate(std::string& log) const
{
    return validateForLoad(log, RenderGraphLoadMode::Executable);
}

bool RenderGraph::validateForLoad(std::string& log, RenderGraphLoadMode mode) const
{
    const bool draft = mode == RenderGraphLoadMode::Draft;
    registerBuiltInRenderGraphPasses();
    log.clear();

    if (!draft && nodes_.empty()) {
        log = validationPrefix("graph has no nodes");
        return false;
    }
    std::unordered_set<uint32_t> ids;
    std::unordered_set<uint32_t> edgeIds;
    std::unordered_set<std::string> names;
    std::unordered_map<std::string, RenderPassReflection> reflections;
    const RenderGraphCompileContext reflectContext{};
    std::string presentationOutput;

    for (const RenderGraphNode& node : nodes_) {
        if (node.id == 0 || !ids.insert(node.id).second) {
            log = validationPrefix("duplicate node id");
            return false;
        }
        if (node.name.empty() || !names.insert(node.name).second) {
            log = validationPrefix("duplicate or empty node name");
            return false;
        }
        std::unique_ptr<RenderGraphPass> pass = createRenderGraphPass(node.type);
        if (pass == nullptr) {
            log = validationPrefix(std::string("unknown pass type '") + node.type + "'");
            return false;
        }
        pass->setProperties(node.properties);
        RenderPassReflection reflection = pass->reflect(reflectContext);
        for (const RenderGraphField& field : reflection.fields()) {
            if (field.resourceType == RenderGraphResourceType::Texture2D &&
                ((field.textureType != TextureType::Texture2D && field.textureType != TextureType::Texture3D) ||
                    (field.textureType == TextureType::Texture2D && field.depth != 1) ||
                    (field.textureType == TextureType::Texture3D && field.layerCount != 1) ||
                    (field.visibility == RenderGraphFieldVisibility::Output &&
                        (field.depth == 0 || field.layerCount == 0)))) {
                log = validationPrefix("invalid texture dimension/depth/layers: " + node.name + "." + field.name);
                return false;
            }
            if (field.presentationOutput) {
                if (field.visibility != RenderGraphFieldVisibility::Output ||
                    field.resourceType != RenderGraphResourceType::Texture2D ||
                    field.textureType != TextureType::Texture2D || field.layerCount != 1) {
                    log = validationPrefix("presentation requires a texture output");
                    return false;
                }
                const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
                if (!draft && !presentationOutput.empty()) {
                    log = validationPrefix("multiple presentation outputs: '" + presentationOutput +
                        "' and '" + fullName + "'");
                    return false;
                }
                presentationOutput = fullName;
            }
            if (!accessMatchesResourceType(field.access, field.resourceType) ||
                std::any_of(field.internalAccesses.begin(), field.internalAccesses.end(), [&](const auto& internal) {
                    return internal.access == RenderGraphResourceAccess::None ||
                        !accessMatchesResourceType(internal.access, field.resourceType);
                })) {
                log = validationPrefix(
                    std::string("field access does not match resource type '") +
                    makeRenderGraphFieldName(node.name, field.name) +
                    "'");
                return false;
            }
            if (field.bindlessAccess == RenderGraphBindlessAccess::SampledImage &&
                field.resourceType != RenderGraphResourceType::Texture2D) {
                log = validationPrefix(
                    std::string("sampled image bindless access requires a texture field '") +
                    makeRenderGraphFieldName(node.name, field.name) +
                    "'");
                return false;
            }
            if (field.bindlessAccess == RenderGraphBindlessAccess::Buffer &&
                field.resourceType != RenderGraphResourceType::Buffer) {
                log = validationPrefix(
                    std::string("buffer bindless access requires a buffer field '") +
                    makeRenderGraphFieldName(node.name, field.name) +
                    "'");
                return false;
            }
            if (field.visibility == RenderGraphFieldVisibility::Output &&
                field.resourceType == RenderGraphResourceType::Buffer &&
                field.size == 0) {
                log = validationPrefix(
                    std::string("buffer output has zero size '") +
                    makeRenderGraphFieldName(node.name, field.name) +
                    "'");
                return false;
            }
            if (field.isTemporal()) {
                if (field.temporal.key.empty()) {
                    log = validationPrefix(
                        std::string("temporal field has empty key '") +
                        makeRenderGraphFieldName(node.name, field.name) +
                        "'");
                    return false;
                }
                if (field.resourceType == RenderGraphResourceType::AccelerationStructure) {
                    log = validationPrefix(
                        std::string("temporal field does not support acceleration structures '") +
                        makeRenderGraphFieldName(node.name, field.name) +
                        "'");
                    return false;
                }
                if (field.temporal.access == RenderGraphTemporalAccess::ReadPrevious &&
                    (field.visibility != RenderGraphFieldVisibility::Input ||
                        field.temporal.frameOffset >= 0 ||
                        static_cast<int64_t>(field.temporal.frameOffset) < -2)) {
                    log = validationPrefix(
                        std::string("temporalRead field must be an input with frameOffset in [-2, -1] '") +
                        makeRenderGraphFieldName(node.name, field.name) +
                        "'");
                    return false;
                }
                if (field.temporal.access == RenderGraphTemporalAccess::WriteCurrent &&
                    (field.visibility != RenderGraphFieldVisibility::Output || field.temporal.frameOffset != 0)) {
                    log = validationPrefix(
                        std::string("temporalWrite field must be an output with frameOffset == 0 '") +
                        makeRenderGraphFieldName(node.name, field.name) +
                        "'");
                    return false;
                }
            }
        }
        reflections.emplace(node.name, std::move(reflection));
    }

    if (!draft && outputs_.empty() && presentationOutput.empty()) {
        log = validationPrefix("graph has no marked output or presentation output");
        return false;
    }

    for (const RenderGraphOutput& output : outputs_) {
        const auto iter = reflections.find(output.passName);
        if (iter == reflections.end() ||
            iter->second.findField(output.fieldName, RenderGraphFieldVisibility::Output) == nullptr) {
            log = validationPrefix(
                std::string("invalid output '") +
                makeRenderGraphFieldName(output.passName, output.fieldName) +
                "'");
            return false;
        }
    }

    for (const RenderGraphEdge& edge : edges_) {
        if (edge.id == 0 || !edgeIds.insert(edge.id).second) {
            log = validationPrefix("duplicate edge id");
            return false;
        }
        const auto src = reflections.find(edge.srcPass);
        const auto dst = reflections.find(edge.dstPass);
        const RenderGraphField* srcField = src == reflections.end()
            ? nullptr
            : src->second.findField(edge.srcField, RenderGraphFieldVisibility::Output);
        if (srcField == nullptr) {
            log = validationPrefix(
                std::string("invalid edge source '") +
                makeRenderGraphFieldName(edge.srcPass, edge.srcField) +
                "'");
            return false;
        }
        const RenderGraphField* dstField = dst == reflections.end()
            ? nullptr
            : dst->second.findField(edge.dstField, RenderGraphFieldVisibility::Input);
        if (dstField == nullptr) {
            log = validationPrefix(
                std::string("invalid edge destination '") +
                makeRenderGraphFieldName(edge.dstPass, edge.dstField) +
                "'");
            return false;
        }
        if (srcField->isTemporal() || dstField->isTemporal()) {
            log = validationPrefix(
                std::string("static graph edge cannot connect temporal field '") +
                makeRenderGraphFieldName(edge.srcPass, edge.srcField) +
                "' -> '" +
                makeRenderGraphFieldName(edge.dstPass, edge.dstField) +
                "'");
            return false;
        }
        if (srcField->resourceType != dstField->resourceType) {
            log = validationPrefix(
                std::string("edge resource type mismatch '") +
                makeRenderGraphFieldName(edge.srcPass, edge.srcField) +
                "' -> '" +
                makeRenderGraphFieldName(edge.dstPass, edge.dstField) +
                "'");
            return false;
        }
        if (!draft && !dstField->sharedProducerInput.empty()) {
            const auto sharedEdge = [&](const std::string& pass) {
                return std::find_if(edges_.begin(), edges_.end(), [&](const RenderGraphEdge& candidate) {
                    return candidate.dstPass == pass && candidate.dstField == dstField->sharedProducerInput;
                });
            };
            const auto producerInput = sharedEdge(edge.srcPass);
            const auto consumerInput = sharedEdge(edge.dstPass);
            if (producerInput == edges_.end() || consumerInput == edges_.end() ||
                producerInput->srcPass != consumerInput->srcPass || producerInput->srcField != consumerInput->srcField) {
                log = validationPrefix(makeRenderGraphFieldName(edge.dstPass, edge.dstField) +
                    " requires both passes to share the same " + dstField->sharedProducerInput + " input");
                return false;
            }
            if (srcField->debugLayout != dstField->debugLayout || srcField->structureStride != dstField->structureStride) {
                log = validationPrefix("incompatible derived buffer layout for " +
                    makeRenderGraphFieldName(edge.dstPass, edge.dstField));
                return false;
            }
        }
        if (srcField->resourceType == RenderGraphResourceType::Texture2D &&
            (srcField->textureType != dstField->textureType ||
                (dstField->depth != 0 && srcField->depth != dstField->depth) ||
                (dstField->layerCount != 0 && srcField->layerCount != dstField->layerCount))) {
            log = validationPrefix("texture dimension/depth/layers mismatch: " +
                makeRenderGraphFieldName(edge.srcPass, edge.srcField) + " -> " +
                makeRenderGraphFieldName(edge.dstPass, edge.dstField));
            return false;
        }
    }

    // Retain identity, pass reflection and endpoint checks for editor input.
    // The executor still validates connectivity and cycles before compilation.
    if (draft) { return true; }

    for (const auto& [passName, reflection] : reflections) {
        for (const RenderGraphField& field : reflection.fields()) {
            if (field.visibility != RenderGraphFieldVisibility::Input || field.optional || field.isTemporal()) {
                continue;
            }
            const bool connected = std::any_of(
                edges_.begin(),
                edges_.end(),
                [&](const RenderGraphEdge& edge) {
                    return edge.dstPass == passName && edge.dstField == field.name;
                });
            if (!connected) {
                log = validationPrefix(
                    std::string("required input is not connected '") +
                    makeRenderGraphFieldName(passName, field.name) +
                    "'");
                return false;
            }
        }
    }

    if (!validateAcyclic(nodes_, edges_, log)) {
        return false;
    }

    log = "RenderGraph is valid";
    return true;
}

void RenderGraph::clear()
{
    name_ = "RenderGraph";
    viewProperties_ = RenderGraphProperties::object();
    nodes_.clear();
    edges_.clear();
    outputs_.clear();
    nextNodeId_ = 1;
    nextEdgeId_ = 1;
    markDirty();
}

std::string RenderGraph::presentationOutputName() const
{
    for (const RenderGraphNode& node : nodes_) {
        std::unique_ptr<RenderGraphPass> pass = createRenderGraphPass(node.type);
        if (pass == nullptr) {
            continue;
        }
        pass->setProperties(node.properties);
        const RenderPassReflection reflection = pass->reflect(RenderGraphCompileContext{});
        for (const RenderGraphField& field : reflection.fields()) {
            if (field.visibility == RenderGraphFieldVisibility::Output && field.presentationOutput) {
                return makeRenderGraphFieldName(node.name, field.name);
            }
        }
    }
    return {};
}

std::string RenderGraph::firstOutputName() const
{
    if (std::string output = presentationOutputName(); !output.empty()) {
        return output;
    }
    if (outputs_.empty()) {
        return {};
    }
    return makeRenderGraphFieldName(outputs_.front().passName, outputs_.front().fieldName);
}

RenderGraph RenderGraph::createDefaultTriangleGraph()
{
    RenderGraph graph;
    graph.setName("DefaultTriangle");
    graph.addNode("TriangleRasterPass", "Triangle", RenderGraphProperties::object(), 40.0f, 80.0f);
    graph.markOutput("Triangle.color");
    graph.clearDirty();
    return graph;
}

RenderGraph RenderGraph::createDefaultBunnyGraph()
{
    RenderGraph graph;
    graph.setName("StanfordBunnyWireframe");
    graph.addNode(
        "BunnyWireframePass",
        "Bunny",
        RenderGraphProperties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        },
        40.0f,
        80.0f);
    graph.markOutput("Bunny.color");
    graph.clearDirty();
    return graph;
}

bool splitRenderGraphFieldName(
    std::string_view fullName,
    std::string& outPassName,
    std::string& outFieldName)
{
    const size_t separator = fullName.find('.');
    if (separator == std::string_view::npos ||
        separator == 0 ||
        separator + 1 >= fullName.size()) {
        return false;
    }
    outPassName = std::string(fullName.substr(0, separator));
    outFieldName = std::string(fullName.substr(separator + 1));
    return true;
}

std::string makeRenderGraphFieldName(std::string_view passName, std::string_view fieldName)
{
    std::string fullName(passName);
    fullName += '.';
    fullName += fieldName;
    return fullName;
}


std::string serializeRenderGraphToString(const RenderGraph& graph)
{
    nlohmann::json root;
    root["version"] = 1;
    root["name"] = graph.name();
    if (!graph.viewProperties().empty()) {
        root["view"] = graph.viewProperties();
        normalizeCameraDepthProperties(root["view"]);
    }
    root["nodes"] = nlohmann::json::array();
    root["edges"] = nlohmann::json::array();
    root["outputs"] = nlohmann::json::array();

    for (const RenderGraphNode& node : graph.nodes()) {
        auto properties = node.properties;
        normalizeNodeDepthProperties(node.type, properties);
        root["nodes"].push_back({
            {"id", node.id},
            {"name", node.name},
            {"type", node.type},
            {"properties", std::move(properties)},
            {"position", {{"x", node.uiX}, {"y", node.uiY}}},
        });
    }

    for (const RenderGraphEdge& edge : graph.edges()) {
        root["edges"].push_back({
            {"id", edge.id},
            {"src", makeRenderGraphFieldName(edge.srcPass, edge.srcField)},
            {"dst", makeRenderGraphFieldName(edge.dstPass, edge.dstField)},
        });
    }

    for (const RenderGraphOutput& output : graph.outputs()) {
        root["outputs"].push_back(makeRenderGraphFieldName(output.passName, output.fieldName));
    }

    return root.dump(4);
}

bool deserializeRenderGraphFromString(
    const std::string& text,
    RenderGraph& outGraph,
    std::string& outMessage,
    RenderGraphLoadMode mode)
{
    try {
        nlohmann::json root = nlohmann::json::parse(text);
        if (!root.is_object() || root.value("version", 0) != 1) {
            outMessage = "Unsupported RenderGraph JSON version";
            return false;
        }

        if (!root.at("nodes").is_array() ||
            (root.contains("edges") && !root.at("edges").is_array()) ||
            (root.contains("outputs") && !root.at("outputs").is_array())) {
            outMessage = "RenderGraph nodes, edges and outputs must be arrays";
            return false;
        }

        RenderGraph graph;
        graph.clear();
        graph.name_ = root.value("name", "RenderGraph");
        graph.viewProperties_ = root.value("view", RenderGraphProperties::object());
        if (!graph.viewProperties_.is_object()) { outMessage = "RenderGraph view must be an object"; return false; }
        normalizeCameraDepthProperties(graph.viewProperties_);
        graph.nodes_.clear();
        graph.edges_.clear();
        graph.outputs_.clear();

        uint32_t maxNodeId = 0;
        uint32_t maxEdgeId = 0;
        for (const nlohmann::json& nodeJson : root.at("nodes")) {
            RenderGraphNode node;
            const auto& id = nodeJson.at("id");
            if (!id.is_number_unsigned() || id.get<uint64_t>() >= std::numeric_limits<uint32_t>::max()) {
                outMessage = "Invalid RenderGraph node id";
                return false;
            }
            node.id = id.get<uint32_t>();
            node.name = nodeJson.value("name", "");
            node.type = nodeJson.value("type", "");
            // Saved graphs use the current type without adding legacy entries
            // to the editor registry or changing node names and connections.
            normalizeSavedPassType(node.type);
            node.properties = nodeJson.value("properties", RenderGraphProperties::object());
            if (!node.properties.is_object()) { outMessage = "RenderGraph node properties must be an object"; return false; }
            normalizeNodeDepthProperties(node.type, node.properties);
            if (nodeJson.contains("position")) {
                node.uiX = nodeJson["position"].value("x", 0.0f);
                node.uiY = nodeJson["position"].value("y", 0.0f);
                if (!std::isfinite(node.uiX) || !std::isfinite(node.uiY)) {
                    outMessage = "Invalid RenderGraph node position";
                    return false;
                }
            }
            maxNodeId = std::max(maxNodeId, node.id);
            graph.nodes_.push_back(std::move(node));
        }

        const nlohmann::json edgesJson = root.value("edges", nlohmann::json::array());
        for (const nlohmann::json& edgeJson : edgesJson) {
            if (edgeJson.contains("id") && (!edgeJson["id"].is_number_unsigned() ||
                    edgeJson["id"].get<uint64_t>() >= std::numeric_limits<uint32_t>::max())) {
                outMessage = "Invalid RenderGraph edge id";
                return false;
            }
            maxEdgeId = std::max(maxEdgeId, edgeJson.value("id", 0u));
        }
        uint32_t generatedEdgeId = maxEdgeId + 1u;
        std::unordered_set<uint32_t> usedEdgeIds;
        for (const nlohmann::json& edgeJson : edgesJson) {
            RenderGraphEdge edge;
            const uint32_t requestedEdgeId = edgeJson.value("id", 0u);
            if (requestedEdgeId != 0u && usedEdgeIds.insert(requestedEdgeId).second) {
                edge.id = requestedEdgeId;
            } else {
                while (generatedEdgeId == 0u || usedEdgeIds.contains(generatedEdgeId)) {
                    ++generatedEdgeId;
                }
                edge.id = generatedEdgeId++;
                usedEdgeIds.insert(edge.id);
            }
            const std::string src = edgeJson.value("src", "");
            const std::string dst = edgeJson.value("dst", "");
            if (!splitRenderGraphFieldName(src, edge.srcPass, edge.srcField) ||
                !splitRenderGraphFieldName(dst, edge.dstPass, edge.dstField)) {
                outMessage = "Invalid edge endpoint in RenderGraph JSON";
                return false;
            }
            maxEdgeId = std::max(maxEdgeId, edge.id);
            graph.edges_.push_back(std::move(edge));
        }

        for (const nlohmann::json& outputJson : root.value("outputs", nlohmann::json::array())) {
            std::string passName;
            std::string fieldName;
            if (!splitRenderGraphFieldName(outputJson.get<std::string>(), passName, fieldName)) {
                outMessage = "Invalid graph output in RenderGraph JSON";
                return false;
            }
            graph.outputs_.push_back(RenderGraphOutput{
                .passName = std::move(passName),
                .fieldName = std::move(fieldName),
            });
        }

        graph.nextNodeId_ = maxNodeId + 1;
        graph.nextEdgeId_ = maxEdgeId + 1;
        graph.markDirty();

        std::string validationLog;
        if (!graph.validateForLoad(validationLog, mode)) {
            outMessage = validationLog;
            return false;
        }

        outGraph = std::move(graph);
        outMessage = "Loaded RenderGraph";
        return true;
    } catch (const std::exception& exception) {
        outMessage = exception.what();
        return false;
    }
}

bool saveRenderGraphToFile(
    const RenderGraph& graph,
    const std::filesystem::path& path,
    std::string& outMessage,
    std::optional<std::string>* version)
{
    try {
        auto text = serializeRenderGraphToString(graph);
        if (io::writeDocument(path, text, outMessage, version) != io::DocumentWrite::Saved) {
            return false;
        }
        if (version) { *version = std::move(text); }
        outMessage = "Saved RenderGraph to " + io::pathUtf8(path);
        return true;
    } catch (const std::exception& e) {
        outMessage = "Cannot save RenderGraph " + io::pathUtf8(path) + ": " + e.what();
        return false;
    }
}

bool loadRenderGraphFromFile(
    const std::filesystem::path& path,
    RenderGraph& outGraph,
    std::string& outMessage,
    std::optional<std::string>* version)
{
    io::DocumentText text;
    if (!io::readDocument(path, text, outMessage)) { return false; }
    if (!text) {
        outMessage = "RenderGraph file not found: " + io::pathUtf8(path);
        return false;
    }
    if (!deserializeRenderGraphFromString(*text, outGraph, outMessage)) { return false; }
    if (version) { *version = std::move(text); }
    return true;
}

} // namespace metallic::render
