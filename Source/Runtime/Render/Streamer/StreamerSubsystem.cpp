#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/StreamAssembly.h"
#include "Runtime/Render/StreamVoxel.h"
#include "Runtime/Render/Debug/RenderDebug.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <thread>
#include <spdlog/spdlog.h>
#include "Runtime/Scene/SceneDocument.h"
#include <fstream>
#include "Runtime/Render/Streamer/MeshletStreamInitialLoader.h"
#include "Runtime/Render/Streamer/StreamedImage.h"
#include "Runtime/Render/Streamer/SceneStreamingConfig.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Profiling/CPUProfile.h"

namespace metallic::render {
namespace {
struct StreamRegionBounds {
    std::array<float, 3> min;
    std::array<float, 3> max;
    bool operator==(const StreamRegionBounds&) const = default;
};

struct StreamRegionSelection {
    std::vector<StreamRegionBounds> bounds;
    float loadDistance = 0.0f;
    float unloadDistance = 0.0f;
    bool viewAndDirectionalCasters = false;
    bool operator==(const StreamRegionSelection&) const = default;
};

Result<> readStreamRegionSelection(const RenderGraphProperties& properties,
    MeshletStreamRuntimeDesc& desc, StreamRegionSelection& selection, std::string& log)
{
    const auto regions = properties.find("streamRegions");
    if (regions == properties.end()) { return {}; }
    const auto readIndex = [](const nlohmann::json& value) {
        if (!value.is_number_integer() || value < 0 || value > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("region instance ranges and IDs must be unsigned 32-bit integers");
        }
        return value.get<uint32_t>();
    };
    try {
        const auto mode = properties.value("geometryRegionSelectionMode", std::string("distance"));
        if (mode != "distance" && mode != "viewAndDirectionalCasters") {
            throw std::invalid_argument("unknown geometryRegionSelectionMode");
        }
        selection.viewAndDirectionalCasters = mode == "viewAndDirectionalCasters";
        selection.loadDistance = properties.at("geometryRegionLoadDistance").get<float>();
        selection.unloadDistance = properties.at("geometryRegionUnloadDistance").get<float>();
        const auto& initialRegions = properties.at("initialStreamRegions");
        if (!regions->is_array() || regions->empty() || !initialRegions.is_array() ||
            !std::isfinite(selection.loadDistance) || !std::isfinite(selection.unloadDistance) ||
            selection.loadDistance < 0.0f || selection.unloadDistance < selection.loadDistance) {
            throw std::invalid_argument("region arrays and ordered, finite load/unload distances required");
        }
        for (const auto& region : *regions) {
            const auto& bounds = region.at("worldBounds");
            const auto& lower = bounds.at("min");
            const auto& upper = bounds.at("max");
            if (!lower.is_array() || !upper.is_array() || lower.size() != 3 || upper.size() != 3) {
                throw std::invalid_argument("region bounds require world-space XYZ min and max");
            }
            const auto components = [&](const nlohmann::json& corner) {
                return std::array<float, 3>{corner[0].get<float>(),
                    selection.viewAndDirectionalCasters ? corner[1].get<float>() : 0.0f, corner[2].get<float>()};
            };
            const StreamRegionBounds world{components(lower), components(upper)};
            for (size_t axis = 0; axis < world.min.size(); ++axis) {
                if (!std::isfinite(world.min[axis]) || !std::isfinite(world.max[axis]) ||
                    world.min[axis] > world.max[axis]) {
                    throw std::invalid_argument("region XYZ bounds must be finite and ordered");
                }
            }
            selection.bounds.push_back(world);
            desc.regions.push_back({readIndex(region.at("sourceInstanceOffset")),
                readIndex(region.at("instanceCount"))});
        }
        for (const auto& id : initialRegions) {
            desc.initialRegions.push_back(readIndex(id));
        }
    } catch (const std::exception& error) {
        log = std::string("Invalid geometry stream region configuration: ") + error.what();
        return makeError(Error::InvalidArgument);
    }
    return {};
}

bool intersectsView(const StreamRegionBounds& bounds, const std::array<float4, 6>& planes)
{
    for (const float4& plane : planes) {
        const double x = double(plane.x) * (plane.x >= 0.0f ? bounds.max[0] : bounds.min[0]);
        const double y = double(plane.y) * (plane.y >= 0.0f ? bounds.max[1] : bounds.min[1]);
        const double z = double(plane.z) * (plane.z >= 0.0f ? bounds.max[2] : bounds.min[2]);
        const double rounding = 8.0 * std::numeric_limits<float>::epsilon() *
            (std::abs(x) + std::abs(y) + std::abs(z) + std::abs(plane.w));
        if (x + y + z + plane.w < -rounding) { return false; }
    }
    return true;
}

bool canCastOnto(const StreamRegionBounds& caster, const StreamRegionBounds& receiver, const float direction[3])
{
    // Sweep the caster box along the emitted rays. A possible receiver only
    // needs the three overlap intervals to share a nonnegative ray distance.
    double enter = 0.0;
    double leave = std::numeric_limits<double>::infinity();
    for (size_t axis = 0; axis < caster.min.size(); ++axis) {
        const double lower = double(receiver.min[axis]) - caster.max[axis];
        const double upper = double(receiver.max[axis]) - caster.min[axis];
        const double component = direction[axis];
        if (component == 0.0) {
            if (lower > 0.0 || upper < 0.0) { return false; }
            continue;
        }
        const double lowerTime = lower / component;
        const double upperTime = upper / component;
        const auto [first, last] = std::minmax(lowerTime, upperTime);
        enter = std::max(enter, first);
        leave = std::min(leave, last);
        if (enter > leave) { return false; }
    }
    // Adjacent regions share their closed boundary. Contact at t=0 alone does not cast onto the receiver.
    return leave > 0.0;
}

std::vector<uint32_t> wantedStreamRegions(const StreamRegionSelection& selection,
    const std::vector<uint32_t>& previous, const ViewCameraConstants& camera,
    const scene::Scene* scene, const RenderWorld* world)
{
    std::vector<uint32_t> receivers;
    GPUCelestialLightRecords lights{};
    if (selection.viewAndDirectionalCasters) {
        const auto planes = gpuSceneLightFrustumPlanes(
            float3(camera.eye[0], camera.eye[1], camera.eye[2]),
            float3(camera.center[0], camera.center[1], camera.center[2]),
            float3(camera.upProjection[0], camera.upProjection[1], camera.upProjection[2]),
            camera.viewport[0], camera.viewport[3], camera.clipOrtho[0], camera.clipOrtho[1],
            camera.upProjection[3] > 0.5f ? camera.clipOrtho[2] : 0.0f);
        for (uint32_t id = 0; id < selection.bounds.size(); ++id) {
            if (intersectsView(selection.bounds[id], planes)) { receivers.push_back(id); }
        }
        lights = buildCelestialLightRecords(resolveWorldEnvironment(scene, world));
    }

    std::vector<uint32_t> wanted;
    for (uint32_t id = 0; id < selection.bounds.size(); ++id) {
        const auto& bounds = selection.bounds[id];
        const float dx = std::max({bounds.min[0] - camera.eye[0], camera.eye[0] - bounds.max[0], 0.0f});
        const float dz = std::max({bounds.min[2] - camera.eye[2], camera.eye[2] - bounds.max[2], 0.0f});
        const float distance = std::ranges::find(previous, id) != previous.end() ? selection.unloadDistance : selection.loadDistance;
        if (std::hypot(dx, dz) <= distance || std::ranges::binary_search(receivers, id) ||
            std::ranges::any_of(lights, [&](const GPUCelestialLight& light) {
                constexpr uint32_t activeCaster = kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow;
                return (light.flags & activeCaster) == activeCaster && std::ranges::any_of(receivers, [&](uint32_t receiver) {
                    return canCastOnto(bounds, selection.bounds[receiver], light.direction);
                });
            })) {
            wanted.push_back(id);
        }
    }
    return wanted;
}
} // namespace

struct SceneStreamingState {
    MeshletStreamRuntimeDesc desc;
    uint64_t sceneIdentity = 0;
    uint64_t structuralRevision = 0;
    bool debugReadback = false;
    StreamRegionSelection regionSelection;
    std::vector<uint32_t> wantedRegions;
    uint64_t mappingRevision = 0;
    const MeshletStreamRuntime* mappedStream = nullptr;
    const scene::Scene* mappedScene = nullptr;
    uint64_t mappedSceneIdentity = 0;
    uint64_t mappedSceneStructuralRevision = 0;
    const GPUSceneSubsystem* mappedGpuScene = nullptr;
    uint32_t mappedGpuSceneGeneration = 0;
    size_t mappedGpuSceneInstanceCount = 0;
    std::vector<uint32_t> cachedRenderNodes;
    std::vector<uint32_t> cachedMapping;
};

Result<> StreamerSubsystem::initialize(const RenderSubsystemInitContext& context, std::string& log)
{
    device_ = &context.device;
    return uploads_.initialize(context.device, log, context.host.frameSlotCount());
}

Result<> StreamerSubsystem::beginFrame(const RenderSubsystemFrameContext& context, RenderChangeBits&, std::string& log)
{
    collectReleasedStreams();
    // Scene/pass replacement has finished and old borrowers have retired. Run
    // initialization before this frame opens the normal graph upload stream.
    const auto result = completeInitialLoads(log);
    if (!result) { return result; }
    textureFrames_.clear();
    debugFrameStreams_.clear();
    if (context.frameResources) { return uploads_.beginFrame(*context.frameResources); }
    uploads_.beginFrame();
    return {};
}

Result<> StreamerSubsystem::recordPostGraph(const RenderSubsystemFrameContext& context, std::string& log)
{
    if (textureFrames_.empty()) { return {}; }
    if (!context.commandBuffer) { return makeError(Error::InvalidArgument); }
    // The graph epilogue joins every consumer, including multiple Deferred
    // passes sharing these scene resources and passes without streamed geometry.
    for (const auto& entry : textureFrames_) {
        const auto& frame = entry.second;
        const auto result = frame.resources->endTextureStreaming(*context.commandBuffer, frame.frameIndex);
        if (!result) {
            log = "Texture feedback readback recording failed: " + std::string(resultToString(result));
            return result;
        }
    }
    return {};
}

void StreamerSubsystem::endFrame(const RenderSubsystemFrameContext&)
{
    textureFrames_.clear();
    uploads_.endFrame();
}

void StreamerSubsystem::prepareBeforePacing(CPUProfileRecorder* profiler)
{
    for (const auto& stream : streams_) {
        // A released view must not advance residency or launch more I/O.
        const long internalRefs = (inFlightInitialLoadPin_ && stream.get() == inFlightInitialLoadPin_.get()) ? 2 : 1;
        if (stream.use_count() > internalRefs) { stream->prepareMaintenance(profiler); }
    }
}

void StreamerSubsystem::appendDebugBindings(const RenderSubsystemFrameContext&, std::vector<DebugResourceBinding>& bindings)
{
    std::erase_if(debugStreamIds_, [&](const auto& item) {
        return item.second.owner.expired() ||
            std::none_of(streams_.begin(), streams_.end(), [&](const auto& stream) { return stream.get() == item.first; });
    });
    for (const auto& stream : streams_) {
        if (!stream->ready() || !debugFrameStreams_.contains(stream.get())) { continue; }
        auto [identity, inserted] = debugStreamIds_.try_emplace(stream.get(), DebugStreamIdentity{stream, nextDebugStreamId_});
        if (inserted) { ++nextDebugStreamId_; }
        const size_t begin = bindings.size();
        stream->appendDebugBindings(bindings, "stream" + std::to_string(identity->second.id) + ".");
        for (size_t i = begin; i < bindings.size(); ++i) {
            auto& binding = bindings[i];
            binding.metadata["streamId"] = identity->second.id;
            if (binding.layout == "CompactStreamVisibleRecord") {
                binding.metadata["captureSupported"] = false;
                binding.metadata["reason"] = "Inspect visible clusters at the producer's AfterPass checkpoint; sparse slots need its visibility evidence";
            }
        }
    }
}

void StreamerSubsystem::shutdown()
{
    // The host waits for submitted work and retires graph passes before this.
    (void)initialLoader_.reset();
    inFlightInitialLoadPin_.reset();
    activeInitialLoadRuntime_.reset();
    activeInitialLoadMetadataOnly_ = false;
    initialLoads_.clear();
    loadRequestActive_ = false;
    completedRequestBatchesSubmitted_ = 0;
    completedRequestBatchesCompleted_ = 0;
    completedRequestUploadedBytes_ = 0;
    loadStageTimings_ = {};
    lastInitialLoadProgress_ = {};
    sceneSkinningViews_.clear();
    sceneAssemblyViews_.clear();
    sceneVoxelViews_.clear();
    bakedSceneAssemblies_.clear();
    bakedSceneAssemblyOwners_.clear();
    bakedSceneAssemblyMappingRevisions_.clear();
    bakedSceneVoxels_.clear();
    bakedSceneVoxelOwners_.clear();
    sceneStreams_.clear();
    streams_.clear();
    debugStreamIds_.clear();
    debugFrameStreams_.clear();
    textureFrames_.clear();
    resources_.clear();
    uploads_.reset();
    device_ = nullptr;
}

Result<> StreamerSubsystem::refreshMaterialParameters(
    const scene::Scene& scene, const PreparedSceneResources& prepared, std::string& log)
{
    // Geometry-only passes have no table. Passes sharing a snapshot also
    // share the immutable generation published by its first consumer.
    const auto& snapshot = prepared.snapshot;
    if (!snapshot || snapshot->sourceMaterialRevision == scene.materialRevision()) { return {}; }
    auto result = snapshot->pathTraceResources->syncRuntimeScene(&scene, log);
    if (result) { snapshot->sourceMaterialRevision = scene.materialRevision(); }
    return result;
}

Result<> StreamerSubsystem::prepareScene(const SceneStreamingRequirements& requirements,
    const RenderGraphProperties& properties, const scene::Scene* scene,
    std::shared_ptr<PreparedSceneResources>& prepared, std::string& log, bool debugReadback)
{
    if (!device_) { return makeError(Error::InvalidArgument); }
    if (requirements.features == SceneResourceFeatureBits::None && !requirements.geometry && !requirements.sampledImage) {
        prepared.reset();
        return {};
    }
    if (!prepared) { prepared = std::make_shared<PreparedSceneResources>(); }
    if (requirements.sampledImage) {
        const auto path = normalizedScenePath(io::pathFromUtf8(
            properties.value("path", std::string(PROJECT_SOURCE_DIR "/Asset/statue-1275469_1280.jpg"))));
        if (!prepared->image || prepared->imagePath != path) {
            auto image = std::make_shared<StreamedImage>();
            const auto result = image->prepare(*device_, io::pathUtf8(path), log);
            if (!result) { return result; }
            prepared->image = std::move(image);
            prepared->imagePath = path;
            prepared->imageView = prepared->image->imageView_.get();
        }
    }
    const bool tessellation = properties.value("rtTessellation", false);
    const auto features = tessellation
        ? requirements.features | SceneResourceFeatureBits::AccelerationStructure |
            SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures
        : requirements.features;
    if (features != SceneResourceFeatureBits::None) {
        auto resourceProperties = properties;
        const auto result = resources_.acquire(*device_, *device_->getQueue(QueueType::Graphics), resourceProperties, scene, features, log).transform([&](auto value) { prepared->snapshot = std::move(value); });
        if (!result) { return result; }
    }
    using namespace streaming_detail;
    constexpr auto geometryFeatures = SceneResourceFeatureBits::Geometry | SceneResourceFeatureBits::Meshlets |
        SceneResourceFeatureBits::AccelerationStructure;
    const bool wantsGeometry = requirements.geometry ||
        (uint32_t(features) & uint32_t(geometryFeatures)) != 0;
    if (!wantsGeometry) { prepared->geometry.reset(); prepared->state.reset(); return {}; }
    if (!scene) {
        const auto resolved = resources_.resolveScene(properties, scene, log);
        if (!resolved) { return makeError(resolved.error()); }
        scene = *resolved;
    }
    prepared->sourceScene = scene;
    auto sourcePath = scene->filename().empty() ? std::filesystem::path{} : normalizedScenePath(scene->filename());
    auto desc = sceneStreamRuntimeDesc(properties, sourcePath, uint32_t(scene->textures().size()) + 1);
    StreamRegionSelection regionSelection;
    if (const auto result = readStreamRegionSelection(properties, desc, regionSelection, log); !result) {
        return result;
    }
    const bool rayTracing = (uint32_t(features) &
        uint32_t(SceneResourceFeatureBits::AccelerationStructure)) != 0 ||
        properties.value("enableClusterRtx", false);
    desc.enableClusterRtx = rayTracing;
    desc.enableClas = rayTracing;
    if (rayTracing && (!device_->capabilities().clusterAccelerationStructure ||
        !device_->capabilities().rayTracingAccelerationStructure)) {
        log = "Scene ray tracing requires CLAS support";
        return makeError(Error::Unsupported);
    }
    const uint64_t identity = scene->resourceIdentity();
    const uint64_t structural = scene->sceneGraph().structuralRevision();
    // A session rebuild uses a unique cache for runtime instance edits and
    // composed scenes. Distinct on-disk scenes reuse their validated offline
    // stream assets; incompatible existing caches still redirect below.
    const bool runtimeCook = scene->isComposed() ||
        (prepared->state && prepared->state->sceneIdentity == identity &&
         prepared->state->structuralRevision != structural);
    if (!desc.regions.empty() && (runtimeCook || sourcePath.empty())) {
        log = "Geometry stream regions require an offline cook for this scene topology";
        return makeError(Error::InvalidArgument);
    }
    const auto selectRuntimeCache = [&]() -> Result<> {
        const auto directory = std::filesystem::path(PROJECT_SOURCE_DIR) / ".cache" / "scene-streams";
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) { log = "Cannot create scene streaming cache: " + error.message(); return makeError(Error::Failure); }
        static const auto sessionId = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto key = std::to_string(sessionId) + "-" + std::to_string(identity) + "-" + std::to_string(structural);
        sourcePath = directory / (key + ".source");
        if (!std::filesystem::exists(sourcePath)) {
            std::ofstream marker(sourcePath);
            marker << io::pathUtf8(scene->filename()) << '\n' << key;
            if (!marker) { log = "Cannot write scene streaming source identity"; return makeError(Error::Failure); }
        }
        desc.sourcePath = sourcePath;
        desc.streamAssetPath = directory / (key + ".streamasset");
        return {};
    };
    if (runtimeCook || sourcePath.empty()) {
        const auto result = selectRuntimeCache();
        if (!result) { return result; }
    }
    if (prepared->state && prepared->state->sceneIdentity == identity &&
        prepared->state->structuralRevision == structural) {
        // Preserve the temporary cache chosen for the current runtime topology.
        desc.sourcePath = prepared->state->desc.sourcePath;
        desc.streamAssetPath = prepared->state->desc.streamAssetPath;
    }
    if (!prepared->state || prepared->state->desc != desc || prepared->state->sceneIdentity != identity ||
        prepared->state->structuralRevision != structural || prepared->state->debugReadback != debugReadback) {
        std::string reason;
        const auto compatibleStreamAsset = [&]() {
            scene::MeshletStreamAsset asset;
            bool compatible = asset.open(desc.streamAssetPath, reason) &&
                asset.isRuntimeCompatibleForSource(desc.sourcePath, reason);
            if (compatible) {
                // Node edits can change instances without changing the source file.
                compatible = asset.instanceCount() == scene->renderNodes().size();
                for (const auto& instance : asset.instances()) {
                    if (!compatible) { break; }
                    compatible = instance.renderNodeIndex < scene->renderNodes().size() &&
                        instance.primitiveIndex < asset.primitives().size();
                    // Offline cooks use canonical source geometry ordinals; stream
                    // metadata creates a primitive per instance. Their indices are
                    // not comparable. Source dependencies and the structural
                    // revision above establish that metadata retains source topology.
                    if (compatible && !scene->hasStreamGeometry()) {
                        const uint32_t assetPrim = asset.primitives()[instance.primitiveIndex].renderPrimitiveIndex;
                        const uint32_t scenePrim = uint32_t(scene->renderNodes()[instance.renderNodeIndex].renderPrimitiveIndex);
                        compatible = (assetPrim == scenePrim) ||
                            (asset.hasAssemblies() && asset.primitiveCount() <= scene->renderPrimitives().size());
                    }
                }
            }
            return compatible;
        };
        bool compatible = compatibleStreamAsset();
        if (!compatible && !desc.regions.empty()) {
            log = "Geometry stream regions require a current offline pack: " + reason;
            return makeError(Error::Failure);
        }
        if (!compatible && std::filesystem::exists(desc.streamAssetPath)) {
            // A graph rebuild can select an already-cooked runtime identity.
            // Validate that replacement before attempting to rewrite its mapped file.
            const auto result = selectRuntimeCache();
            if (!result) { return result; }
            compatible = compatibleStreamAsset();
        }
        if (!compatible) {
            const scene::Scene* geometryScene = scene;
            scene::SceneDocument importedGeometry;
            if (scene->hasStreamGeometry()) {
                if (!importedGeometry.load(scene->filename())) {
                    log = "Cannot import geometry for scene streaming: " + importedGeometry.lastLoadResult().error;
                    return makeError(Error::Failure);
                }
                geometryScene = &importedGeometry;
            }
            if (!scene::buildMeshletStreamAsset({.scene = geometryScene, .instanceScene = scene,
                    .sourcePath = desc.sourcePath, .outputPath = desc.streamAssetPath}, reason)) {
                log = "Cannot cook scene streaming geometry: " + reason;
                return makeError(Error::Failure);
            }
        }
        std::shared_ptr<MeshletStreamRuntime> stream;
        auto result = acquireStream(desc, debugReadback, log).transform([&](auto value) { stream = std::move(value); });
        if (!result) { return result; }
        prepared->geometry = std::move(stream);
        collectReleasedStreams();
        prepared->state = std::make_shared<SceneStreamingState>(
            SceneStreamingState{desc, identity, structural, debugReadback, regionSelection, desc.initialRegions});
        prepared->streamSourcePath = desc.sourcePath;
        prepared->streamAssetPath = desc.streamAssetPath;
    }
    if (prepared->state->regionSelection != regionSelection) {
        prepared->state->regionSelection = std::move(regionSelection);
    }
    return {};
}

Result<> StreamerSubsystem::recordSceneBegin(PreparedSceneResources& prepared,
    const SceneStreamingRequirements& requirements, RenderGraphExecutionContext& context, const MeshletStreamFrameDesc& view, std::string& log)
{
    prepared.textureFeedback = {};
    prepared.textureFeedbackEnabled = false;
    prepared.ready = !prepared.snapshot || !prepared.snapshot->pathTraceResources ||
        prepared.snapshot->pathTraceResources->textureUploadsReady();
    if (!prepared.ready) { return {}; }
    if (prepared.snapshot && prepared.snapshot->pathTraceResources) {
        // A TLAS retains addresses into BLAS and backend dependencies owned by the scene snapshot.
        // External recordings also need that ownership until commands retire.
        const auto result = context.commandBuffer().retainResource(prepared.snapshot->pathTraceResources);
        if (!result) { log = "Failed to retain scene path-trace resources"; return result; }
    }
    if (prepared.geometry) {
        const auto result = context.commandBuffer().retainResource(prepared.geometry);
        if (!result) { log = "Failed to retain streamed geometry"; return result; }
    }
    if (prepared.image) {
        const auto result = prepared.image->upload(context.commandBuffer());
        if (!result) { log = "Failed to upload streamed image"; return result; }
        if (auto* frame = metallic::render::RenderFrameContext::from(context.commandBuffer())) { frame->retain(prepared.image); }
    }
    if (prepared.geometry) {
        auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        if (!gpuScene) { log = "Geometry streaming requires GPUSceneSubsystem"; return makeError(Error::InvalidArgument); }
        auto& stream = *prepared.geometry;
        auto& state = *prepared.state;
        const auto& regions = state.regionSelection;
        if (!regions.bounds.empty()) {
            // The pass-specific stream view is described after this stage.
            const auto* renderView = context.viewConstants();
            if (renderView == nullptr) {
                log = "Geometry stream region selection requires a render view";
                return makeError(Error::InvalidArgument);
            }
            auto wanted = wantedStreamRegions(regions, state.wantedRegions, renderView->current,
                prepared.sourceScene, context.world());
            if (const auto result = stream.updateRegionSelection(wanted, log); !result) { return result; }
            state.wantedRegions = std::move(wanted);
        }
        const auto* scene = prepared.sourceScene;
        const bool profilePrepare = context.properties().value("benchmarkPrepareProfile", false);
        CPUProfileRecorder prepareRecorder;
        prepareRecorder.threadDiagnostics = context.properties().value("benchmarkCPUThreadDiagnostics", false);
        CPUProfileScope preparePhase(profilePrepare ? &prepareRecorder : nullptr, "Stream instance mapping");
        CPUProfileScope* prepareWork = profilePrepare ? &preparePhase : nullptr;
        if (!scene) { log = "Geometry streaming requires a source scene"; return makeError(Error::InvalidArgument); }
        const size_t streamInstanceCount = stream.asset().instanceCount();
        const size_t gpuSceneInstanceCount = gpuScene->instances().size();
        const size_t ownerMaskSize = std::max<size_t>(gpuSceneInstanceCount, 1);
        const uint32_t gpuSceneGeneration = gpuScene->drawSet().generation;
        const uint64_t sceneIdentity = scene->resourceIdentity();
        const uint64_t sceneStructuralRevision = scene->sceneGraph().structuralRevision();
        const bool mappingCacheHit =
            state.mappingRevision != 0 &&
            state.mappedStream == &stream &&
            state.mappedScene == scene &&
            state.mappedSceneIdentity == sceneIdentity &&
            state.mappedSceneStructuralRevision == sceneStructuralRevision &&
            state.mappedGpuScene == gpuScene &&
            state.mappedGpuSceneGeneration == gpuSceneGeneration &&
            state.mappedGpuSceneInstanceCount == gpuSceneInstanceCount &&
            state.cachedRenderNodes.size() == streamInstanceCount &&
            state.cachedMapping.size() == streamInstanceCount &&
            prepared.geometryOwnerMask.size() == ownerMaskSize &&
            prepared.geometryOwnerMaskRevision == state.mappingRevision;
        if (!mappingCacheHit) {
            state.cachedRenderNodes.resize(streamInstanceCount);
            state.cachedMapping.assign(streamInstanceCount, UINT32_MAX);
            prepared.geometryOwnerMask.assign(ownerMaskSize, 0);
            prepared.mappedInstanceCount = 0;
            const auto assetInstances = stream.asset().instances();
            for (size_t i = 0; i < streamInstanceCount; ++i) {
                const auto local = assetInstances[i].renderNodeIndex;
                state.cachedRenderNodes[i] = local;
                if (local == UINT32_MAX) { log = "Stream source has no matching render node"; return makeError(Error::InvalidArgument); }
                const auto instance = gpuScene->instanceForRenderNode(local);
                if (instance.valid() && instance.index < prepared.geometryOwnerMask.size()) {
                    state.cachedMapping[i] = instance.index;
                    prepared.geometryOwnerMask[instance.index] = 1;
                    ++prepared.mappedInstanceCount;
                }
            }
            state.mappingRevision = nextMappingRevision_++;
            if (nextMappingRevision_ == 0) { nextMappingRevision_ = 1; }
            state.mappedStream = &stream;
            state.mappedScene = scene;
            state.mappedSceneIdentity = sceneIdentity;
            state.mappedSceneStructuralRevision = sceneStructuralRevision;
            state.mappedGpuScene = gpuScene;
            state.mappedGpuSceneGeneration = gpuSceneGeneration;
            state.mappedGpuSceneInstanceCount = gpuSceneInstanceCount;
            prepared.geometryOwnerMaskRevision = state.mappingRevision;
            preparePhase.work("cacheHit", 0);
            preparePhase.work("instanceRecordsVisited", streamInstanceCount);
            preparePhase.work("mappedInstances", prepared.mappedInstanceCount);
            preparePhase.work("ownerMaskBytes", prepared.geometryOwnerMask.size() * sizeof(uint32_t));
            preparePhase.work("mappingArrayBytes", (state.cachedRenderNodes.size() + state.cachedMapping.size()) * sizeof(uint32_t));
        } else {
            preparePhase.work("cacheHit", 1);
            preparePhase.work("instanceRecordsVisited", 0);
            preparePhase.work("mappedInstances", prepared.mappedInstanceCount);
            preparePhase.work("ownerMaskBytes", 0);
            preparePhase.work("mappingArrayBytes", 0);
        }
        const std::span<const uint32_t> renderNodes = state.cachedRenderNodes;
        const std::span<const uint32_t> mapping = state.cachedMapping;
        {
            preparePhase.next("Stream runtime scene sync");
            auto result = stream.syncRuntimeScene(*scene, renderNodes, log, prepareWork, &context.commandBuffer(), state.mappingRevision);
            if (!result) { return result; }
            if (scene != nullptr && stream.asset().hasAssemblies()) {
                auto& baked = bakedSceneAssemblies_[scene];
                const MeshletStreamRuntime*& owner = bakedSceneAssemblyOwners_[scene];
                uint64_t& bakedMappingRev = bakedSceneAssemblyMappingRevisions_[scene];
                if (!baked || owner != &stream) {
                    auto hydrated = std::make_shared<StreamAssemblyRuntime>();
                    std::string asmLog;
                    if (auto asmResult = hydrated->loadFromAsset(*device_, stream.asset(), mapping, asmLog); !asmResult) {
                        log = "Failed to hydrate baked Nanite Assemblies: " + asmLog;
                        return asmResult;
                    }
                    baked = std::move(hydrated);
                    owner = &stream;
                    bakedMappingRev = state.mappingRevision;
                } else if (bakedMappingRev != state.mappingRevision) {
                    std::string asmLog;
                    if (auto asmResult = baked->updateTemplateGpuSceneMapping(mapping, asmLog); !asmResult) {
                        log = "Failed to update baked Nanite Assembly mapping: " + asmLog;
                        return asmResult;
                    }
                    bakedMappingRev = state.mappingRevision;
                }
                if (sceneAssemblyViews_.find(scene) == sceneAssemblyViews_.end()) {
                    stream.setStreamAssemblyView(baked->bindingView());
                }
            }
            if (const auto explicitAsm = sceneAssemblyViews_.find(scene);
                explicitAsm != sceneAssemblyViews_.end()) {
                stream.setStreamAssemblyView(explicitAsm->second);
            }
            if (scene != nullptr && stream.asset().hasVoxels()) {
                auto& bakedVox = bakedSceneVoxels_[scene];
                const MeshletStreamRuntime*& voxOwner = bakedSceneVoxelOwners_[scene];
                if (!bakedVox || voxOwner != &stream) {
                    auto hydrated = std::make_shared<StreamVoxelRuntime>();
                    std::string voxLog;
                    if (auto voxResult = hydrated->loadFromAsset(*device_, stream.asset(), voxLog); !voxResult) {
                        log = "Failed to hydrate baked Nanite Voxels: " + voxLog;
                        return voxResult;
                    }
                    bakedVox = std::move(hydrated);
                    voxOwner = &stream;
                }
                if (sceneVoxelViews_.find(scene) == sceneVoxelViews_.end()) {
                    stream.setStreamVoxelView(bakedVox->bindingView());
                }
            }
            if (const auto explicitVoxel = sceneVoxelViews_.find(scene);
                explicitVoxel != sceneVoxelViews_.end()) {
                stream.setStreamVoxelView(explicitVoxel->second);
            }
            stream.setSceneMaterialRevision(scene->materialRevision());
            result = stream.syncInstanceMeta(*scene, renderNodes, context.frameIndex(), log);
            if (!result) { return result; }

        }
        preparePhase.next("Stream GPUScene mapping sync");
        auto result = stream.syncGPUSceneInstanceMapping(mapping, prepareWork, &context.commandBuffer(), state.mappingRevision);
        if (!result) { log = "Failed to sync GPUScene instance mapping"; return result; }
        preparePhase.next("Stream GPUScene binding");
        Buffer* gpuSceneInstances = gpuScene->globalBufferViews().instances.buffer;
        preparePhase.work("descriptorBindings", gpuSceneInstances != nullptr ? 1u : 0u);
        // recordPreGraph publishes GPUScene instance uploads with an AllCommands
        // shader-read barrier, including this stream TLAS input compute pass.
        // Standalone path-resolved graphs may not publish GPUScene buffers;
        // passing nullptr clears the handle so TLAS generation uses software coverage.
        result = stream.bindGPUSceneInstances(gpuSceneInstances);
        if (!result) { log = "Failed to bind GPUScene instances"; return result; }
        preparePhase.end();
        if (!prepareRecorder.sections.empty()) { context.publishCpuProfile(prepareRecorder.sections); }
        auto scope = context.profileScope("Stream Begin");
        result = stream.cmdBeginFrame(context.commandBuffer(), *streamer(), view, [&] {
            auto upload = context.profileScope("Upload preflight");
            return flush(context.commandBuffer(), [&](const char* name) { upload.next(name); });
        });
        context.publishCpuProfile(stream.beginFrameCpuProfile().sections);
        if (!result) { if (log.empty()) { log = "MeshletStreamRuntime cmdBeginFrame failed"; } return result; }
        if (context.debugEnabled()) { debugFrameStreams_.insert(prepared.geometry.get()); }
        if (auto* frame = metallic::render::RenderFrameContext::from(context.commandBuffer())) { frame->retain(prepared.geometry); }
    }
    if (prepared.snapshot && prepared.snapshot->pathTraceResources) {
        auto resources = prepared.snapshot->pathTraceResources;
        if (requirements.textureFeedback) {
            auto [entry, inserted] = textureFrames_.try_emplace(resources.get());
            if (inserted) {
                entry->second.resources = resources;
                entry->second.frameIndex = context.frameIndex();
                CPUProfileRecorder profiler;
                Result<> result;
                {
                    CPUProfileScope profile(&profiler, "Texture streaming");
                    result = resources->beginTextureStreaming(context.commandBuffer(), context.frameIndex(),
                        entry->second.feedback, &profiler, context.properties().value("benchmarkFreezeStreaming", false) ||
                            context.properties().value("benchmarkFreezeResidency", false),
                        &entry->second.captureDemand);
                }
                context.publishCpuProfile(profiler.sections);
                if (!result) { log = "Failed to begin texture streaming"; textureFrames_.erase(entry); return result; }
            }
            prepared.textureFeedback = entry->second.feedback;
            prepared.textureFeedbackEnabled = entry->second.captureDemand;
        }
        const auto result = resources->uploadMaterialTextures(context.commandBuffer());
        if (!result) { log = "Failed to upload scene material textures"; return result; }
        if (prepared.geometry && prepared.sourceScene != nullptr) {
            sceneStreams_[prepared.sourceScene] = prepared.geometry;
            if (const auto found = sceneSkinningViews_.find(prepared.sourceScene);
                found != sceneSkinningViews_.end()) {
                prepared.geometry->setStreamSkinningView(found->second);
            }
        }
        // Scene begin precedes describeSceneView; allocation settings come from
        // the pass properties here, while traversal receives its resolved view.
        if (prepared.geometry && context.properties().value("rtTessellation", false)) {
            const StreamCLASTessellationSettings settings{
                .enabled = true, .maxPatches = context.properties().value("rtTessellationMaxPatches", 16384u),
                .buildMode = parseStreamCLASTessellationBuildMode(
                    context.properties().value("rtTessellationBuildMode", std::string("triangles"))),
                .diagnosticBuildSizes = context.properties().value("benchmarkCLASBuildSizes", false),
                .templateShape = parseStreamCLASTessellationTemplateShape(
                    context.properties().value("rtTessellationTemplateShape", std::string("right"))),
                .instantiationFlags = parseStreamCLASTessellationInstantiationFlags(
                    context.properties().value("rtTessellationInstantiationFlags", std::string("fastTrace"))),
                .templateBoundsMode = parseStreamCLASTessellationTemplateBoundsMode(
                    context.properties().value("rtTessellationTemplateBounds", std::string("none")))};
            const auto configured = prepared.geometry->configureTessellation(*device_, *prepared.sourceScene,
                *resources, settings, log);
            if (!configured) { return configured; }
        }
    }
    return {};
}

Result<> StreamerSubsystem::recordSceneTraversal(PreparedSceneResources& prepared,
    RenderGraphExecutionContext& context, const MeshletStreamFrameDesc& view,
    const MeshletStreamRuntime::TraversalCheckpoint& checkpoint)
{
    if (!prepared.geometry) { return {}; }
    if (auto* rigSub = context.subsystem<CharacterRigSubsystem>();
        rigSub != nullptr && prepared.sourceScene != nullptr &&
        rigSub->hasActiveRigForScene(prepared.sourceScene)) {
        auto rigProfile = context.profileScope("Character GPU skinning");
        std::string rigLog;
        if (auto r = rigSub->recordGpuDeform(
                context.commandBuffer(), *prepared.sourceScene, *prepared.geometry, rigLog); !r) {
            spdlog::error("[StreamerSubsystem] Character GPU deform failed: {}", rigLog);
            return r;
        }
    }
    auto traversalProfile = context.profileScope("Stream traversal");
    auto phaseProfile = context.profileScope("Traversal setup");
    RenderGraphExecutionContext::ProfileScope clasProfile;
    RenderGraphExecutionContext::ProfileScope rtCutProfile;
    RenderGraphExecutionContext::ProfileScope tessellationClasProfile;
    const bool profilePrepare = context.properties().value("benchmarkPrepareProfile", false);
    MeshletStreamFrameDesc resolvedView = view;
    resolvedView.allowTemporalCutReuse = context.properties().value("allowTemporalCutReuse", true);
    if (context.output("accelerationStructure") != nullptr) {
        resolvedView.includeVoxelRayTracingInTlas =
            context.accelerationStructureNeedsProceduralPrimitives("accelerationStructure");
    }
    const auto result = prepared.geometry->cmdPreTraversal(context.commandBuffer(), resolvedView,
        [&](std::string_view point) {
            if (point == "BeforeStreamUpdates") { phaseProfile.next("Page updates"); }
            else if (point == "AfterStreamUpdates") { phaseProfile.next("Priority clear"); }
            else if (point == "AfterStreamPriorityClear") { phaseProfile.next("LOD clear / demand seed"); }
            else if (point == "AfterStreamStateClear") { phaseProfile.next("Detail demand"); }
            else if (point == "AfterStreamDemand") { phaseProfile.next("LOD frontier"); }
            else if (point == "AfterStreamFrontier") { phaseProfile.next("LOD mask"); }
            else if (point == "AfterStreamMask") { phaseProfile.next("LOD prefix"); }
            else if (point == "AfterStreamPrefix") { phaseProfile.next("LOD emit"); }
            else if (point == "AfterStreamEmit") { phaseProfile.next("Prefetch"); }
            else if (point == "BeforeAssemblyExpand") { phaseProfile.next("Assembly expand"); }
            else if (point == "AfterStreamPrefetch") { phaseProfile.next("Traversal finalize"); }
            else if (point == "BeforeStreamClasBuild") {
                phaseProfile.next("CLAS build");
                clasProfile = context.profileScope("CLAS preparation");
            }
            else if (point == "BeforeCLASScratchBuild") { clasProfile.next("CLAS scratch build"); }
            else if (point == "BeforeCLASAllocate") { clasProfile.next("CLAS allocate"); }
            else if (point == "BeforeCLASMove") { clasProfile.next("CLAS move"); }
            else if (point == "BeforeCLASPublish") { clasProfile.next("CLAS publish"); }
            else if (point == "AfterStreamClasBuild") { clasProfile.end(); phaseProfile.end(); }
            else if (point == "BeforeFallbackBlas") { phaseProfile.next("Fallback BLAS"); }
            else if (point == "BeforeRTRepresentationClassify") { phaseProfile.next("RT representation classify"); }
            else if (point == "BeforeRTRepresentationCut") {
                phaseProfile.next("RT representation cut");
                if (profilePrepare) { rtCutProfile = context.profileScope("RT cut count"); }
            }
            else if (point == "BeforeRTCutAdmission") { if (profilePrepare) { rtCutProfile.next("RT cut admission"); } }
            else if (point == "BeforeRTCutCacheSelection") { if (profilePrepare) { rtCutProfile.next("RT cut cache selection"); } }
            else if (point == "BeforeRTCutPublish") { if (profilePrepare) { rtCutProfile.next("RT cut publish"); } }
            else if (point == "BeforeBlasReset") { rtCutProfile.end(); phaseProfile.next("BLAS reset"); }
            else if (point == "BeforeBlasCompare") { phaseProfile.next("BLAS cut compare"); }
            else if (point == "BeforeBlasCount") { phaseProfile.next("BLAS count"); }
            else if (point == "BeforeBlasSetup") { phaseProfile.next("BLAS setup"); }
            else if (point == "BeforeBlasAllocate") { phaseProfile.next("BLAS prepare allocation"); }
            else if (point == "BeforeBlasInsert") { phaseProfile.next("BLAS insert"); }
            else if (point == "BeforeBlasBuild") { phaseProfile.next("BLAS build"); }
            else if (point == "BeforeBlasGPUAllocate") { phaseProfile.next("BLAS GPU allocate"); }
            else if (point == "BeforeBlasMove") { phaseProfile.next("BLAS move"); }
            else if (point == "BeforeBlasPublish") { phaseProfile.next("BLAS publish"); }
            else if (point == "BeforeBlasStatistics") { phaseProfile.next("BLAS statistics"); }
            else if (point == "BeforeTessellation") { phaseProfile.next("CLAS tessellation"); }
            else if (point == "BeforeTessellationCLAS") { tessellationClasProfile = context.profileScope("Tessellation CLAS build"); }
            else if (point == "AfterTessellationCLAS") { tessellationClasProfile.end(); }
            else if (point == "AfterTessellation") { phaseProfile.end(); }
            else if (point == "BeforeTessellationPublish") { phaseProfile.next("Tessellation publish"); }
            else if (point == "AfterTessellationPublish") { phaseProfile.end(); }
            else if (point == "BeforeTlasInput") { phaseProfile.next("TLAS input"); }
            else if (point == "BeforeTlasBuild") { phaseProfile.next("TLAS build"); }
            else if (point == "AfterTlasBuild") { phaseProfile.end(); }
            if (checkpoint) { checkpoint(point); }
        }, context.output("accelerationStructure") != nullptr &&
            context.properties().value("AsyncComputePreferred", true) && context.supportsParallelCompute());
    clasProfile.end();
    rtCutProfile.end();
    tessellationClasProfile.end();
    phaseProfile.end();
    if (result && checkpoint) { checkpoint("AfterTraversal"); }
    return result;
}

Result<> StreamerSubsystem::recordSceneEnd(PreparedSceneResources& prepared, RenderGraphExecutionContext& context,
    MeshletStreamRuntime::RequestReadbackSubmission* submitReadback)
{
    if (!prepared.geometry) { return {}; }
    auto scope = context.profileScope("Stream End");
    auto result = prepared.geometry->cmdPostTraversal(context.commandBuffer());
    if (result) { result = prepared.geometry->cmdEndFrame(context.commandBuffer(), submitReadback); }
    if (result) {
        auto profile = prepared.geometry->profilingStats();
        const bool captureSemanticSource = context.properties().value("benchmarkCaptureSemanticSource", false);
        if (context.properties().value("benchmarkFreezeResidency", false) || captureSemanticSource) {
            const auto push = prepared.geometry->userPush();
            profile.diagnosticSourceIdentity = std::to_string(push.pageBuffer) + ":" +
                std::to_string(push.pageTableBuffer) + ":" + std::to_string(push.pageTableMutationSerial) + ":" +
                std::to_string(push.clasPublicationRevision);
            if (prepared.snapshot && prepared.snapshot->pathTraceResources) {
                profile.diagnosticSourceIdentity += ":" +
                    prepared.snapshot->pathTraceResources->diagnosticTextureResidencyIdentity(context.frameIndex());
                if (captureSemanticSource) {
                    profile.diagnosticTextureSemanticIdentity =
                        prepared.snapshot->pathTraceResources->diagnosticTextureSemanticIdentity(context.frameIndex());
                }
            }
        }
        profile.softwareRasterIdentity = prepared.softwareRasterIdentity;
        if (prepared.snapshot && prepared.snapshot->pathTraceResources) {
            const auto textures = prepared.snapshot->pathTraceResources->textureStats();
            profile.textureUpload = textures.lastUpload;
            profile.textureStreaming = textures.streamingEnabled;
            profile.textureResidentBytes = textures.residentAllocationBytes;
            profile.textureBudgetBytes = textures.budgetBytes;
            profile.texturePendingBytes = textures.pendingAllocationBytes;
            profile.textureRetiredBytes = textures.retiredAllocationBytes;
            profile.textureUpgrades = textures.upgrades; profile.textureDowngrades = textures.downgrades;
            profile.textureBudgetDeferrals = textures.budgetDeferrals; profile.textureFeedbackFrames = textures.feedbackFrames;
            profile.textureUploadBytes = textures.streamingUploadBytes; profile.textureMaxRequestFrames = textures.maxRequestLatencyFrames;
            profile.textureRefinedImages = textures.refinedImages; profile.textureRequestedImages = textures.requestedImages;
            profile.texturePendingImages = textures.pendingImages;
        }
        context.publishStreamingProfile(std::move(profile));
    }
    return result;
}

Result<std::shared_ptr<MeshletStreamRuntime>> StreamerSubsystem::acquireStream(
    const MeshletStreamRuntimeDesc& desc,
    bool debugReadback,
    std::string& log,
    PipelineCache* cache)
{
    std::shared_ptr<MeshletStreamRuntime> outSession{};
    if (!device_) { return makeError(Error::InvalidArgument); }
    collectReleasedStreams();
    auto session = std::make_shared<MeshletStreamRuntime>();
    session->setDebugReadbackEnabled(debugReadback);
    Result<> result = session->initialize(*device_, desc, log, cache);
    if (!result) { return makeError(result.error()); }
    if (desc.initialLoad || desc.deviceImmutableMetadata) {
        // Immutable Device tables are mandatory before any consumer, even when
        // root pages keep their existing lazy-loading policy.
        const bool startingNewRequest = !hasPendingInitialLoads();
        initialLoads_.push_back({.runtime = session, .metadataOnly = !desc.initialLoad});
        if (startingNewRequest) {
            loadRequestActive_ = true;
            loadRequestStartedAt_ = std::chrono::steady_clock::now();
            loadFirstReadyAt_ = {};
            loadConvergedAt_ = {};
            completedRequestBatchesSubmitted_ = 0;
            completedRequestBatchesCompleted_ = 0;
            completedRequestUploadedBytes_ = 0;
            loadStageTimings_ = {.active = true};
            lastInitialLoadProgress_ = {};
        }
    }
    streams_.push_back(session);
    outSession = std::move(session);
    return outSession;
}

void StreamerSubsystem::pruneExpiredInitialLoads()
{
    std::erase_if(initialLoads_, [](const InitialLoad& entry) { return entry.runtime.expired(); });
}

Result<> StreamerSubsystem::switchInitialLoaderTarget(
    const std::shared_ptr<MeshletStreamRuntime>& session, bool metadataOnly, std::string& log)
{
    const auto active = activeInitialLoadRuntime_.lock();
    if (active && active.get() == session.get() && activeInitialLoadMetadataOnly_ == metadataOnly &&
        initialLoader_.initialized()) {
        return {};
    }
    if (initialLoader_.initialized()) {
        std::string drainLog;
        if (auto drained = initialLoader_.cancelAndDrain(drainLog, initialLoadGpuWaitTimeoutNanoseconds_); !drained) {
            log = drainLog;
            return drained;
        }
        if (auto resetResult = initialLoader_.reset(); !resetResult) {
            log = "Initial geometry loader reset failed before switching stream target";
            return resetResult;
        }
    }
    inFlightInitialLoadPin_.reset();
    activeInitialLoadRuntime_.reset();
    activeInitialLoadMetadataOnly_ = metadataOnly;
    if (auto initResult = initialLoader_.initialize(*device_, log); !initResult) {
        return initResult;
    }
    initialLoader_.setGpuWaitTimeoutNanoseconds(initialLoadGpuWaitTimeoutNanoseconds_);
    activeInitialLoadRuntime_ = session;
    return {};
}

Result<bool> StreamerSubsystem::pumpInitialLoads(
    double budgetMilliseconds,
    std::string& log,
    const MeshletStreamInitialLoadBatchLimits& limits,
    bool waitForGpuWithinBudget)
{
    log.clear();
    if (!device_ || !limits.valid() || !std::isfinite(budgetMilliseconds) || budgetMilliseconds < 0.0) {
        log = "StreamerSubsystem::pumpInitialLoads requires an initialized device, valid limits, and a finite budget";
        return makeError(Error::InvalidArgument);
    }
    collectReleasedStreams();
    pruneExpiredInitialLoads();
    if (initialLoads_.empty()) {
        if (initialLoader_.initialized()) {
            std::string drainLog;
            (void)initialLoader_.cancelAndDrain(drainLog, initialLoadGpuWaitTimeoutNanoseconds_);
            (void)initialLoader_.reset();
            inFlightInitialLoadPin_.reset();
            activeInitialLoadRuntime_.reset();
        }
        if (loadRequestActive_ && !loadStageTimings_.hasFirstReady) {
            loadFirstReadyAt_ = std::chrono::steady_clock::now();
            loadStageTimings_.hasFirstReady = true;
            loadStageTimings_.requestToFirstReadyMilliseconds =
                std::chrono::duration<double, std::milli>(loadFirstReadyAt_ - loadRequestStartedAt_).count();
        }
        return true;
    }

    auto& pending = initialLoads_.front();
    const auto session = pending.runtime.lock();
    if (!session) {
        initialLoads_.erase(initialLoads_.begin());
        return initialLoads_.empty();
    }
    if (pending.failure) {
        log = pending.failureLog;
        return makeError(*pending.failure);
    }
    const auto fail = [&](Result<> result) -> Result<bool> {
        pending.failure = result.error();
        pending.failureLog = log;
        lastInitialLoadProgress_ = initialLoader_.progress(session.get(), pending.metadataOnly);
        lastInitialLoadProgress_.state = InitialLoadState::Failed;
        lastInitialLoadProgress_.errorMessage = log;
        return makeError(result.error());
    };

    if (auto targetResult = switchInitialLoaderTarget(session, pending.metadataOnly, log); !targetResult) {
        return fail(targetResult);
    }

    bool complete = false;
    auto stepResult = initialLoader_.step(*session, budgetMilliseconds, complete, log,
        pending.metadataOnly, limits, waitForGpuWithinBudget);
    if (initialLoader_.gpuBatchInFlight()) {
        inFlightInitialLoadPin_ = session;
    } else {
        inFlightInitialLoadPin_.reset();
    }
    lastInitialLoadProgress_ = initialLoader_.progress(session.get(), pending.metadataOnly);
    loadStageTimings_.maxMainThreadStallMilliseconds = std::max(
        loadStageTimings_.maxMainThreadStallMilliseconds,
        lastInitialLoadProgress_.maxMainThreadStallMilliseconds);
    loadStageTimings_.batchesSubmitted = completedRequestBatchesSubmitted_ + lastInitialLoadProgress_.batchesSubmitted;
    loadStageTimings_.batchesCompleted = completedRequestBatchesCompleted_ + lastInitialLoadProgress_.batchesCompleted;
    loadStageTimings_.uploadedBytes = completedRequestUploadedBytes_ + lastInitialLoadProgress_.uploadedBytes;
    if (!stepResult) { return fail(stepResult); }

    if (complete) {
        const auto stats = initialLoader_.stats();
        const bool metadataOnly = pending.metadataOnly;
        auto resetResult = initialLoader_.reset();
        inFlightInitialLoadPin_.reset();
        activeInitialLoadRuntime_.reset();
        if (!resetResult) {
            log = "Initial geometry loader handoff failed";
            return fail(resetResult);
        }
        completedRequestBatchesSubmitted_ += stats.batches;
        completedRequestBatchesCompleted_ += stats.batchesCompleted;
        completedRequestUploadedBytes_ += stats.uploadBytes;
        if (metadataOnly) {
            spdlog::info("[StreamMetadataLoad] ready batches={} uploadedMiB={:.1f} maxStallMs={:.3f} gpuWaitMs={:.3f}",
                stats.batches, double(session->immutableMetadataUploadedBytes()) / (1024.0 * 1024.0),
                stats.maxStepMilliseconds, stats.gpuWaitMilliseconds);
        } else {
            spdlog::info("[StreamInitialLoad] ready resources={} batches={} uploadedMiB={:.1f} maxStallMs={:.3f} gpuWaitMs={:.3f}",
                session->sceneReadiness().requiredPages, stats.batches,
                double(stats.uploadBytes) / (1024.0 * 1024.0),
                stats.maxStepMilliseconds, stats.gpuWaitMilliseconds);
        }
        initialLoads_.erase(initialLoads_.begin());
        if (initialLoads_.empty()) {
            lastInitialLoadProgress_.state = InitialLoadState::Ready;
            lastInitialLoadProgress_.fraction = 1.0;
            lastInitialLoadProgress_.gpuBatchInFlight = false;
            if (loadRequestActive_ && !loadStageTimings_.hasFirstReady) {
                loadFirstReadyAt_ = std::chrono::steady_clock::now();
                loadStageTimings_.hasFirstReady = true;
                loadStageTimings_.requestToFirstReadyMilliseconds =
                    std::chrono::duration<double, std::milli>(loadFirstReadyAt_ - loadRequestStartedAt_).count();
            }
            return true;
        }
    }
    return false;
}

Result<> StreamerSubsystem::cancelInitialLoads(std::string& log)
{
    log.clear();
    Result<> drainResult{};
    if (initialLoader_.initialized()) {
        drainResult = initialLoader_.cancelAndDrain(log, initialLoadGpuWaitTimeoutNanoseconds_);
        const auto active = activeInitialLoadRuntime_.lock();
        lastInitialLoadProgress_ = initialLoader_.progress(active.get(), activeInitialLoadMetadataOnly_);
        auto resetResult = initialLoader_.reset();
        if (drainResult && !resetResult) {
            drainResult = resetResult;
            log = "Initial geometry loader reset failed after cancellation";
        }
    } else {
        lastInitialLoadProgress_.state = InitialLoadState::Cancelled;
        lastInitialLoadProgress_.cancelRequested = true;
        lastInitialLoadProgress_.gpuBatchInFlight = false;
    }
    inFlightInitialLoadPin_.reset();
    activeInitialLoadRuntime_.reset();
    activeInitialLoadMetadataOnly_ = false;
    initialLoads_.clear();
    loadRequestActive_ = false;
    completedRequestBatchesSubmitted_ = 0;
    completedRequestBatchesCompleted_ = 0;
    completedRequestUploadedBytes_ = 0;
    loadStageTimings_.active = false;
    collectReleasedStreams();
    return drainResult;
}

bool StreamerSubsystem::hasPendingInitialLoads() const
{
    return std::any_of(initialLoads_.begin(), initialLoads_.end(),
        [](const InitialLoad& entry) { return !entry.runtime.expired(); });
}

MeshletStreamInitialLoadProgress StreamerSubsystem::initialLoadProgress() const
{
    if (initialLoader_.initialized()) {
        const auto active = activeInitialLoadRuntime_.lock();
        if (active) {
            return initialLoader_.progress(active.get(), activeInitialLoadMetadataOnly_);
        }
    }
    for (const auto& entry : initialLoads_) {
        if (const auto session = entry.runtime.lock()) {
            MeshletStreamInitialLoadProgress progress = lastInitialLoadProgress_;
            progress.metadataOnly = entry.metadataOnly;
            progress.metadataReady = session->immutableMetadataReady();
            progress.metadataUploadedBytes = session->immutableMetadataUploadedBytes();
            progress.metadataTotalBytes = session->immutableMetadataTotalBytes();
            const auto readiness = session->sceneReadiness();
            progress.completedResources = readiness.completedPages;
            progress.requiredResources = readiness.requiredPages;
            if (entry.failure) {
                progress.state = InitialLoadState::Failed;
                progress.errorMessage = entry.failureLog;
            } else if (progress.state == InitialLoadState::Idle) {
                progress.state = progress.metadataReady ? InitialLoadState::LoadingRoots : InitialLoadState::LoadingMetadata;
            }
            return progress;
        }
    }
    return lastInitialLoadProgress_;
}

void StreamerSubsystem::observeStreamConvergence(bool converged)
{
    if (!converged || !loadStageTimings_.hasFirstReady || loadStageTimings_.hasConverged) {
        return;
    }
    loadConvergedAt_ = std::chrono::steady_clock::now();
    loadStageTimings_.hasConverged = true;
    loadStageTimings_.firstReadyToConvergedMilliseconds =
        std::chrono::duration<double, std::milli>(loadConvergedAt_ - loadFirstReadyAt_).count();
    loadStageTimings_.requestToConvergedMilliseconds =
        std::chrono::duration<double, std::milli>(loadConvergedAt_ - loadRequestStartedAt_).count();
}

void StreamerSubsystem::setInitialLoadGpuWaitTimeoutNanoseconds(uint64_t timeoutNanoseconds)
{
    initialLoadGpuWaitTimeoutNanoseconds_ = timeoutNanoseconds;
    initialLoader_.setGpuWaitTimeoutNanoseconds(timeoutNanoseconds);
}

Result<> StreamerSubsystem::completeInitialLoads(std::string& log)
{
    pruneExpiredInitialLoads();
    if (initialLoads_.empty()) { return {}; }
    const auto start = std::chrono::steady_clock::now();
    auto progressAt = start;
    const MeshletStreamInitialLoadBatchLimits fullLimits{};
    while (!initialLoads_.empty()) {
        const auto beforeProgress = initialLoadProgress();
        auto pumped = pumpInitialLoads(16.0, log, fullLimits, true);
        if (!pumped) { return makeError(pumped.error()); }
        if (*pumped) { break; }
        const auto now = std::chrono::steady_clock::now();
        const auto afterProgress = initialLoadProgress();
        if (now - progressAt >= std::chrono::seconds(5)) {
            if (afterProgress.metadataOnly) {
                spdlog::info("[StreamMetadataLoad] batches={} uploadedMiB={:.1f}",
                    afterProgress.batchesSubmitted,
                    double(afterProgress.metadataUploadedBytes) / (1024.0 * 1024.0));
            } else {
                spdlog::info("[StreamInitialLoad] resources={}/{} batches={} uploadedMiB={:.1f}",
                    afterProgress.completedResources, afterProgress.requiredResources,
                    afterProgress.batchesSubmitted,
                    double(afterProgress.uploadedBytes) / (1024.0 * 1024.0));
            }
            progressAt = now;
        }
        if (now - start >= std::chrono::minutes(5)) {
            log = afterProgress.metadataOnly
                ? "Immutable geometry metadata did not become ready within 5 minutes"
                : "Initial geometry loading did not become ready within 5 minutes";
            return makeError(Error::Failure);
        }
        if (beforeProgress.uploadedBytes == afterProgress.uploadedBytes &&
            beforeProgress.completedResources == afterProgress.completedResources &&
            beforeProgress.batchesCompleted == afterProgress.batchesCompleted) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return {};
}

StreamSceneReadiness StreamerSubsystem::sceneReadiness() const
{
    StreamSceneReadiness result;
    for (const auto& stream : streams_) {
        const long internalRefs = (inFlightInitialLoadPin_ && stream.get() == inFlightInitialLoadPin_.get()) ? 2 : 1;
        if (stream.use_count() <= internalRefs) { continue; }
        const auto state = stream->sceneReadiness();
        result.requiredPages += state.requiredPages;
        result.completedPages += state.completedPages;
        result.ready = result.ready && state.ready;
    }
    return result;
}

void StreamerSubsystem::collectReleasedStreams()
{
    if (inFlightInitialLoadPin_) {
        const bool inStreams = std::any_of(streams_.begin(), streams_.end(),
            [&](const auto& session) { return session.get() == inFlightInitialLoadPin_.get(); });
        const long internalRefs = inStreams ? 2 : 1;
        if (inFlightInitialLoadPin_.use_count() <= internalRefs) {
            std::string drainLog;
            (void)initialLoader_.cancelAndDrain(drainLog, initialLoadGpuWaitTimeoutNanoseconds_);
            (void)initialLoader_.reset();
            const MeshletStreamRuntime* abandoned = inFlightInitialLoadPin_.get();
            std::erase_if(initialLoads_, [&](const InitialLoad& entry) {
                const auto locked = entry.runtime.lock();
                return !locked || locked.get() == abandoned;
            });
            inFlightInitialLoadPin_.reset();
            activeInitialLoadRuntime_.reset();
            activeInitialLoadMetadataOnly_ = false;
        }
    }
    std::erase_if(streams_, [](const auto& session) { return session.use_count() == 1; });
    pruneExpiredInitialLoads();
}

Result<> StreamerSubsystem::flush(CommandBuffer& commands, const StreamUploadPhaseCallback& phase)
{
    if (streamer() && streamer()->stats().pendingCopies.copyCount() != 0) { if (auto commandResult = uploads_.flush(commands, phase); !commandResult) { return commandResult; } }
    return {};
}

Result<> StreamerSubsystem::declarePreparedSceneResources(
    const PreparedSceneResources& prepared,
    uint64_t viewId,
    RenderGraphResourceRequestBuilder& builder) const
{
    if (auto contract = externalDomainContract()) {
        Result<> domainResult = builder.declareExternalDomain(std::move(*contract));
        if (!domainResult) { return domainResult; }
    }
    const auto publishBuffer = [&](std::string_view name, Buffer* buffer, uint64_t revision,
                                   std::shared_ptr<void> owner) -> Result<> {
        if (buffer == nullptr) { return {}; }
        const ResourceMemoryInfo mem = buffer->memoryInfo();
        const uint64_t backingId = mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
        const LogicalResourceId logicalId = makeLogicalResourceId("render.streamer", name, viewId, 0);
        ExternalResourcePublication pub{
            .logicalId = logicalId,
            .version = ResourceVersionId{
                .logicalId = logicalId,
                .version = revision != 0 ? revision : 1ull,
                .contentRevision = revision != 0 ? revision : 1ull,
                .allocationGeneration = backingId != 0 ? backingId : 1ull,
            },
            .type = RenderGraphResourceType::Buffer,
            .ownership = RenderGraphResourceOwnership::ProviderOwned,
            .buffer = buffer,
            .owner = std::move(owner),
            .finalState = ResourceState::ShaderRead,
            .backingAllocationId = backingId,
            .sizeBytes = mem.backingSizeBytes != 0 ? mem.backingSizeBytes : buffer->desc().size,
            .writtenByProducer = false,
        };
        return builder.trackPublishedResource(pub, false);
    };
    if (prepared.snapshot && prepared.snapshot->pathTraceResources) {
        const auto& pt = prepared.snapshot->pathTraceResources;
        if (auto r = publishBuffer("materials", pt->materialBuffer(), pt->revision(), pt); !r) {
            return r;
        }
        if (auto binding = pt->materialBinding(); binding && binding->valueBuffer() != nullptr) {
            if (auto r = publishBuffer("materialValues", binding->valueBuffer(), pt->revision(), pt); !r) {
                return r;
            }
        }
    }
    if (prepared.geometry) {
        const auto deferred = prepared.geometry->deferredGpuResources();
        const uint64_t rev = prepared.geometry->shadingRevision();
        if (auto r = publishBuffer("pages", deferred.pageBuffer, rev, prepared.geometry); !r) {
            return r;
        }
        if (auto r = publishBuffer("pageTable", deferred.pageTableBuffer, rev, prepared.geometry); !r) {
            return r;
        }
    }
    return {};
}

void StreamerSubsystem::setSceneStreamSkinningView(
    const scene::Scene* scene, const StreamSkinningBindingView& view)
{
    if (scene == nullptr) { return; }
    sceneSkinningViews_[scene] = view;
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamSkinningView(view);
        }
    }
}

void StreamerSubsystem::clearSceneStreamSkinningView(const scene::Scene* scene)
{
    if (scene == nullptr) { return; }
    sceneSkinningViews_.erase(scene);
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamSkinningView({});
        }
    }
}

StreamSkinningBindingView StreamerSubsystem::sceneStreamSkinningView(const scene::Scene* scene) const
{
    if (scene == nullptr) { return {}; }
    if (const auto found = sceneSkinningViews_.find(scene); found != sceneSkinningViews_.end()) {
        return found->second;
    }
    return {};
}

void StreamerSubsystem::setSceneStreamAssemblyView(
    const scene::Scene* scene, const StreamAssemblyBindingView& view)
{
    if (scene == nullptr) { return; }
    sceneAssemblyViews_[scene] = view;
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamAssemblyView(view);
        }
    }
}

void StreamerSubsystem::clearSceneStreamAssemblyView(const scene::Scene* scene)
{
    if (scene == nullptr) { return; }
    sceneAssemblyViews_.erase(scene);
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamAssemblyView({});
        }
    }
}

StreamAssemblyBindingView StreamerSubsystem::sceneStreamAssemblyView(const scene::Scene* scene) const
{
    if (scene == nullptr) { return {}; }
    if (const auto found = sceneAssemblyViews_.find(scene); found != sceneAssemblyViews_.end()) {
        return found->second;
    }
    if (const auto baked = bakedSceneAssemblies_.find(scene);
        baked != bakedSceneAssemblies_.end() && baked->second) {
        return baked->second->bindingView();
    }
    return {};
}

void StreamerSubsystem::setSceneStreamVoxelView(
    const scene::Scene* scene, const StreamVoxelBindingView& view)
{
    if (scene == nullptr) { return; }
    sceneVoxelViews_[scene] = view;
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamVoxelView(view);
        }
    }
}

void StreamerSubsystem::clearSceneStreamVoxelView(const scene::Scene* scene)
{
    if (scene == nullptr) { return; }
    sceneVoxelViews_.erase(scene);
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        if (auto runtime = found->second.lock()) {
            runtime->setStreamVoxelView({});
        }
    }
}

StreamVoxelBindingView StreamerSubsystem::sceneStreamVoxelView(const scene::Scene* scene) const
{
    if (scene == nullptr) { return {}; }
    if (const auto found = sceneVoxelViews_.find(scene); found != sceneVoxelViews_.end()) {
        return found->second;
    }
    if (const auto baked = bakedSceneVoxels_.find(scene);
        baked != bakedSceneVoxels_.end() && baked->second) {
        return baked->second->bindingView();
    }
    return {};
}

std::shared_ptr<MeshletStreamRuntime> StreamerSubsystem::activeStreamForScene(const scene::Scene* scene) const
{
    if (scene == nullptr) { return {}; }
    if (const auto found = sceneStreams_.find(scene); found != sceneStreams_.end()) {
        return found->second.lock();
    }
    return {};
}

} // namespace metallic::render
