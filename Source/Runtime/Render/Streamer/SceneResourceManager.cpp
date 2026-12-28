#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"

#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <algorithm>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic::render {
namespace {

std::filesystem::path propertyPath(
    const RenderGraphProperties& properties,
    const char* name)
{
    if (properties.contains(name) && properties[name].is_string()) {
        return io::pathFromUtf8(properties[name].get_ref<const std::string&>());
    }
    return {};
}

std::string resourceKey(const std::filesystem::path& scenePath, const RenderGraphProperties& properties)
{
    return io::pathUtf8(normalizedScenePath(scenePath)) + "#textures:" +
        std::to_string(properties.value("materialTextureMaxDimension",512)) + ":" +
        std::to_string(properties.value("materialTextureBudgetMiB",2048)) + ":" +
        std::to_string(properties.value("materialTextureMaskMaxDimension",0)) + ":" +
        std::to_string(properties.value("materialTextureRefineDimension",512)) + ":" +
        std::to_string(properties.value("materialTextureColdFrames",180)) +
        (properties.value("diagnosticTextureFeedbackWaveHistogram", false) ? ":waveHist1" : "");
}

void stampSnapshot(
    SceneResourceSnapshot& snapshot,
    const scene::Scene& sourceScene)
{
    snapshot.sourceResourceIdentity = sourceScene.resourceIdentity();
    snapshot.sourceStructuralRevision = sourceScene.sceneGraph().structuralRevision();
    snapshot.sourceTransformRevision = sourceScene.transformRevision();
    snapshot.sourceVisibilityRevision = sourceScene.visibilityRevision();
    snapshot.sourceMaterialRevision = sourceScene.materialRevision();
}

bool snapshotMatchesScene(
    const SceneResourceSnapshot& snapshot,
    const scene::Scene& sourceScene)
{
    return snapshot.sourceResourceIdentity == sourceScene.resourceIdentity();
}

} // namespace

struct SceneResourceManager::Impl {
    void collectRetired()
    {
        retiredSnapshots.erase(
            std::remove_if(
                retiredSnapshots.begin(),
                retiredSnapshots.end(),
                [](const std::shared_ptr<SceneResourceSnapshot>& snapshot) {
                    return snapshot == nullptr ||
                        snapshot->pathTraceResources == nullptr ||
                        snapshot->pathTraceResources->gpuWorkComplete();
                }),
            retiredSnapshots.end());
    }

    Device* device = nullptr;
    std::unordered_map<std::string, std::shared_ptr<SceneResourceSnapshot>> snapshots;
    std::unordered_map<std::string, std::shared_ptr<scene::SceneDocument>> scenes;
    std::vector<std::shared_ptr<SceneResourceSnapshot>> retiredSnapshots;
};

Result<const scene::Scene*> SceneResourceManager::resolveScene(
    const RenderGraphProperties& properties,
    const scene::Scene* runtimeScene,
    std::string& log,
    bool requireCpuGeometry)
{
    const scene::Scene* outScene{};
    if (impl_ == nullptr) {
        impl_ = std::make_shared<Impl>();
    }
    impl_->collectRetired();
    const std::filesystem::path scenePath = propertyPath(properties, "path");
    outScene = scenePath.empty() && runtimeScene && runtimeScene->valid()
        ? runtimeScene : runtimeSceneForPath(runtimeScene, scenePath);
    if (outScene != nullptr) {
        return outScene;
    }

    const std::filesystem::path resolvedPath = normalizedScenePath(scenePath);
    const std::string baseKey = io::pathUtf8(resolvedPath);
    const std::string key = requireCpuGeometry ? (baseKey + "|cpu") : baseKey;
    const auto found = impl_->scenes.find(key);
    if (found != impl_->scenes.end()) {
        outScene = found->second.get();
        return outScene;
    }
    if (!requireCpuGeometry) {
        if (const auto fullFound = impl_->scenes.find(baseKey + "|cpu"); fullFound != impl_->scenes.end()) {
            outScene = fullFound->second.get();
            return outScene;
        }
    }

    auto loadedScene = std::make_shared<scene::SceneDocument>();
    const auto streamSource = scene::SceneDocument::streamGeometrySource(resolvedPath);
    const std::filesystem::path geometrySourcePath =
        streamSource.path.empty() ? resolvedPath : streamSource.path;
    auto assetPath = propertyPath(properties, "streamAssetPath");
    assetPath = assetPath.empty() ? scene::meshletStreamAssetPathFor(geometrySourcePath) : normalizedScenePath(assetPath);
    scene::MeshletStreamAsset asset;
    std::string cacheReason;
    const bool isStreamableGltf =
        geometrySourcePath.extension() == ".gltf" || geometrySourcePath.extension() == ".glb";
    const bool metadataImport = !requireCpuGeometry &&
        !streamSource.path.empty() &&
        (!streamSource.requiresSourceTriangles || geometrySourcePath.extension() == ".glb") &&
        isStreamableGltf &&
        asset.open(assetPath, cacheReason) && asset.isRuntimeCompatibleForSource(geometrySourcePath, cacheReason);
    bool loaded = false;
    if (metadataImport) {
        loaded = loadedScene->loadStreamMetadata(resolvedPath);
    }
    if (!loaded) {
        loaded = loadedScene->load(resolvedPath);
    }
    if (!loaded) {
        const std::string& detail = loadedScene->documentWarning().empty()
            ? loadedScene->lastLoadResult().error
            : loadedScene->documentWarning();
        log = "SceneResourceManager failed to load scene: " +
            detail;
        return makeError(Error::Failure);
    }
    outScene = loadedScene.get();
    impl_->scenes.emplace(key, std::move(loadedScene));
    return outScene;
}

Result<std::shared_ptr<SceneResourceSnapshot>> SceneResourceManager::acquire(
    Device& device,
    Queue& graphicsQueue,
    const RenderGraphProperties& properties,
    const scene::Scene* runtimeScene,
    SceneResourceFeatureBits features,
    std::string& log)
{
    std::shared_ptr<SceneResourceSnapshot> outSnapshot{};
    if (impl_ == nullptr) {
        impl_ = std::make_shared<Impl>();
    }
    impl_->collectRetired();
    if (impl_->device != nullptr && impl_->device != &device) {
        clear();
        impl_ = std::make_shared<Impl>();
    }
    impl_->device = &device;

    auto sceneResult = resolveScene(properties, runtimeScene, log);
    if (!sceneResult) {
        return makeError(sceneResult.error());
    }
    const scene::Scene* resolvedScene = *sceneResult;
    const std::filesystem::path scenePath = propertyPath(properties, "path");
    const std::string key = resourceKey(scenePath, properties);
    auto found = impl_->snapshots.find(key);
    outSnapshot.reset();
    if (found != impl_->snapshots.end()) {
        if (found->second != nullptr &&
            snapshotMatchesScene(*found->second, *resolvedScene)) {
            outSnapshot = found->second;
        } else {
            if (found->second != nullptr) {
                impl_->retiredSnapshots.push_back(found->second);
            }
            impl_->snapshots.erase(found);
            outSnapshot.reset();
        }
    }
    if (outSnapshot == nullptr) {
        outSnapshot = std::make_shared<SceneResourceSnapshot>();
        outSnapshot->scenePath = normalizedScenePath(scenePath);
        outSnapshot->features = features;
        stampSnapshot(*outSnapshot, *resolvedScene);
        outSnapshot->pathTraceResources = std::make_shared<ScenePathTraceResources>();
        impl_->snapshots[key] = outSnapshot;
    } else {
        outSnapshot->features = outSnapshot->features | features;
        if (outSnapshot->pathTraceResources != nullptr &&
            outSnapshot->pathTraceResources->valid()) {
            const Result<> result = outSnapshot->pathTraceResources->syncRuntimeScene(resolvedScene, log);
            if (result) {
                stampSnapshot(*outSnapshot, *resolvedScene);
            }
            return result.transform([&] { return std::move(outSnapshot); });
        }
    }

    Result<> result = outSnapshot->pathTraceResources->beginPrepareAsync(
        device,
        graphicsQueue,
        properties,
        *resolvedScene,
        log);
    bool complete = false;
    scene::SceneLoadProgress progress;
    while (result && !complete) {
        result = outSnapshot->pathTraceResources->pumpPrepareAsync(std::numeric_limits<double>::max(), progress, log).transform([&](auto value) { complete = std::move(value); });
        if (result && !complete) {
            std::this_thread::yield();
        }
    }
    if (!result) {
        impl_->snapshots.erase(key);
        outSnapshot.reset();
    }
    return result.transform([&] { return std::move(outSnapshot); });
}

Result<std::shared_ptr<SceneResourceSnapshot>> SceneResourceManager::beginAcquireAsync(
    Device& device,
    Queue& graphicsQueue,
    const RenderGraphProperties& properties,
    const scene::Scene& runtimeScene,
    SceneResourceFeatureBits features,
    std::string& log)
{
    std::shared_ptr<SceneResourceSnapshot> outSnapshot{};
    if (impl_ == nullptr) {
        impl_ = std::make_shared<Impl>();
    }
    impl_->collectRetired();
    if (impl_->device != nullptr && impl_->device != &device) {
        clear();
    }
    impl_->device = &device;

    const std::filesystem::path scenePath = propertyPath(properties, "path");
    const std::string key = resourceKey(scenePath, properties);
    auto found = impl_->snapshots.find(key);
    outSnapshot.reset();
    if (found != impl_->snapshots.end()) {
        if (found->second != nullptr &&
            snapshotMatchesScene(*found->second, runtimeScene)) {
            outSnapshot = found->second;
            outSnapshot->features = outSnapshot->features | features;
            if (outSnapshot->pathTraceResources->valid()) {
                const Result<> result = outSnapshot->pathTraceResources->syncRuntimeScene(&runtimeScene, log);
                if (result) {
                    stampSnapshot(*outSnapshot, runtimeScene);
                }
                return result.transform([&] { return std::move(outSnapshot); });
            }
            if (outSnapshot->pathTraceResources->preparing()) {
                return outSnapshot;
            }
        } else {
            if (found->second != nullptr) {
                impl_->retiredSnapshots.push_back(found->second);
            }
            impl_->snapshots.erase(found);
            outSnapshot.reset();
        }
    }
    if (outSnapshot == nullptr) {
        outSnapshot = std::make_shared<SceneResourceSnapshot>();
        outSnapshot->scenePath = normalizedScenePath(scenePath);
        outSnapshot->features = features;
        stampSnapshot(*outSnapshot, runtimeScene);
        outSnapshot->pathTraceResources = std::make_shared<ScenePathTraceResources>();
        impl_->snapshots.emplace(key, outSnapshot);
    }

    Result<> result = outSnapshot->pathTraceResources->beginPrepareAsync(
        device,
        graphicsQueue,
        properties,
        runtimeScene,
        log);
    if (!result) {
        impl_->snapshots.erase(key);
        outSnapshot.reset();
    }
    return result.transform([&] { return std::move(outSnapshot); });
}

Result<bool> SceneResourceManager::pumpAsync(
    const std::shared_ptr<SceneResourceSnapshot>& snapshot,
    const scene::Scene& runtimeScene,
    double budgetMilliseconds,
    scene::SceneLoadProgress& progress,
    std::string& log)
{
    bool complete{};
    if (snapshot == nullptr || snapshot->pathTraceResources == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (snapshot->sourceResourceIdentity != runtimeScene.resourceIdentity() ||
        snapshot->sourceStructuralRevision !=
            runtimeScene.sceneGraph().structuralRevision() ||
        snapshot->sourceVisibilityRevision !=
            runtimeScene.visibilityRevision()) {
        log = "Scene changed while asynchronous GPU resources were being prepared.";
        return makeError(Error::Failure);
    }
    if (impl_ != nullptr) {
        impl_->collectRetired();
    }
    Result<> result = snapshot->pathTraceResources->pumpPrepareAsync(budgetMilliseconds, progress, log).transform([&](auto value) { complete = std::move(value); });
    if (result && complete && snapshot->pathTraceResources->valid() &&
        (snapshot->sourceTransformRevision != runtimeScene.transformRevision() ||
         snapshot->sourceMaterialRevision != runtimeScene.materialRevision())) {
        result = snapshot->pathTraceResources->syncRuntimeScene(
            &runtimeScene,
            log);
        if (result) {
            stampSnapshot(*snapshot, runtimeScene);
        }
    }
    return result.transform([&] { return std::move(complete); });
}

void SceneResourceManager::discard(const std::shared_ptr<SceneResourceSnapshot>& snapshot)
{
    if (impl_ == nullptr || snapshot == nullptr) {
        return;
    }
    for (auto iter = impl_->snapshots.begin(); iter != impl_->snapshots.end();) {
        if (iter->second == snapshot) {
            iter = impl_->snapshots.erase(iter);
        } else {
            ++iter;
        }
    }
    impl_->retiredSnapshots.push_back(snapshot);
    impl_->collectRetired();
}

std::vector<std::shared_ptr<ScenePathTraceResources>> SceneResourceManager::activePathTraceResources() const
{
    std::vector<std::shared_ptr<ScenePathTraceResources>> active;
    if (impl_ == nullptr) {
        return active;
    }
    active.reserve(impl_->snapshots.size());
    for (const auto& [key, snapshot] : impl_->snapshots) {
        (void)key;
        if (snapshot != nullptr && snapshot->pathTraceResources != nullptr) {
            active.push_back(snapshot->pathTraceResources);
        }
    }
    return active;
}

void SceneResourceManager::clear()
{
    if (impl_ != nullptr) {
        impl_->snapshots.clear();
        impl_->scenes.clear();
        impl_->retiredSnapshots.clear();
        impl_->device = nullptr;
    }
}

} // namespace metallic::render
