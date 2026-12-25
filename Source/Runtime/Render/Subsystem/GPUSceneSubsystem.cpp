#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Core/SceneColorConversion.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstring>
#include <limits>
#include <vector>

namespace metallic::render {
namespace {

class GPUSceneLightGridShaderReload final : public RenderSubsystemShaderReload {
public:
    struct Entry {
        // Grid-level reloads reference their owner. Keep even a destroyed View's
        // grid alive until the host commits or discards the prepared reloads.
        std::shared_ptr<ClusterLightGrid> owner;
        std::unique_ptr<RenderSubsystemShaderReload> reload;
    };

    void commit() noexcept override
    {
        for (const Entry& entry : entries) { entry.reload->commit(); }
    }

    std::vector<Entry> entries;
};

uint32_t gpuUint(int32_t value)
{
    return std::bit_cast<uint32_t>(value);
}

uint32_t gpuCount(uint64_t value)
{
    return static_cast<uint32_t>(
        std::min<uint64_t>(value, std::numeric_limits<uint32_t>::max()));
}

std::array<const scene::RenderTextureInfo*, kGPUSceneMaterialTextureSlotCount>
materialTextures(const scene::RenderMaterial& material)
{
    return {
        &material.baseColorTexture,
        &material.metallicRoughnessTexture,
        &material.normalTexture,
        &material.occlusionTexture,
        &material.emissiveTexture,
        &material.transmissionTexture,
    };
}

struct GPUSceneCPUUploadData {
    std::vector<GPUSceneGPUGeometryRecord> geometries;
    std::vector<GPUSceneGPUMaterialRecord> materials;
    std::vector<GPUSceneGPUInstanceRecord> instances;
    std::vector<GPUSceneGPUDrawKeyRecord> drawKeys;
    std::vector<uint32_t> drawInstanceIds;
    std::vector<GPUSceneGPUDescriptorRemapRecord> descriptorRemap;
};

std::vector<GPUSceneGPUInstanceRecord> buildGpuInstanceRecords(
    const GPUScene& gpuScene)
{
    std::vector<GPUSceneGPUInstanceRecord> records;
    records.reserve(gpuScene.instances().size());
    for (const GPUSceneInstanceRecord& instance : gpuScene.instances()) {
        GPUSceneGPUInstanceRecord gpu;
        std::copy_n(instance.worldMatrix.a, 16, gpu.worldMatrix.begin());
        std::copy_n(instance.previousWorldMatrix.a, 16, gpu.previousWorldMatrix.begin());
        gpu.localBoundingSphere = {
            instance.localBoundingSphere.x,
            instance.localBoundingSphere.y,
            instance.localBoundingSphere.z,
            instance.localBoundingSphere.w,
        };
        uint32_t flags = instance.visible ? GPUSceneGPUInstanceVisible : 0u;
        const GPUSceneDrawBucket bucket = instance.drawKey.bucket;
        if (bucket == GPUSceneDrawBucket::OpaqueDoubleSided ||
            bucket == GPUSceneDrawBucket::MaskedDoubleSided ||
            bucket == GPUSceneDrawBucket::Blend) {
            flags |= GPUSceneGPUInstanceDoubleSided;
        }
        if (bucket == GPUSceneDrawBucket::MaskedSingleSided ||
            bucket == GPUSceneDrawBucket::MaskedDoubleSided) {
            flags |= GPUSceneGPUInstanceMasked;
        } else if (bucket == GPUSceneDrawBucket::Blend) {
            flags |= GPUSceneGPUInstanceBlend;
        }
        if (instance.material.index < gpuScene.materials().size()) {
            const uint32_t toonClass = gpuScene.materials()[instance.material.index].material.toonSurfaceMask & 0x7u;
            if (toonClass >= 3u && toonClass <= 5u) {
                flags |= GPUSceneGPUInstanceToonOverlay;
            }
        }
        gpu.identity = {
            instance.geometry.index,
            instance.material.index,
            gpuUint(instance.sourceRenderNodeIndex),
            flags,
        };
        records.push_back(gpu);
    }
    return records;
}

GPUSceneGPUMaterialTextureInfo buildGpuMaterialTextureInfo(
    const scene::RenderTextureInfo& source,
    uint32_t materialIndex,
    uint32_t textureSlot,
    GPUSceneCPUUploadData& data)
{
    GPUSceneGPUMaterialTextureInfo texture;
    texture.textureIndex = gpuCount(data.descriptorRemap.size());
    texture.texCoord = static_cast<uint32_t>(std::max(source.texCoord, 0));
    texture.transform0[0] = source.uvTransform[0];
    texture.transform0[1] = source.uvTransform[1];
    texture.transform0[2] = source.uvTransform[2];
    texture.transform0[3] = float(textureColorFlags(source.colorMetadata));
    texture.transform1[0] = source.uvTransform[3];
    texture.transform1[1] = source.uvTransform[4];
    texture.transform1[2] = source.uvTransform[5];
    texture.transform1[3] = 0.0f;
    data.descriptorRemap.push_back(GPUSceneGPUDescriptorRemapRecord{
        .logicalTextureId = source.textureIndex,
        .descriptorIndex = std::numeric_limits<uint32_t>::max(),
        .materialIndex = materialIndex,
        .textureSlot = textureSlot,
    });
    return texture;
}

void buildGpuGeometryRecords(const GPUScene& gpuScene, GPUSceneCPUUploadData& data)
{
    data.geometries.reserve(gpuScene.geometries().size());
    for (const GPUSceneGeometryRecord& geometry : gpuScene.geometries()) {
        GPUSceneGPUGeometryRecord gpu;
        gpu.source = {
            gpuUint(geometry.sourceRenderPrimitiveIndex),
            gpuUint(geometry.meshIndex),
            gpuUint(geometry.primitiveIndex),
            gpuUint(geometry.mode),
        };
        gpu.counts = {
            gpuCount(geometry.vertexCount),
            gpuCount(geometry.indexCount),
            gpuCount(geometry.triangleCount),
            0,
        };
        const float3 center = geometry.localBounds.valid
            ? geometry.localBounds.center()
            : float3(0.0f, 0.0f, 0.0f);
        gpu.localBoundingSphere = {
            center.x,
            center.y,
            center.z,
            geometry.localBounds.valid ? std::max(geometry.localBounds.radius(), 0.0f) : 0.0f,
        };
        gpu.identity = {
            geometry.id.index,
            geometry.id.generation,
            static_cast<uint32_t>(geometry.payloadFingerprint),
            static_cast<uint32_t>(geometry.payloadFingerprint >> 32u),
        };

        gpu.payload = {
            std::numeric_limits<uint32_t>::max(),
            std::numeric_limits<uint32_t>::max(),
            std::numeric_limits<uint32_t>::max(),
            0,
        };
        gpu.meshletPayload = {
            std::numeric_limits<uint32_t>::max(),
            0,
            std::numeric_limits<uint32_t>::max(),
            0,
        };

        data.geometries.push_back(gpu);
    }
}

void buildGpuMaterialRecords(const GPUScene& gpuScene, GPUSceneCPUUploadData& data)
{
    data.materials.reserve(gpuScene.materials().size());
    for (const GPUSceneMaterialRecord& material : gpuScene.materials()) {
        const auto source = resolveWorkingMaterial(material.material);
        GPUSceneGPUMaterialRecord gpu;
        gpu.baseColor = {
            source.baseColorFactor.x,
            source.baseColorFactor.y,
            source.baseColorFactor.z,
            source.baseColorFactor.w,
        };
        gpu.emissive = {
            source.emissiveFactor.x,
            source.emissiveFactor.y,
            source.emissiveFactor.z,
            0.0f,
        };
        gpu.params = {
            source.metallicFactor,
            source.roughnessFactor,
            source.alphaCutoff,
            source.doubleSided ? 1.0f : 0.0f,
        };
        gpu.textureParams = {
            source.normalTextureScale,
            source.occlusionTextureStrength,
            source.thinFabricGrazing,
            source.thinFabricDenier,
        };
        gpu.glassParams = {
            source.transmissionFactor,
            source.ior,
            source.thicknessFactor,
            source.attenuationDistance,
        };
        const auto textures = materialTextures(source);
        std::array<GPUSceneGPUMaterialTextureInfo*, kGPUSceneMaterialTextureSlotCount>
            gpuTextures{
                &gpu.baseColorTexture,
                &gpu.metallicRoughnessTexture,
                &gpu.normalTexture,
                &gpu.occlusionTexture,
                &gpu.emissiveTexture,
                &gpu.transmissionTexture,
            };
        for (uint32_t textureSlot = 0; textureSlot < textures.size(); ++textureSlot) {
            *gpuTextures[textureSlot] = buildGpuMaterialTextureInfo(
                *textures[textureSlot],
                material.id.index,
                textureSlot,
                data);
        }
        uint32_t flags = material.fallback ? 1u << 4 : 0u;
        if (source.doubleSided) {
            flags |= GPUSceneGPUInstanceDoubleSided;
        }
        if (material.bucket == GPUSceneDrawBucket::MaskedSingleSided ||
            material.bucket == GPUSceneDrawBucket::MaskedDoubleSided) {
            flags |= GPUSceneGPUInstanceMasked;
        } else if (material.bucket == GPUSceneDrawBucket::Blend) {
            flags |= GPUSceneGPUInstanceBlend;
        }
        gpu.identity = {
            material.id.index,
            material.id.generation,
            gpuUint(material.sourceMaterialIndex),
            flags,
        };
        data.materials.push_back(gpu);
    }
}

GPUSceneCPUUploadData buildGpuUploadData(const GPUScene& gpuScene)
{
    GPUSceneCPUUploadData data;
    buildGpuGeometryRecords(gpuScene, data);
    buildGpuMaterialRecords(gpuScene, data);
    data.instances = buildGpuInstanceRecords(gpuScene);
    data.drawInstanceIds.reserve(gpuScene.drawSet().instances.size());

    const GPUSceneDrawSet& drawSet = gpuScene.drawSet();
    for (GPUSceneInstanceId id : drawSet.instances) {
        data.drawInstanceIds.push_back(id.index);
        const GPUSceneInstanceRecord* instance = gpuScene.instance(id);
        if (instance == nullptr) {
            continue;
        }
        if (!data.drawKeys.empty()) {
            GPUSceneGPUDrawKeyRecord& last = data.drawKeys.back();
            if (last.key[0] == static_cast<uint32_t>(instance->drawKey.bucket) &&
                last.key[1] == instance->material.index &&
                last.key[2] == instance->geometry.index) {
                ++last.range[0];
                continue;
            }
        }
        GPUSceneGPUDrawKeyRecord key;
        key.key = {
            static_cast<uint32_t>(instance->drawKey.bucket),
            instance->material.index,
            instance->geometry.index,
            gpuCount(data.drawInstanceIds.size() - 1),
        };
        key.range = {
            1,
            instance->material.generation,
            instance->geometry.generation,
            0,
        };
        data.drawKeys.push_back(key);
    }

    return data;
}

} // namespace

struct GPUSceneSubsystem::GPUBufferResource {
    std::unique_ptr<Buffer> buffer;
    ResourceLease resource;
    uint64_t byteSize = 0;
    uint32_t structureStride = 0;

    GPUSceneBufferView sceneView(uint32_t generation, uint64_t revision) const
    {
        if (buffer == nullptr || !resource.valid()) {
            return {};
        }
        return GPUSceneBufferView{
            .buffer = buffer.get(),
            .resource = resource,
            .offset = 0,
            .size = byteSize,
            .structureStride = structureStride,
            .generation = generation,
            .revision = revision,
        };
    }
};

struct GPUSceneSubsystem::GPUResources {
    std::array<GPUBufferResource, kGPUSceneGlobalBufferKindCount> buffers;
    uint32_t generation = 0;
    GPUSceneTableRevisions tableRevisions;
    uint64_t revision = 0;

    GPUBufferResource& resource(GPUSceneGlobalBufferKind kind)
    {
        return buffers[static_cast<size_t>(kind)];
    }

    const GPUBufferResource& resource(GPUSceneGlobalBufferKind kind) const
    {
        return buffers[static_cast<size_t>(kind)];
    }

    GPUSceneGlobalBufferViews views() const
    {
        GPUSceneGlobalBufferViews result;
        result.geometries = resource(GPUSceneGlobalBufferKind::Geometries).sceneView(generation, revision);
        result.materials = resource(GPUSceneGlobalBufferKind::Materials).sceneView(generation, revision);
        result.instances = resource(GPUSceneGlobalBufferKind::Instances).sceneView(generation, revision);
        result.drawKeys = resource(GPUSceneGlobalBufferKind::DrawKeys).sceneView(generation, revision);
        result.drawInstanceIds = resource(GPUSceneGlobalBufferKind::DrawInstanceIds).sceneView(generation, revision);
        result.descriptorRemap = resource(GPUSceneGlobalBufferKind::DescriptorRemap).sceneView(generation, revision);
        result.drawSetGeneration = generation;
        result.drawSetRevision = revision;
        return result;
    }
};

struct GPUSceneSubsystem::ViewGPUResources {
    GPUSceneViewId sourceView;
    GPUSceneViewDesc desc;
    // Device-only culling/worklist buffers are shared across frame slots and
    // ordered across in-flight frames via addCommandDependency + pre-write barriers.
    GPUBufferResource instanceVisibilityStates;
    GPUBufferResource visibleInstanceIds;
    GPUBufferResource visibleInstanceCounter;
    std::array<GPUBufferResource, kGPUSceneCullPhaseCount> visibleMeshletIds;
    std::array<GPUBufferResource, kGPUSceneCullPhaseCount> indirectArguments;
    std::array<GPUBufferResource, 2> hzbHistory;
    uint64_t allocationId = 0;
    bool cullingBuffersInitialized = false;
    bool hzbInitialized = false;
    GPUCompletionPoint lastAcceptedCompletion;
    GPUCompletionPoint activeDependencyCompletion;

    GPUSceneViewGPUResourcesView view(
        uint32_t frameSlot,
        uint32_t generation,
        uint64_t revision) const
    {
        GPUSceneViewGPUResourcesView result;
        if (frameSlot >= desc.frameSlotCount) {
            return result;
        }
        result.sourceView = sourceView;
        result.desc = desc;
        result.frameSlot = frameSlot;
        result.allocationId = allocationId;
        result.frameSlotInitialized = cullingBuffersInitialized;
        result.hzbInitialized = hzbInitialized;
        result.instanceVisibilityStates =
            instanceVisibilityStates.sceneView(generation, revision);
        result.visibleInstanceIds =
            visibleInstanceIds.sceneView(generation, revision);
        result.visibleInstanceCounter =
            visibleInstanceCounter.sceneView(generation, revision);
        uint32_t visibleMeshletOffset = 0;
        for (size_t phaseIndex = 0;
             phaseIndex < kGPUSceneCullPhaseCount;
             ++phaseIndex) {
            GPUSceneCullPhaseGPUView& phase = result.phases[phaseIndex];
            phase.visibleMeshletIds =
                visibleMeshletIds[phaseIndex].sceneView(generation, revision);
            const GPUSceneBufferView indirect =
                indirectArguments[phaseIndex].sceneView(generation, revision);
            visibleMeshletOffset = 0;
            for (size_t bucketIndex = 0;
                 bucketIndex < kGPUSceneRasterDrawBucketCount;
                 ++bucketIndex) {
                GPUSceneBucketGPUView& bucket = phase.buckets[bucketIndex];
                bucket.indirectArguments = indirect;
                bucket.indirectArguments.offset = bucketIndex * 4u * sizeof(uint32_t);
                bucket.indirectArguments.size = 3u * sizeof(uint32_t);
                bucket.overflow = indirect;
                bucket.overflow.offset =
                    bucketIndex * 4u * sizeof(uint32_t) + 3u * sizeof(uint32_t);
                bucket.overflow.size = sizeof(uint32_t);
                bucket.visibleMeshletOffset = visibleMeshletOffset;
                bucket.visibleMeshletCapacity = desc.visibleMeshletCapacity[bucketIndex];
                visibleMeshletOffset += bucket.visibleMeshletCapacity;
            }
        }
        for (size_t historyIndex = 0;
             historyIndex < hzbHistory.size();
             ++historyIndex) {
            result.hzbHistory[historyIndex] =
                hzbHistory[historyIndex].sceneView(generation, revision);
        }
        return result;
    }
};

struct GPUSceneSubsystem::UploadResources {
    std::vector<std::unique_ptr<Buffer>> stagingBuffers;
};

Result<> GPUSceneSubsystem::initialize(
    const RenderSubsystemInitContext& context,
    std::string&)
{
    device_ = &context.device;
    host_ = &context.host;
    frameSlotCount_ = context.host.frameSlotCount();
    scene_.setDefaultFrameSlotCount(frameSlotCount_);
    pendingUpload_ = PendingUpload::Full;
    return {};
}

uint64_t GPUSceneSubsystem::viewResourceKey(GPUSceneViewId view)
{
    return (static_cast<uint64_t>(view.generation) << 32u) | view.index;
}

void GPUSceneSubsystem::retireViewGpuResources(
    std::shared_ptr<ViewGPUResources> resources)
{
    if (resources != nullptr && host_ != nullptr) {
        host_->retire(std::static_pointer_cast<void>(std::move(resources)));
    }
}

Result<> GPUSceneSubsystem::ensureViewGpuDependency(
    CommandBuffer& commandBuffer,
    const std::shared_ptr<ViewGPUResources>& owned)
{
    RenderFrameContext* frame = RenderFrameContext::from(commandBuffer);
    if (frame == nullptr || owned == nullptr || host_ == nullptr) {
        return {};
    }
    const GPUCompletionPoint current = frame->completion();
    if (!current.valid()) {
        return {};
    }
    if (owned->activeDependencyCompletion.valid() &&
        owned->activeDependencyCompletion.sameSubmission(current)) {
        return {};
    }
    if (owned->lastAcceptedCompletion.valid() &&
        owned->lastAcceptedCompletion.isSubmitted() &&
        !owned->lastAcceptedCompletion.isCancelled() &&
        !owned->lastAcceptedCompletion.isComplete() &&
        !owned->lastAcceptedCompletion.sameSubmission(current)) {
        if (auto depResult = addCommandDependency(commandBuffer, owned->lastAcceptedCompletion); !depResult) {
            return depResult;
        }
    }
    owned->activeDependencyCompletion = current;
    frame->retain(owned);
    return host_->deferSubmission(commandBuffer,
        [owned, current]() {
            owned->lastAcceptedCompletion = current;
            if (owned->activeDependencyCompletion.sameSubmission(current)) {
                owned->activeDependencyCompletion = {};
            }
        },
        [owned, current]() {
            if (owned->activeDependencyCompletion.sameSubmission(current)) {
                owned->activeDependencyCompletion = {};
            }
        }).transform([](auto) {});
}

Result<GPUSceneViewId> GPUSceneSubsystem::createView(const GPUSceneViewDesc& desc, std::string& log)
{
    GPUSceneViewId view{};
    view = scene_.createView(desc);
    if (!view) {
        log = "GPUSceneSubsystem failed to allocate a CPU View slot";
        return makeError(Error::Failure);
    }
    const bool requestsGpuResources = desc.instanceCapacity != 0 ||
        std::ranges::any_of(
            desc.visibleMeshletCapacity,
            [](uint32_t capacity) { return capacity != 0; }) ||
        desc.hzbWidth != 0 || desc.hzbHeight != 0 ||
        desc.hzbMipCount != 0 || desc.hzbElementCount != 0;
    if (!requestsGpuResources) {
        return view;
    }

    Result<> result = ensureViewGpuResources(view, desc, log);
    if (!result) {
        scene_.destroyView(view);
        return makeError(result.error());
    }
    return view;
}

bool GPUSceneSubsystem::destroyView(GPUSceneViewId view)
{
    if (!scene_.destroyView(view)) {
        return false;
    }
    visibilityStreams_.erase(viewResourceKey(view));
    shadowGeometry_.erase(viewResourceKey(view));
    const auto grid = lightGrids_.find(viewResourceKey(view));
    if (grid != lightGrids_.end()) {
        if (host_ != nullptr) { host_->retire(std::move(grid->second)); }
        lightGrids_.erase(grid);
    }
    const auto resources = viewGpuResources_.find(viewResourceKey(view));
    if (resources != viewGpuResources_.end()) {
        std::shared_ptr<ViewGPUResources> retired = std::move(resources->second);
        viewGpuResources_.erase(resources);
        retireViewGpuResources(std::move(retired));
    }
    return true;
}

Result<> GPUSceneSubsystem::ensureViewGpuResources(
    GPUSceneViewId view,
    const GPUSceneViewDesc& requestedDesc,
    std::string& log)
{
    if (device_ == nullptr || host_ == nullptr) {
        log = "GPUSceneSubsystem View GPU resources require an initialized subsystem";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t viewFrameSlotCount = scene_.viewFrameSlotCount(view);
    if (viewFrameSlotCount == 0) {
        log = "GPUSceneSubsystem View GPU resources require a live View";
        return makeError(Error::InvalidArgument);
    }

    GPUSceneViewDesc desc = requestedDesc;
    if (desc.frameSlotCount == 0) {
        desc.frameSlotCount = viewFrameSlotCount;
    }
    if (desc.frameSlotCount != viewFrameSlotCount ||
        desc.instanceCapacity == 0 ||
        desc.hzbWidth == 0 || desc.hzbHeight == 0 ||
        desc.hzbMipCount == 0 || desc.hzbMipCount > 32 ||
        desc.hzbElementCount == 0 ||
        std::ranges::any_of(
            desc.visibleMeshletCapacity,
            [](uint32_t capacity) { return capacity == 0; })) {
        log = "GPUSceneSubsystem View GPU resource description is incomplete or does not match the View frame-slot count";
        return makeError(Error::InvalidArgument);
    }

    uint32_t mipWidth = desc.hzbWidth;
    uint32_t mipHeight = desc.hzbHeight;
    uint64_t minimumHzbElementCount = 0;
    for (uint32_t mipLevel = 0; mipLevel < desc.hzbMipCount; ++mipLevel) {
        const uint64_t mipElementCount =
            static_cast<uint64_t>(mipWidth) * mipHeight;
        if (mipElementCount >
            std::numeric_limits<uint64_t>::max() - minimumHzbElementCount) {
            log = "GPUSceneSubsystem HZB mip-chain element count overflow";
            return makeError(Error::InvalidArgument);
        }
        minimumHzbElementCount += mipElementCount;
        mipWidth = std::max(1u, mipWidth / 2u + mipWidth % 2u);
        mipHeight = std::max(1u, mipHeight / 2u + mipHeight % 2u);
    }
    if (desc.hzbElementCount < minimumHzbElementCount) {
        log = "GPUSceneSubsystem HZB element capacity is smaller than its mip chain";
        return makeError(Error::InvalidArgument);
    }

    const uint64_t key = viewResourceKey(view);
    const auto current = viewGpuResources_.find(key);
    if (current != viewGpuResources_.end()) {
        const GPUSceneViewDesc& currentDesc = current->second->desc;
        desc.instanceCapacity = std::max(
            desc.instanceCapacity,
            currentDesc.instanceCapacity);
        for (size_t bucketIndex = 0;
             bucketIndex < kGPUSceneRasterDrawBucketCount;
             ++bucketIndex) {
            desc.visibleMeshletCapacity[bucketIndex] = std::max(
                desc.visibleMeshletCapacity[bucketIndex],
                currentDesc.visibleMeshletCapacity[bucketIndex]);
        }
        if (desc.hzbWidth == currentDesc.hzbWidth &&
            desc.hzbHeight == currentDesc.hzbHeight &&
            desc.hzbMipCount == currentDesc.hzbMipCount) {
            desc.hzbElementCount = std::max(
                desc.hzbElementCount,
                currentDesc.hzbElementCount);
        }
        const bool sameAllocation =
            desc.frameSlotCount == currentDesc.frameSlotCount &&
            desc.instanceCapacity == currentDesc.instanceCapacity &&
            desc.visibleMeshletCapacity == currentDesc.visibleMeshletCapacity &&
            desc.hzbWidth == currentDesc.hzbWidth &&
            desc.hzbHeight == currentDesc.hzbHeight &&
            desc.hzbMipCount == currentDesc.hzbMipCount &&
            desc.hzbElementCount == currentDesc.hzbElementCount;
        if (sameAllocation) {
            return {};
        }
    }

    uint64_t totalVisibleMeshletCapacity = 0;
    for (uint32_t capacity : desc.visibleMeshletCapacity) {
        totalVisibleMeshletCapacity += capacity;
    }
    if (totalVisibleMeshletCapacity > std::numeric_limits<uint32_t>::max() ||
        desc.instanceCapacity > std::numeric_limits<uint64_t>::max() / sizeof(uint32_t) ||
        totalVisibleMeshletCapacity >
            std::numeric_limits<uint64_t>::max() / sizeof(uint32_t) ||
        desc.hzbElementCount >
            std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        log = "GPUSceneSubsystem View GPU resource size overflow";
        return makeError(Error::InvalidArgument);
    }

    auto next = std::make_shared<ViewGPUResources>();
    next->sourceView = view;
    next->desc = desc;
    next->allocationId = nextViewGpuResourceAllocationId_++;
    if (nextViewGpuResourceAllocationId_ == 0) {
        nextViewGpuResourceAllocationId_ = 1;
    }

    auto createBufferResource = [this, &log](
                                    uint64_t byteSize,
                                    uint32_t structureStride,
                                    BufferUsageBits usage,
                                    GPUBufferResource& resource,
                                    const char* label) -> Result<> {
        Result<> result = device_->createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = structureStride,
                .usage = debugReadbackEnabled_ ? usage | BufferUsageBits::TransferSource : usage,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics |
                    QueueAccessBits::Compute,
            }).transform([&](auto rhiValue) { resource.buffer = std::move(rhiValue); });
        if (!result || resource.buffer == nullptr) {
            log = std::string("GPUSceneSubsystem failed to create View ") +
                label + " buffer: " + resultToString(result);
            return result ? makeError(Error::Failure) : result;
        }
        resource.byteSize = byteSize;
        resource.structureStride = structureStride;
        std::shared_ptr<ResourceRegistry> registry;
        result = metallic::render::ResourceRegistry::forDevice(*device_).transform([&](auto rhiValue) { registry = std::move(rhiValue); });
        if (result) { result = registry->storageBuffer(*resource.buffer).transform([&](auto value) { resource.resource = std::move(value); }); }
        if (!result) { return result; }
        return {};
    };

    const uint64_t instanceByteSize =
        static_cast<uint64_t>(desc.instanceCapacity) * sizeof(uint32_t);
    const uint64_t visibleMeshletByteSize =
        totalVisibleMeshletCapacity * sizeof(uint32_t);
    constexpr uint64_t kIndirectByteSize =
        kGPUSceneRasterDrawBucketCount * 4u * sizeof(uint32_t);
    const uint64_t hzbByteSize = desc.hzbElementCount * sizeof(float);
    Result<> result = createBufferResource(
        instanceByteSize,
        sizeof(uint32_t),
        BufferUsageBits::Storage,
        next->instanceVisibilityStates,
        "instance visibility");
    if (result) {
        result = createBufferResource(
            instanceByteSize,
            sizeof(uint32_t),
            BufferUsageBits::Storage,
            next->visibleInstanceIds,
            "visible instance IDs");
    }
    if (result) {
        result = createBufferResource(
            sizeof(uint32_t),
            sizeof(uint32_t),
            BufferUsageBits::Storage,
            next->visibleInstanceCounter,
            "visible instance counter");
    }
    for (size_t phaseIndex = 0;
         phaseIndex < kGPUSceneCullPhaseCount && result;
         ++phaseIndex) {
        result = createBufferResource(
            visibleMeshletByteSize,
            sizeof(uint32_t),
            BufferUsageBits::Storage,
            next->visibleMeshletIds[phaseIndex],
            "visible meshlet worklist");
        if (result) {
            result = createBufferResource(
                kIndirectByteSize,
                sizeof(uint32_t),
                BufferUsageBits::Storage | BufferUsageBits::Indirect,
                next->indirectArguments[phaseIndex],
                "mesh task indirect arguments");
        }
    }
    for (size_t historyIndex = 0;
         historyIndex < next->hzbHistory.size() && result;
         ++historyIndex) {
        result = createBufferResource(
            hzbByteSize,
            sizeof(float),
            BufferUsageBits::Storage,
            next->hzbHistory[historyIndex],
            "HZB history");
    }
    if (!result) {
        return result;
    }

    // The new HZB allocation has no temporal contents. Clear all previously
    // published raw views before the old bundle enters deferred retirement.
    scene_.invalidateViewGpuResources(view, true);
    if (current != viewGpuResources_.end()) {
        std::shared_ptr<ViewGPUResources> retired = std::move(current->second);
        current->second = next;
        retireViewGpuResources(std::move(retired));
    } else {
        viewGpuResources_.emplace(key, next);
    }
    return {};
}

bool GPUSceneSubsystem::viewGpuResources(
    GPUSceneViewId view,
    uint32_t frameSlot,
    GPUSceneViewGPUResourcesView& resources) const
{
    resources = {};
    const auto found = viewGpuResources_.find(viewResourceKey(view));
    if (found == viewGpuResources_.end() || found->second == nullptr ||
        found->second->sourceView != view ||
        frameSlot >= found->second->desc.frameSlotCount) {
        return false;
    }
    resources = found->second->view(
        frameSlot,
        scene_.drawSet().generation,
        scene_.drawSet().revision);
    return resources.sourceView == view;
}

Result<> GPUSceneSubsystem::recordInitialize(
    CommandBuffer& commandBuffer,
    GPUSceneViewId view,
    uint32_t frameSlot,
    std::string& log)
{
    const auto found = viewGpuResources_.find(viewResourceKey(view));
    if (found == viewGpuResources_.end() || found->second == nullptr ||
        found->second->sourceView != view ||
        frameSlot >= found->second->desc.frameSlotCount) {
        log = "GPUSceneSubsystem recordInitialize requires a live View GPU bundle and frame slot";
        return makeError(Error::InvalidArgument);
    }
    ViewGPUResources& resources = *found->second;
    const auto owned = found->second;
    Result<> depResult = ensureViewGpuDependency(commandBuffer, owned);
    if (!depResult) { return depResult; }
    const bool initialized = resources.cullingBuffersInitialized;
    const bool hzbInitialized = resources.hzbInitialized;
    Result<> result = host_->deferSubmission(commandBuffer, {},
        [this, owned, initialized, hzbInitialized]() {
            owned->cullingBuffersInitialized = initialized;
            owned->hzbInitialized = hzbInitialized;
            const auto current = viewGpuResources_.find(viewResourceKey(owned->sourceView));
            if (current != viewGpuResources_.end() && current->second == owned) {
                scene_.invalidateViewGpuResources(owned->sourceView, true);
            }
        }).transform([](auto) {});
    if (!result) { return result; }
    host_->retire(std::static_pointer_cast<void>(owned));
    std::vector<BufferBarrierDesc> barriers;
    barriers.reserve(9);
    constexpr SyncScope kCullingBefore{
        PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::Transfer,
        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead};
    constexpr SyncScope kCullingAfter{
        PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
        AccessBits::ShaderRead | AccessBits::ShaderWrite};
    constexpr SyncScope kIndirectBefore{
        PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect | PipelineStageBits::Transfer,
        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead | AccessBits::TransferRead};
    constexpr SyncScope kIndirectAfter{
        PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
        AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead};
    const SyncScope cullingBefore = initialized ? kCullingBefore : SyncScope{};
    const SyncScope indirectBefore = initialized ? kIndirectBefore : SyncScope{};
    auto transitionResource = [&barriers](const GPUBufferResource& resource, const SyncScope& before, const SyncScope& after) {
        barriers.push_back(BufferBarrierDesc{
            .buffer = resource.buffer.get(),
            .before = before,
            .after = after,
            .range = {.offset = 0, .size = resource.byteSize},
        });
    };
    transitionResource(resources.instanceVisibilityStates, cullingBefore, kCullingAfter);
    transitionResource(resources.visibleInstanceIds, cullingBefore, kCullingAfter);
    transitionResource(resources.visibleInstanceCounter, cullingBefore, kCullingAfter);
    for (size_t phaseIndex = 0;
         phaseIndex < kGPUSceneCullPhaseCount;
         ++phaseIndex) {
        transitionResource(resources.visibleMeshletIds[phaseIndex], cullingBefore, kCullingAfter);
        transitionResource(resources.indirectArguments[phaseIndex], indirectBefore, kIndirectAfter);
    }
    if (!resources.hzbInitialized) {
        for (const GPUBufferResource& history : resources.hzbHistory) {
            transitionResource(history, {}, kCullingAfter);
        }
    }
    if (!barriers.empty()) {
        if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
            .buffers = {barriers.data(), gpuCount(barriers.size())},
        }); !commandResult) { return commandResult; }
    }
    resources.cullingBuffersInitialized = true;
    resources.hzbInitialized = true;
    return {};
}

Result<> GPUSceneSubsystem::publishViewGpuResources(
    GPUSceneViewId view,
    uint32_t frameSlot,
    uint32_t hzbWriteIndex,
    std::string& log)
{
    if (hzbWriteIndex >= 2) {
        log = "GPUSceneSubsystem publishViewGpuResources received an invalid HZB write index";
        return makeError(Error::InvalidArgument);
    }
    const GPUSceneVisibleDrawSet* visible = scene_.visibleDrawSet(view, frameSlot);
    GPUSceneViewGPUResourcesView owned;
    if (visible == nullptr || !viewGpuResources(view, frameSlot, owned)) {
        log = "GPUSceneSubsystem publishViewGpuResources requires a prepared live View frame slot";
        return makeError(Error::InvalidArgument);
    }

    GPUSceneVisibleGPUResources published;
    published.sourceView = view;
    published.frameSlot = frameSlot;
    published.sourceDrawSetGeneration = scene_.drawSet().generation;
    published.sourceDrawSetRevision = scene_.drawSet().revision;
    published.instanceVisibilityStates = owned.instanceVisibilityStates;
    published.visibleInstanceIds = owned.visibleInstanceIds;
    published.visibleInstanceCounter = owned.visibleInstanceCounter;
    published.phases = owned.phases;
    published.hzb.history = owned.hzbHistory;
    published.hzb.width = owned.desc.hzbWidth;
    published.hzb.height = owned.desc.hzbHeight;
    published.hzb.mipCount = owned.desc.hzbMipCount;
    published.hzb.writeIndex = hzbWriteIndex;
    published.hzb.historyEpoch = visible->stats.hzbHistoryEpoch;
    published.hzb.valid = visible->stats.hzbValid;
    if (!scene_.setVisibleGpuResources(view, frameSlot, std::move(published))) {
        log = "GPUSceneSubsystem failed to publish its View GPU bundle";
        return makeError(Error::Failure);
    }
    return {};
}

void GPUSceneSubsystem::requestUpload(PendingUpload upload)
{
    if (static_cast<uint8_t>(upload) > static_cast<uint8_t>(pendingUpload_)) {
        pendingUpload_ = upload;
    }
}

void GPUSceneSubsystem::onWorldChanged(RenderWorld* world)
{
    world_ = world;
    sourceDirty_ = true;
}

const scene::Scene* GPUSceneSubsystem::effectiveSourceOverride() const
{
    return leasedSourceOverride_ != nullptr ? leasedSourceOverride_ : sourceOverride_;
}

const scene::Scene* GPUSceneSubsystem::sourceOverride() const
{
    return effectiveSourceOverride();
}

void GPUSceneSubsystem::sourceOverrideChanged(const scene::Scene* previousOverride)
{
    if (effectiveSourceOverride() == previousOverride) {
        return;
    }
    ++sourceOverrideRevision_;
    if (sourceOverrideRevision_ == 0) {
        sourceOverrideRevision_ = 1;
    }
    sourceDirty_ = true;
}

Result<GPUSceneSourceOverrideToken> GPUSceneSubsystem::acquireSourceOverride(
    const scene::Scene* scene,
    std::string& log)
{
    GPUSceneSourceOverrideToken token{};
    token = {};
    if (scene == nullptr) {
        log = "GPUScene source override lease requires a non-null Scene";
        return makeError(Error::InvalidArgument);
    }
    if (leasedSourceOverride_ != nullptr && leasedSourceOverride_ != scene) {
        log = "GPUScene source override lease conflicts with a different Scene";
        return makeError(Error::InvalidArgument);
    }

    const scene::Scene* previousOverride = effectiveSourceOverride();
    uint64_t tokenValue = nextSourceOverrideToken_++;
    if (nextSourceOverrideToken_ == 0) {
        nextSourceOverrideToken_ = 1;
    }
    while (tokenValue == 0 || sourceOverrideLeases_.contains(tokenValue)) {
        tokenValue = nextSourceOverrideToken_++;
        if (nextSourceOverrideToken_ == 0) {
            nextSourceOverrideToken_ = 1;
        }
    }

    sourceOverrideLeases_.emplace(tokenValue, scene);
    leasedSourceOverride_ = scene;
    token.value = tokenValue;
    sourceOverrideChanged(previousOverride);
    return token;
}

bool GPUSceneSubsystem::releaseSourceOverride(GPUSceneSourceOverrideToken token)
{
    const auto lease = sourceOverrideLeases_.find(token.value);
    if (!token || lease == sourceOverrideLeases_.end()) {
        return false;
    }

    const scene::Scene* previousOverride = effectiveSourceOverride();
    sourceOverrideLeases_.erase(lease);
    if (sourceOverrideLeases_.empty()) {
        leasedSourceOverride_ = nullptr;
    }
    sourceOverrideChanged(previousOverride);
    return true;
}

void GPUSceneSubsystem::setSourceOverride(const scene::Scene* scene)
{
    if (sourceOverride_ == scene) {
        return;
    }
    const scene::Scene* previousOverride = effectiveSourceOverride();
    sourceOverride_ = scene;
    sourceOverrideChanged(previousOverride);
}

bool GPUSceneSubsystem::clearSourceOverride(const scene::Scene* scene)
{
    if (sourceOverride_ != scene) {
        return false;
    }
    setSourceOverride(nullptr);
    return true;
}

bool GPUSceneSubsystem::setDynamicInstanceTransform(
    uint32_t renderNodeIndex,
    const float4x4& worldMatrix,
    const float4x4& previousWorldMatrix,
    bool visible)
{
    if (!scene_.setDynamicInstanceTransform(renderNodeIndex, worldMatrix, previousWorldMatrix, visible)) {
        return false;
    }
    requestUpload(PendingUpload::Incremental);
    return true;
}

bool GPUSceneSubsystem::clearDynamicInstanceTransforms()
{
    if (!scene_.clearDynamicInstanceTransforms(sourceScene_)) {
        return false;
    }
    requestUpload(PendingUpload::Incremental);
    return true;
}

Result<> GPUSceneSubsystem::beginFrame(
    const RenderSubsystemFrameContext& context,
    RenderChangeBits& changes,
    std::string& log)
{
    world_ = context.world;
    currentFrameIndex_ = context.frameIndex;
    currentFrameSlot_ = context.frameSlot;
    const scene::Scene* overrideScene = effectiveSourceOverride();
    const scene::Scene* currentScene = overrideScene != nullptr
        ? overrideScene
        : (world_ != nullptr ? world_->scene() : nullptr);
    const uint64_t externalRevision = overrideScene != nullptr
        ? sourceOverrideRevision_
        : (world_ != nullptr ? world_->sceneContentRevision() : 0);
    const auto resolvedLighting = resolveSceneLighting(currentScene, world_);
    auto packedRectLights = buildRectLightRecords(resolvedLighting.rectLights);
    if (!packedRectLights) {
        log = "GPUScene could not pack rectangular lights";
        return makeError(packedRectLights.error());
    }
    rectLights_ = std::move(*packedRectLights);
    const auto virtualLights = std::span<const scene::PunctualLight>(resolvedLighting.lights);
    const uint64_t previousLightRevision = scene_.drawSet().lightRevision;
    const auto publishLightChanges = [&]() {
        if (scene_.drawSet().lightRevision != previousLightRevision) {
            changes |= RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
        }
    };

    if (sourceDirty_ || currentScene != sourceScene_) {
        sourceDirty_ = false;
        sourceScene_ = currentScene;
        if (sourceScene_ == nullptr) {
            const bool hadSource = scene_.stats().geometryCount != 0 ||
                scene_.stats().materialCount != 0 || scene_.stats().instanceCount != 0;
            scene_.clearSource();
            scene_.syncLights({}, virtualLights);
            publishLightChanges();
            if (hadSource) {
                requestUpload(PendingUpload::Full);
                changes |= RenderChangeBits::Geometry |
                    RenderChangeBits::Material |
                    RenderChangeBits::InvalidateTemporalHistory;
            }
            return {};
        }

        Result<> result = scene_.rebuild(
            GPUSceneSourceView::fromScene(*sourceScene_, externalRevision, virtualLights),
            log);
        if (!result) {
            return result;
        }
        publishLightChanges();
        requestUpload(PendingUpload::Full);
        changes |= RenderChangeBits::Geometry |
            RenderChangeBits::Material |
            RenderChangeBits::InvalidateTemporalHistory;
        return {};
    }

    if (sourceScene_ == nullptr) {
        scene_.syncLights({}, virtualLights);
        publishLightChanges();
        return {};
    }

    const GPUSceneSourceView source =
        GPUSceneSourceView::fromScene(*sourceScene_, externalRevision, virtualLights);
    const auto previousTables = scene_.drawSet().tableRevisions;
    const GPUSceneSyncResult syncResult = scene_.sync(source);
    if (syncResult == GPUSceneSyncResult::RebuildRequired) {
        Result<> result = scene_.rebuild(source, log);
        if (!result) {
            return result;
        }
        requestUpload(PendingUpload::Full);
        changes |= RenderChangeBits::Geometry |
            RenderChangeBits::Material |
            RenderChangeBits::InvalidateTemporalHistory;
    } else if (syncResult == GPUSceneSyncResult::Updated || syncResult == GPUSceneSyncResult::HistoryUpdated) {
        requestUpload(PendingUpload::Incremental);
        const auto& tables = scene_.drawSet().tableRevisions;
        if (tables.materials != previousTables.materials) {
            changes |= RenderChangeBits::Material | RenderChangeBits::InvalidateTemporalHistory;
        }
        if (syncResult == GPUSceneSyncResult::Updated && tables.instances != previousTables.instances) {
            changes |= RenderChangeBits::Geometry | RenderChangeBits::InvalidateTemporalHistory;
        }
    }
    publishLightChanges();
    return {};
}

Result<> GPUSceneSubsystem::recordPreGraph(
    const RenderSubsystemFrameContext& context,
    std::string& log)
{
    if (context.commandBuffer == nullptr || device_ == nullptr || host_ == nullptr) {
        log = "GPUSceneSubsystem recordPreGraph requires an initialized subsystem and command buffer";
        return makeError(Error::InvalidArgument);
    }
    if (pendingPublication_ != nullptr && !pendingPublication_->resolved()) {
        log = "GPUScene publication must be submitted or cancelled before recording again";
        return makeError(Error::InvalidArgument);
    }
    const GPUSceneDrawSet& drawSet = scene_.drawSet();
    if (drawSet.generation == 0 || drawSet.revision == 0) {
        scene_.invalidateGpuResources();
        if (gpuResources_ != nullptr) {
            context.host.retire(std::static_pointer_cast<void>(gpuResources_));
            gpuResources_.reset();
        }
        gpuUploadStats_.drawSetGeneration = 0;
        gpuUploadStats_.drawSetRevision = 0;
        return {};
    }
    PendingUpload upload = pendingUpload_;
    if (gpuResources_ == nullptr || gpuResources_->generation != drawSet.generation) {
        upload = PendingUpload::Full;
    } else if (gpuResources_->revision != drawSet.revision &&
        upload == PendingUpload::None) {
        upload = PendingUpload::Incremental;
    }

    Result<> result;
    if (upload != PendingUpload::None) {
        const auto previousResources = gpuResources_;
        const auto previousRevision = gpuResources_ != nullptr ? gpuResources_->revision : 0;
        const auto previousTables = gpuResources_ ? gpuResources_->tableRevisions : GPUSceneTableRevisions{};
        const auto previousStats = gpuUploadStats_;
        result = context.host.deferSubmission(*context.commandBuffer, {},
            [this, previousResources, previousRevision, previousTables, previousStats, upload]() {
                gpuResources_ = previousResources;
                if (gpuResources_ != nullptr) {
                    gpuResources_->revision = previousRevision;
                    gpuResources_->tableRevisions = previousTables;
                }
                gpuUploadStats_ = previousStats;
                scene_.invalidateGpuResources();
                if (gpuResources_ != nullptr) { scene_.setGlobalBufferViews(gpuResources_->views()); }
                requestUpload(upload);
            }).transform([&](auto transaction) { pendingPublication_ = std::move(transaction); });
        if (!result) { return result; }
    }
    if (upload == PendingUpload::Full) {
        result = uploadFullScene(context, log);
    } else if (upload == PendingUpload::Incremental) {
        result = uploadChangedTables(context, log);
    } else if (!scene_.globalBufferViews().validFor(
                   drawSet.generation,
                   drawSet.revision)) {
        if (gpuResources_ == nullptr ||
            !scene_.setGlobalBufferViews(gpuResources_->views())) {
            log = "GPUSceneSubsystem could not republish its current global buffer views";
            return makeError(Error::Failure);
        }
    }
    if (result) {
        pendingUpload_ = PendingUpload::None;
    }
    return result;
}

void GPUSceneSubsystem::appendDebugBindings(const RenderSubsystemFrameContext&, std::vector<DebugResourceBinding>& bindings)
{
    const auto& globals = globalBufferViews();
    const auto add = [&](const char* name, const GPUSceneBufferView& buffer, const char* layout = "raw") {
        if (!buffer.validFor(globals.drawSetGeneration, globals.drawSetRevision)) { return; }
        bindings.push_back({.id = name, .buffer = buffer.buffer, .state = ResourceState::ShaderRead,
            .offset = buffer.offset, .size = buffer.size, .layout = layout, .allocation = buffer.generation,
            .metadata = {{"drawSetGeneration", buffer.generation}, {"drawSetRevision", buffer.revision},
                {"validity", "Global upload tables; capacity may include sentinel records"}}});
    };
    add("instances", globals.instances, "GPUSceneGPUInstanceRecord");
    add("geometries", globals.geometries, "GPUSceneGPUGeometryRecord");
    add("materials", globals.materials);
    add("drawKeys", globals.drawKeys);
    add("drawInstanceIds", globals.drawInstanceIds, "u32");
    add("descriptorRemap", globals.descriptorRemap, "u32");
}

Result<> GPUSceneSubsystem::uploadFullScene(
    const RenderSubsystemFrameContext& context,
    std::string& log)
{
    GPUSceneCPUUploadData data = buildGpuUploadData(scene_);
    // Mandatory tables always retain one sentinel element so consumers can
    // bind a stable non-zero structured buffer for an empty DrawSet.
    if (data.geometries.empty()) {
        data.geometries.emplace_back();
    }
    if (data.materials.empty()) {
        data.materials.emplace_back();
    }
    if (data.instances.empty()) {
        data.instances.emplace_back();
    }
    if (data.drawKeys.empty()) {
        data.drawKeys.emplace_back();
    }

    auto next = std::make_shared<GPUResources>();
    next->generation = scene_.drawSet().generation;
    next->revision = scene_.drawSet().revision;
    next->tableRevisions = scene_.drawSet().tableRevisions;
    auto uploads = std::make_shared<UploadResources>();
    struct PendingCopy {
        Buffer* source = nullptr;
        Buffer* destination = nullptr;
        uint64_t byteSize = 0;
    };
    std::vector<PendingCopy> copies;
    copies.reserve(kGPUSceneGlobalBufferKindCount);

    auto createResource = [&]<typename T>(
                              GPUSceneGlobalBufferKind kind,
                              const std::vector<T>& records,
                              const char* label) -> Result<> {
        if (records.empty()) {
            return {};
        }
        if (records.size() > std::numeric_limits<uint64_t>::max() / sizeof(T)) {
            log = std::string("GPUScene ") + label + " buffer size overflow";
            return makeError(Error::InvalidArgument);
        }
        const uint64_t byteSize = static_cast<uint64_t>(records.size()) * sizeof(T);
        GPUBufferResource& resource = next->resource(kind);
        Result<> result = device_->createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = sizeof(T),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::TransferSource |
                    BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics |
                    QueueAccessBits::Compute,
            }).transform([&](auto rhiValue) { resource.buffer = std::move(rhiValue); });
        if (!result || resource.buffer == nullptr) {
            log = std::string("GPUScene failed to create device-local ") + label +
                " buffer: " + resultToString(result);
            return result ? makeError(Error::Failure) : result;
        }
        resource.byteSize = byteSize;
        resource.structureStride = sizeof(T);
        std::shared_ptr<ResourceRegistry> registry;
        result = metallic::render::ResourceRegistry::forDevice(*device_).transform([&](auto rhiValue) { registry = std::move(rhiValue); });
        if (result) { result = registry->storageBuffer(*resource.buffer).transform([&](auto value) { resource.resource = std::move(value); }); }
        if (!result) { return result; }

        std::unique_ptr<Buffer> staging;
        result = device_->createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = sizeof(T),
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics,
            }).transform([&](auto rhiValue) { staging = std::move(rhiValue); });
        if (!result || staging == nullptr) {
            log = std::string("GPUScene failed to create ") + label +
                " staging buffer: " + resultToString(result);
            return result ? makeError(Error::Failure) : result;
        }
        void* mapped = staging->map();
        if (mapped == nullptr) {
            log = std::string("GPUScene failed to map ") + label + " staging buffer";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, records.data(), static_cast<size_t>(byteSize));
        staging->flush({0, byteSize});
        staging->unmap();
        copies.push_back(PendingCopy{
            .source = staging.get(),
            .destination = resource.buffer.get(),
            .byteSize = byteSize,
        });
        uploads->stagingBuffers.push_back(std::move(staging));
        return {};
    };

    Result<> result = createResource(
        GPUSceneGlobalBufferKind::Geometries, data.geometries, "geometry");
    if (result) {
        result = createResource(
            GPUSceneGlobalBufferKind::Materials, data.materials, "material");
    }
    if (result) {
        result = createResource(
            GPUSceneGlobalBufferKind::Instances, data.instances, "instance");
    }
    if (result) {
        result = createResource(
            GPUSceneGlobalBufferKind::DrawKeys, data.drawKeys, "draw-key");
    }
    if (result) {
        result = createResource(
            GPUSceneGlobalBufferKind::DrawInstanceIds,
            data.drawInstanceIds,
            "draw-instance ID");
    }
    if (result) {
        result = createResource(
            GPUSceneGlobalBufferKind::DescriptorRemap,
            data.descriptorRemap,
            "descriptor remap");
    }
    if (!result) {
        return result;
    }

    const GPUSceneGlobalBufferViews views = next->views();
    if (!views.validFor(next->generation, next->revision)) {
        log = "GPUScene generated invalid global buffer views";
        return makeError(Error::Failure);
    }

    std::vector<BufferBarrierDesc> toTransfer;
    std::vector<BufferBarrierDesc> toRead;
    toTransfer.reserve(copies.size());
    toRead.reserve(copies.size());
    uint64_t uploadedBytes = 0;
    for (const PendingCopy& copy : copies) {
        toTransfer.push_back(BufferBarrierDesc{
            .buffer = copy.destination,
            .before = {},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = copy.byteSize},
        });
        toRead.push_back(BufferBarrierDesc{
            .buffer = copy.destination,
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {.offset = 0, .size = copy.byteSize},
        });
        uploadedBytes += copy.byteSize;
    }
    context.host.retire(std::static_pointer_cast<void>(next));
    if (!toTransfer.empty()) {
        if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
            .buffers = {toTransfer.data(), gpuCount(toTransfer.size())},
        }); !commandResult) { return commandResult; }
    }
    for (const PendingCopy& copy : copies) {
        {
            auto sourceSlice = copy.source->slice({0, copy.byteSize});
            if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
            auto destinationSlice = copy.destination->slice({0, copy.byteSize});
            if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
            if (auto commandResult = context.commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
        }
    }
    if (!toRead.empty()) {
        if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
            .buffers = {toRead.data(), gpuCount(toRead.size())},
        }); !commandResult) { return commandResult; }
    }

    if (!scene_.setGlobalBufferViews(views)) {
        // Commands already reference these resources. Retire them with the
        // staging bundle even on this defensive publication failure path.
        context.host.retire(std::static_pointer_cast<void>(uploads));
        context.host.retire(std::static_pointer_cast<void>(next));
        log = "GPUScene failed to publish uploaded global buffer views";
        return makeError(Error::Failure);
    }

    context.host.retire(std::static_pointer_cast<void>(uploads));
    if (gpuResources_ != nullptr) {
        context.host.retire(std::static_pointer_cast<void>(gpuResources_));
    }
    gpuResources_ = std::move(next);
    ++gpuUploadStats_.fullUploadCount;
    gpuUploadStats_.uploadedByteCount += uploadedBytes;
    gpuUploadStats_.drawSetGeneration = gpuResources_->generation;
    gpuUploadStats_.drawSetRevision = gpuResources_->revision;
    return {};
}

template<typename Record>
Result<> GPUSceneSubsystem::uploadTable(
    const RenderSubsystemFrameContext& context, GPUSceneGlobalBufferKind kind,
    const std::vector<Record>& records, std::string& log)
{
    const uint64_t byteSize = static_cast<uint64_t>(records.size()) * sizeof(Record);
    GPUBufferResource& resource = gpuResources_->resource(kind);
    // A capacity or layout change requires a new generation and a full upload.
    assert(resource.buffer && resource.resource.valid() && resource.byteSize == byteSize &&
        resource.structureStride == sizeof(Record));

    auto uploads = std::make_shared<UploadResources>();
    std::unique_ptr<Buffer> staging;
    Result<> result = device_->createBuffer(BufferDesc{
            .size = byteSize,
            .structureStride = sizeof(Record),
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics,
        }).transform([&](auto rhiValue) { staging = std::move(rhiValue); });
    if (!result || staging == nullptr) {
        log = "GPUScene failed to create table staging buffer: ";
        log += resultToString(result);
        return result ? makeError(Error::Failure) : result;
    }
    void* mapped = staging->map();
    if (mapped == nullptr) {
        log = "GPUScene failed to map table staging buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, records.data(), static_cast<size_t>(byteSize));
    staging->flush({0, byteSize});
    staging->unmap();

    BufferBarrierDesc toTransfer{
        .buffer = resource.buffer.get(),
        .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .range = {.offset = 0, .size = byteSize},
    };
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .buffers = {&toTransfer, 1},
    }); !commandResult) { return commandResult; }
    {
        auto sourceSlice = staging.get()->slice({0, byteSize});
        if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
        auto destinationSlice = resource.buffer.get()->slice({0, byteSize});
        if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
        if (auto commandResult = context.commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
    }
    BufferBarrierDesc toRead{
        .buffer = resource.buffer.get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .range = {.offset = 0, .size = byteSize},
    };
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .buffers = {&toRead, 1},
    }); !commandResult) { return commandResult; }

    uploads->stagingBuffers.push_back(std::move(staging));
    context.host.retire(std::static_pointer_cast<void>(uploads));
    gpuUploadStats_.uploadedByteCount += byteSize;
    return {};
}

Result<> GPUSceneSubsystem::uploadChangedTables(
    const RenderSubsystemFrameContext& context,
    std::string& log)
{
    const auto& drawSet = scene_.drawSet();
    if (gpuResources_->tableRevisions.instances != drawSet.tableRevisions.instances) {
        auto instances = buildGpuInstanceRecords(scene_);
        if (auto result = uploadTable(context, GPUSceneGlobalBufferKind::Instances, instances, log); !result) { return result; }
        ++gpuUploadStats_.instanceUploadCount;
    }
    if (gpuResources_->tableRevisions.materials != drawSet.tableRevisions.materials) {
        GPUSceneCPUUploadData data;
        buildGpuMaterialRecords(scene_, data);
        if (auto result = uploadTable(context, GPUSceneGlobalBufferKind::Materials, data.materials, log); !result) { return result; }
        ++gpuUploadStats_.materialUploadCount;
    }
    gpuResources_->revision = drawSet.revision;
    gpuResources_->tableRevisions = drawSet.tableRevisions;
    if (!scene_.setGlobalBufferViews(gpuResources_->views())) {
        log = "GPUScene failed to publish incrementally updated buffer views";
        return makeError(Error::Failure);
    }
    gpuUploadStats_.drawSetGeneration = gpuResources_->generation;
    gpuUploadStats_.drawSetRevision = gpuResources_->revision;
    return {};
}

Result<GPUSceneConsumerBindings> GPUSceneSubsystem::createBindings(std::string& log) const
{
    GPUSceneConsumerBindings bindings{};
    releaseBindings(bindings);
    const GPUSceneGlobalBufferViews& views = scene_.globalBufferViews();
    const uint32_t generation = scene_.drawSet().generation;
    const uint64_t revision = scene_.drawSet().revision;
    if (!views.validFor(generation, revision)) {
        log = "GPUScene createBindings requires current global GPU buffer views";
        return makeError(Error::InvalidArgument);
    }
    const std::array<const GPUSceneBufferView*, kGPUSceneGlobalBufferKindCount> bufferViews{
        &views.geometries,
        &views.materials,
        &views.instances,
        &views.drawKeys,
        &views.drawInstanceIds,
        &views.descriptorRemap,
    };
    for (size_t index = 0; index < bufferViews.size(); ++index) {
        const GPUSceneBufferView& view = *bufferViews[index];
        if (view.buffer == nullptr && view.size == 0) {
            continue;
        }
        if (!view.resource.valid()) {
            log = "GPUScene createBindings encountered a buffer without a registry lease";
            releaseBindings(bindings);
            return makeError(Error::Failure);
        }
        bindings.buffers[index] = view.resource;
    }
    bindings.drawSetGeneration = generation;
    bindings.drawSetRevision = revision;
    if (!bindings.validFor(views)) {
        log = "GPUScene createBindings produced an incomplete binding set";
        releaseBindings(bindings);
        return makeError(Error::Failure);
    }
    return bindings;
}

void GPUSceneSubsystem::releaseBindings(
    GPUSceneConsumerBindings& bindings) const
{
    bindings = {};
}

Result<std::unique_ptr<RenderSubsystemShaderReload>> GPUSceneSubsystem::prepareShaderReload(
    const RenderSubsystemInitContext& context,
    std::string& log)
{
    std::unique_ptr<RenderSubsystemShaderReload> outReload{};
    outReload.reset();
    if (device_ != &context.device || host_ != &context.host) {
        log = "GPUSceneSubsystem shader reload requires its initialized Device and host";
        return makeError(Error::InvalidArgument);
    }
    auto reload = std::make_unique<GPUSceneLightGridShaderReload>();
    for (const auto& [viewKey, grid] : lightGrids_) {
        if (grid == nullptr) { continue; }
        std::unique_ptr<RenderSubsystemShaderReload> gridReload;
        Result<> result = grid->prepareShaderReload(context.device, log).transform([&](auto value) { gridReload = std::move(value); });
        if (!result) { return makeError(result.error()); }
        if (gridReload != nullptr) {
            reload->entries.push_back({grid, std::move(gridReload)});
        }
    }
    if (!reload->entries.empty()) {
        log = "prepared cluster light-grid shaders for " +
            std::to_string(reload->entries.size()) + " View grids";
        outReload = std::move(reload);
    }
    return outReload;
}

void GPUSceneSubsystem::publishVisibilityStream(GPUSceneViewId view, uint64_t frameIndex,
    uint64_t sceneIdentity, MeshletStreamDeferredGPUResourcesView resources)
{
    visibilityStreams_[viewResourceKey(view)] = {frameIndex, sceneIdentity, resources};
}

const MeshletStreamDeferredGPUResourcesView* GPUSceneSubsystem::visibilityStream(
    GPUSceneViewId view, uint64_t frameIndex, uint64_t sceneIdentity) const
{
    const auto found = visibilityStreams_.find(viewResourceKey(view));
    return found != visibilityStreams_.end() && found->second.frameIndex == frameIndex &&
        found->second.sceneIdentity == sceneIdentity && found->second.resources.valid()
        ? &found->second.resources : nullptr;
}

void GPUSceneSubsystem::publishShadowGeometry(GPUSceneViewId view, uint64_t frameIndex,
    uint64_t sceneIdentity, MeshletStreamShadowGeometryView resources)
{
    shadowGeometry_[viewResourceKey(view)] = {frameIndex, sceneIdentity, std::move(resources)};
}

const MeshletStreamShadowGeometryView* GPUSceneSubsystem::shadowGeometry(
    GPUSceneViewId view, uint64_t frameIndex, uint64_t sceneIdentity) const
{
    const auto found = shadowGeometry_.find(viewResourceKey(view));
    return found != shadowGeometry_.end() && found->second.frameIndex == frameIndex &&
        found->second.sceneIdentity == sceneIdentity && found->second.resources.valid()
        ? &found->second.resources : nullptr;
}

const MeshletStreamShadowGeometryView* GPUSceneSubsystem::latestShadowGeometry(
    uint64_t frameIndex, uint64_t sceneIdentity) const
{
    for (const auto& [key, entry] : shadowGeometry_) {
        if (entry.frameIndex == frameIndex &&
            entry.sceneIdentity == sceneIdentity &&
            entry.resources.valid()) {
            return &entry.resources;
        }
    }
    return nullptr;
}

void GPUSceneSubsystem::publishRayTracingStream(const RayTracingAccelerationStructure* accelerationStructure,
    uint64_t frameIndex, uint64_t sceneIdentity, LumenHardwareRayTracingStreamView resources)
{
    if (accelerationStructure == nullptr || !resources.valid()) {
        return;
    }
    rayTracingStreams_[accelerationStructure] = {frameIndex, sceneIdentity, std::move(resources)};
}

const LumenHardwareRayTracingStreamView* GPUSceneSubsystem::rayTracingStreamForAccelerationStructure(
    const RayTracingAccelerationStructure* accelerationStructure,
    uint64_t frameIndex, uint64_t sceneIdentity) const
{
    if (accelerationStructure == nullptr) {
        return nullptr;
    }
    const auto found = rayTracingStreams_.find(accelerationStructure);
    if (found == rayTracingStreams_.end() || found->second.frameIndex != frameIndex ||
        !found->second.resources.valid()) {
        return nullptr;
    }
    if (sceneIdentity != 0 && found->second.sceneIdentity != 0 &&
        found->second.sceneIdentity != sceneIdentity) {
        return nullptr;
    }
    return &found->second.resources;
}

void GPUSceneSubsystem::endFrame(const RenderSubsystemFrameContext&)
{
    // This publication is only consumed while recording the matching frame.
    // Recorded consumers retain their runtime until the submission retires.
    shadowGeometry_.clear();
    rayTracingStreams_.clear();
}

void GPUSceneSubsystem::shutdown()
{
    visibilityStreams_.clear();
    shadowGeometry_.clear();
    rayTracingStreams_.clear();
    if (pendingPublication_ != nullptr) { pendingPublication_->cancel(); }
    pendingPublication_.reset();
    scene_.invalidateGpuResources();
    lightGrids_.clear();
    rectLights_.clear();
    viewGpuResources_.clear();
    gpuResources_.reset();
    scene_.shutdown();
    device_ = nullptr;
    host_ = nullptr;
    world_ = nullptr;
    sourceScene_ = nullptr;
    sourceOverride_ = nullptr;
    leasedSourceOverride_ = nullptr;
    sourceOverrideLeases_.clear();
    currentFrameIndex_ = 0;
    currentFrameSlot_ = 0;
    frameSlotCount_ = 1;
    sourceOverrideRevision_ = 0;
    nextSourceOverrideToken_ = 1;
    nextViewGpuResourceAllocationId_ = 1;
    gpuUploadStats_ = {};
    pendingUpload_ = PendingUpload::Full;
    sourceDirty_ = true;
}

Result<> GPUSceneSubsystem::recordLightGrid(CommandBuffer& commandBuffer, GPUSceneViewId view,
    uint32_t frameSlot, const ClusterLightGridDesc& desc, std::string& log)
{
    const uint32_t slots = scene_.viewFrameSlotCount(view);
    if (device_ == nullptr || host_ == nullptr || frameSlot >= slots) {
        log = "GPUScene light grid requires an initialized subsystem and live View/frame slot";
        return makeError(Error::InvalidArgument);
    }
    auto& grid = lightGrids_[viewResourceKey(view)];
    if (grid == nullptr) { grid = std::make_shared<ClusterLightGrid>(); }
    return grid->record(*device_, commandBuffer, *host_, scene_, view, frameSlot, desc, log, rectLights_);
}

const ClusterLightGridSnapshot* GPUSceneSubsystem::lightGrid(GPUSceneViewId view, uint32_t frameSlot) const
{
    const auto found = lightGrids_.find(viewResourceKey(view));
    if (found == lightGrids_.end() || found->second == nullptr) {
        return nullptr;
    }
    const ClusterLightGridSnapshot* snapshot = found->second->snapshot(scene_);
    return snapshot != nullptr && snapshot->frameSlot == frameSlot ? snapshot : nullptr;
}

Result<> GPUSceneSubsystem::recordCull(
    CommandBuffer& commandBuffer,
    GPUSceneViewId view,
    uint32_t frameSlot,
    const GPUSceneCullRecordDesc& desc,
    std::string& log)
{
    const GPUSceneVisibleDrawSet* visible = scene_.visibleDrawSet(view, frameSlot);
    const uint32_t generation = scene_.drawSet().generation;
    const uint64_t revision = scene_.drawSet().revision;
    if (visible == nullptr ||
        visible->gpu.sourceView != view ||
        visible->gpu.frameSlot != frameSlot ||
        !visible->gpu.validFor(generation, revision)) {
        log = "GPUScene recordCull requires a live View with a prepared current-revision frame slot";
        return makeError(Error::InvalidArgument);
    }
    const size_t phaseIndex = static_cast<size_t>(desc.phase);
    if (phaseIndex >= kGPUSceneCullPhaseCount ||
        desc.bindlessHeap == nullptr ||
        desc.resetPipeline == nullptr ||
        desc.instanceCullPipeline == nullptr ||
        desc.compactPipeline == nullptr ||
        desc.pushData == nullptr ||
        desc.pushDataSize == 0) {
        log = "GPUScene recordCull received an incomplete culling description";
        return makeError(Error::InvalidArgument);
    }

    const GPUSceneCullPhaseGPUView& phase = visible->gpu.phases[phaseIndex];
    Buffer* indirectBuffer = phase.buckets.front().indirectArguments.buffer;
    Buffer* instanceVisibilityBuffer = visible->gpu.instanceVisibilityStates.buffer;
    Buffer* visibleMeshletBuffer = phase.visibleMeshletIds.buffer;
    if (indirectBuffer == nullptr ||
        instanceVisibilityBuffer == nullptr ||
        visibleMeshletBuffer == nullptr) {
        log = "GPUScene recordCull found an incomplete VisibleDrawSet GPU bundle";
        return makeError(Error::InvalidArgument);
    }
    for (const GPUSceneBucketGPUView& bucket : phase.buckets) {
        if (bucket.indirectArguments.buffer != indirectBuffer ||
            bucket.overflow.buffer != indirectBuffer) {
            log = "GPUScene recordCull requires all bucket arguments and overflow counters in one buffer";
            return makeError(Error::InvalidArgument);
        }
    }

    if (const auto owned = viewGpuResources_.find(viewResourceKey(view));
        owned != viewGpuResources_.end() && owned->second != nullptr) {
        if (auto depResult = ensureViewGpuDependency(commandBuffer, owned->second); !depResult) {
            return depResult;
        }
    }

    constexpr SyncScope kAllRW{PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite};
    constexpr SyncScope kComputeRW{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
    std::array<BufferBarrierDesc, 5> preResetBarriers{};
    uint32_t preResetCount = 0;
    preResetBarriers[preResetCount++] = {.buffer = indirectBuffer, .before = kAllRW, .after = kComputeRW};
    preResetBarriers[preResetCount++] = {.buffer = instanceVisibilityBuffer, .before = kAllRW, .after = kComputeRW};
    preResetBarriers[preResetCount++] = {.buffer = visibleMeshletBuffer, .before = kAllRW, .after = kComputeRW};
    if (visible->gpu.visibleInstanceCounter.buffer != nullptr) {
        preResetBarriers[preResetCount++] = {
            .buffer = visible->gpu.visibleInstanceCounter.buffer,
            .before = kAllRW,
            .after = kComputeRW,
        };
    }
    if (visible->gpu.visibleInstanceIds.buffer != nullptr) {
        preResetBarriers[preResetCount++] = {
            .buffer = visible->gpu.visibleInstanceIds.buffer,
            .before = kAllRW,
            .after = kComputeRW,
        };
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {preResetBarriers.data(), preResetCount},
    }); !commandResult) { return commandResult; }

    if (auto commandResult = commandBuffer.bindBindlessHeap(*desc.bindlessHeap); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.pushBindlessData(desc.pushData, desc.pushDataSize); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((desc.resetPipeline)->execution()); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.dispatch(1, 1, 1); !commandResult) { return commandResult; }

    std::vector<BufferBarrierDesc> resetBarriers;
    resetBarriers.reserve(2);
    resetBarriers.push_back(BufferBarrierDesc{
        .buffer = indirectBuffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    });
    if (visible->gpu.visibleInstanceCounter.buffer != nullptr) {
        resetBarriers.push_back(BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceCounter.buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        });
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {resetBarriers.data(), gpuCount(resetBarriers.size())},
    }); !commandResult) { return commandResult; }

    if (auto commandResult = commandBuffer.pushBindlessData(desc.pushData, desc.pushDataSize); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((desc.instanceCullPipeline)->execution()); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.dispatch(desc.instanceGroupCountX, 1, 1); !commandResult) { return commandResult; }

    std::vector<BufferBarrierDesc> cullBarriers;
    cullBarriers.reserve(4);
    cullBarriers.push_back(BufferBarrierDesc{
        .buffer = indirectBuffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    });
    cullBarriers.push_back(BufferBarrierDesc{
        .buffer = instanceVisibilityBuffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    });
    if (visible->gpu.visibleInstanceIds.buffer != nullptr) {
        cullBarriers.push_back(BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceIds.buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        });
    }
    if (visible->gpu.visibleInstanceCounter.buffer != nullptr) {
        cullBarriers.push_back(BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceCounter.buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        });
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {cullBarriers.data(), gpuCount(cullBarriers.size())},
    }); !commandResult) { return commandResult; }

    if (auto commandResult = commandBuffer.pushBindlessData(desc.pushData, desc.pushDataSize); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((desc.compactPipeline)->execution()); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.dispatch(desc.meshletGroupCountX, 1, 1); !commandResult) { return commandResult; }

    std::vector<BufferBarrierDesc> compactBarriers;
    compactBarriers.reserve(4);
    compactBarriers.push_back(BufferBarrierDesc{
        .buffer = visibleMeshletBuffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    });
    compactBarriers.push_back(BufferBarrierDesc{
        .buffer = indirectBuffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    });
    if (visible->gpu.visibleInstanceIds.buffer != nullptr) {
        compactBarriers.push_back(BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceIds.buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        });
    }
    if (visible->gpu.visibleInstanceCounter.buffer != nullptr) {
        compactBarriers.push_back(BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceCounter.buffer,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        });
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {compactBarriers.data(), gpuCount(compactBarriers.size())},
    }); !commandResult) { return commandResult; }
    return {};
}

Result<> GPUSceneSubsystem::recordInstanceCull(
    CommandBuffer& commandBuffer,
    GPUSceneViewId view,
    uint32_t frameSlot,
    const GPUSceneInstanceCullRecordDesc& desc,
    std::string& log)
{
    const GPUSceneVisibleDrawSet* visible = scene_.visibleDrawSet(view, frameSlot);
    const uint32_t generation = scene_.drawSet().generation;
    const uint64_t revision = scene_.drawSet().revision;
    if (visible == nullptr ||
        visible->gpu.sourceView != view ||
        visible->gpu.frameSlot != frameSlot ||
        !visible->gpu.validFor(generation, revision)) {
        log = "GPUScene recordInstanceCull requires a live View with a prepared current-revision frame slot";
        return makeError(Error::InvalidArgument);
    }
    const size_t phaseIndex = static_cast<size_t>(desc.phase);
    if (phaseIndex >= kGPUSceneCullPhaseCount ||
        desc.bindlessHeap == nullptr ||
        (desc.resetGroupCountX != 0 && desc.resetPipeline == nullptr) ||
        (desc.instanceGroupCountX != 0 && desc.instanceCullPipeline == nullptr) ||
        desc.pushData == nullptr ||
        desc.pushDataSize == 0 ||
        visible->gpu.instanceVisibilityStates.buffer == nullptr ||
        visible->gpu.visibleInstanceCounter.buffer == nullptr) {
        log = "GPUScene recordInstanceCull received an incomplete culling description";
        return makeError(Error::InvalidArgument);
    }
    if (desc.resetGroupCountX == 0 && desc.instanceGroupCountX == 0) {
        return {};
    }

    if (const auto owned = viewGpuResources_.find(viewResourceKey(view));
        owned != viewGpuResources_.end() && owned->second != nullptr) {
        if (auto depResult = ensureViewGpuDependency(commandBuffer, owned->second); !depResult) {
            return depResult;
        }
    }

    constexpr SyncScope kComputeWrite{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
    constexpr SyncScope kComputeRW{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
    constexpr SyncScope kCullConsumers{
        PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
        AccessBits::ShaderRead | AccessBits::ShaderWrite};

    if (auto commandResult = commandBuffer.bindBindlessHeap(*desc.bindlessHeap); !commandResult) { return commandResult; }
    if (desc.resetGroupCountX != 0) {
        std::array<BufferBarrierDesc, 3> preResetBarriers{};
        uint32_t preResetCount = 0;
        constexpr SyncScope kCullingBefore{
            PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::Transfer,
            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead};
        preResetBarriers[preResetCount++] = {
            .buffer = visible->gpu.visibleInstanceCounter.buffer,
            .before = kCullingBefore,
            .after = kComputeWrite,
        };
        preResetBarriers[preResetCount++] = {
            .buffer = visible->gpu.instanceVisibilityStates.buffer,
            .before = kCullingBefore,
            .after = kComputeWrite,
        };
        if (visible->gpu.visibleInstanceIds.buffer != nullptr) {
            preResetBarriers[preResetCount++] = {
                .buffer = visible->gpu.visibleInstanceIds.buffer,
                .before = kCullingBefore,
                .after = kComputeWrite,
            };
        }
        if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
            .buffers = {preResetBarriers.data(), preResetCount},
        }); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.pushBindlessData(desc.pushData, desc.pushDataSize); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution((desc.resetPipeline)->execution()); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.dispatch(desc.resetGroupCountX, 1u, 1u); !commandResult) { return commandResult; }

        const SyncScope resetAfter = desc.instanceGroupCountX != 0 ? kComputeRW : kCullConsumers;
        const BufferBarrierDesc resetBarriers[]{
            {
                .buffer = visible->gpu.visibleInstanceCounter.buffer,
                .before = kComputeWrite,
                .after = resetAfter,
            }, {
                .buffer = visible->gpu.instanceVisibilityStates.buffer,
                .before = kComputeWrite,
                .after = resetAfter,
            },
        };
        if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
            .buffers = resetBarriers,
        }); !commandResult) { return commandResult; }
    }

    if (desc.instanceGroupCountX == 0) {
        return {};
    }

    if (auto commandResult = commandBuffer.pushBindlessData(desc.pushData, desc.pushDataSize); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((desc.instanceCullPipeline)->execution()); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.dispatch(desc.instanceGroupCountX, 1u, 1u); !commandResult) { return commandResult; }

    std::array<BufferBarrierDesc, 3> barriers{};
    uint32_t barrierCount = 0;
    barriers[barrierCount++] = BufferBarrierDesc{
        .buffer = visible->gpu.instanceVisibilityStates.buffer,
        .before = kComputeWrite,
        .after = kCullConsumers,
    };
    if (visible->gpu.visibleInstanceIds.buffer != nullptr) {
        barriers[barrierCount++] = BufferBarrierDesc{
            .buffer = visible->gpu.visibleInstanceIds.buffer,
            .before = kComputeWrite,
            .after = kCullConsumers,
        };
    }
    barriers[barrierCount++] = BufferBarrierDesc{
        .buffer = visible->gpu.visibleInstanceCounter.buffer,
        .before = kComputeWrite,
        .after = kCullConsumers,
    };
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {barriers.data(), barrierCount},
    }); !commandResult) { return commandResult; }
    return {};
}

Result<> GPUSceneSubsystem::recordBuildHzb(
    CommandBuffer& commandBuffer,
    GPUSceneViewId view,
    uint32_t frameSlot,
    const GPUSceneHZBRecordDesc& desc,
    std::string& log)
{
    const GPUSceneVisibleDrawSet* visible = scene_.visibleDrawSet(view, frameSlot);
    const uint32_t generation = scene_.drawSet().generation;
    const uint64_t revision = scene_.drawSet().revision;
    if (visible == nullptr ||
        visible->gpu.sourceView != view ||
        visible->gpu.frameSlot != frameSlot ||
        !visible->gpu.validFor(generation, revision)) {
        log = "GPUScene recordBuildHzb requires a live View with a prepared current-revision frame slot";
        return makeError(Error::InvalidArgument);
    }
    if (desc.bindlessHeap == nullptr ||
        desc.pipeline == nullptr ||
        desc.dispatches.empty() ||
        (desc.indirectDispatchArguments.has_value() && !desc.singleDispatch)) {
        log = "GPUScene recordBuildHzb received an incomplete HZB description";
        return makeError(Error::InvalidArgument);
    }

    const GPUSceneHZBGPUView& hzb = visible->gpu.hzb;
    Buffer* writeBuffer = hzb.history[hzb.writeIndex].buffer;
    if (writeBuffer == nullptr || desc.dispatches.size() != (desc.singleDispatch ? 1u : hzb.mipCount) ||
        (desc.singleDispatch && (desc.counterBuffer == nullptr ||
            (!desc.indirectDispatchArguments.has_value() && desc.counterResetSource == nullptr)))) {
        log = "GPUScene recordBuildHzb dispatch count does not match the View HZB mip chain";
        return makeError(Error::InvalidArgument);
    }
    for (const GPUSceneComputeDispatchDesc& dispatch : desc.dispatches) {
        if (dispatch.pushData == nullptr ||
            dispatch.pushDataSize == 0 ||
            (!desc.indirectDispatchArguments.has_value() &&
                (dispatch.groupCountX == 0 || dispatch.groupCountY == 0 || dispatch.groupCountZ == 0))) {
            log = "GPUScene recordBuildHzb received an invalid mip dispatch";
            return makeError(Error::InvalidArgument);
        }
    }

    const auto owned = viewGpuResources_.find(viewResourceKey(view));
    if (owned == viewGpuResources_.end()) { return makeError(Error::InvalidArgument); }
    Result<> result = ensureViewGpuDependency(commandBuffer, owned->second);
    if (!result) { return result; }
    result = host_->deferSubmission(commandBuffer, {},
        [this, resources = owned->second, view]() {
            const auto current = viewGpuResources_.find(viewResourceKey(view));
            if (current != viewGpuResources_.end() && current->second == resources) {
                scene_.invalidateViewGpuResources(view, true);
            }
        }).transform([](auto) {});
    if (!result) { return result; }
    host_->retire(std::static_pointer_cast<void>(owned->second));
    if (desc.singleDispatch) {
        constexpr SyncScope kComputeRW{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
        constexpr SyncScope kComputeWrite{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
        constexpr SyncScope kHzbRead{
            PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
            AccessBits::ShaderRead};
        if (!desc.indirectDispatchArguments.has_value()) {
            // Reset on the GPU for every direct build, including cancelled/repeated builds.
            const BufferBarrierDesc resetPre{
                .buffer = desc.counterBuffer,
                .before = kComputeWrite,
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            };
            if (auto commandResult = commandBuffer.synchronize({.buffers = {&resetPre, 1}}); !commandResult) { return commandResult; }
            auto sourceSlice = desc.counterResetSource->slice({0, sizeof(uint32_t)});
            if (!sourceSlice) { return makeError(sourceSlice.error()); }
            auto destinationSlice = desc.counterBuffer->slice({0, sizeof(uint32_t)});
            if (!destinationSlice) { return makeError(destinationSlice.error()); }
            if (auto commandResult = commandBuffer.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
            const BufferBarrierDesc dispatchPre[] = {
                {.buffer = writeBuffer, .before = kHzbRead, .after = kComputeRW},
                {.buffer = desc.counterBuffer, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite}, .after = kComputeRW},
            };
            if (auto commandResult = commandBuffer.synchronize({.buffers = {dispatchPre, 2}}); !commandResult) { return commandResult; }
        } else {
            // Indirect Late HZB follows a completed Early HZB SPD pass in the
            // same frame, which leaves counterBuffer[0] == 0 on completion.
            const BufferBarrierDesc dispatchPre[] = {
                {.buffer = writeBuffer, .before = kHzbRead, .after = kComputeRW},
                {.buffer = desc.counterBuffer, .before = kComputeWrite, .after = kComputeRW},
            };
            if (auto commandResult = commandBuffer.synchronize({.buffers = {dispatchPre, 2}}); !commandResult) { return commandResult; }
        }
        const GPUSceneComputeDispatchDesc& dispatch = desc.dispatches[0];
        if (auto commandResult = commandBuffer.bindBindlessHeap(*desc.bindlessHeap); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.pushBindlessData(dispatch.pushData, dispatch.pushDataSize); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution(desc.pipeline->execution()); !commandResult) { return commandResult; }
        if (desc.indirectDispatchArguments.has_value()) {
            if (auto commandResult = commandBuffer.dispatchIndirect(*desc.indirectDispatchArguments); !commandResult) { return commandResult; }
        } else {
            if (auto commandResult = commandBuffer.dispatch(dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ); !commandResult) { return commandResult; }
        }
        const BufferBarrierDesc dispatchPost{
            .buffer = writeBuffer,
            .before = kComputeWrite,
            .after = kHzbRead,
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&dispatchPost, 1}}); !commandResult) { return commandResult; }
        return {};
    }
    using namespace detail;
    using Access = RenderGraphResourceAccess;
    constexpr auto compute = RenderGraphPassKind::Compute;
    std::vector<GraphAccessResource> resources;
    std::vector<GraphAccessBinding> bindings;
    auto slice = writeBuffer->slice();
    if (!slice) { return makeError(slice.error()); }
    resources.push_back({.type = RenderGraphResourceType::Buffer, .state = ResourceState::General,
        .scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}});
    bindings.push_back({.buffer = std::move(*slice)});
    std::vector<GraphAccessPass> phases;
    for (size_t i = 0; i < desc.dispatches.size(); ++i) {
        auto& phase = phases.emplace_back();
        phase.uses.push_back(declaredGraphAccess(0, Access::BufferStorageReadWrite, compute));
    }
    phases.push_back({.uses = {declaredGraphAccess(0, Access::BufferShaderRead, RenderGraphPassKind::Unsafe)}});
    auto plan = buildGraphAccessPlan(resources, phases);
    if (!plan) { return makeError(plan.error()); }
    size_t phase = 0;
    if (auto commandResult = commandBuffer.bindBindlessHeap(*desc.bindlessHeap); !commandResult) { return commandResult; }
    for (const GPUSceneComputeDispatchDesc& dispatch : desc.dispatches) {
        result = recordGraphAccessBarriers(commandBuffer, plan->passes[phase++], bindings);
        if (!result) { return result; }
        if (auto commandResult = commandBuffer.pushBindlessData(dispatch.pushData, dispatch.pushDataSize); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.bindExecution(desc.pipeline->execution()); !commandResult) { return commandResult; }
        if (auto commandResult = commandBuffer.dispatch(dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ); !commandResult) { return commandResult; }
    }
    result = recordGraphAccessBarriers(commandBuffer, plan->passes[phase], bindings);
    if (!result) { return result; }
    return {};
}

} // namespace metallic::render
