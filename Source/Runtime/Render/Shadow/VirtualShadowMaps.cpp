#include "Runtime/Render/Shadow/VirtualShadowMapsInternal.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLODInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapPhysicalPoolInterop.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Debug/DebugHash.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <thread>
#include <unordered_set>
#include <vector>

namespace metallic::render {

using namespace virtual_shadow_map_detail;

namespace virtual_shadow_map_detail {

uint32_t hybridScratchPageCount(uint32_t physicalPages, uint32_t pageSize)
{
    // The remaining physical slots use the regular D32 path. A large virtual
    // shadow pool therefore does not require a second full-sized depth atlas.
    constexpr uint32_t kScratchBytes = 64u << 20;
    constexpr uint32_t kScratchTexels = kScratchBytes / sizeof(uint32_t);
    return std::min(physicalPages, kScratchTexels / (pageSize * pageSize));
}

uint32_t vsmVoxelSwScratchPageCount(uint32_t physicalPages, uint32_t pageSize)
{
    // Vulkan guarantees >= 128 MiB storage buffer range, accommodating up to 2048
    // 128x128 uint32 physical pages so 4K VSM budgets (1024-1536+) stay on the
    // Dual-Wave32 compute SW voxel DDA rasterizer instead of falling back to HW.
    constexpr uint32_t kVoxelSwScratchBytes = 128u << 20;
    constexpr uint32_t kVoxelSwScratchTexels = kVoxelSwScratchBytes / sizeof(uint32_t);
    return std::min(physicalPages, kVoxelSwScratchTexels / (pageSize * pageSize));
}

float dot(const Vector& a, const Vector& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Vector cross(const Vector& a, const Vector& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vector normalized(Vector value)
{
    const float length = std::sqrt(dot(value, value));
    for (auto& component : value) { component /= length; }
    return value;
}

bool validProjectionSettings(const VirtualShadowMapSettings& settings)
{
    return settings.pageSize != 0 && settings.pageSize <= 128 && !(settings.pageSize & (settings.pageSize - 1)) &&
        settings.virtualPagesPerAxis != 0 && settings.virtualPagesPerAxis <= 128 &&
        settings.clipmapCount != 0 && settings.clipmapCount <= 12 &&
        std::isfinite(settings.firstClipmapExtent) && settings.firstClipmapExtent > 0 &&
        std::isfinite(settings.shadowBias) && settings.shadowBias >= 0 &&
        std::isfinite(settings.normalBias) && settings.normalBias >= 0 && settings.normalBias <= 8 &&
        std::isfinite(settings.contactShadowLength) && settings.contactShadowLength >= 0 && settings.contactShadowLength <= 1 &&
        std::isfinite(settings.pcssMaxRadiusTexels) && settings.pcssMaxRadiusTexels >= 0 && settings.pcssMaxRadiusTexels <= 16 &&
        std::isfinite(settings.pcssMinRadiusTexels) && settings.pcssMinRadiusTexels >= 0 && settings.pcssMinRadiusTexels <= 8 &&
        std::isfinite(settings.pcssRadiusScale) && settings.pcssRadiusScale >= 0 && settings.pcssRadiusScale <= 16 &&
        std::isfinite(settings.pcssBlockerConeBias) && settings.pcssBlockerConeBias >= 0 && settings.pcssBlockerConeBias <= 4 &&
        settings.pcssBlockerSamples >= 4 && settings.pcssBlockerSamples <= 16 &&
        settings.pcssFilterSamples >= 4 && settings.pcssFilterSamples <= 16 &&
        std::isfinite(settings.resolutionLodBias) && settings.resolutionLodBias >= 0 &&
        std::isfinite(settings.shadowLODErrorTexels) && settings.shadowLODErrorTexels >= 0 &&
        std::isfinite(settings.shadowLODWorldErrorTexels) && settings.shadowLODWorldErrorTexels >= 0 &&
        std::isfinite(settings.shadowLODFineWorldErrorTexels) && settings.shadowLODFineWorldErrorTexels >= 0 &&
        std::isfinite(settings.shadowLODScreenRayLength) && settings.shadowLODScreenRayLength >= 0 &&
        settings.shadowLODScreenRayLength <= 1;
}

Result<> validateProjectionLight(const VirtualShadowMapLight& light, std::string& log)
{
    const bool directional = light.type == VirtualShadowMapLightType::Directional;
    const auto finite = [](const Vector& value) {
        return std::all_of(value.begin(), value.end(), [](float v) { return std::isfinite(v); });
    };
    if (uint32_t(light.type) > uint32_t(VirtualShadowMapLightType::PointFace) ||
        !std::isfinite(light.angularRadius) || light.angularRadius < 0 || light.angularRadius >= 1.5707963267948966f ||
        !std::isfinite(light.sourceRadius) || light.sourceRadius < 0 ||
        (light.type != VirtualShadowMapLightType::PointFace && (!finite(light.direction) || dot(light.direction, light.direction) < 1e-12f)) ||
        (!directional && (!finite(light.position) || !std::isfinite(light.range) || light.range < 0 ||
            !std::isfinite(light.nearPlane) || light.nearPlane <= 0)) ||
        (light.type == VirtualShadowMapLightType::PointFace && light.face >= 6)) {
        log += "Invalid VSM light projection.\n";
        return makeError(Error::InvalidArgument);
    }
    if (light.type == VirtualShadowMapLightType::Spot && (!std::isfinite(light.outerConeAngle) ||
        light.outerConeAngle <= 0 || light.outerConeAngle >= 1.5707963267948966f)) {
        log += "VSM spot projection requires an outer half-angle strictly between zero and pi/2.\n";
        return makeError(Error::Unsupported);
    }
    return {};
}

std::vector<ShadowProjection> makeProjections(const scene::Bounds& bounds, const ViewConstants& view,
    Vector direction, const VirtualShadowMapSettings& settings)
{
    const auto z = normalized(direction);
    Vector x{0, 0, -1};
    if (settings.continuousDirectionalBasis) {
        // Rotate the seed basis from world down to z. Resolve the exact antipode
        // with a half-turn about the seed X axis. The horizontal direction avoids
        // a division by 1 - z.y when approaching that pole.
        const double directionX = z[0], directionZ = z[2];
        const double horizontalLength = std::sqrt(directionX * directionX + directionZ * directionZ);
        if (horizontalLength > 0.0) {
            const double horizontalX = directionX / horizontalLength;
            const double horizontalZ = directionZ / horizontalLength;
            const double tilt = (1.0 + z[1]) * horizontalZ;
            x = normalized({float(horizontalX * tilt), -z[2], float(-1.0 + horizontalZ * tilt)});
        }
    } else {
        x = normalized(cross(std::abs(z[1]) < 0.95f ? Vector{0, 1, 0} : Vector{1, 0, 0}, z));
    }
    const auto y = cross(z, x);
    Vector low{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    Vector high{-low[0], -low[1], -low[2]};
    for (uint32_t corner = 0; corner < 8; ++corner) {
        const Vector position = bounds.valid ? Vector{corner & 1 ? bounds.max.x : bounds.min.x,
            corner & 2 ? bounds.max.y : bounds.min.y, corner & 4 ? bounds.max.z : bounds.min.z} : Vector{0, 0, 0};
        const Vector light{dot(x, position), dot(y, position), dot(z, position)};
        for (size_t axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], light[axis]); high[axis] = std::max(high[axis], light[axis]);
        }
    }
    const float margin = std::max(0.01f, settings.shadowBias * 2) +
        (settings.cacheEnabled ? std::max(high[2] - low[2], 1.f) * .25f : 0.f);
    low[2] -= margin; high[2] += margin;
    const float depthRange = std::max(high[2] - low[2], 0.01f);
    const Vector eye{view.current.eye[0], view.current.eye[1], view.current.eye[2]};
    const Vector eyeLight{dot(x, eye), dot(y, eye), dot(z, eye)};
    std::vector<ShadowProjection> result;
    for (uint32_t level = 0; level <= settings.clipmapCount; ++level) {
        const bool coarse = level == settings.clipmapCount;
        const uint32_t axis = coarse ? 1 : settings.virtualPagesPerAxis;
        const float extent = coarse ? std::max({(high[0] - low[0]) * .5f, (high[1] - low[1]) * .5f, 0.01f}) *
            (1.0f + 4.0f / settings.pageSize + (settings.cacheEnabled ? .25f : 0.f)) + margin : std::ldexp(settings.firstClipmapExtent, int(level));
        const float pageWorldSize = 2 * extent / axis;
        const float pageOriginX = coarse ? 0.f : std::floor(eyeLight[0] / pageWorldSize);
        const float pageOriginY = coarse ? 0.f : std::floor(eyeLight[1] / pageWorldSize);
        const float centerX = coarse ? (low[0] + high[0]) * .5f : pageOriginX * pageWorldSize;
        const float centerY = coarse ? (low[1] + high[1]) * .5f : pageOriginY * pageWorldSize;
        // Fine projection offsets share the canonical page grid used by the
        // rasterizer; avoid a world-size multiply/divide round trip.
        result.push_back({{x[0] / extent, x[1] / extent, x[2] / extent,
                coarse ? -centerX / extent : -pageOriginX * (2.f / axis)},
            {y[0] / extent, y[1] / extent, y[2] / extent,
                coarse ? -centerY / extent : -pageOriginY * (2.f / axis)},
            {-z[0] / depthRange, -z[1] / depthRange, -z[2] / depthRange, high[2] / depthRange},
            {0, 0, 0, 1},
            {extent, pageWorldSize / settings.pageSize, settings.shadowBias / depthRange, 0},
            {level * settings.virtualPagesPerAxis * settings.virtualPagesPerAxis, axis, level, coarse ? 1u : 0u},
            {pageOriginX, pageOriginY, 0, 0}});
    }
    return result;
}

std::pair<Vector, Vector> projectedBounds(const scene::Bounds& bounds, const ShadowProjection& projection)
{
    Vector low{FLT_MAX, FLT_MAX, FLT_MAX}, high{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    const std::array rows{projection.rowX, projection.rowY, projection.rowZ};
    float lowW = FLT_MAX, highW = -FLT_MAX;
    for (uint32_t corner = 0; corner < 8; ++corner) {
        const Vector p{corner & 1 ? bounds.max.x : bounds.min.x, corner & 2 ? bounds.max.y : bounds.min.y,
            corner & 4 ? bounds.max.z : bounds.min.z};
        const auto& w = projection.rowW;
        const float clipW = w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3];
        lowW = std::min(lowW, clipW); highW = std::max(highW, clipW);
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto& row = rows[axis];
            const float value = (row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3]) /
                (projection.metric[3] == 0 ? 1.f : std::max(clipW, projection.originNear[3]));
            low[axis] = std::min(low[axis], value); high[axis] = std::max(high[axis], value);
        }
    }
    if (projection.metric[3] != 0 && lowW <= projection.originNear[3]) {
        // A near-plane crossing can cover any part of this face after clipping.
        // A box entirely behind it contributes nothing to this face.
        return highW < projection.originNear[3] ? std::pair{Vector{2, 2, 2}, Vector{2, 2, 2}} :
            std::pair{Vector{-1, -1, 0}, Vector{1, 1, 1}};
    }
    return {low, high};
}

float localFarExtent(const scene::Bounds& bounds, const VirtualShadowMapLight& light)
{
    if (light.range > 0) { return light.range; }
    float distance = light.nearPlane;
    if (bounds.valid) {
        for (uint32_t corner = 0; corner < 8; ++corner) {
            const Vector delta{(corner & 1 ? bounds.max.x : bounds.min.x) - light.position[0],
                (corner & 2 ? bounds.max.y : bounds.min.y) - light.position[1],
                (corner & 4 ? bounds.max.z : bounds.min.z) - light.position[2]};
            distance = std::max(distance, std::sqrt(dot(delta, delta)));
        }
    }
    return distance;
}

bool useDistantLightSinglePage(const ViewConstants& view, const VirtualShadowMapLight& light,
    const VirtualShadowMapSettings& settings)
{
    if (!settings.distantLightSinglePage || light.type == VirtualShadowMapLightType::Directional || light.range == 0.f) {
        return false;
    }
    // A narrow spot cone needs more shadow texels per unit of world space.
    const float maxRadius = float(settings.pageSize) * (light.type == VirtualShadowMapLightType::Spot ?
        std::min(1.f, std::tan(light.outerConeAngle)) : 1.f);
    const auto& camera = view.current;
    if (camera.upProjection[3] != 0.f) {
        return light.range * camera.viewport[2] <= maxRadius * camera.clipOrtho[2];
    }
    const Vector delta{light.position[0] - camera.eye[0], light.position[1] - camera.eye[1], light.position[2] - camera.eye[2]};
    const Vector forward = normalized({camera.center[0] - camera.eye[0], camera.center[1] - camera.eye[1],
        camera.center[2] - camera.eye[2]});
    const float depth = dot(delta, forward);
    const float nearest = depth - light.range;
    if (nearest <= camera.clipOrtho[0]) { return false; }
    // Bound the radius along either image axis. Off-axis spheres can have
    // larger projected extents than an on-axis sphere at the same view depth.
    const float offAxisScale = std::sqrt(dot(delta, delta)) / depth;
    const float screenRadius = light.range / nearest * offAxisScale * camera.viewport[2] /
        (2.f * std::tan(camera.viewport[3] * .5f));
    return screenRadius <= maxRadius;
}

std::vector<ShadowProjection> makeLocalProjections(const VirtualShadowMapLight& light,
    float farPlane, const VirtualShadowMapSettings& settings)
{
    Vector x, y, z;
    if (light.type == VirtualShadowMapLightType::PointFace) {
        constexpr std::array<Vector, 6> forward{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
        constexpr std::array<Vector, 6> right{{{0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {-1, 0, 0}}};
        z = forward[light.face]; x = right[light.face]; y = cross(z, x);
    } else {
        z = normalized(light.direction);
        x = normalized(cross(std::abs(z[1]) < .95f ? Vector{0, 1, 0} : Vector{1, 0, 0}, z));
        y = cross(z, x);
    }
    const float tangent = light.type == VirtualShadowMapLightType::PointFace ? 1.f : std::tan(light.outerConeAngle);
    const float depthScale = -light.nearPlane / (farPlane - light.nearPlane);
    const float depthOffset = light.nearPlane * farPlane / (farPlane - light.nearPlane);
    std::vector<ShadowProjection> result;
    for (uint32_t level = 0; level <= settings.clipmapCount; ++level) {
        const bool coarse = level == settings.clipmapCount;
        const uint32_t axis = coarse ? 1u : std::max(1u, settings.virtualPagesPerAxis >> level);
        result.push_back({{x[0] / tangent, x[1] / tangent, x[2] / tangent, -dot(x, light.position) / tangent},
            {y[0] / tangent, y[1] / tangent, y[2] / tangent, -dot(y, light.position) / tangent},
            {z[0] * depthScale, z[1] * depthScale, z[2] * depthScale, depthOffset - depthScale * dot(z, light.position)},
            {z[0], z[1], z[2], -dot(z, light.position)},
            {tangent, 0, settings.shadowBias, float(light.type)},
            {level * settings.virtualPagesPerAxis * settings.virtualPagesPerAxis, axis, level, coarse ? 1u : 0u},
            {light.position[0], light.position[1], light.position[2], light.nearPlane}});
    }
    return result;
}

bool compatibleLight(const VirtualShadowMapLight& a, const VirtualShadowMapLight& b)
{
    if (a.type != b.type || a.enabled != b.enabled) { return false; }
    if (a.type == VirtualShadowMapLightType::Directional) { return a.direction == b.direction; }
    return a.position == b.position && a.range == b.range && a.nearPlane == b.nearPlane &&
        (a.type == VirtualShadowMapLightType::PointFace ? a.face == b.face :
            a.direction == b.direction && a.outerConeAngle == b.outerConeAngle);
}

bool compatibleSettings(const VirtualShadowMapSettings& a, const VirtualShadowMapSettings& b)
{
    return a.pageSize == b.pageSize && a.virtualPagesPerAxis == b.virtualPagesPerAxis &&
        a.clipmapCount == b.clipmapCount && a.physicalPageCount == b.physicalPageCount &&
        a.firstClipmapExtent == b.firstClipmapExtent && a.continuousDirectionalBasis == b.continuousDirectionalBasis &&
        a.shadowBias == b.shadowBias && a.enabled == b.enabled &&
        a.clusterHybridRaster == b.clusterHybridRaster && a.twoPassHZB == b.twoPassHZB &&
        a.hierarchyHZB == b.hierarchyHZB && a.packedHardwareClip == b.packedHardwareClip &&
        a.streamCandidateCache == b.streamCandidateCache && a.minInstanceTexels == b.minInstanceTexels;
}

void setGridJobs(VirtualShadowMapProjectionGrid& grid, uint32_t slot, uint32_t first, uint32_t count)
{
    grid.jobs[slot] = {first, count};
    if (slot >= 2u) {
        const uint32_t local = slot - 2u;
        auto& mask = local < 32u ? grid.admittedLow : grid.admittedHigh;
        mask |= 1u << (local & 31u);
        grid.localJobCount += count;
    }
}

Result<> bindGridBuffer(ResourceRegistry& registry, std::vector<ResourceLease>& leases, Buffer& buffer, uint32_t& index)
{
    auto lease = registry.storageBuffer(buffer);
    if (!lease) { return std::unexpected(lease.error()); }
    index = lease->shaderIndex();
    leases.push_back(*lease);
    return {};
}

Result<> bindLightGrid(ResourceRegistry& registry, std::vector<ResourceLease>& leases,
    const ClusterLightGridSnapshot& snapshot, VirtualShadowMapProjectionGrid& grid)
{
    if (auto r = bindGridBuffer(registry, leases, *snapshot.parameters, grid.parameters); !r) { return r; }
    if (auto r = bindGridBuffer(registry, leases, *snapshot.cells, grid.cells); !r) { return r; }
    if (auto r = bindGridBuffer(registry, leases, *snapshot.lightIndices, grid.lightIndices); !r) { return r; }
    return bindGridBuffer(registry, leases, *snapshot.candidates, grid.candidates);
}

} // namespace virtual_shadow_map_detail

VirtualShadowMaps::VirtualShadowMaps() = default;

VirtualShadowMapPhysicalPool::VirtualShadowMapPhysicalPool() = default;
VirtualShadowMapPhysicalPool::~VirtualShadowMapPhysicalPool() = default;
VirtualShadowMapPhysicalPool::VirtualShadowMapPhysicalPool(VirtualShadowMapPhysicalPool&&) noexcept = default;
VirtualShadowMapPhysicalPool& VirtualShadowMapPhysicalPool::operator=(VirtualShadowMapPhysicalPool&&) noexcept = default;

struct VirtualShadowMapPressureFeedback::Slot
{
    std::shared_ptr<Buffer> fineDemand;
    std::shared_ptr<SubmissionTransaction> submission;
    GPUCompletionPoint completion;
    VirtualShadowMapPressureSample sample;
};

struct VirtualShadowMapRasterFeedback::Slot
{
    std::unique_ptr<TimestampQueryPool> queries;
    std::shared_ptr<SubmissionTransaction> submission;
    GPUCompletionPoint completion;
    uint64_t sequence = 0;
    uint32_t queryCount = 0, written = 0;
    float appliedBias = 0;
};

Result<> VirtualShadowMapRasterFeedback::prepare(Device& device, CommandBuffer& commands, uint32_t rangeCount, float appliedBias)
{
    auto* frame = RenderFrameContext::from(commands);
    assert(frame && frame->recording() && rangeCount != 0);
    const uint32_t queryCount = rangeCount * 2u;
    const auto available = std::ranges::find_if(slots_, [&](const auto& slot) {
        return !slot->submission || (slot->completion.isComplete() &&
            (slot->submission->cancelled() || slot->sequence <= consumedSequence_));
    });
    const auto slot = available == slots_.end() ? slots_.emplace_back(std::make_shared<Slot>()) : *available;
    if (!slot->queries || slot->queries->desc().queryCount < queryCount) {
        auto queries = device.createTimestampQueryPool(*device.getQueue(QueueType::Graphics), {.queryCount = queryCount});
        if (!queries) { return std::unexpected(queries.error()); }
        slot->queries = std::move(*queries);
    }
    auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    if (auto r = commands.retainResource(slot); !r) { return r; }
    if (auto r = commands.addSubmissionTransaction(transaction); !r) { return r; }
    slot->submission = std::move(transaction);
    slot->completion = frame->completion();
    slot->sequence = 0;
    slot->written = 0;
    slot->queryCount = queryCount;
    slot->appliedBias = appliedBias;
    recording_ = slot;
    return commands.resetTimestampQueries(*slot->queries, 0, queryCount);
}

Result<> VirtualShadowMapRasterFeedback::timestamp(CommandBuffer& commands)
{
    assert(recording_ && recording_->written < recording_->queryCount);
    auto& slot = *recording_;
    // Both timestamps wait for prior commands to finish, excluding the Build
    // that precedes each raster interval on the sequential path.
    if (auto r = commands.writeTimestamp(*slot.queries, slot.written, PipelineStageBits::BottomOfPipe); !r) { return r; }
    if (++slot.written == slot.queryCount) { slot.sequence = nextSequence_++; }
    return {};
}

Result<std::optional<VirtualShadowMapRasterSample>> VirtualShadowMapRasterFeedback::poll()
{
    Slot* newest = nullptr;
    uint64_t sequence = consumedSequence_;
    for (const auto& slot : slots_) {
        if (slot->sequence > sequence && slot->submission->resolved() && !slot->submission->cancelled() &&
            slot->completion.isSubmitted() && slot->completion.isComplete()) {
            newest = slot.get();
            sequence = slot->sequence;
        }
    }
    if (!newest) { return std::nullopt; }

    std::vector<TimestampQueryResult> results(newest->queryCount);
    if (auto r = newest->queries->readResults(0, results); !r) { return std::unexpected(r.error()); }
    consumedSequence_ = sequence;
    double milliseconds = 0;
    for (size_t i = 0; i < results.size(); i += 2) {
        const auto& begin = results[i];
        const auto& end = results[i + 1];
        if (!begin.available || !end.available) { return std::nullopt; }
        milliseconds += newest->queries->durationMilliseconds(begin.value, end.value);
    }
    return VirtualShadowMapRasterSample{float(milliseconds), newest->appliedBias};
}

Result<> VirtualShadowMapPressureFeedback::record(Device& device, CommandBuffer& commands,
    std::span<const VirtualShadowMapResult> faces, uint32_t capacity, float appliedBias,
    const VirtualShadowMapPhysicalPool* pool, bool motionBiased)
{
    auto* frame = RenderFrameContext::from(commands);
    if (!frame || !frame->recording()) { return makeError(Error::InvalidArgument); }
    Buffer* source = nullptr;
    uint64_t offset = 0;
    if (!faces.empty()) {
        if (pool) {
            if (!pool->impl_ || !pool->impl_->pending) { return makeError(Error::InvalidArgument); }
            const auto& allocation = pool->impl_->pending;
            if (allocation->faceCount != faces.size() || allocation->storage->capacity != capacity) {
                return makeError(Error::InvalidArgument);
            }
            source = allocation->metadata.get();
            offset = (1u + faces.size() + capacity * 2u) * 16u;
            if (auto r = commands.retainResource(allocation); !r) { return r; }
        } else {
            if (faces.size() != 1 || !faces.front().statistics) { return makeError(Error::InvalidArgument); }
            source = faces.front().statistics; // statistics[0] counts all unique requested fine pages.
            if (auto r = commands.retainResource(faces.front().resourceOwner); !r) { return r; }
        }
    }

    // A cancelled tail can share a frame completion with a submitted prefix.
    // Reuse the host buffer only after every accepted use has finished.
    auto available = std::ranges::find_if(slots_, [&](const auto& slot) {
        return !slot->submission || (slot->completion.isComplete() &&
            (slot->submission->cancelled() || slot->sample.sequence <= consumedSequence_));
    });
    const auto slot = available == slots_.end() ? slots_.emplace_back(std::make_shared<Slot>()) : *available;
    if (source && !slot->fineDemand) {
        auto buffer = device.createBuffer({.size = sizeof(uint32_t), .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
        if (!buffer) { return std::unexpected(buffer.error()); }
        slot->fineDemand = std::move(*buffer);
    }
    auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    if (auto r = commands.retainResource(slot); !r) { return r; }
    if (auto r = commands.addSubmissionTransaction(transaction); !r) { return r; }
    slot->submission = std::move(transaction);
    slot->completion = frame->completion();
    // The slot stays in flight even if recording the copy fails partway.
    slot->sample = {};
    if (source) {
        const BufferRange range{offset, sizeof(uint32_t)};
        auto from = source->slice(range);
        if (!from) { return std::unexpected(from.error()); }
        auto to = slot->fineDemand->slice();
        if (!to) { return std::unexpected(to.error()); }
        const BufferBarrierDesc before{.buffer = source,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = range};
        if (auto r = commands.synchronize({.buffers = {&before, 1}}); !r) { return r; }
        if (auto r = commands.copyBuffer(*from, *to); !r) { return r; }
        const BufferBarrierDesc after[]{
            {.buffer = source, .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}, .range = range},
            {.buffer = slot->fineDemand.get(), .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}}};
        if (auto r = commands.synchronize({.buffers = after}); !r) { return r; }
    }
    slot->sample = {nextSequence_++, frame->frameIndex(), uint32_t(faces.size()), capacity, appliedBias, motionBiased};
    return {};
}

Result<std::optional<VirtualShadowMapPressureSample>> VirtualShadowMapPressureFeedback::poll()
{
    Slot* newest = nullptr;
    uint64_t sequence = consumedSequence_;
    for (const auto& slot : slots_) {
        if (slot->sample.sequence > sequence && slot->submission && slot->submission->resolved() &&
            !slot->submission->cancelled() && slot->completion.isSubmitted() && slot->completion.isComplete()) {
            newest = slot.get();
            sequence = slot->sample.sequence;
        }
    }
    if (!newest) { return std::optional<VirtualShadowMapPressureSample>{}; }
    auto sample = newest->sample;
    if (sample.requestedPages != 0) {
        auto* fine = static_cast<const uint32_t*>(newest->fineDemand->map());
        if (!fine) { return makeError(Error::Failure); }
        newest->fineDemand->invalidate();
        sample.requestedPages += *fine;
        newest->fineDemand->unmap();
    }
    consumedSequence_ = sequence;
    return std::optional{sample};
}

Result<std::vector<VirtualShadowMapLODProjection>> VirtualShadowMaps::makeShadowLODProjections(
    const scene::Bounds& bounds, const ViewConstants& view, const VirtualShadowMapLight& light,
    const VirtualShadowMapSettings& settings, std::string& log)
{
    if (!validProjectionSettings(settings)) {
        log += "Invalid VSM shadow LOD projection settings.\n";
        return makeError(Error::InvalidArgument);
    }
    if (auto valid = validateProjectionLight(light, log); !valid) { return std::unexpected(valid.error()); }
    if (!light.enabled || !settings.enabled) { return std::vector<VirtualShadowMapLODProjection>{}; }
    const bool directional = light.type == VirtualShadowMapLightType::Directional;
    auto faceSettings = settings;
    if (useDistantLightSinglePage(view, light, settings)) { faceSettings.clipmapCount = 0; }
    // Only X/Y/W are consumed by LOD; local far depth does not affect them.
    auto projections = directional ? makeProjections(bounds, view, light.direction, settings) :
        makeLocalProjections(light, light.nearPlane * 2, faceSettings);
    if (directional && bounds.valid) {
        auto& coarse = projections.back();
        const auto [low, high] = projectedBounds(bounds, coarse);
        const float minimumExtent = std::max(.01f, .5f * coarse.metric[0] *
            std::max(high[0] - low[0], high[1] - low[1]));
        // A reused coarse cache may have a smaller padded domain than a newly
        // constructed projection. Every valid cache contains these full bounds;
        // their unpadded extent conservatively bounds its texel density.
        const float scale = coarse.metric[0] / minimumExtent;
        for (auto& component : coarse.rowX) { component *= scale; }
        for (auto& component : coarse.rowY) { component *= scale; }
    }
    std::vector<VirtualShadowMapLODProjection> result;
    result.reserve(projections.size());
    for (const auto& projection : projections) {
        result.push_back({projection.rowX, projection.rowY, projection.rowW,
            projection.page[1] * settings.pageSize, directional ? 0.f : light.nearPlane});
    }
    return result;
}
VirtualShadowMaps::~VirtualShadowMaps() = default;

bool VirtualShadowMaps::resolvePendingCache()
{
    if (!pending_) { return false; }
    if (pending_->submission->cancelled() || pending_->completion.isCancelled()) {
        pending_.reset();
        return true;
    }
    if (pending_->submission->resolved() && pending_->completion.isSubmitted()) {
        cache_ = std::move(pending_);
    }
    return false;
}

bool VirtualShadowMaps::retainInactiveCache(uint64_t frameIndex, uint32_t maxAge)
{
    resolvePendingCache();
    if (!pending_ && (!cache_ || cache_->physicalPoolStorage.expired() || frameIndex - cache_->recordedFrame > maxAge)) {
        return false;
    }
    state_.reset();
    pool_.reset();
    return true;
}

Result<VirtualShadowMapResult> VirtualShadowMaps::record(Device& device, CommandBuffer& commands,
    TextureView& depth, const ViewConstants& view, const GPUCelestialLight& sun,
    const VirtualShadowMapCasterResources& casters, std::span<const scene::RenderMaterial> materials,
    std::span<TextureView* const> alphaTextures, const VirtualShadowMapSettings& settings, std::string& log, bool deferProjection,
    const VirtualShadowMapProjectionTarget* output, CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapReceiverResources* receiver, VirtualShadowMapRasterFeedback* rasterFeedback)
{
    CPUProfileScope total(profiler, "VSM sun record");
    VirtualShadowMapLight light;
    light.enabled = (sun.flags & (kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow)) ==
        (kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow);
    if (light.enabled) { light.direction = {sun.direction[0], sun.direction[1], sun.direction[2]}; }
    light.angularRadius = sun.angularRadius;
    return record(device, commands, depth, view, light, casters, materials, alphaTextures, settings, log, deferProjection,
        output, profiler, gpuProfiler, receiver, rasterFeedback);
}

Result<VirtualShadowMapResult> VirtualShadowMaps::record(Device& device, CommandBuffer& commands,
    TextureView& depth, const ViewConstants& view, const VirtualShadowMapLight& inputLight,
    const VirtualShadowMapCasterResources& casters, std::span<const scene::RenderMaterial> materials,
    std::span<TextureView* const> alphaTextures, const VirtualShadowMapSettings& settings, std::string& log, bool deferProjection,
    const VirtualShadowMapProjectionTarget* output, CPUProfileRecorder* profiler, RenderGraphExecutionContext* gpuProfiler,
    const VirtualShadowMapReceiverResources* receiver, VirtualShadowMapRasterFeedback* rasterFeedback)
{
    return recordInternal(device, commands, depth, view, inputLight, casters, materials, alphaTextures,
        settings, log, deferProjection, output, profiler, gpuProfiler, receiver, nullptr, 0, nullptr, rasterFeedback, false);
}


VirtualShadowMapMemoryUsage VirtualShadowMaps::memoryUsage() const
{
    VirtualShadowMapMemoryUsage usage;
    std::unordered_set<const Texture*> textures;
    std::unordered_set<const Buffer*> buffers;
    const auto addAtlas = [&](const Texture* texture, uint32_t pageSize, bool staticLayer = false) {
        if (texture && textures.insert(texture).second) {
            const auto& desc = texture->desc();
            usage.atlasBytes += uint64_t(desc.width) * desc.height * 4;
            if (staticLayer) { usage.staticAtlasBytes += uint64_t(desc.width) * desc.height * 4; }
            usage.allocatedAtlasPages += uint64_t(desc.width / pageSize) * (desc.height / pageSize);
        }
    };
    const auto addBuffer = [&](const Buffer* buffer) {
        if (buffer && buffers.insert(buffer).second) { usage.bufferBytes += buffer->desc().size; }
    };
    const auto addCache = [&](const std::shared_ptr<Cache>& cache) {
        if (cache) {
            if (cache->poolSerial == 0) {
                addAtlas(cache->atlas->texture.get(), cache->settings.pageSize);
                if (cache->staticAtlas) { addAtlas(cache->staticAtlas->texture.get(), cache->settings.pageSize, true); }
                addBuffer(cache->staticHZB.get());
            }
            addBuffer(cache->pages.get());
            addBuffer(cache->lodSelection.get());
        }
    };
    addCache(cache_);
    addCache(pending_);
    if (state_) {
        if (!state_->resources->physicalPoolStorage) {
            addAtlas(state_->resources->textures[0].get(), state_->push.pageSize);
            if (state_->resources->staticAtlas) { addAtlas(state_->resources->staticAtlas->texture.get(), state_->push.pageSize, true); }
            addBuffer(state_->resources->staticHZB.get());
            addBuffer(state_->resources->hybridDepth.get());
            addBuffer(state_->resources->rasterHZB.get());
            addBuffer(state_->resources->swVoxelDepth.get());
            addBuffer(state_->resources->swVoxelBin1x1.get());
            addBuffer(state_->resources->swVoxelBinMulti.get());
            addBuffer(state_->resources->swVoxelViewBases.get());
        }
        addBuffer(state_->resources->swVoxelTouchedPages.get());
        addBuffer(state_->resources->swVoxelIndirect.get());
        addBuffer(state_->resources->cacheDiagnostics.get());
        addBuffer(state_->resources->coarseRasterQueue.get());
        addBuffer(state_->resources->hierarchyHZBQueue.get());
        addBuffer(state_->resources->lodContext.get());
        addBuffer(state_->resources->lodGroupStates.get());
        addBuffer(state_->resources->lodSelection.get());
        addBuffer(state_->resources->lodChanges.get());
        addBuffer(state_->resources->lodStatistics.get());
        addBuffer(state_->resources->staticHZBJobs.get());
        addBuffer(state_->resources->clusterVisibility.get());
        for (const auto& layer : state_->resources->casterLayers) {
            if (!layer) { continue; }
            for (const auto& buffer : layer->buffers) { addBuffer(buffer.get()); }
        }
        for (size_t index = 1; index < state_->resources->textures.size(); ++index) {
            if (const auto& texture = state_->resources->textures[index]; texture && textures.insert(texture.get()).second) {
                const auto& desc = texture->desc();
                usage.privateOutputBytes += uint64_t(desc.width) * desc.height * (index == 1 ? 1 : 4);
            }
        }
        for (const auto& buffer : state_->resources->buffers) { addBuffer(buffer.get()); }
        addBuffer(state_->resources->pointFaces.get());
        addBuffer(state_->resources->projectionJobs.get());
        addBuffer(state_->resources->projectionGrid.get());
        addBuffer(state_->resources->receiverGeometry.get());
        addCache(state_->previous);
        addCache(state_->next);
    }
    if (pool_) {
        for (const auto& slot : pool_->buffers) {
            for (const auto& entry : slot) { addBuffer(entry.buffer.get()); }
        }
        for (size_t slot = 0; slot < pool_->textures.size(); ++slot) {
            for (const auto& entry : pool_->textures[slot]) {
                const auto* texture = entry.resource.texture.get();
                if (slot == 0 || slot == 3) { addAtlas(texture, entry.pageSize, slot == 3); }
                else if (textures.insert(texture).second) {
                    const auto& desc = texture->desc();
                    usage.privateOutputBytes += uint64_t(desc.width) * desc.height * (slot == 1 ? 1 : 4);
                }
            }
        }
    }
    return usage;
}

VirtualShadowMapResourcePoolStats VirtualShadowMaps::resourcePoolStats() const
{
    if (!pool_) { return {}; }
    auto stats = pool_->stats;
    for (const auto& slot : pool_->buffers) {
        for (const auto& entry : slot) {
            ++stats.retainedBuffers;
            stats.retainedBufferBytes += entry.buffer->desc().size;
        }
    }
    for (const auto& slot : pool_->textures) {
        for (const auto& entry : slot) {
            ++stats.retainedTextures;
            const auto& desc = entry.resource.texture->desc();
            stats.retainedTextureBytes += uint64_t(desc.width) * desc.height * (desc.format == Format::R8Unorm ? 1 : 4);
        }
    }
    return stats;
}

} // namespace metallic::render
