#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/SceneLighting.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <unordered_map>

namespace metallic::render::builtin_pass {
namespace {

template <typename T>
bool gpuDrivenPreviewEqualVectorBytes(
    const std::vector<T>& left,
    const std::vector<T>& right)
{
    return left.size() == right.size() &&
        (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(T)) == 0);
}

} // namespace

float radicalInverse(uint64_t index, uint32_t base)
{
    float result = 0.0f;
    float factor = 1.0f / static_cast<float>(base);
    while (index != 0) {
        result += static_cast<float>(index % base) * factor;
        index /= base;
        factor /= static_cast<float>(base);
    }
    return result;
}

std::array<float, 2> dlssTemporalJitter(uint64_t frameIndex)
{
    const uint64_t sequenceIndex = frameIndex % 1024u + 1u;
    return {
        radicalInverse(sequenceIndex, 2u) - 0.5f,
        radicalInverse(sequenceIndex, 3u) - 0.5f,
    };
}

int32_t computeSceneHdrPreExposureExponent(const RenderWorld* world, const scene::Scene* runtimeScene)
{
    const scene::LightingSettings fallbackLighting{};
    const scene::LightingSettings& lighting = world != nullptr
        ? world->lighting()
        : (runtimeScene != nullptr ? runtimeScene->authoredLighting() : fallbackLighting);

    // Match AutoExposure's physical luminance convention (Lmax = 2^EV100 cd/m^2,
    // exposure = 2^(compensation - EV100)). Quantizing to an integer power of two
    // eliminates mantissa rounding loss across FP16/FP32 scaling and stays constant
    // across small lighting variations so temporal history remains stable.
    float targetEV100 = lighting.exposureEV100;
    if (lighting.autoExposure.enabled) {
        const float sunIrradianceMax = world != nullptr ? world->sunIrradianceMax() : 0.0f;
        if (std::isfinite(sunIrradianceMax) && sunIrradianceMax > 1e-6f) {
            constexpr float kInvPi = 0.3183098861837907f;
            targetEV100 = std::log2(sunIrradianceMax * kInvPi);
        }
        targetEV100 = std::clamp(targetEV100, lighting.autoExposure.minEV100, lighting.autoExposure.maxEV100);
    }
    const float compensation = std::isfinite(lighting.autoExposure.compensation)
        ? lighting.autoExposure.compensation : 0.0f;
    // Clamp exponent to [-19, +16] -> preExposure in [2^-19 (~1.9e-6), 2^16 (65536)],
    // strictly inside AutoExposure's [1e-6, 65536] sourceExposure bounds.
    const float rawExponent = std::isfinite(targetEV100) ? (compensation - targetEV100) : 0.0f;
    return static_cast<int32_t>(std::clamp(std::round(rawExponent), -19.0f, 16.0f));
}

float computeSceneHdrPreExposure(const RenderWorld* world, const scene::Scene* runtimeScene)
{
    return std::exp2(static_cast<float>(computeSceneHdrPreExposureExponent(world, runtimeScene)));
}

RenderGraphRuntimeSetting runtimeBoolSetting(
    std::string key,
    std::string label,
    bool defaultValue,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Bool,
        .defaultValue = defaultValue,
        .invalidateHistory = invalidateHistory,
    };
}

RenderGraphRuntimeSetting runtimeIntSetting(
    std::string key,
    std::string label,
    int32_t defaultValue,
    int32_t minValue,
    int32_t maxValue,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Int,
        .defaultValue = defaultValue,
        .minValue = minValue,
        .maxValue = maxValue,
        .invalidateHistory = invalidateHistory,
    };
}

RenderGraphRuntimeSetting runtimeFloatSetting(
    std::string key,
    std::string label,
    float defaultValue,
    float minValue,
    float maxValue,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Float,
        .defaultValue = defaultValue,
        .minValue = minValue,
        .maxValue = maxValue,
        .invalidateHistory = invalidateHistory,
    };
}

RenderGraphRuntimeSetting runtimeFloat3Setting(
    std::string key,
    std::string label,
    const std::array<float, 3>& defaultValue,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Float3,
        .defaultValue = RenderGraphProperties::array({defaultValue[0], defaultValue[1], defaultValue[2]}),
        .invalidateHistory = invalidateHistory,
    };
}

RenderGraphRuntimeSetting runtimeColor4Setting(
    std::string key,
    std::string label,
    const std::array<float, 4>& defaultValue,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Color4,
        .defaultValue = RenderGraphProperties::array({defaultValue[0], defaultValue[1], defaultValue[2], defaultValue[3]}),
        .minValue = RenderGraphProperties::array({0.0f, 0.0f, 0.0f, 0.0f}),
        .maxValue = RenderGraphProperties::array({1.0f, 1.0f, 1.0f, 1.0f}),
        .invalidateHistory = invalidateHistory,
    };
}

RenderGraphRuntimeSetting runtimeEnumSetting(
    std::string key,
    std::string label,
    std::string defaultValue,
    std::initializer_list<std::pair<std::string_view, std::string_view>> options,
    bool invalidateHistory,
    bool rebuildGraph)
{
    RenderGraphRuntimeSetting setting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::Enum,
        .defaultValue = std::move(defaultValue),
        .invalidateHistory = invalidateHistory,
        .rebuildGraph = rebuildGraph,
    };
    setting.options.reserve(options.size());
    for (const auto& [optionLabel, optionValue] : options) {
        setting.options.push_back(RenderGraphRuntimeSettingOption{
            .label = std::string(optionLabel),
            .value = std::string(optionValue),
        });
    }
    return setting;
}

RenderGraphRuntimeSetting runtimeActionCounterSetting(
    std::string key,
    std::string label,
    bool invalidateHistory)
{
    return RenderGraphRuntimeSetting{
        .key = std::move(key),
        .label = std::move(label),
        .type = RenderGraphRuntimeSettingType::ActionCounter,
        .defaultValue = 0,
        .minValue = 0,
        .maxValue = std::numeric_limits<int32_t>::max(),
        .invalidateHistory = invalidateHistory,
    };
}

void appendCameraRuntimeSettings(
    std::vector<RenderGraphRuntimeSetting>& settings,
    const std::array<float, 3>& eye,
    const std::array<float, 3>& center,
    float fovDegrees,
    bool invalidateHistory)
{
    settings.push_back(runtimeFloat3Setting("camera.eye", "Eye", eye, invalidateHistory));
    settings.push_back(runtimeFloat3Setting("camera.center", "Center", center, invalidateHistory));
    settings.push_back(runtimeFloat3Setting("camera.up", "Up", {0.0f, 1.0f, 0.0f}, invalidateHistory));
    settings.push_back(runtimeFloatSetting("camera.fovDegrees", "FOV", fovDegrees, 1.0f, 179.0f, invalidateHistory));
}

std::vector<SceneGPUTransform> buildSceneGpuTransforms(const scene::Scene& loadedScene)
{
    std::vector<SceneGPUTransform> transforms(loadedScene.renderNodes().size());
    for (size_t index = 0; index < loadedScene.renderNodes().size(); ++index) {
        std::memcpy(
            transforms[index].world,
            loadedScene.renderNodes()[index].worldMatrix.a,
            sizeof(transforms[index].world));
    }
    return transforms;
}

uint64_t gpuDrivenPreviewGeometryKey(
    const scene::RenderPrimitive& primitive,
    uint32_t renderPrimitiveIndex)
{
    if (primitive.meshIndex >= 0 && primitive.primitiveIndex >= 0) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(primitive.meshIndex)) << 32u) |
            static_cast<uint32_t>(primitive.primitiveIndex);
    }
    return (1ull << 63u) | renderPrimitiveIndex;
}

bool gpuDrivenPreviewMatchingGeometryPayload(
    const scene::RenderPrimitive& left,
    const scene::RenderPrimitive& right)
{
    return left.mode == right.mode &&
        left.vertexCount == right.vertexCount &&
        left.indexCount == right.indexCount &&
        left.triangleCount == right.triangleCount &&
        left.localBounds.valid == right.localBounds.valid &&
        std::memcmp(&left.localBounds.min, &right.localBounds.min, sizeof(left.localBounds.min)) == 0 &&
        std::memcmp(&left.localBounds.max, &right.localBounds.max, sizeof(left.localBounds.max)) == 0 &&
        left.hasAuthoredNormals == right.hasAuthoredNormals &&
        left.hasAuthoredTangents == right.hasAuthoredTangents &&
        gpuDrivenPreviewEqualVectorBytes(left.positions, right.positions) &&
        gpuDrivenPreviewEqualVectorBytes(left.normals, right.normals) &&
        gpuDrivenPreviewEqualVectorBytes(left.tangents, right.tangents) &&
        gpuDrivenPreviewEqualVectorBytes(left.texcoords0, right.texcoords0) &&
        gpuDrivenPreviewEqualVectorBytes(left.indices, right.indices) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletClusters, right.meshletClusters) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletVertices, right.meshletVertices) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletTriangles, right.meshletTriangles) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletLodLevels, right.meshletLodLevels) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletLodGroups, right.meshletLodGroups) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletLodClusters, right.meshletLodClusters) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletLodVertices, right.meshletLodVertices) &&
        gpuDrivenPreviewEqualVectorBytes(left.meshletLodTriangles, right.meshletLodTriangles);
}

GPUDrivenPreviewGeometryDedupPlan buildGPUDrivenPreviewGeometryDedupPlan(
    std::span<const GPUDrivenPreviewGeometrySource> sources)
{
    struct Candidate {
        const scene::RenderPrimitive* primitive = nullptr;
        uint32_t geometryIndex = 0;
    };

    GPUDrivenPreviewGeometryDedupPlan result;
    result.geometryIndices.resize(sources.size(), UINT32_MAX);
    std::unordered_map<uint64_t, std::vector<Candidate>> candidatesByKey;
    for (size_t sourceIndex = 0; sourceIndex < sources.size(); ++sourceIndex) {
        const GPUDrivenPreviewGeometrySource& source = sources[sourceIndex];
        if (source.primitive == nullptr) {
            continue;
        }
        const uint64_t key = gpuDrivenPreviewGeometryKey(
            *source.primitive,
            source.renderPrimitiveIndex);
        std::vector<Candidate>& candidates = candidatesByKey[key];
        for (const Candidate& candidate : candidates) {
            if (gpuDrivenPreviewMatchingGeometryPayload(*candidate.primitive, *source.primitive)) {
                result.geometryIndices[sourceIndex] = candidate.geometryIndex;
                break;
            }
        }
        if (result.geometryIndices[sourceIndex] != UINT32_MAX) {
            continue;
        }
        if (!candidates.empty()) {
            ++result.conflictingPayloadCount;
        }
        const uint32_t geometryIndex = result.geometryCount++;
        candidates.push_back(Candidate{
            .primitive = source.primitive,
            .geometryIndex = geometryIndex,
        });
        result.geometryIndices[sourceIndex] = geometryIndex;
    }
    return result;
}

Result<Buffer*> LocalViewBufferPool::resolve(
    Device& device,
    RenderGraphExecutionContext& context,
    const ViewConstants& view,
    uint32_t width,
    uint32_t height,
    bool preferContextBuffer)
{
    if (preferContextBuffer &&
        context.viewConstants() != nullptr &&
        context.viewConstantsBuffer() != nullptr &&
        context.viewConstantsBuffer()->desc().size >= sizeof(ViewConstants) &&
        static_cast<uint32_t>(context.viewConstants()->current.viewport[1]) == width &&
        static_cast<uint32_t>(context.viewConstants()->current.viewport[2]) == height) {
        return context.viewConstantsBuffer();
    }
    const BufferDesc viewDesc{
        .size = sizeof(ViewConstants),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload,
    };
    std::shared_ptr<Buffer> target;
    if (RenderFrameContext* frame = RenderFrameContext::from(context.commandBuffer())) {
        auto it = std::find_if(allocations.begin(), allocations.end(),
            [](const Entry& candidate) { return candidate.completion.isComplete(); });
        if (it == allocations.end()) {
            std::unique_ptr<Buffer> buffer;
            Result<> created = device.createBuffer(viewDesc).transform([&](auto value) { buffer = std::move(value); });
            if (!created) { return makeError(created.error()); }
            allocations.push_back({std::move(buffer), frame->completion()});
            it = std::prev(allocations.end());
        }
        it->completion = frame->completion();
        target = it->buffer;
        frame->retain(target);
    } else {
        if (!fallback) {
            std::unique_ptr<Buffer> buffer;
            Result<> created = device.createBuffer(viewDesc).transform([&](auto value) { buffer = std::move(value); });
            if (!created) { return makeError(created.error()); }
            fallback = std::move(buffer);
        }
        target = fallback;
    }
    ViewConstants uploadView = view;
    populateViewConstantsBases(uploadView);
    void* mapped = target->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(mapped, &uploadView, sizeof(uploadView));
    target->flush({0, sizeof(uploadView)});
    target->unmap();
    return target.get();
}

void LocalViewBufferPool::clear()
{
    allocations.clear();
    fallback.reset();
}

std::string resultMessage(std::string_view label, const Result<>& result)
{
    std::string message(label);
    message += " returned ";
    message += resultToString(result);
    return message;
}

bool boolProperty(const RenderGraphProperties* properties, const char* key, bool fallback)
{
    if (properties == nullptr) {
        return fallback;
    }
    auto iter = properties->find(key);
    return iter != properties->end() && iter->is_boolean() ? iter->get<bool>() : fallback;
}

Result<> createSlangShaderModule(
    Device& device,
    const char* moduleName,
    const char* entryPointName,
    std::unique_ptr<ShaderModule>& outShaderModule,
    std::string& log)
{
    ShaderCompileResult compileResult;
    Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPointName,
            .searchPath = kTriangleShaderSearchPath,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    if (!result) {
        log += "compileSlangShaderToSpirv(";
        log += moduleName;
        log += ".";
        log += entryPointName;
        log += ") returned ";
        log += resultToString(result);
        if (!compileResult.diagnostics.empty()) {
            log += ": ";
            log += compileResult.diagnostics;
        }
        log += '\n';
        return result;
    }

    const std::string shaderDebugName = std::string(moduleName) + "." + entryPointName;
    result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
        .spirv = compileResult.spirv,
        .debugName = shaderDebugName.c_str(),
    }).transform([&](auto rhiValue) { outShaderModule = std::move(rhiValue); });
    if (!result) {
        log += resultMessage("createShaderModule", result);
        log += '\n';
    }
    return result;
}

Result<> compileSlangShader(
    const char* moduleName,
    const char* entryPointName,
    ShaderCompileResult& outCompileResult,
    std::string& log)
{
    Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPointName,
            .searchPath = kTriangleShaderSearchPath,
        }, outCompileResult.diagnostics).transform([&](auto value) { outCompileResult = std::move(value); });
    if (!result) {
        log += "compileSlangShaderToSpirv(";
        log += moduleName;
        log += ".";
        log += entryPointName;
        log += ") returned ";
        log += resultToString(result);
        if (!outCompileResult.diagnostics.empty()) {
            log += ": ";
            log += outCompileResult.diagnostics;
        }
        log += '\n';
    }
    return result;
}

} // namespace metallic::render::builtin_pass
