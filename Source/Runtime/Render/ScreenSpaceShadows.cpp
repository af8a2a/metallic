#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderGraph/NRDRuntime.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Debug/DebugHash.h"
#include "../../../Shaders/Interop/ShadowRayCapture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>

namespace metallic::render {
namespace {

#if METALLIC_HAS_NRD
void writeCameraMatrices(const ViewCameraConstants& camera, float* worldToView, float* viewToClip)
{
    const float3 eye(camera.eye[0], camera.eye[1], camera.eye[2]);
    const float3 forward = normalize(float3(camera.center[0], camera.center[1], camera.center[2]) - eye);
    const float3 right = normalize(cross(forward, float3(camera.upProjection[0], camera.upProjection[1], camera.upProjection[2])));
    const float3 up = cross(right, forward);
    const float view[] = {
        right.x, up.x, forward.x, 0, right.y, up.y, forward.y, 0,
        right.z, up.z, forward.z, 0, -dot(right, eye), -dot(up, eye), -dot(forward, eye), 1,
    };
    std::memcpy(worldToView, view, sizeof(view));
    std::fill_n(viewToClip, 16, 0.0f);
    const float nearPlane = camera.clipOrtho[0], farPlane = camera.clipOrtho[1];
    const bool ortho = camera.upProjection[3] > 0.5f;
    viewToClip[5] = ortho ? 2.0f / camera.clipOrtho[2] : 1.0f / std::tan(camera.viewport[3] * 0.5f);
    viewToClip[0] = viewToClip[5] / camera.viewport[0];
    viewToClip[10] = (ortho ? 1.0f : farPlane) / (farPlane - nearPlane);
    viewToClip[14] = -nearPlane * (ortho ? 1.0f : farPlane) / (farPlane - nearPlane);
    viewToClip[ortho ? 15 : 11] = 1.0f;
}
#endif

} // namespace

std::vector<ScreenSpaceShadowLightRecord> buildScreenSpaceShadowLightRecords(
    const scene::Scene* scene, const scene::LightingSettings& lighting,
    const environment::EnvironmentSnapshot& environment)
{
    const auto sources = buildSceneLightRecords(scene != nullptr
        ? std::span<const scene::RenderLight>(scene->lights()) : std::span<const scene::RenderLight>(), lighting.lights);
    const auto celestial = buildCelestialLightRecords(environment);
    std::vector<ScreenSpaceShadowLightRecord> lights(celestial.size() + sources.size());
    for (size_t i = 0; i < celestial.size(); ++i) {
        lights[i] = {.celestial = celestial[i], .sourceIndex = static_cast<uint32_t>(i),
            .isCelestial = true, .enabled = (celestial[i].flags & kGPUCelestialLightEnabled) != 0};
        lights[i].celestial.shadowImportance *= std::max(-celestial[i].direction[1], 0.0f);
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        // Trace beam/range visibility independently of photometry. The receiving
        // lighting pass applies the IES distribution after reading visibility.
        lights[celestial.size() + i] = {.local = sources[i].gpu,
            .sourceIndex = static_cast<uint32_t>(i), .enabled = sources[i].enabled};
    }
    return lights;
}

uint32_t selectScreenSpaceShadowLight(std::span<const ScreenSpaceShadowLightRecord> lights, int32_t requestedIndex)
{
    const auto enabled = [&](size_t entry) {
        return entry < lights.size() && lights[entry].enabled;
    };
    if (requestedIndex >= 0 && enabled(size_t(requestedIndex))) {
        return static_cast<uint32_t>(requestedIndex);
    }
    uint32_t selected = UINT32_MAX;
    uint32_t selectedCelestial = UINT32_MAX;
    float celestialImportance = 0.0f;
    for (size_t i = 0; i < lights.size(); ++i) {
        if (!enabled(i)) { continue; }
        if (!lights[i].isCelestial && selected == UINT32_MAX) { selected = static_cast<uint32_t>(i); }
        if (lights[i].isCelestial && lights[i].celestial.shadowImportance > celestialImportance) {
            celestialImportance = lights[i].celestial.shadowImportance;
            selectedCelestial = static_cast<uint32_t>(i);
        }
    }
    return selectedCelestial != UINT32_MAX ? selectedCelestial : selected;
}

struct ScreenSpaceShadows::State {
    struct RawShadowTarget {
        std::unique_ptr<Texture> texture;
        std::unique_ptr<TextureView> view;
        TextureLayout layout = TextureLayout::Undefined;
        uint32_t width = 0;
        uint32_t height = 0;
    };
    struct FallbackHistorySlot {
        std::unique_ptr<Texture> shadowViewZ; // RG16Sfloat: .r = linear visibility, .g = linear viewZ
        std::unique_ptr<TextureView> view;
        TextureLayout layout = TextureLayout::Undefined;
    };
    std::array<std::unique_ptr<Texture>, 5> textures; // penumbra, normal, viewZ, MV, shadow
    std::array<std::unique_ptr<TextureView>, 5> views;
    std::array<FallbackHistorySlot, 2> fallbackHistory;
    std::shared_ptr<Buffer> parameters;
    std::vector<std::shared_ptr<Buffer>> parameterPool;
    std::vector<std::shared_ptr<RawShadowTarget>> rawShadowPool;
    std::unique_ptr<Buffer> rayCapture;
    uint32_t width = 0, height = 0;
    uint32_t fallbackHistoryWriteSlot = 0;
    uint64_t sceneRevision = 0;
    uint64_t transformRevision = 0;
    GPUPunctualLight light{};
    ScreenSpaceShadowSettings settings;
    uint32_t lightIndex = UINT32_MAX;
    bool initialized = false;
    bool fallbackHistoryValid = false;
    bool cancelled = false;
    bool traceEnabled = false;
    float angularRadius = 0.0f;
#if METALLIC_HAS_NRD
    NRDRuntime sigma;
#endif
};

void ScreenSpaceShadows::clear()
{
    state_.reset();
    trace_.clear();
    traceEncoder_.clear();
    filter_.clear();
    filterEncoder_.clear();
    filterCheckerboard_ = false;
}

Result<ScreenSpaceShadowResult> ScreenSpaceShadows::record(
    Device& device,
    CommandBuffer& commands,
    Streamer& streamer,
    TextureView& depth,
    const ViewConstants& view,
    std::span<const ScreenSpaceShadowLightRecord> lights,
    uint64_t sceneRevision,
    uint64_t transformRevision,
    const ScreenSpaceShadowSettings& settings,
    std::string& log,
    Buffer& textureSamplingMetadata,
    ScenePathTraceResources* geometry,
    const MeshletStreamDeferredGPUResourcesView* streamGeometry,
    CPUProfileRecorder* profiler,
    RayTracingAccelerationStructure* accelerationStructure,
    const std::function<void(std::string_view)>& checkpoint,
    Texture* directOutputTexture,
    TextureView* directOutputView)
{
    ScreenSpaceShadowResult output{};
    CPUProfileScope profile(profiler, "Validate shadow resources");
    output = {};
    const uint32_t width = static_cast<uint32_t>(view.current.viewport[1]);
    const uint32_t height = static_cast<uint32_t>(view.current.viewport[2]);
    if (width == 0 || height == 0 || width > UINT16_MAX || height > UINT16_MAX ||
        !std::isfinite(settings.maxDistance) || settings.maxDistance <= 0 || settings.maxDistance > 1000000 ||
        !std::isfinite(settings.normalBias) || settings.normalBias < 0 ||
        !std::isfinite(settings.lightRadius) || settings.lightRadius < 0) {
        log = "Invalid ray-traced shadow dimensions or trace settings";
        return makeError(Error::InvalidArgument);
    }
    if (!device.capabilities().rayQuery || !device.capabilities().rayTracingAccelerationStructure || !device.capabilities().clusterAccelerationStructure) {
        log = "Ray-traced shadows require ray queries and a scene acceleration structure";
        return makeError(Error::Unsupported);
    }
    if (streamGeometry == nullptr || geometry == nullptr || !geometry->valid()) {
        log = "Ray-traced shadows require prepared streaming geometry and material resources";
        return makeError(Error::InvalidArgument);
    }
    if (streamGeometry->accelerationStructure == nullptr) {
        log = "Ray-traced shadows require a ready CLAS scene; defer rendering until streaming initialization completes";
        return makeError(Error::InvalidArgument);
    }
    if (accelerationStructure != nullptr && accelerationStructure != streamGeometry->accelerationStructure) {
        log = "Ray-traced shadows require the CLAS TLAS and geometry buffers from the same streaming session";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t selected = selectScreenSpaceShadowLight(lights, settings.lightIndex);
    const bool traceEnabled = settings.enabled && selected != UINT32_MAX;
    const bool denoise = METALLIC_HAS_NRD && settings.denoise && traceEnabled;
    const bool fallbackDenoise = !METALLIC_HAS_NRD && settings.denoise && traceEnabled && !settings.diagnosticCaptureRays;
    const bool binaryVisibility = !denoise && !settings.diagnosticCaptureRays;
    const bool celestialOnly = binaryVisibility && selected != UINT32_MAX && lights[selected].isCelestial;
    const float effectiveLightRadius = (selected != UINT32_MAX && lights[selected].isCelestial)
        ? static_cast<float>(std::tan(std::min(double(lights[selected].celestial.angularRadius), 1.57079632679489661923 - 1e-6)))
        : settings.lightRadius;
    const bool checkerboardTrace = fallbackDenoise && !settings.debug &&
        effectiveLightRadius > 1e-6f && width >= 4u && height >= 4u;
    const uint32_t rawShadowWidth = checkerboardTrace ? ((width + 1u) >> 1u) : width;
    const auto materialBinding = geometry->materialBinding();
    const bool noCustomCoverage = binaryVisibility &&
        (!materialBinding || !materialBinding->values() || materialBinding->values()->coverageProgramCount() == 0u);
    const bool strictOpaque = binaryVisibility && !settings.dynamicMaterialParameters &&
        materialBinding && materialBinding->strictlyOpaqueShadows();
    const uint32_t variantFlags = (binaryVisibility ? 1u : 0u) | (celestialOnly ? 2u : 0u) |
        (noCustomCoverage ? 4u : 0u) | (strictOpaque ? 8u : 0u) | (checkerboardTrace ? 16u : 0u);
    const bool useDirectOutput = binaryVisibility && directOutputTexture != nullptr && directOutputView != nullptr;

    profile.next("Prepare trace pipeline");
    auto& trace = trace_;
    constexpr ComputeResourceMember shadowOutputs[] = {
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, penumbra),
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowNormal),
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowViewZ),
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowMotion),
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowOutput)
    };
    const uint32_t textureCount = geometry->materialTextureCount();
    if (trace.valid() && (traceTextureCount_ != textureCount || traceCaptureRays_ != settings.diagnosticCaptureRays ||
        traceVariantFlags_ != variantFlags)) {
        if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(std::make_shared<ComputeKernel>(std::move(trace))); }
        else { (void)device.waitIdle(); trace.clear(); }
        traceEncoder_.clear();
    }
    traceTextureCount_ = textureCount;
    traceCaptureRays_ = settings.diagnosticCaptureRays;
    traceVariantFlags_ = variantFlags;
    if (!trace.valid()) {
        auto request = makeShadowShaderRequest();
        if (settings.diagnosticCaptureRays) { request.defines.emplace_back("METALLIC_SHADOW_RAY_CAPTURE", "1"); }
        if (binaryVisibility) {
            request.defines.emplace_back("METALLIC_SHADOW_BINARY_VISIBILITY", "1");
        }
        if (celestialOnly) { request.defines.emplace_back("METALLIC_SHADOW_CELESTIAL_ONLY", "1"); }
        if (noCustomCoverage) { request.defines.emplace_back("METALLIC_SHADOW_NO_CUSTOM_COVERAGE", "1"); }
        if (strictOpaque) { request.defines.emplace_back("METALLIC_SHADOW_STRICT_OPAQUE", "1"); }
        if (checkerboardTrace) { request.defines.emplace_back("METALLIC_SHADOW_CHECKERBOARD", "1"); }
        const ShaderRequestView source(request);
        ShaderCompileResult shader;
        auto result = ShaderRegistry::instance().getShader(source.desc(), shader.diagnostics)
            .transform([&](auto value) { shader = std::move(value); });
        if (!result) { log = shader.diagnostics; return result.transform([&] { return std::move(output); }); }
        traceShaderSha256_ = debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(shader.spirv.data()),
            shader.spirv.size() * sizeof(uint32_t)));
        if (!settings.diagnosticCaptureRays) { ordinaryShaderSha256_ = traceShaderSha256_; }
        std::vector<ComputeResourceBindingDesc> layout = {
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters)},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowDepth), .kind = ComputeResourceBindingKind::SampledImage},
        };
        if (binaryVisibility) {
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowOutput), .kind = ComputeResourceBindingKind::StorageImage});
        } else {
            for (const auto member : shadowOutputs) {
                layout.push_back({.binding = member, .kind = ComputeResourceBindingKind::StorageImage});
            }
        }
        {
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene), .kind = ComputeResourceBindingKind::AccelerationStructure});
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues)});
        }
        {
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials)});
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata)});
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures), .kind = ComputeResourceBindingKind::SampledImage, .descriptorCount = textureCount});
            layout.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .kind = ComputeResourceBindingKind::Sampler});
            for (const auto member : {METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPages), METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPageTable), METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamInstances), METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamHeader), METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamChanges), METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount)}) { layout.push_back({.binding = member}); }
        }
        result = initializeResourceKernel(device, {
            .spirv = shader.spirv,
            .pushConstantSize = uint32_t(settings.diagnosticCaptureRays ? sizeof(ShadowRayCapturePush) : sizeof(uint32_t)),
            .bindings = layout,
            .debugName = binaryVisibility ? "Ray-traced shadows (binary)" : "Ray-traced shadows",
            .requiresRayQuery = true,
            .resourceParameterSize = sizeof(SceneResourceParameters),
        }, trace, traceEncoder_, log);
        if (!result) { return makeError(result.error()); }
    }
    if (fallbackDenoise && filter_.valid() && filterCheckerboard_ != checkerboardTrace) {
        if (auto* frame = metallic::render::RenderFrameContext::from(commands)) {
            frame->retain(std::make_shared<ComputeKernel>(std::move(filter_)));
        } else {
            (void)device.waitIdle();
            filter_.clear();
        }
        filterEncoder_.clear();
    }
    if (fallbackDenoise && !filter_.valid()) {
        filterCheckerboard_ = checkerboardTrace;
        ShaderRequest filterRequest{
            .module = "Features/Lighting/ScreenSpaceShadows",
            .entry = "rayTracedShadowSpatialFilterMain",
        };
        if (checkerboardTrace) {
            filterRequest.defines.emplace_back("METALLIC_SHADOW_CHECKERBOARD", "1");
        }
        const ShaderRequestView filterSource(filterRequest);
        ShaderCompileResult filterShader;
        auto filterResult = ShaderRegistry::instance().getShader(filterSource.desc(), filterShader.diagnostics)
            .transform([&](auto value) { filterShader = std::move(value); });
        if (!filterResult) { log = filterShader.diagnostics; return filterResult.transform([&] { return std::move(output); }); }
        const std::vector<ComputeResourceBindingDesc> filterLayout = {
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters)},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowDepth), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowVisibility), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterDomain), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .kind = ComputeResourceBindingKind::Sampler},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowOutput), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerMotion), .kind = ComputeResourceBindingKind::StorageImage},
        };
        filterResult = initializeResourceKernel(device, {
            .spirv = filterShader.spirv,
            .pushConstantSize = 0u,
            .bindings = filterLayout,
            .debugName = checkerboardTrace
                ? "Ray-traced shadows (checkerboard spatial filter)"
                : "Ray-traced shadows (spatial filter)",
            .resourceParameterSize = sizeof(SceneResourceParameters),
        }, filter_, filterEncoder_, log);
        if (!filterResult) { return makeError(filterResult.error()); }
    }
    profile.next("Prepare shadow images");
    if (!state_ || state_->cancelled || state_->width != width || state_->height != height) {
        auto next = std::make_shared<State>();
        next->width = width;
        next->height = height;
        state_ = std::move(next);
    }
    auto state = state_;
    if (!useDirectOutput && !state->textures[0]) {
        const Format formats[] = {Format::R16Sfloat, nrdNormalRoughnessFormat(), Format::R32Sfloat,
            Format::RGBA16Sfloat, Format::R8Unorm};
        for (size_t i = 0; i < state->textures.size(); ++i) {
            auto result = device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::Storage |
                TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
                .format = formats[i], .width = width, .height = height}).transform([&](auto rhiValue) { state->textures[i] = std::move(rhiValue); });
            if (!result) { return makeError(result.error()); }
            result = device.createTextureView(*state->textures[i], {.format = formats[i]}).transform([&](auto rhiValue) { state->views[i] = std::move(rhiValue); });
            if (!result) { return makeError(result.error()); }
        }
        state->initialized = false;
    }
    if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(state); }
    std::shared_ptr<State::RawShadowTarget> rawShadow;
    if (fallbackDenoise) {
        for (auto& candidate : state->rawShadowPool) {
            if (candidate.use_count() == 1 &&
                candidate->width == rawShadowWidth &&
                candidate->height == height) {
                rawShadow = candidate;
                break;
            }
        }
        if (!rawShadow) {
            auto created = std::make_shared<State::RawShadowTarget>();
            auto texResult = device.createTexture({
                .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
                .format = Format::R8Unorm,
                .width = rawShadowWidth,
                .height = height,
            }).transform([&](auto rhiValue) { created->texture = std::move(rhiValue); });
            if (!texResult) { return makeError(texResult.error()); }
            texResult = device.createTextureView(*created->texture, {.format = Format::R8Unorm})
                .transform([&](auto rhiValue) { created->view = std::move(rhiValue); });
            if (!texResult) { return makeError(texResult.error()); }
            created->width = rawShadowWidth;
            created->height = height;
            state->rawShadowPool.push_back(created);
            rawShadow = std::move(created);
        }
        if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(rawShadow); }
        if (!state->fallbackHistory[0].shadowViewZ) {
            for (auto& slot : state->fallbackHistory) {
                auto histTex = device.createTexture({
                    .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
                    .format = Format::RG16Sfloat,
                    .width = width,
                    .height = height,
                }).transform([&](auto rhiValue) { slot.shadowViewZ = std::move(rhiValue); });
                if (!histTex) { return makeError(histTex.error()); }
                histTex = device.createTextureView(*slot.shadowViewZ, {.format = Format::RG16Sfloat})
                    .transform([&](auto rhiValue) { slot.view = std::move(rhiValue); });
                if (!histTex) { return makeError(histTex.error()); }
                slot.layout = TextureLayout::Undefined;
            }
            state->fallbackHistoryWriteSlot = 0u;
            state->fallbackHistoryValid = false;
        }
    }
    state->rayCapture.reset();
    if (settings.diagnosticCaptureRays) {
        auto capture = device.createBuffer({.size = uint64_t(width) * height * sizeof(ShadowRayCaptureRecord),
            .structureStride = sizeof(ShadowRayCaptureRecord),
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device});
        if (!capture) { return makeError(capture.error()); }
        state->rayCapture = std::move(*capture);
        // The raw device address is not tracked by the resource encoder.
        auto retained = commands.retainResource(state->rayCapture->retainAllocation());
        if (!retained) { return makeError(retained.error()); }
    }
    profile.next("Prepare shadow parameters");
    state->parameters.reset();
    for (auto& candidate : state->parameterPool) {
        if (candidate.use_count() == 1) { state->parameters = candidate; break; }
    }
    if (!state->parameters) {
        std::unique_ptr<Buffer> buffer;
        auto allocated = device.createBuffer({.size = sizeof(ScreenSpaceShadowParameters),
            .structureStride = sizeof(ScreenSpaceShadowParameters), .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!allocated) { return makeError(allocated.error()); }
        state->parameters = std::move(buffer);
        state->parameterPool.push_back(state->parameters);
    }
    if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(state->parameters); }
    auto result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>([] {},
        [state] { state->cancelled = true; }));
    if (!result) { return makeError(result.error()); }

    // Deferred compares the domain-tagged identity with the lighting sample.
    ScreenSpaceShadowParameters parameters{};
    parameters.view = view;
    if (selected != UINT32_MAX) {
        const auto& light = lights[selected];
        parameters.control[1] = light.isCelestial ? 1u : 0u;
        parameters.control[2] = light.sourceIndex | (light.isCelestial ? kCelestialLightSourceTag : 0u);
        if (light.isCelestial) {
            for (size_t i = 0; i < 3; ++i) {
                parameters.light.directionType[i] = light.celestial.direction[i];
                parameters.light.colorIntensity[i] = light.celestial.irradiance[i];
            }
            parameters.light.colorIntensity[3] = 1.0f;
            parameters.trace[3] = static_cast<float>(std::tan(std::min(
                double(light.celestial.angularRadius), 1.57079632679489661923 - 1e-6)));
        } else {
            parameters.light = light.local;
        }
    } else {
        parameters.control[2] = UINT32_MAX;
    }
    const bool fallbackTemporalValid = fallbackDenoise &&
        settings.historyLength > 0u &&
        state->fallbackHistoryValid &&
        view.frame[1] != 0u &&
        sceneRevision == state->sceneRevision &&
        transformRevision == state->transformRevision &&
        traceEnabled == state->traceEnabled &&
        selected == state->lightIndex &&
        settings == state->settings &&
        parameters.trace[3] == state->angularRadius &&
        std::memcmp(&parameters.light, &state->light, sizeof(GPUPunctualLight)) == 0 &&
        !settings.debug;
    parameters.trace[0] = settings.maxDistance;
    parameters.trace[1] = fallbackTemporalValid ? float(settings.historyLength) : 0.0f;
    parameters.trace[2] = settings.normalBias;
    parameters.control[0] = traceEnabled;
    parameters.control[3] = settings.debug;
    parameters.shape[0] = settings.lightRadius;
    parameters.shape[1] = denoise ? 1.0f : 0.0f;
    parameters.shape[2] = fallbackDenoise ? 1.0f : 0.0f;
    parameters.shape[3] = checkerboardTrace ? 1.0f : 0.0f;
    void* mapped = state->parameters->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, &parameters, sizeof(parameters));
    state->parameters->flush({0, sizeof(parameters)});
    state->parameters->unmap();
    commands.hostWriteBarrier();

    profile.next("Plan shadow accesses");
    std::array<detail::GraphAccessResource, 5> accessResources;
    std::array<detail::GraphAccessBinding, 5> accessBindings;
    std::array<detail::GraphAccessPass, 4> accessStages;
    std::optional<detail::GraphAccessPlan> accessPlan;
    const auto enterStage = [&](size_t index) -> Result<> {
        if (!accessPlan) { return {}; }
        return detail::recordGraphAccessBarriers(commands, accessPlan->passes[index], accessBindings);
    };
    if (!useDirectOutput) {
        for (size_t i = 0; i < accessResources.size(); ++i) {
            accessResources[i] = {.type = RenderGraphResourceType::Texture2D,
                .state = state->initialized ? (i == 4 ? ResourceState::ShaderRead : ResourceState::General) : ResourceState::Undefined,
                .scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
            accessBindings[i] = {.texture = state->textures[i].get()};
            if (!state->initialized) {
                accessStages[0].uses.push_back({i, ResourceState::TransferDestination,
                    {PipelineStageBits::Transfer, AccessBits::TransferWrite}, true});
            }
            if (!binaryVisibility || i == 4) {
                accessStages[1].uses.push_back({i, ResourceState::General,
                    {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}, true});
            }
            if (denoise) {
                accessStages[2].uses.push_back({i, ResourceState::General,
                    {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}, true});
            }
        }
        accessStages[3].uses.push_back({4, ResourceState::ShaderRead,
            {PipelineStageBits::AllCommands, AccessBits::ShaderRead}, false});
        auto builtPlan = detail::buildGraphAccessPlan(accessResources, accessStages);
        if (!builtPlan) { return makeError(builtPlan.error()); }
        accessPlan = std::move(*builtPlan);
        if (!state->initialized) {
            result = enterStage(0);
            if (!result) { return makeError(result.error()); }
            for (size_t i = 0; i < accessResources.size(); ++i) {
                if (auto commandResult = commands.clearColorTexture(*state->textures[i], TextureLayout::TransferDestination, {1, 1, 1, 1}); !commandResult) { return makeError(commandResult.error()); }
            }
        }
    }
    profile.next("Prepare dispatch bindings");
    TextureView* depthView = &depth;
    static constexpr SamplerDesc kShadowAlphaSampler{
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Nearest,
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::Repeat,
        .addressW = SamplerAddressMode::Repeat,
    };
    std::vector<ComputeDispatchBinding> bindings{
        {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters), .buffer = state->parameters.get()},
        {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowDepth), .textureViews = {&depthView, 1}},
    };
    if (binaryVisibility) {
        TextureView* traceTargetView = fallbackDenoise
            ? rawShadow->view.get()
            : (useDirectOutput ? directOutputView : state->views[4].get());
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowOutput),
            .textureView = traceTargetView});
    } else {
        for (uint32_t i = 0; i < 5; ++i) {
            bindings.push_back({.binding = shadowOutputs[i], .textureView = state->views[i].get()});
        }
    }
    ShadowRayCapturePush geometryPush{0, 0, state->rayCapture ? state->rayCapture->deviceAddress() : 0};
    {
        CPUProfileScope resources(profiler, "Prepare material textures");
        if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(std::make_shared<ScenePathTraceResources>(*geometry)); }
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
            .accelerationStructure = streamGeometry->accelerationStructure});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials), .buffer = geometry->materialBuffer()});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .buffer = &textureSamplingMetadata});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures), .textureViews = {geometry->materialTextureViews().data(), textureCount}, .sampledImages = geometry->materialTextureSnapshot()});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .sampler = &kShadowAlphaSampler});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPages), .buffer = streamGeometry->pageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPageTable), .buffer = streamGeometry->pageTableBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamInstances), .buffer = streamGeometry->instanceBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamHeader), .buffer = streamGeometry->activeHeaderBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamChanges), .buffer = streamGeometry->shadingChangeBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount), .buffer = streamGeometry->paramsBuffer});
        geometryPush.materialTextureCount = textureCount;
    }

    profile.next("Record trace dispatch");
    if (geometry) {
        const auto inputs = geometry->materialBinding();
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .buffer = inputs->valueBuffer() ? inputs->valueBuffer() : inputs->buffer()});
        if (auto* frame = RenderFrameContext::from(commands)) { frame->retain(inputs); }
    }
    result = enterStage(1);
    if (!result) { return makeError(result.error()); }
    if (fallbackDenoise) {
        const bool firstUse = rawShadow->layout == TextureLayout::Undefined;
        const TextureBarrierDesc toTrace{
            .texture = rawShadow->texture.get(),
            .oldLayout = rawShadow->layout,
            .newLayout = TextureLayout::General,
            .before = firstUse
                ? SyncScope{PipelineStageBits::None, AccessBits::None}
                : SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        };
        result = commands.synchronize({.textures = {&toTrace, 1}});
        if (!result) { return makeError(result.error()); }
    }
    // The trace interval starts after the access barrier so it measures the
    // actual dispatch separately from setup and final output transitions.
    if (checkpoint) { checkpoint("BeforeShadowTrace"); }
    commands.beginDebugLabel({.name = "Ray-traced shadows"});
    result = dispatchResources(trace, traceEncoder_, {
        .commandBuffer = &commands,
        .bindings = bindings,
        .pushData = &geometryPush,
        .pushDataSize = uint32_t(settings.diagnosticCaptureRays ? sizeof(geometryPush) : sizeof(uint32_t)),
        .groupCountX = ((checkerboardTrace ? rawShadowWidth : width) + 7) / 8,
        .groupCountY = (height + 7) / 8,
        .profiler = profiler,
    });
    commands.endDebugLabel();
    if (checkpoint) { checkpoint("AfterShadowTrace"); }
    if (!result) { return makeError(result.error()); }
    profile.next("Record denoising");
    if (fallbackDenoise) {
        if (checkpoint) { checkpoint("BeforeShadowDenoise"); }
        const uint32_t writeSlot = state->fallbackHistoryWriteSlot;
        const uint32_t readSlot = 1u - writeSlot;
        auto& writeHistory = state->fallbackHistory[writeSlot];
        auto& readHistory = state->fallbackHistory[readSlot];
        std::vector<TextureBarrierDesc> filterBarriers;
        filterBarriers.reserve(3u);
        filterBarriers.push_back({
            .texture = rawShadow->texture.get(),
            .oldLayout = TextureLayout::General,
            .newLayout = TextureLayout::ShaderRead,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        });
        const bool writeFirstUse = writeHistory.layout == TextureLayout::Undefined;
        const SyncScope writeBefore = writeFirstUse
            ? SyncScope{PipelineStageBits::None, AccessBits::None}
            : (writeHistory.layout == TextureLayout::General
                ? SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}
                : SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderRead});
        filterBarriers.push_back({
            .texture = writeHistory.shadowViewZ.get(),
            .oldLayout = writeHistory.layout,
            .newLayout = TextureLayout::General,
            .before = writeBefore,
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        });
        if (readHistory.layout != TextureLayout::ShaderRead) {
            const bool readFirstUse = readHistory.layout == TextureLayout::Undefined;
            const SyncScope readBefore = readFirstUse
                ? SyncScope{PipelineStageBits::None, AccessBits::None}
                : SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
            filterBarriers.push_back({
                .texture = readHistory.shadowViewZ.get(),
                .oldLayout = readHistory.layout,
                .newLayout = TextureLayout::ShaderRead,
                .before = readBefore,
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
            });
        }
        result = commands.synchronize({.textures = filterBarriers});
        if (!result) { return makeError(result.error()); }
        static constexpr SamplerDesc kShadowHistorySampler{
            .minFilter = SamplerFilter::Linear,
            .magFilter = SamplerFilter::Linear,
            .mipFilter = SamplerFilter::Nearest,
            .addressU = SamplerAddressMode::ClampToEdge,
            .addressV = SamplerAddressMode::ClampToEdge,
            .addressW = SamplerAddressMode::ClampToEdge,
        };
        TextureView* rawShadowView = rawShadow->view.get();
        TextureView* historyInView = readHistory.view.get();
        TextureView* filterOutputView = useDirectOutput ? directOutputView : state->views[4].get();
        const std::array<ComputeDispatchBinding, 7> filterBindings{{
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters), .buffer = state->parameters.get()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowDepth), .textureViews = {&depthView, 1}},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowVisibility), .textureViews = {&rawShadowView, 1}},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterDomain), .textureViews = {&historyInView, 1}},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .sampler = &kShadowHistorySampler},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowOutput), .textureView = filterOutputView},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerMotion), .textureView = writeHistory.view.get()},
        }};
        commands.beginDebugLabel({.name = "Ray-traced shadows (temporal spatial filter)"});
        result = dispatchResources(filter_, filterEncoder_, {
            .commandBuffer = &commands,
            .bindings = filterBindings,
            .groupCountX = (width + 15) / 16,
            .groupCountY = (height + 7) / 8,
            .profiler = profiler,
        });
        commands.endDebugLabel();
        if (checkpoint) { checkpoint("AfterShadowDenoise"); }
        if (!result) { return makeError(result.error()); }
        result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [rawShadow, state, writeSlot, readSlot] {
                rawShadow->layout = TextureLayout::ShaderRead;
                state->fallbackHistory[writeSlot].layout = TextureLayout::General;
                state->fallbackHistory[readSlot].layout = TextureLayout::ShaderRead;
                state->fallbackHistoryWriteSlot = readSlot;
                state->fallbackHistoryValid = true;
            },
            [rawShadow, state, writeSlot, readSlot] {
                rawShadow->layout = TextureLayout::Undefined;
                state->fallbackHistory[writeSlot].layout = TextureLayout::Undefined;
                state->fallbackHistory[readSlot].layout = TextureLayout::Undefined;
                state->fallbackHistoryValid = false;
            }));
        if (!result) { return makeError(result.error()); }
    }
#if METALLIC_HAS_NRD
    if (denoise) {
        if (checkpoint) { checkpoint("BeforeShadowDenoise"); }
        result = enterStage(2);
        if (!result) { return makeError(result.error()); }
        if (!state->sigma.valid()) {
            NRDUserTexturePool pool{};
            const denoising::ResourceType resources[] = {denoising::ResourceType::IN_PENUMBRA,
                denoising::ResourceType::IN_NORMAL_ROUGHNESS, denoising::ResourceType::IN_VIEWZ,
                denoising::ResourceType::IN_MV, denoising::ResourceType::OUT_SHADOW_TRANSLUCENCY};
            for (size_t i = 0; i < 5; ++i) { pool[static_cast<size_t>(resources[i])] = {state->textures[i].get(), state->views[i].get()}; }
            result = state->sigma.initialize(device, static_cast<uint16_t>(width), static_cast<uint16_t>(height), pool, log, true);
            if (!result) { return makeError(result.error()); }
        }
        denoising::CommonSettings common;
        writeCameraMatrices(view.current, common.worldToViewMatrix, common.viewToClipMatrix);
        writeCameraMatrices(view.previous, common.worldToViewMatrixPrev, common.viewToClipMatrixPrev);
        for (auto* size : {common.resourceSize, common.resourceSizePrev, common.rectSize, common.rectSizePrev}) {
            size[0] = static_cast<uint16_t>(width);
            size[1] = static_cast<uint16_t>(height);
        }
        for (size_t i = 0; i < 2; ++i) {
            common.cameraJitter[i] = view.frame[2] ? view.jitter[i] : 0.0f;
            common.cameraJitterPrev[i] = view.frame[2] ? view.jitter[i + 2] : 0.0f;
        }
        common.frameIndex = view.frame[0];
        common.denoisingRange = std::min(view.current.clipOrtho[1], 500000.0f);
        common.timeDeltaBetweenFrames = 1000.0f / 60.0f;
        common.accumulationMode = !state->initialized || !view.frame[1] || sceneRevision != state->sceneRevision ||
            transformRevision != state->transformRevision || (parameters.control[0] != 0) != state->traceEnabled ||
            selected != state->lightIndex || settings != state->settings ||
            parameters.trace[3] != state->angularRadius ||
            std::memcmp(&parameters.light, &state->light, sizeof(GPUPunctualLight)) != 0
            ? denoising::AccumulationMode::CLEAR_AND_RESTART : denoising::AccumulationMode::CONTINUE;
        result = state->sigma.setCommonSettings(common);
        if (!result) { return makeError(result.error()); }
        denoising::SigmaSettings sigma;
        sigma.maxStabilizedFrameNum = std::min(settings.historyLength, denoising::SIGMA_MAX_HISTORY_FRAME_NUM);
        if (parameters.control[1] != 0) {
            for (size_t i = 0; i < 3; ++i) { sigma.lightDirection[i] = -parameters.light.directionType[i]; }
        }
        result = state->sigma.setSigmaSettings(sigma);
        if (result) { result = state->sigma.denoise(NRDDenoiserMode::Sigma, commands); }
        if (checkpoint) { checkpoint("AfterShadowDenoise"); }
        if (!result) { return makeError(result.error()); }
    }
#endif
    profile.next("Finalize shadow state");
    if (checkpoint) { checkpoint("BeforeShadowFinalize"); }
    result = enterStage(3);
    if (!result) { return makeError(result.error()); }
    if (!useDirectOutput) { state->initialized = true; }
    if (!fallbackDenoise) { state->fallbackHistoryValid = false; }
    state->sceneRevision = sceneRevision;
    state->transformRevision = transformRevision;
    state->lightIndex = selected;
    state->light = parameters.light;
    state->settings = settings;
    state->traceEnabled = parameters.control[0] != 0;
    state->angularRadius = parameters.trace[3];
    output = {
        .texture = useDirectOutput ? directOutputTexture : state->textures[4].get(),
        .shadow = useDirectOutput ? directOutputView : state->views[4].get(),
        .parameters = state->parameters.get(),
        .rayCapture = state->rayCapture.get(),
        .captureShaderSha256 = settings.diagnosticCaptureRays ? traceShaderSha256_ : std::string{},
        .ordinaryShaderSha256 = settings.diagnosticCaptureRays ? ordinaryShaderSha256_ : std::string{},
        .wroteDirectOutput = useDirectOutput,
    };
    if (checkpoint) { checkpoint("AfterShadowFinalize"); }
    return output;
}

} // namespace metallic::render
