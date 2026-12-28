#include "Runtime/Render/Core/MaterialCoverageShader.h"
#include "StreamRayTracingBindings.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"

namespace metallic::render::builtin_pass {
namespace {

class SceneMaterialVisualizationPass final : public ComputePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return {.features = SceneResourceFeatureBits::Geometry | SceneResourceFeatureBits::Materials |
            SceneResourceFeatureBits::MaterialTextures | SceneResourceFeatureBits::AccelerationStructure, .geometry = true, .textureFeedback = true};
    }

    void describeSceneView(const RenderGraphExecutionContext& context, MeshletStreamFrameDesc& view) const override
    {
        ViewCameraConstants camera{};
        if (const ViewConstants* contextView = context.viewConstants()) {
            camera = contextView->current;
        } else {
            buildCamera(context.width(), context.height(), context.properties(), sceneResources_.bounds(), camera);
        }
        describeStreamRayView(camera, context.width(), context.height(), context.displayHeight(), context.properties(), view);
    }

    RenderGraphSceneDependency sceneDependency() const override { return {.source = RenderGraphSceneSource::World, .materialParameters = MaterialParameterUpdate::Refresh}; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    bool supportsFrameOverlap() const override { return true; }
    std::vector<std::string> debugCheckpoints() const override { return {"MaterialVisualization", "AfterPass"}; }

    ~SceneMaterialVisualizationPass() override = default;

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addTextureOutput("color", "glTF material diagnostic visualization")
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite)
            .format = Format::RGBA8Unorm;
        return reflection;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f),
            runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f),
            runtimeEnumSetting(
                "mode",
                "Mode",
                "material",
                {
                    {"Material", "material"},
                    {"Base Color", "baseColor"},
                    {"World Normal RGB", "normal"},
                    {"Roughness", "roughness"},
                    {"Metallic", "metallic"},
                    {"AO", "ao"},
                    {"Geometry Normal RGB", "geometryNormal"},
                    {"Vertex Normal RGB", "vertexNormal"},
                    {"Normal Texture RGB", "normalTexture"},
                    {"Tangent RGB", "tangent"},
                    {"Bitangent RGB", "bitangent"},
                    {"NRD Packed Normal", "nrdNormalRoughness"},
                    {"Normal Deviation", "normalDeviation"},
                }),
            runtimeBoolSetting("flipBitangent", "Flip Bitangent", false),
        };
        appendStreamRayLODRuntimeSettings(settings);
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 0.42f, 1.15f},
            std::array<float, 3>{0.0f, 0.075f, 0.0f},
            45.0f);
        return settings;
    }
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.preparedScene && context.preparedScene->snapshot &&
            context.preparedScene->snapshot->pathTraceResources) {
            if (const auto binding = context.preparedScene->snapshot->pathTraceResources->materialBinding()) {
                SceneShaderOptions coverageOptions;
                if (!prepareMaterialCoverageShader(binding->values().get(), coverageOptions, log)) {
                    return makeError(Error::Failure);
                }
            }
        }
        return {};
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr || context.graphicsQueue == nullptr) {
            log = "SceneMaterialVisualizationPass requires a device and graphics queue";
            return makeError(Error::InvalidArgument);
        }
        if (!context.device->capabilities().rayTracingAccelerationStructure ||
            !context.device->capabilities().rayQuery) {
            log = "SceneMaterialVisualizationPass requires rayTracingAccelerationStructure and rayQuery capabilities";
            return makeError(Error::Unsupported);
        }
        device_ = context.device;
        graphicsQueue_ = context.graphicsQueue;
        if (!context.preparedScene || !context.preparedScene->snapshot ||
            !context.preparedScene->snapshot->pathTraceResources) {
            log = "Scene resources were not prepared by StreamerSubsystem";
            return makeError(Error::InvalidArgument);
        }
        sceneResources_ = *context.preparedScene->snapshot->pathTraceResources;
        Result<> result;
        const auto valuePrograms = sceneResources_.materialBinding()->values();
        const uint64_t coverageKey = materialCoverageShaderKey(valuePrograms.get());
        if (rayQueryProgram_.valid() && compiledCoverageKey_ == coverageKey &&
            compiledTextureCount_ == sceneResources_.materialTextureCount()) {
            return {};
        }
        rayQueryProgram_.clear();
        rayQueryProgramEncoder_.clear();

        ShaderCompileResult computeCompile;
        SceneShaderOptions shaderOptions;
        if (!prepareMaterialCoverageShader(valuePrograms.get(), shaderOptions, log)) {
            return makeError(Error::Failure);
        }
        const auto request = makeSceneRayQueryRequest(SceneRayQueryProgram::MaterialVisualization, shaderOptions);
        const ShaderRequestView source(request);
        result = ShaderRegistry::instance().getShader(source.desc(), computeCompile.diagnostics)
            .transform([&](auto value) { computeCompile = std::move(value); });
        if (!result) {
            log += "compileSlangShaderToSpirv(";
            log += kSceneMaterialVisualizationShaderModuleName;
            log += ".";
            log += kSceneMaterialVisualizationEntryPoint;
            log += ") returned ";
            log += resultToString(result);
            if (!computeCompile.diagnostics.empty()) {
                log += ": ";
                log += computeCompile.diagnostics;
            }
            log += '\n';
            rayQueryProgram_.clear();
            rayQueryProgramEncoder_.clear();
            return result;
        }

        std::vector<ComputeResourceBindingDesc> bindings{
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
                .kind = ComputeResourceBindingKind::AccelerationStructure,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output),
                .kind = ComputeResourceBindingKind::StorageImage,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                .kind = ComputeResourceBindingKind::SampledImage,
                .descriptorCount = sceneResources_.materialTextureCount(),
            },
        };
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .kind = ComputeResourceBindingKind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .kind = ComputeResourceBindingKind::StorageBuffer});
        appendStreamRayLayout(bindings);
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = ComputeResourceBindingKind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .kind = ComputeResourceBindingKind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .kind = ComputeResourceBindingKind::StorageBuffer});
        std::string programLog;
        result = initializeResourceKernel(
            *context.device,
            ResourceComputeKernelDesc{
                .spirv = computeCompile.spirv,
                .pushConstantSize = sizeof(SceneMaterialVisualizationPush),
                .bindings = bindings,
                .debugName = "SceneMaterialVisualizationPass",
                .resourceParameterSize = sizeof(SceneResourceParameters),
            }, rayQueryProgram_, rayQueryProgramEncoder_,
            programLog);
        if (!programLog.empty()) {
            if (!log.empty() && log.back() != '\n') {
                log += '\n';
            }
            log += programLog;
        }
        if (!result) {
            rayQueryProgram_.clear();
            rayQueryProgramEncoder_.clear();
            return result;
        }
        compiledTextureCount_ = sceneResources_.materialTextureCount();
        compiledCoverageKey_ = coverageKey;
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        std::string syncLog;
        TextureHandle color = context.outputTexture("color");
        const auto& materialTextureViews = sceneResources_.materialTextureViews();
        if (!color.valid() ||
            color.view() == nullptr ||
            !rayQueryProgram_.valid() ||
            !sceneResources_.valid() ||
            materialTextureViews[0] == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        ViewConstants view{};
        if (const ViewConstants* contextView = context.viewConstants()) {
            view = *contextView;
        } else {
            buildCamera(context.width(), context.height(), context.properties(), sceneResources_.bounds(), view.current);
            view.previous = view.current;
        }
        auto viewBuffer = localViewBuffer_.resolve(*device_, context, view, context.width(), context.height());
        if (!viewBuffer) { return makeError(viewBuffer.error()); }

        SceneMaterialVisualizationPush push;
        buildPush(context.width(), context.height(), context.properties(), push);
        push.materialTextureCount = sceneResources_.materialTextureCount();

        Result<> result;

        const auto* prepared = context.preparedScene();
        if (!prepared || !prepared->geometry) { return makeError(Error::InvalidArgument); }
        const auto streamGeometry = prepared->geometry->deferredGpuResources();
        if (!streamGeometry.valid() || !streamGeometry.accelerationStructure) { return makeError(Error::InvalidArgument); }
        std::vector<ComputeDispatchBinding> bindings{
            ComputeDispatchBinding{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
                .accelerationStructure =
                    streamGeometry.accelerationStructure,
            },
            ComputeDispatchBinding{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output),
                .textureView = color.view(),
            },
            ComputeDispatchBinding{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
                .buffer = sceneResources_.materialBuffer(),
            },
            ComputeDispatchBinding{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                .textureViews = materialTextureViews,
                .sampledImages = sceneResources_.materialTextureSnapshot(),
            },
        };
        appendStreamRayBindings(bindings, streamGeometry, prepared->geometry->shadingChangeBuffer());
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .buffer = prepared->textureFeedback.samplingMetadata});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .buffer = prepared->textureFeedback.demandMip});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .buffer = prepared->textureFeedback.demandHits});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .buffer = sceneResources_.materialBinding()->valueBuffer()
            ? sceneResources_.materialBinding()->valueBuffer() : sceneResources_.materialBuffer()});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .buffer = *viewBuffer});
        result = dispatchResources(rayQueryProgram_, rayQueryProgramEncoder_, ComputeDispatchDesc{
            .commandBuffer = &context.commandBuffer(),
            .bindings = bindings,
            .pushData = &push,
            .pushDataSize = sizeof(push),
            .groupCountX = (context.width() + 7) / 8,
            .groupCountY = (context.height() + 7) / 8,
            .groupCountZ = 1,
        });
        if (result && context.debugEnabled()) { context.debugTextureCheckpoint("MaterialVisualization", "color"); }
        return result;
    }

private:
    static float finiteOr(float value, float fallback)
    {
        return std::isfinite(value) ? value : fallback;
    }

    static const RenderGraphProperties* cameraPropertiesFrom(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return nullptr;
        }
        auto iter = properties.find("camera");
        if (iter == properties.end() || !iter->is_object()) {
            return nullptr;
        }
        return &(*iter);
    }

    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_number()) {
            return fallback;
        }
        return finiteOr(iter->get<float>(), fallback);
    }

    static float3 cameraVec3(
        const RenderGraphProperties* camera,
        const char* key,
        const float3& fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_array() || iter->size() < 3) {
            return fallback;
        }

        float values[3] = {fallback.x, fallback.y, fallback.z};
        for (size_t index = 0; index < 3; ++index) {
            const RenderGraphProperties& component = (*iter)[index];
            if (component.is_number()) {
                values[index] = finiteOr(component.get<float>(), values[index]);
            }
        }
        return float3(values[0], values[1], values[2]);
    }

    static bool cameraIsOrthographic(const RenderGraphProperties* camera)
    {
        if (camera == nullptr) {
            return false;
        }
        auto iter = camera->find("projection");
        if (iter == camera->end() || !iter->is_string()) {
            return false;
        }
        const std::string projection = iter->get<std::string>();
        return projection == "orthographic" || projection == "ortho";
    }

    static uint32_t visualizationModeFromProperties(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return kSceneMaterialVisualizationModeMaterial;
        }
        auto iter = properties.find("mode");
        if (iter == properties.end() || !iter->is_string()) {
            return kSceneMaterialVisualizationModeMaterial;
        }
        const std::string mode = iter->get<std::string>();
        if (mode == "baseColor" || mode == "basecolor" || mode == "base color") {
            return kSceneMaterialVisualizationModeBaseColor;
        }
        if (mode == "normal") {
            return kSceneMaterialVisualizationModeNormal;
        }
        if (mode == "roughness") {
            return kSceneMaterialVisualizationModeRoughness;
        }
        if (mode == "metallic") {
            return kSceneMaterialVisualizationModeMetallic;
        }
        if (mode == "ao" || mode == "AO" || mode == "occlusion") {
            return kSceneMaterialVisualizationModeAo;
        }
        if (mode == "geometryNormal" || mode == "geometry normal" || mode == "geometricNormal") {
            return kSceneMaterialVisualizationModeGeometryNormal;
        }
        if (mode == "vertexNormal" || mode == "vertex normal" || mode == "shadingNormal" || mode == "shading normal") {
            return kSceneMaterialVisualizationModeVertexNormal;
        }
        if (mode == "normalTexture" || mode == "normal texture" || mode == "normalMap" || mode == "normal map") {
            return kSceneMaterialVisualizationModeNormalTexture;
        }
        if (mode == "tangent") {
            return kSceneMaterialVisualizationModeTangent;
        }
        if (mode == "bitangent") {
            return kSceneMaterialVisualizationModeBitangent;
        }
        if (
            mode == "nrdNormalRoughness" ||
            mode == "nrd normal roughness" ||
            mode == "normalRoughness" ||
            mode == "normal roughness") {
            return kSceneMaterialVisualizationModeNRDNormalRoughness;
        }
        if (mode == "normalDeviation" || mode == "normal deviation") {
            return kSceneMaterialVisualizationModeNormalDeviation;
        }
        return kSceneMaterialVisualizationModeMaterial;
    }

    static void writeParamVec3(const float3& value, float out[4], float w)
    {
        out[0] = value.x;
        out[1] = value.y;
        out[2] = value.z;
        out[3] = w;
    }

    static void buildCamera(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds,
        ViewCameraConstants& outCamera)
    {
        outCamera = ViewCameraConstants{};
        const float3 center = drawBounds.center();
        const float3 halfExtent = (drawBounds.max - drawBounds.min) * 0.5f;
        const float radius = std::max(drawBounds.radius(), 0.01f);
        const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
        const float frameHalfHeight = std::max(halfExtent.y, halfExtent.x / std::max(aspect, 0.001f));
        const RenderGraphProperties* cameraProperties = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovDegrees = std::clamp(
            cameraFloat(cameraProperties, "fovDegrees", 45.0f),
            1.0f,
            179.0f);
        const float fovRadians = fovDegrees * (kPi / 180.0f);
        const float defaultDistance = std::max(
            frameHalfHeight > 0.000001f
                ? frameHalfHeight / (0.72f * std::tan(fovRadians * 0.5f)) + radius
                : radius * 2.5f,
            0.05f);
        const float3 defaultEye(center.x, center.y + radius * 0.45f, center.z + defaultDistance);
        const float3 eye = cameraVec3(cameraProperties, "eye", defaultEye);
        const float3 target = cameraVec3(cameraProperties, "center", center);
        const float3 up = cameraVec3(cameraProperties, "up", float3(0.0f, 1.0f, 0.0f));
        const float zNear = std::max(cameraFloat(cameraProperties, "znear", 0.001f), 0.0001f);
        const float zFar = std::max(
            cameraFloat(cameraProperties, "zfar", defaultDistance + radius * 4.0f),
            zNear + 0.001f);
        const float cameraDistance = std::max(length(eye - target), 0.001f);
        const float defaultOrthoHeight = std::max(2.0f * cameraDistance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float orthoHeight = std::max(
            cameraFloat(cameraProperties, "orthoHeight", defaultOrthoHeight),
            0.0001f);

        writeParamVec3(eye, outCamera.eye, 0.0f);
        writeParamVec3(target, outCamera.center, 0.0f);
        writeParamVec3(up, outCamera.upProjection, cameraIsOrthographic(cameraProperties) ? 1.0f : 0.0f);
        outCamera.viewport[0] = aspect;
        outCamera.viewport[1] = static_cast<float>(width);
        outCamera.viewport[2] = static_cast<float>(height);
        outCamera.viewport[3] = fovRadians;
        outCamera.clipOrtho[0] = zNear;
        outCamera.clipOrtho[1] = zFar;
        outCamera.clipOrtho[2] = orthoHeight;
        outCamera.clipOrtho[3] = 1.0f;
    }

    static void buildPush(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        SceneMaterialVisualizationPush& outPush)
    {
        outPush = SceneMaterialVisualizationPush{};
        outPush.width = width;
        outPush.height = height;
        outPush.mode = visualizationModeFromProperties(properties);
        outPush.bitangentFlip = metallic::render::builtin_pass::boolProperty(&properties, "flipBitangent", false)
            ? -1.0f
            : 1.0f;
    }

    ScenePathTraceResources sceneResources_;
    Device* device_ = nullptr;
    Queue* graphicsQueue_ = nullptr;
    ComputeKernel rayQueryProgram_;
    ComputeResourceEncoder rayQueryProgramEncoder_;
    LocalViewBufferPool localViewBuffer_;
    uint32_t compiledTextureCount_ = 0;
    uint64_t compiledCoverageKey_ = 0;
};

} // namespace

std::unique_ptr<RenderGraphPass> createSceneMaterialVisualizationPass()
{
    return std::make_unique<SceneMaterialVisualizationPass>();
}

} // namespace metallic::render::builtin_pass
