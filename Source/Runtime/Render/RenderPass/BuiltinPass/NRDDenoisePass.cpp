#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderGraph/NRDRuntime.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

struct NRDCameraSnapshot {
    float3 eye{0.0f, 0.25f, 3.0f};
    float3 center{0.0f, 0.15f, 0.0f};
    float3 up{0.0f, 1.0f, 0.0f};
    float fovRadians = 0.87266463f;
    float aspectRatio = 1.0f;
    float zNear = 0.001f;
    float zFar = 10000.0f;
    float orthoHeight = 1.0f;
    bool orthographic = false;
};

class NRDDenoisePass final : public ComputePass {
public:
    ~NRDDenoisePass() override = default;

    bool supportsFrameOverlap() const override { return false; }

    std::optional<RenderGraphExternalDomainContract> externalDomainContract() const override
    {
        return RenderGraphExternalDomainContract{
            .domainName = "render.sdk.nrd",
            .ownership = RenderGraphResourceOwnership::OpaqueSDK,
            .hasUndeclaredImplicitAccesses = true,
            .conservativeReason = "NVIDIA NRD third-party SDK opaque temporal history and internal barriers",
        };
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        RenderGraphField& noisyDiffuse = reflection.addTextureInput(
            "noisyDiffuse",
            "Noisy diffuse radiance and hit distance").storageReadWrite();
        noisyDiffuse.format = Format::RGBA16Sfloat;
        noisyDiffuse.usage = TextureUsageBits::Sampled;
        RenderGraphField& noisySpecular = reflection.addTextureInput(
            "noisySpecular",
            "Noisy specular radiance and hit distance").storageReadWrite();
        noisySpecular.format = Format::RGBA16Sfloat;
        noisySpecular.usage = TextureUsageBits::Sampled;
        RenderGraphField& normalRoughness = reflection.addTextureInput(
            "normalRoughness",
            "NRD packed normal and roughness").storageReadWrite();
        normalRoughness.format = nrdNormalRoughnessFormat();
        normalRoughness.usage = TextureUsageBits::Sampled;
        RenderGraphField& motionVectors = reflection.addTextureInput(
            "motionVectors",
            "NRD motion vectors").storageReadWrite();
        motionVectors.format = Format::RGBA16Sfloat;
        motionVectors.usage = TextureUsageBits::Sampled;
        RenderGraphField& viewZ = reflection.addTextureInput(
            "viewZ",
            "NRD linear view depth").storageReadWrite();
        viewZ.format = Format::R16Sfloat;
        viewZ.usage = TextureUsageBits::Sampled;
        RenderGraphField& baseColorMetalness = reflection.addTextureInput(
            "baseColorMetalness",
            "Base color and metalness").storageReadWrite().setOptional();
        baseColorMetalness.format = Format::RGBA8Unorm;
        baseColorMetalness.usage = TextureUsageBits::Sampled;
        RenderGraphField& diffuseConfidence = reflection.addTextureInput(
            "diffuseConfidence",
            "Diffuse history confidence").storageReadWrite().setOptional();
        diffuseConfidence.format = Format::R8Unorm;
        diffuseConfidence.usage = TextureUsageBits::Sampled;
        RenderGraphField& specularConfidence = reflection.addTextureInput(
            "specularConfidence",
            "Specular history confidence").storageReadWrite().setOptional();
        specularConfidence.format = Format::R8Unorm;
        specularConfidence.usage = TextureUsageBits::Sampled;
        RenderGraphField& denoisedDiffuse = reflection.addTextureOutput(
            "denoisedDiffuse",
            "NRD denoised diffuse radiance and hit distance").storageReadWrite();
        denoisedDiffuse.format = Format::RGBA16Sfloat;
        denoisedDiffuse.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled;
        RenderGraphField& denoisedSpecular = reflection.addTextureOutput(
            "denoisedSpecular",
            "NRD denoised specular radiance and hit distance").storageReadWrite();
        denoisedSpecular.format = Format::RGBA16Sfloat;
        denoisedSpecular.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled;
        RenderGraphField& validation = reflection.addTextureOutput(
            "validation",
            "NRD validation/debug output").storageReadWrite();
        validation.format = Format::RGBA8Unorm;
        validation.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled;
        return reflection;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeEnumSetting(
                "denoiser",
                "Denoiser",
                "REBLUR",
                {{"REBLUR", "REBLUR"}, {"RELAX", "RELAX"}, {"REFERENCE", "REFERENCE"}},
                true),
            runtimeBoolSetting("enableValidation", "Validation", true),
            runtimeIntSetting("relaxHistoryLength", "RELAX History", 30, 0, 255, true),
            runtimeIntSetting("relaxFastHistoryLength", "RELAX Fast History", 6, 0, 255, true),
            runtimeIntSetting("relaxAtrousIterations", "RELAX A-Trous Iterations", 5, 2, 8, true),
            runtimeFloatSetting("relaxDiffusePrepassRadius", "RELAX Diffuse Prepass", 30.0f, 0.0f, 50.0f, true),
            runtimeFloatSetting("relaxSpecularPrepassRadius", "RELAX Specular Prepass", 50.0f, 0.0f, 50.0f, true),
            runtimeFloatSetting("relaxMinHitDistanceWeight", "RELAX Min Hit Weight", 0.1f, 0.001f, 0.2f, true),
            runtimeBoolSetting("relaxAntiFirefly", "RELAX Anti-Firefly", true, true),
            runtimeBoolSetting("relaxConfidenceInputs", "RELAX Confidence Inputs", true, true),
            runtimeActionCounterSetting("resetSerial", "Reset", true),
        };
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 0.25f, 3.0f},
            std::array<float, 3>{0.0f, 0.15f, 0.0f},
            50.0f);
        return settings;
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
#if !METALLIC_HAS_NRD
        log = "NRDDenoisePass requires METALLIC_ENABLE_NRD=ON";
        return makeError(Error::Unsupported);
#else
        if (context.device == nullptr) {
            log = "NRDDenoisePass requires a device";
            return makeError(Error::InvalidArgument);
        }
        if (!context.device->capabilities().bindlessDescriptorHeap) {
            log = "NRDDenoisePass requires bindless descriptor heaps";
            return makeError(Error::Unsupported);
        }

        if (device_ != context.device) {
            nrd_.reset();
            frameIndex_ = 0;
            hasPreviousCamera_ = false;
            hadBaseColorMetalness_ = false;
            hadDiffuseConfidence_ = false;
            hadSpecularConfidence_ = false;
        }
        device_ = context.device;
        return {};
#endif
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
#if !METALLIC_HAS_NRD
        (void)context;
        return makeError(Error::Unsupported);
#else
        TextureHandle noisyDiffuse = context.inputTexture("noisyDiffuse");
        TextureHandle noisySpecular = context.inputTexture("noisySpecular");
        TextureHandle normalRoughness = context.inputTexture("normalRoughness");
        TextureHandle motionVectors = context.inputTexture("motionVectors");
        TextureHandle viewZ = context.inputTexture("viewZ");
        TextureHandle baseColorMetalness = context.inputTexture("baseColorMetalness");
        TextureHandle diffuseConfidence = context.inputTexture("diffuseConfidence");
        TextureHandle specularConfidence = context.inputTexture("specularConfidence");
        TextureHandle denoisedDiffuse = context.outputTexture("denoisedDiffuse");
        TextureHandle denoisedSpecular = context.outputTexture("denoisedSpecular");
        TextureHandle validation = context.outputTexture("validation");

        if (!validTexture(noisyDiffuse) ||
            !validTexture(noisySpecular) ||
            !validTexture(normalRoughness) ||
            !validTexture(motionVectors) ||
            !validTexture(viewZ) ||
            !validTexture(denoisedDiffuse) ||
            !validTexture(denoisedSpecular) ||
            !validTexture(validation) ||
            device_ == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        const bool hasBaseColorMetalness = validTexture(baseColorMetalness);
        const bool hasDiffuseConfidence = validTexture(diffuseConfidence);
        const bool hasSpecularConfidence = validTexture(specularConfidence);

        const uint32_t denoiserMode = denoiserModeFromProperties(context.properties());
        const uint32_t resetSerial = uintProperty(
            context.properties(),
            "resetSerial",
            0,
            0,
            std::numeric_limits<uint32_t>::max());
        const ViewConstants* view = context.viewConstants();
        const bool hasView = view != nullptr;
        const bool temporalJitter = hasView && view->frame[2] != 0u;
        const uint32_t cameraCutSerial = hasView ? view->frame[3] : 0u;
        const bool resetAccumulation =
            lastDenoiserMode_ != denoiserMode ||
            lastResetSerial_ != resetSerial ||
            hadViewConstants_ != hasView ||
            (hasView && (view->frame[1] == 0u ||
                         lastCameraCutSerial_ != cameraCutSerial ||
                         temporalJitter != lastTemporalJitter_));
        if (resetAccumulation) {
            frameIndex_ = 0;
            hasPreviousCamera_ = false;
            lastDenoiserMode_ = denoiserMode;
            lastResetSerial_ = resetSerial;
            lastCameraCutSerial_ = cameraCutSerial;
            lastTemporalJitter_ = temporalJitter;
            hadViewConstants_ = hasView;
        }

        const NRDCameraSnapshot currentCamera = hasView
            ? cameraFromViewConstants(view->current, context.width(), context.height())
            : cameraFromProperties(context.width(), context.height(), context.properties());

        Result<> result = ensureNrd(
            context,
            noisyDiffuse,
            noisySpecular,
            normalRoughness,
            motionVectors,
            viewZ,
            baseColorMetalness,
            diffuseConfidence,
            specularConfidence,
            denoisedDiffuse,
            denoisedSpecular,
            validation);
        if (!result) {
            return result;
        }

        const NRDCameraSnapshot previousCamera = hasView
            ? ((hasPreviousCamera_ && view->frame[1] != 0u)
                ? cameraFromViewConstants(view->previous, context.width(), context.height())
                : currentCamera)
            : (hasPreviousCamera_ ? previousCamera_ : currentCamera);
        result = runNrd(
            context,
            denoiserMode,
            noisyDiffuse,
            noisySpecular,
            denoisedDiffuse,
            denoisedSpecular,
            currentCamera,
            previousCamera,
            view,
            hasBaseColorMetalness,
            hasDiffuseConfidence,
            hasSpecularConfidence);
        if (result) {
            ++frameIndex_;
            previousCamera_ = currentCamera;
            hasPreviousCamera_ = true;
        }
        return result;
#endif
    }

private:
    static bool validTexture(TextureHandle texture)
    {
        return texture.valid() && texture.texture() != nullptr && texture.view() != nullptr;
    }

    static uint32_t uintProperty(
        const RenderGraphProperties& properties,
        const char* key,
        uint32_t fallback,
        uint32_t minimum,
        uint32_t maximum)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        uint32_t value = fallback;
        if (iter->is_number_unsigned()) {
            value = iter->get<uint32_t>();
        } else if (iter->is_number_integer()) {
            const int64_t signedValue = iter->get<int64_t>();
            value = signedValue > 0 ? static_cast<uint32_t>(signedValue) : minimum;
        } else {
            value = static_cast<uint32_t>(std::max(iter->get<float>(), static_cast<float>(minimum)));
        }
        return std::clamp(value, minimum, maximum);
    }

    static float floatProperty(
        const RenderGraphProperties& properties,
        const char* key,
        float fallback,
        float minimum,
        float maximum)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        const float value = iter->get<float>();
        if (!std::isfinite(value)) {
            return fallback;
        }
        return std::clamp(value, minimum, maximum);
    }

    static uint32_t denoiserModeFromProperties(const RenderGraphProperties& properties)
    {
        if (properties.is_object()) {
            auto iter = properties.find("denoiser");
            if (iter != properties.end() && iter->is_string()) {
                const std::string value = iter->get<std::string>();
                if (value == "RELAX" || value == "Relax" || value == "relax") {
                    return kNRDDenoiserModeRelax;
                }
                if (value == "REFERENCE" || value == "Reference" || value == "reference") {
                    return kNRDDenoiserModeReference;
                }
            }
        }
        return kNRDDenoiserModeReblur;
    }

#if METALLIC_HAS_NRD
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
        return iter != properties.end() && iter->is_object() ? &(*iter) : nullptr;
    }

    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        return iter != camera->end() && iter->is_number()
            ? finiteOr(iter->get<float>(), fallback)
            : fallback;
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
            if ((*iter)[index].is_number()) {
                values[index] = finiteOr((*iter)[index].get<float>(), values[index]);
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

    static NRDCameraSnapshot cameraFromViewConstants(
        const ViewCameraConstants& camera,
        uint32_t fallbackWidth,
        uint32_t fallbackHeight)
    {
        constexpr float kPi = 3.14159265358979323846f;
        NRDCameraSnapshot snapshot;
        snapshot.eye = float3(
            finiteOr(camera.eye[0], snapshot.eye.x),
            finiteOr(camera.eye[1], snapshot.eye.y),
            finiteOr(camera.eye[2], snapshot.eye.z));
        snapshot.center = float3(
            finiteOr(camera.center[0], snapshot.center.x),
            finiteOr(camera.center[1], snapshot.center.y),
            finiteOr(camera.center[2], snapshot.center.z));
        snapshot.up = float3(
            finiteOr(camera.upProjection[0], snapshot.up.x),
            finiteOr(camera.upProjection[1], snapshot.up.y),
            finiteOr(camera.upProjection[2], snapshot.up.z));
        snapshot.orthographic = finiteOr(camera.upProjection[3], 0.0f) > 0.5f;
        const float fallbackAspect = fallbackHeight == 0
            ? 1.0f
            : static_cast<float>(fallbackWidth) / static_cast<float>(fallbackHeight);
        snapshot.aspectRatio = (std::isfinite(camera.viewport[0]) && camera.viewport[0] > 0.0f)
            ? camera.viewport[0]
            : fallbackAspect;
        const float minFov = 1.0f * (kPi / 180.0f);
        const float maxFov = 179.0f * (kPi / 180.0f);
        snapshot.fovRadians = (std::isfinite(camera.viewport[3]) && camera.viewport[3] > 0.0f)
            ? std::clamp(camera.viewport[3], minFov, maxFov)
            : (50.0f * (kPi / 180.0f));
        snapshot.zNear = std::max(finiteOr(camera.clipOrtho[0], snapshot.zNear), 0.0001f);
        snapshot.zFar = std::max(finiteOr(camera.clipOrtho[1], snapshot.zFar), snapshot.zNear + 0.001f);
        const float cameraDistance = std::max(length(snapshot.eye - snapshot.center), 0.001f);
        const float defaultOrthoHeight = std::max(
            2.0f * cameraDistance * std::tan(snapshot.fovRadians * 0.5f),
            0.0001f);
        snapshot.orthoHeight = (std::isfinite(camera.clipOrtho[2]) && camera.clipOrtho[2] > 0.0f)
            ? std::max(camera.clipOrtho[2], 0.0001f)
            : defaultOrthoHeight;
        return snapshot;
    }

    static NRDCameraSnapshot cameraFromProperties(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties)
    {
        const RenderGraphProperties* camera = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        NRDCameraSnapshot snapshot;
        snapshot.aspectRatio = height == 0
            ? 1.0f
            : static_cast<float>(width) / static_cast<float>(height);
        const float fovDegrees = std::clamp(cameraFloat(camera, "fovDegrees", 50.0f), 1.0f, 179.0f);
        snapshot.fovRadians = fovDegrees * (kPi / 180.0f);
        snapshot.eye = cameraVec3(camera, "eye", snapshot.eye);
        snapshot.center = cameraVec3(camera, "center", snapshot.center);
        snapshot.up = cameraVec3(camera, "up", snapshot.up);
        snapshot.zNear = std::max(cameraFloat(camera, "znear", snapshot.zNear), 0.0001f);
        snapshot.zFar = std::max(
            cameraFloat(camera, "zfar", snapshot.zFar),
            snapshot.zNear + 0.001f);
        const float cameraDistance = std::max(length(snapshot.eye - snapshot.center), 0.001f);
        const float defaultOrthoHeight = std::max(
            2.0f * cameraDistance * std::tan(snapshot.fovRadians * 0.5f),
            0.0001f);
        snapshot.orthoHeight = std::max(
            cameraFloat(camera, "orthoHeight", defaultOrthoHeight),
            0.0001f);
        snapshot.orthographic = cameraIsOrthographic(camera);
        return snapshot;
    }

    static void setIdentity(float matrix[16])
    {
        for (uint32_t index = 0; index < 16; ++index) {
            matrix[index] = 0.0f;
        }
        matrix[0] = 1.0f;
        matrix[5] = 1.0f;
        matrix[10] = 1.0f;
        matrix[15] = 1.0f;
    }

    static float3 normalizeOr(const float3& value, const float3& fallback)
    {
        const float lengthSquared = dot(value, value);
        return lengthSquared > 0.00000001f
            ? value / std::sqrt(lengthSquared)
            : fallback;
    }

    static void writeWorldToViewMatrix(const NRDCameraSnapshot& camera, float matrix[16])
    {
        const float3 forward = normalizeOr(camera.center - camera.eye, float3(0.0f, 0.0f, -1.0f));
        const float3 right = normalizeOr(cross(forward, camera.up), float3(1.0f, 0.0f, 0.0f));
        const float3 up = normalizeOr(cross(right, forward), float3(0.0f, 1.0f, 0.0f));
        matrix[0] = right.x;
        matrix[1] = up.x;
        matrix[2] = forward.x;
        matrix[3] = 0.0f;
        matrix[4] = right.y;
        matrix[5] = up.y;
        matrix[6] = forward.y;
        matrix[7] = 0.0f;
        matrix[8] = right.z;
        matrix[9] = up.z;
        matrix[10] = forward.z;
        matrix[11] = 0.0f;
        matrix[12] = -dot(right, camera.eye);
        matrix[13] = -dot(up, camera.eye);
        matrix[14] = -dot(forward, camera.eye);
        matrix[15] = 1.0f;
    }

    static void writeViewToClipMatrix(const NRDCameraSnapshot& camera, float matrix[16])
    {
        setIdentity(matrix);
        const float zNear = std::max(camera.zNear, 0.0001f);
        const float zFar = std::max(camera.zFar, zNear + 0.001f);
        if (camera.orthographic) {
            const float height = std::max(camera.orthoHeight, 0.0001f);
            const float width = std::max(height * camera.aspectRatio, 0.0001f);
            matrix[0] = 2.0f / width;
            matrix[5] = 2.0f / height;
            matrix[10] = 1.0f / (zFar - zNear);
            matrix[14] = -zNear / (zFar - zNear);
            return;
        }

        const float yScale = 1.0f / std::tan(camera.fovRadians * 0.5f);
        const float xScale = yScale / std::max(camera.aspectRatio, 0.001f);
        std::fill(matrix, matrix + 16, 0.0f);
        matrix[0] = xScale;
        matrix[5] = yScale;
        matrix[10] = zFar / (zFar - zNear);
        matrix[11] = 1.0f;
        matrix[14] = -(zNear * zFar) / (zFar - zNear);
    }

    static NRDDenoiserMode runtimeMode(uint32_t denoiserMode)
    {
        if (denoiserMode == kNRDDenoiserModeRelax) {
            return NRDDenoiserMode::Relax;
        }
        if (denoiserMode == kNRDDenoiserModeReference) {
            return NRDDenoiserMode::Reference;
        }
        return NRDDenoiserMode::Reblur;
    }

    Result<> ensureNrd(
        RenderGraphExecutionContext& context,
        TextureHandle noisyDiffuse,
        TextureHandle noisySpecular,
        TextureHandle normalRoughness,
        TextureHandle motionVectors,
        TextureHandle viewZ,
        TextureHandle baseColorMetalness,
        TextureHandle diffuseConfidence,
        TextureHandle specularConfidence,
        TextureHandle denoisedDiffuse,
        TextureHandle denoisedSpecular,
        TextureHandle validation)
    {
        if (context.width() > std::numeric_limits<uint16_t>::max() ||
            context.height() > std::numeric_limits<uint16_t>::max()) {
            return makeError(Error::InvalidArgument);
        }

        const bool hasBaseColorMetalness = validTexture(baseColorMetalness);
        const bool hasDiffuseConfidence = validTexture(diffuseConfidence);
        const bool hasSpecularConfidence = validTexture(specularConfidence);
        const bool optionalInputRemoved =
            (hadBaseColorMetalness_ && !hasBaseColorMetalness) ||
            (hadDiffuseConfidence_ && !hasDiffuseConfidence) ||
            (hadSpecularConfidence_ && !hasSpecularConfidence);

        NRDUserTexturePool pool{};
        auto put = [&pool](denoising::ResourceType resource, TextureHandle texture) {
            pool[static_cast<size_t>(resource)] = NRDTextureRef{
                .texture = texture.texture(),
                .view = texture.view(),
            };
        };
        put(denoising::ResourceType::IN_DIFF_RADIANCE_HITDIST, noisyDiffuse);
        put(denoising::ResourceType::IN_SPEC_RADIANCE_HITDIST, noisySpecular);
        put(denoising::ResourceType::OUT_DIFF_RADIANCE_HITDIST, denoisedDiffuse);
        put(denoising::ResourceType::OUT_SPEC_RADIANCE_HITDIST, denoisedSpecular);
        put(denoising::ResourceType::IN_NORMAL_ROUGHNESS, normalRoughness);
        put(denoising::ResourceType::IN_MV, motionVectors);
        put(denoising::ResourceType::IN_VIEWZ, viewZ);
        if (hasBaseColorMetalness) {
            put(denoising::ResourceType::IN_BASECOLOR_METALNESS, baseColorMetalness);
        }
        if (hasDiffuseConfidence) {
            put(denoising::ResourceType::IN_DIFF_CONFIDENCE, diffuseConfidence);
        }
        if (hasSpecularConfidence) {
            put(denoising::ResourceType::IN_SPEC_CONFIDENCE, specularConfidence);
        }
        put(denoising::ResourceType::OUT_VALIDATION, validation);
        put(denoising::ResourceType::IN_SIGNAL, noisyDiffuse);
        put(denoising::ResourceType::OUT_SIGNAL, denoisedDiffuse);

        const uint16_t width = static_cast<uint16_t>(context.width());
        const uint16_t height = static_cast<uint16_t>(context.height());
        const bool sizeChanged = nrd_ == nullptr ||
            !nrd_->valid() ||
            nrd_->width() != width ||
            nrd_->height() != height ||
            optionalInputRemoved;
        if (sizeChanged) {
            nrd_ = std::make_unique<NRDRuntime>();
            std::string log;
            Result<> result = nrd_->initialize(*device_, width, height, pool, log);
            if (!result) {
                nrd_.reset();
                return result;
            }
            frameIndex_ = 0;
            hasPreviousCamera_ = false;
            hadBaseColorMetalness_ = hasBaseColorMetalness;
            hadDiffuseConfidence_ = hasDiffuseConfidence;
            hadSpecularConfidence_ = hasSpecularConfidence;
            return {};
        }

        nrd_->setUserPoolTexture(denoising::ResourceType::IN_DIFF_RADIANCE_HITDIST, *noisyDiffuse.texture(), *noisyDiffuse.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::IN_SPEC_RADIANCE_HITDIST, *noisySpecular.texture(), *noisySpecular.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::OUT_DIFF_RADIANCE_HITDIST, *denoisedDiffuse.texture(), *denoisedDiffuse.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::OUT_SPEC_RADIANCE_HITDIST, *denoisedSpecular.texture(), *denoisedSpecular.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::IN_NORMAL_ROUGHNESS, *normalRoughness.texture(), *normalRoughness.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::IN_MV, *motionVectors.texture(), *motionVectors.view());
        nrd_->setUserPoolTexture(denoising::ResourceType::IN_VIEWZ, *viewZ.texture(), *viewZ.view());
        if (hasBaseColorMetalness) {
            nrd_->setUserPoolTexture(denoising::ResourceType::IN_BASECOLOR_METALNESS, *baseColorMetalness.texture(), *baseColorMetalness.view());
        }
        if (hasDiffuseConfidence) {
            nrd_->setUserPoolTexture(denoising::ResourceType::IN_DIFF_CONFIDENCE, *diffuseConfidence.texture(), *diffuseConfidence.view());
        }
        if (hasSpecularConfidence) {
            nrd_->setUserPoolTexture(denoising::ResourceType::IN_SPEC_CONFIDENCE, *specularConfidence.texture(), *specularConfidence.view());
        }
        nrd_->setUserPoolTexture(denoising::ResourceType::OUT_VALIDATION, *validation.texture(), *validation.view());
        hadBaseColorMetalness_ = hasBaseColorMetalness;
        hadDiffuseConfidence_ = hasDiffuseConfidence;
        hadSpecularConfidence_ = hasSpecularConfidence;
        return {};
    }

    Result<> runNrd(
        RenderGraphExecutionContext& context,
        uint32_t denoiserMode,
        TextureHandle noisyDiffuse,
        TextureHandle noisySpecular,
        TextureHandle denoisedDiffuse,
        TextureHandle denoisedSpecular,
        const NRDCameraSnapshot& currentCamera,
        const NRDCameraSnapshot& previousCamera,
        const ViewConstants* view,
        bool hasBaseColorMetalness,
        bool hasDiffuseConfidence,
        bool hasSpecularConfidence)
    {
        if (nrd_ == nullptr || !nrd_->valid()) {
            return makeError(Error::InvalidArgument);
        }

        const RenderGraphProperties& properties = context.properties();
        denoising::CommonSettings commonSettings;
        writeViewToClipMatrix(currentCamera, commonSettings.viewToClipMatrix);
        writeViewToClipMatrix(previousCamera, commonSettings.viewToClipMatrixPrev);
        writeWorldToViewMatrix(currentCamera, commonSettings.worldToViewMatrix);
        writeWorldToViewMatrix(previousCamera, commonSettings.worldToViewMatrixPrev);
        commonSettings.motionVectorScale[0] = floatProperty(properties, "motionVectorScaleX", 1.0f, -65504.0f, 65504.0f);
        commonSettings.motionVectorScale[1] = floatProperty(properties, "motionVectorScaleY", 1.0f, -65504.0f, 65504.0f);
        commonSettings.motionVectorScale[2] = 0.0f;
        if (view != nullptr && view->frame[2] != 0u) {
            // Metallic ViewConstants::jitter holds subpixel sample offsets in [-0.5, 0.5] render pixels
            // (+x right, +y down: samplePixel = pixel + 0.5 + jitter.xy, matching RasterCluster.slang and
            // OpenPBRPrimaryGuides.slang). NRD CommonSettings::cameraJitter expects the identical sign and
            // [-0.5, 0.5] pixel range (NRDSettings.h:111, NRDPlan.cpp:58-62, RELAX_Validation.slang:160).
            commonSettings.cameraJitter[0] = std::clamp(finiteOr(view->jitter[0], 0.0f), -0.5f, 0.5f);
            commonSettings.cameraJitter[1] = std::clamp(finiteOr(view->jitter[1], 0.0f), -0.5f, 0.5f);
            commonSettings.cameraJitterPrev[0] = frameIndex_ == 0
                ? commonSettings.cameraJitter[0]
                : std::clamp(finiteOr(view->jitter[2], 0.0f), -0.5f, 0.5f);
            commonSettings.cameraJitterPrev[1] = frameIndex_ == 0
                ? commonSettings.cameraJitter[1]
                : std::clamp(finiteOr(view->jitter[3], 0.0f), -0.5f, 0.5f);
        } else {
            commonSettings.cameraJitter[0] = 0.0f;
            commonSettings.cameraJitter[1] = 0.0f;
            commonSettings.cameraJitterPrev[0] = 0.0f;
            commonSettings.cameraJitterPrev[1] = 0.0f;
        }
        commonSettings.resourceSize[0] = static_cast<uint16_t>(context.width());
        commonSettings.resourceSize[1] = static_cast<uint16_t>(context.height());
        commonSettings.resourceSizePrev[0] = static_cast<uint16_t>(context.width());
        commonSettings.resourceSizePrev[1] = static_cast<uint16_t>(context.height());
        commonSettings.rectSize[0] = static_cast<uint16_t>(context.width());
        commonSettings.rectSize[1] = static_cast<uint16_t>(context.height());
        commonSettings.rectSizePrev[0] = static_cast<uint16_t>(context.width());
        commonSettings.rectSizePrev[1] = static_cast<uint16_t>(context.height());
        commonSettings.frameIndex = frameIndex_;
        commonSettings.timeDeltaBetweenFrames = 1000.0f * floatProperty(properties, "timeDeltaSeconds", 1.0f / 60.0f, 0.0f, 1.0f);
        commonSettings.denoisingRange = floatProperty(properties, "denoisingRange", 10000.0f, 0.0f, 1000000.0f);
        commonSettings.accumulationMode = frameIndex_ == 0
            ? denoising::AccumulationMode::CLEAR_AND_RESTART
            : denoising::AccumulationMode::CONTINUE;
        commonSettings.isMotionVectorInWorldSpace = boolProperty(&properties, "motionVectorInWorldSpace", false);
        commonSettings.isBaseColorMetalnessAvailable = hasBaseColorMetalness;
        commonSettings.isHistoryConfidenceAvailable =
            denoiserMode == kNRDDenoiserModeRelax &&
            boolProperty(&properties, "relaxConfidenceInputs", true) &&
            hasDiffuseConfidence &&
            hasSpecularConfidence;
        commonSettings.enableValidation = boolProperty(&properties, "enableValidation", true);

        Result<> result = nrd_->setCommonSettings(commonSettings);
        if (!result) {
            return result;
        }

        if (denoiserMode == kNRDDenoiserModeReference) {
            nrd_->setUserPoolTexture(denoising::ResourceType::IN_SIGNAL, *noisyDiffuse.texture(), *noisyDiffuse.view());
            nrd_->setUserPoolTexture(denoising::ResourceType::OUT_SIGNAL, *denoisedDiffuse.texture(), *denoisedDiffuse.view());
            result = nrd_->denoiseReference(false, context.commandBuffer());
            if (!result) {
                return result;
            }

            nrd_->setUserPoolTexture(denoising::ResourceType::IN_SIGNAL, *noisySpecular.texture(), *noisySpecular.view());
            nrd_->setUserPoolTexture(denoising::ResourceType::OUT_SIGNAL, *denoisedSpecular.texture(), *denoisedSpecular.view());
            return nrd_->denoiseReference(true, context.commandBuffer());
        }

        if (denoiserMode == kNRDDenoiserModeRelax) {
            denoising::RelaxSettings relaxSettings;
            const uint32_t historyLength = uintProperty(
                properties,
                "relaxHistoryLength",
                relaxSettings.diffuseMaxAccumulatedFrameNum,
                0,
                denoising::RELAX_MAX_HISTORY_FRAME_NUM);
            const uint32_t fastHistoryLength = std::min(
                uintProperty(
                    properties,
                    "relaxFastHistoryLength",
                    relaxSettings.diffuseMaxFastAccumulatedFrameNum,
                    0,
                    denoising::RELAX_MAX_HISTORY_FRAME_NUM),
                historyLength);
            relaxSettings.diffuseMaxAccumulatedFrameNum = historyLength;
            relaxSettings.specularMaxAccumulatedFrameNum = historyLength;
            relaxSettings.diffuseMaxFastAccumulatedFrameNum = fastHistoryLength;
            relaxSettings.specularMaxFastAccumulatedFrameNum = fastHistoryLength;
            relaxSettings.atrousIterationNum = uintProperty(
                properties,
                "relaxAtrousIterations",
                relaxSettings.atrousIterationNum,
                2,
                8);
            relaxSettings.diffusePrepassBlurRadius = floatProperty(
                properties,
                "relaxDiffusePrepassRadius",
                relaxSettings.diffusePrepassBlurRadius,
                0.0f,
                50.0f);
            relaxSettings.specularPrepassBlurRadius = floatProperty(
                properties,
                "relaxSpecularPrepassRadius",
                relaxSettings.specularPrepassBlurRadius,
                0.0f,
                50.0f);
            relaxSettings.minHitDistanceWeight = floatProperty(
                properties,
                "relaxMinHitDistanceWeight",
                relaxSettings.minHitDistanceWeight,
                0.001f,
                0.2f);
            relaxSettings.enableAntiFirefly = boolProperty(
                &properties,
                "relaxAntiFirefly",
                true);
            result = nrd_->setRelaxSettings(relaxSettings);
            if (!result) {
                return result;
            }
        } else {
            denoising::ReblurSettings reblurSettings;
            result = nrd_->setReblurSettings(reblurSettings);
            if (!result) {
                return result;
            }
        }
        return nrd_->denoise(
            runtimeMode(denoiserMode),
            context.commandBuffer());
    }
#endif

    Device* device_ = nullptr;
    uint32_t frameIndex_ = 0;
    uint32_t lastDenoiserMode_ = std::numeric_limits<uint32_t>::max();
    uint32_t lastResetSerial_ = 0;
    uint32_t lastCameraCutSerial_ = 0;
    bool lastTemporalJitter_ = false;
    bool hadViewConstants_ = false;
    bool hadBaseColorMetalness_ = false;
    bool hadDiffuseConfidence_ = false;
    bool hadSpecularConfidence_ = false;
    NRDCameraSnapshot previousCamera_;
    bool hasPreviousCamera_ = false;
#if METALLIC_HAS_NRD
    std::unique_ptr<NRDRuntime> nrd_;
#endif
};

constexpr uint64_t kLumenNRDCompositeABI = 0x4c554d454e040001ull;
constexpr uint64_t kLumenNRDCompositeRoughSpecularABIBit = 0x0000000000100000ull;

struct alignas(16) LumenNRDCompositeParams {
    ShaderSampledImage denoisedDiffuse;
    ShaderSampledImage denoisedSpecular;
    ShaderSampledImage position;
    ShaderSampledImage diffuse;
    ShaderSampledImage directColor;
    ShaderStorageImage indirectDiffuse;
    ShaderStorageImage roughSpecular;
    ShaderStorageImage color;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t flags = 0;
    uint32_t padding = 0;
};
static_assert(sizeof(LumenNRDCompositeParams) == 48 &&
    alignof(LumenNRDCompositeParams) == 16 &&
    offsetof(LumenNRDCompositeParams, denoisedDiffuse) == 0 &&
    offsetof(LumenNRDCompositeParams, denoisedSpecular) == 4 &&
    offsetof(LumenNRDCompositeParams, position) == 8 &&
    offsetof(LumenNRDCompositeParams, diffuse) == 12 &&
    offsetof(LumenNRDCompositeParams, directColor) == 16 &&
    offsetof(LumenNRDCompositeParams, indirectDiffuse) == 20 &&
    offsetof(LumenNRDCompositeParams, roughSpecular) == 24 &&
    offsetof(LumenNRDCompositeParams, color) == 28 &&
    offsetof(LumenNRDCompositeParams, width) == 32 &&
    offsetof(LumenNRDCompositeParams, height) == 36 &&
    offsetof(LumenNRDCompositeParams, flags) == 40);

class LumenNRDCompositePass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        const bool roughSpecular = roughSpecularEnabled();
        reflection.addTextureInput("denoisedDiffuse", "NRD RELAX denoised indirect diffuse radiance")
            .sampledRead()
            .format = Format::RGBA16Sfloat;
        if (roughSpecular) {
            reflection.addTextureInput("denoisedSpecular", "NRD RELAX denoised rough specular radiance")
                .sampledRead()
                .format = Format::RGBA16Sfloat;
        }
        reflection.addTextureInput("position", "Receiver world position and linear depth validity (w > 0)")
            .sampledRead()
            .format = Format::RGBA32Sfloat;
        reflection.addTextureInput("diffuse", "Receiver diffuse albedo / response")
            .sampledRead()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureInput("directColor", "Unexposed direct scene lighting and sky")
            .sampledRead()
            .format = Format::RGBA32Sfloat;

        auto& indirectDiffuse = reflection.addTextureOutput("indirectDiffuse", "Composited diffuse indirect lighting")
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        indirectDiffuse.format = Format::RGBA16Sfloat;
        indirectDiffuse.colorEncoding = DisplayColorEncoding::SceneLinear;

        if (roughSpecular) {
            auto& roughSpecOut = reflection.addTextureOutput("roughSpecular", "Denoised rough specular indirect lighting")
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            roughSpecOut.format = Format::RGBA16Sfloat;
            roughSpecOut.colorEncoding = DisplayColorEncoding::SceneLinear;
        }

        auto& color = reflection.addTextureOutput("color", "Composited direct plus NRD-denoised indirect scene color")
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA32Sfloat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
        return reflection;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("roughSpecular", "Rough Specular", false, true),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            log = "LumenNRDCompositePass requires a device";
            return makeError(Error::InvalidArgument);
        }
        if (!context.device->capabilities().bindlessDescriptorHeap) {
            log = "LumenNRDCompositePass requires bindless descriptor heaps";
            return makeError(Error::Unsupported);
        }
        const auto roughSpecIt = properties().find("roughSpecular");
        if (roughSpecIt != properties().end() && !roughSpecIt->is_boolean()) {
            log = "LumenNRDCompositePass roughSpecular must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const bool roughSpecular = roughSpecIt != properties().end() && roughSpecIt->get<bool>();
        if (kernel_.valid() && device_ == context.device && compiledRoughSpecular_ == roughSpecular) {
            return {};
        }

        device_ = context.device;
        std::vector<SlangMacroDefine> defines;
        if (roughSpecular) {
            defines.push_back({"METALLIC_LUMEN_ROUGH_SPECULAR", "1"});
        }
        const uint64_t abi = roughSpecular
            ? (kLumenNRDCompositeABI | kLumenNRDCompositeRoughSpecularABIBit)
            : kLumenNRDCompositeABI;
        Result<> result = ShaderRegistry::instance().getComputeKernel(
            *device_,
            SlangShaderDesc{
                .moduleName = "Features/DistanceField/LumenNRDComposite",
                .entryPointName = "lumenNrdCompositeMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                .macroDefines = defines,
            },
            ComputeKernelDesc{
                .parameters = parameterAbi<LumenNRDCompositeParams>(abi),
                .debugName = roughSpecular ? "LumenNRDCompositeRoughSpecular" : "LumenNRDComposite",
            },
            kernel_,
            log);
        if (!result) {
            kernel_.clear();
            return result;
        }
        compiledRoughSpecular_ = roughSpecular;
        return {};
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto roughSpec = properties().value("roughSpecular", RenderGraphProperties(false));
        return !roughSpec.is_boolean() ||
            roughSpec.get<bool>() != compiledRoughSpecular_ ||
            !kernel_.valid() ||
            device_ != context.device
            ? compile(context, log)
            : Result<>{};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        if (device_ == nullptr || !kernel_.valid()) {
            return makeError(Error::InvalidArgument);
        }
        const TextureHandle denoisedDiffuse = context.inputTexture("denoisedDiffuse");
        const TextureHandle position = context.inputTexture("position");
        const TextureHandle diffuse = context.inputTexture("diffuse");
        const TextureHandle directColor = context.inputTexture("directColor");
        const TextureHandle indirectDiffuse = context.outputTexture("indirectDiffuse");
        const TextureHandle color = context.outputTexture("color");
        if (!validTexture(denoisedDiffuse) ||
            !validTexture(position) ||
            !validTexture(diffuse) ||
            !validTexture(directColor) ||
            !validTexture(indirectDiffuse) ||
            !validTexture(color)) {
            return makeError(Error::InvalidArgument);
        }

        TextureHandle denoisedSpecular{};
        TextureHandle roughSpecularOut{};
        if (compiledRoughSpecular_) {
            denoisedSpecular = context.inputTexture("denoisedSpecular");
            roughSpecularOut = context.outputTexture("roughSpecular");
            if (!validTexture(denoisedSpecular) || !validTexture(roughSpecularOut)) {
                return makeError(Error::InvalidArgument);
            }
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(context.commandBuffer()));
        LumenNRDCompositeParams params{};
        params.denoisedDiffuse = writer.sampledImageHandle(denoisedDiffuse.view());
        if (compiledRoughSpecular_) {
            params.denoisedSpecular = writer.sampledImageHandle(denoisedSpecular.view());
            params.roughSpecular = writer.storageImageHandle(roughSpecularOut.view());
        }
        params.position = writer.sampledImageHandle(position.view());
        params.diffuse = writer.sampledImageHandle(diffuse.view());
        params.directColor = writer.sampledImageHandle(directColor.view());
        params.indirectDiffuse = writer.storageImageHandle(indirectDiffuse.view());
        params.color = writer.storageImageHandle(color.view());
        params.width = context.width();
        params.height = context.height();
        params.flags = compiledRoughSpecular_ ? 1u : 0u;

        const uint64_t abi = compiledRoughSpecular_
            ? (kLumenNRDCompositeABI | kLumenNRDCompositeRoughSpecularABIBit)
            : kLumenNRDCompositeABI;
        auto encoded = writer.encode(params, abi);
        if (!encoded) { return makeError(encoded.error()); }
        return kernel_.dispatch(
            context.commandBuffer(),
            *encoded,
            (context.width() + 7u) / 8u,
            (context.height() + 7u) / 8u,
            1u);
    }

private:
    static bool validTexture(TextureHandle texture)
    {
        return texture.valid() && texture.texture() != nullptr && texture.view() != nullptr;
    }

    bool roughSpecularEnabled() const
    {
        const auto value = properties().find("roughSpecular");
        return value != properties().end() && value->is_boolean() && value->get<bool>();
    }

    Device* device_ = nullptr;
    ComputeKernel kernel_;
    bool compiledRoughSpecular_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createNrdDenoisePass()
{
    return std::make_unique<NRDDenoisePass>();
}

std::unique_ptr<RenderGraphPass> createLumenNrdCompositePass()
{
    return std::make_unique<LumenNRDCompositePass>();
}

} // namespace metallic::render::builtin_pass
