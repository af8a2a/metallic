// Included inside metallic::render::builtin_pass anonymous namespace in StrandPass.cpp.

class ToonFaceCompositePass final : public ComputePass
{
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return {.features = SceneResourceFeatureBits::Materials};
    }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input,
                .inputs = {"accelerationStructure"},
                .recompileOnTransform = false};
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        auto& sourceColor = r.addTextureInput("sourceColor", "Pre-DLSS HDR scene color (RGBA32F)")
                                .sampledRead();
        sourceColor.format = Format::RGBA32Sfloat;
        auto& sceneDepth = r.addTextureInput("sceneDepth", "VBuffer reversed-Z depth (D32Sfloat)")
                               .sampledRead();
        sceneDepth.format = Format::D32Sfloat;
        auto& toonMask = r.addTextureInput("toonSurfaceMask", "Optional packed 8-bit stylized toon surface mask (R8Uint)")
                             .sampledRead()
                             .setOptional();
        toonMask.format = Format::R8Uint;
        auto& overlayLayer = r.addTextureInput("toonOverlayLayer", "Optional shaded HDR eye/eyebrow/eyelash overlay layer (RGBA16F)")
                                 .sampledRead()
                                 .setOptional();
        overlayLayer.format = Format::RGBA16Sfloat;
        auto& overlayDepth = r.addTextureInput("toonOverlayDepth", "Optional reversed-Z depth of toon overlay features (D32Sfloat)")
                                 .sampledRead()
                                 .setOptional();
        overlayDepth.format = Format::D32Sfloat;
        auto& scenePos = r.addTextureInput("scenePosition", "Optional world position (Deferred.lumenPosition, RGBA32F) for 3D RayQuery bangs shadow")
                             .sampledRead()
                             .setOptional();
        scenePos.format = Format::RGBA32Sfloat;
        auto& sceneNrm = r.addTextureInput("sceneNormal", "Optional world normal (Deferred.lumenNormal, RGBA16F) for 3D RayQuery bangs shadow")
                             .sampledRead()
                             .setOptional();
        sceneNrm.format = Format::RGBA16Sfloat;
        r.addAccelerationStructureInput("accelerationStructure", "Optional live skinned CLAS TLAS for 3D RayQuery Ground-Truth bangs shadow")
            .accelerationStructureRead()
            .setOptional();

        auto& outColor = r.addTextureOutput("color", "HDR scene with 3D RayQuery Ground-Truth face bangs shadow and eye/eyebrow/eyelash see-through")
                             .storageWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = Format::RGBA32Sfloat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        return r;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Enable Toon Face Composite", true),
            runtimeBoolSetting("bangsShadowEnabled", "Face-Only Bangs Shadow", true),
            runtimeIntSetting("bangsShadowMode", "Bangs Shadow Mode (0=RayQuery3D GT, 1=ScreenSpace)", 0, 0, 1),
            runtimeBoolSetting("useSceneKeyLight", "Track Scene Primary Key Light", true),
            runtimeIntSetting("bangsShadowRaySamples", "RayQuery GT Cone Samples", 8, 1, 16),
            runtimeFloatSetting("bangsShadowConeDegrees", "RayQuery GT Soft Penumbra Angle (deg)", 3.2f, 0.0f, 15.0f),
            runtimeFloatSetting("bangsShadowMinElevation", "RayQuery GT Min Light Elevation (sin)", 0.30f, 0.0f, 0.80f),
            runtimeFloatSetting("bangsShadowRayBiasM", "RayQuery GT Origin Normal Bias (m)", 0.0018f, 0.0005f, 0.01f),
            runtimeFloatSetting("bangsShadowMaxRayDistM", "RayQuery GT Max Bangs Distance (m)", 0.14f, 0.02f, 0.50f),
            runtimeFloatSetting("bangsShadowStrength", "Bangs Shadow Strength", 0.78f, 0.0f, 1.0f),
            runtimeFloatSetting("bangsShadowOffsetM", "Legacy SS Offset (m)", 0.014f, 0.002f, 0.06f),
            runtimeFloatSetting("bangsShadowMaxDepthDeltaM", "Legacy SS Max Depth Delta (m)", 0.085f, 0.01f, 0.25f),
            runtimeFloatSetting("bangsShadowSoftnessPx", "Legacy SS AA Radius (px)", 1.15f, 0.25f, 4.0f),
            runtimeFloatSetting("bangsShadowMinPx", "Legacy SS Min Screen Offset (px)", 2.0f, 0.5f, 12.0f),
            runtimeFloatSetting("bangsShadowMaxPx", "Legacy SS Max Screen Offset (px)", 22.0f, 4.0f, 64.0f),
            runtimeBoolSetting("seeThroughEnabled", "Eye/Eyebrow/Eyelash See-Through", true),
            runtimeFloatSetting("seeThroughMaxDepthDeltaM", "See-Through Max Depth Delta (m)", 0.085f, 0.01f, 0.25f),
            runtimeFloatSetting("eyeSeeThrough", "Eye/Liner See-Through Strength", 0.36f, 0.0f, 1.0f),
            runtimeFloatSetting("eyebrowSeeThrough", "Eyebrow See-Through Strength", 0.64f, 0.0f, 1.0f),
            runtimeFloatSetting("eyelashSeeThrough", "Eyelash See-Through Strength", 0.78f, 0.0f, 1.0f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device) {
            log = "ToonFaceCompositePass requires an RHI device";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        supportsRayQuery_ = device_->capabilities().rayQuery &&
                            device_->capabilities().rayTracingAccelerationStructure;

        std::vector<SlangMacroDefine> defines;
        std::vector<const char*> capabilities;
        if (supportsRayQuery_) {
            defines.push_back({"METALLIC_TOON_RAYQUERY", "1"});
            capabilities.push_back("spvRayQueryKHR");
        }

        const auto abi = parameterAbi<ToonFaceCompositeParams>(kToonFaceCompositeABI);
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Toon/ToonFaceComposite",
             .entryPointName = "toonFaceCompositeMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders",
             .capabilities = capabilities,
             .macroDefines = defines},
            {.parameters = abi, .debugName = "ToonFaceComposite.Main"},
            compositeKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto sourceColor = context.inputTexture("sourceColor");
        auto sceneDepth = context.inputTexture("sceneDepth");
        auto toonMask = context.inputTexture("toonSurfaceMask");
        auto overlayLayer = context.inputTexture("toonOverlayLayer");
        auto overlayDepth = context.inputTexture("toonOverlayDepth");
        auto scenePos = context.inputTexture("scenePosition");
        auto sceneNrm = context.inputTexture("sceneNormal");
        auto* tlas = context.inputAccelerationStructure("accelerationStructure");
        auto outColor = context.outputTexture("color");
        if (!sourceColor.valid() || !sceneDepth.valid() || !outColor.valid()) {
            return makeError(Error::InvalidArgument);
        }
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        const uint32_t width = context.width();
        const uint32_t height = context.height();
        const auto& props = context.properties();

        const bool hasMask = toonMask.valid() && toonMask.view() != nullptr;
        const bool hasOverlay = overlayLayer.valid() && overlayLayer.view() != nullptr &&
                                overlayDepth.valid() && overlayDepth.view() != nullptr;
        const bool hasWorldPos = scenePos.valid() && scenePos.view() != nullptr;
        const bool hasWorldNormal = sceneNrm.valid() && sceneNrm.view() != nullptr;
        const bool enabled = hasMask && props.value("enabled", true);
        const bool bangsShadowEnabled = props.value("bangsShadowEnabled", true);
        const bool seeThroughEnabled = props.value("seeThroughEnabled", true);
        const uint32_t bangsShadowMode = static_cast<uint32_t>(std::clamp(props.value("bangsShadowMode", 0), 0, 1));

        // Resolve live skinned CLAS TLAS + stream instance buffer + SceneMaterialData buffer for 3D RayQuery GT.
        bool useRayQuery3D = false;
        ShaderAccelerationStructure tlasHandle{};
        ShaderBuffer streamInstancesHandle{};
        ShaderBuffer materialsHandle{};
        uint32_t streamInstanceCount = 0u;
        uint32_t materialCount = 0u;
        if (enabled && bangsShadowEnabled && supportsRayQuery_ &&
            bangsShadowMode == kToonBangsShadowModeRayQuery3D && tlas != nullptr) {
            const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
            const scene::Scene* scene =
                (context.preparedScene() && context.preparedScene()->sourceScene)
                    ? context.preparedScene()->sourceScene
                    : (context.world() ? context.world()->scene() : context.runtimeScene());
            const uint64_t sceneIdentity = scene ? scene->resourceIdentity() : 0u;
            const MeshletStreamRayTracingView* rtView =
                gpuScene ? gpuScene->rayTracingStreamForAccelerationStructure(tlas, context.frameIndex(), sceneIdentity)
                         : nullptr;
            const auto* prepared = context.preparedScene();
            Buffer* materialBuf =
                (prepared && prepared->snapshot && prepared->snapshot->pathTraceResources &&
                 prepared->snapshot->pathTraceResources->valid())
                    ? prepared->snapshot->pathTraceResources->materialBuffer()
                    : nullptr;
            if (rtView != nullptr && rtView->valid() && rtView->stream.instanceBuffer != nullptr &&
                materialBuf != nullptr && materialBuf->desc().size >= sizeof(SceneMaterialData)) {
                tlasHandle = writer.accelerationStructure(tlas);
                streamInstancesHandle = writer.buffer(rtView->stream.instanceBuffer);
                materialsHandle = writer.buffer(materialBuf);
                streamInstanceCount = static_cast<uint32_t>(
                    std::min<uint64_t>(rtView->stream.instanceBuffer->desc().size / sizeof(MeshletStreamGPUInstance), UINT32_MAX));
                const uint32_t maxMats = static_cast<uint32_t>(
                    std::min<uint64_t>(materialBuf->desc().size / sizeof(SceneMaterialData), UINT32_MAX));
                materialCount = (scene && !scene->materials().empty())
                                    ? std::min<uint32_t>(static_cast<uint32_t>(scene->materials().size()), maxMats)
                                    : maxMats;
                useRayQuery3D = (streamInstanceCount > 0u && materialCount > 0u);
            }
        }

        const auto norm3 = [](float3 v, float3 fb) -> float3 {
            const float l2 = dot(v, v);
            return l2 > 1e-12f ? (v * (1.0f / std::sqrt(l2))) : fb;
        };

        // Extract exact camera basis from active ViewConstants.
        float3 camRight{1.0f, 0.0f, 0.0f};
        float3 camUp{0.0f, 1.0f, 0.0f};
        float3 camFwd{0.0f, 0.0f, -1.0f};
        float3 camEye{0.0f, 1.4f, 2.0f};
        float tanHalfFovY = std::tan(38.0f * 0.5f * std::numbers::pi_v<float> / 180.0f);
        float tanHalfFovX = tanHalfFovY * (float(std::max(width, 1u)) / float(std::max(height, 1u)));
        float zNear = 0.02f;
        float zFar = 100.0f;
        bool isOrtho = false;
        if (const auto* view = context.viewConstants()) {
            const float3 rh{view->currentBasis.rightHalfFov[0], view->currentBasis.rightHalfFov[1], view->currentBasis.rightHalfFov[2]};
            const float3 uh{view->currentBasis.upHalfFov[0], view->currentBasis.upHalfFov[1], view->currentBasis.upHalfFov[2]};
            const float3 fw{view->currentBasis.forward[0], view->currentBasis.forward[1], view->currentBasis.forward[2]};
            const float rLen = std::sqrt(dot(rh, rh));
            const float uLen = std::sqrt(dot(uh, uh));
            if (rLen > 1e-5f && std::isfinite(rLen)) {
                camRight = rh * (1.0f / rLen);
                tanHalfFovX = rLen;
            }
            if (uLen > 1e-5f && std::isfinite(uLen)) {
                camUp = uh * (1.0f / uLen);
                tanHalfFovY = uLen;
            }
            camFwd = norm3(fw, camFwd);
            camEye = {view->current.eye[0], view->current.eye[1], view->current.eye[2]};
            if (std::isfinite(view->current.clipOrtho[0]) && view->current.clipOrtho[0] > 0.0f) {
                zNear = view->current.clipOrtho[0];
            }
            if (std::isfinite(view->current.clipOrtho[1]) && view->current.clipOrtho[1] > zNear) {
                zFar = view->current.clipOrtho[1];
            }
            isOrtho = view->currentBasis.upHalfFov[3] > 0.5f;
        }

        // Resolve direction TOWARD the strongest key light for bangs shadow casting.
        float3 lightToKey{0.45f, 0.45f, 0.77f};
        if (props.contains("bangsShadowLightDir") && props["bangsShadowLightDir"].is_array() &&
            props["bangsShadowLightDir"].size() >= 3) {
            const auto& arr = props["bangsShadowLightDir"];
            lightToKey = norm3({arr[0].get<float>(), arr[1].get<float>(), arr[2].get<float>()}, lightToKey);
        }
        if (props.value("useSceneKeyLight", true)) {
            if (const RenderWorld* world = context.world()) {
                std::vector<StrandSceneLight> sceneLights;
                std::vector<StrandDomLightCandidate> domLights;
                const float3 headApprox{0.0f, 1.56f, 0.08f};
                collectStrandSceneLights(world, headApprox, 1u, sceneLights, &domLights);
                if (!domLights.empty()) {
                    lightToKey = norm3(domLights[0].toLight, lightToKey);
                }
            }
        }

        float3 tintRec709{0.72f, 0.54f, 0.65f};
        if (props.contains("bangsShadowTint") && props["bangsShadowTint"].is_array() &&
            props["bangsShadowTint"].size() >= 3) {
            const auto& arr = props["bangsShadowTint"];
            tintRec709 = {
                std::clamp(arr[0].get<float>(), 0.05f, 1.0f),
                std::clamp(arr[1].get<float>(), 0.05f, 1.0f),
                std::clamp(arr[2].get<float>(), 0.05f, 1.0f),
            };
        }
        const auto tintWorking = color::fromLinearRec709({tintRec709.x, tintRec709.y, tintRec709.z});

        ToonFaceCompositeParams params{};
        params.sourceColor = writer.sampledImageHandle(sourceColor.view());
        params.sceneDepth = writer.sampledImageHandle(sceneDepth.view());
        params.toonSurfaceMask = hasMask ? writer.sampledImageHandle(toonMask.view()) : params.sourceColor;
        params.toonOverlayLayer = hasOverlay ? writer.sampledImageHandle(overlayLayer.view()) : params.sourceColor;
        params.toonOverlayDepth = hasOverlay ? writer.sampledImageHandle(overlayDepth.view()) : params.sceneDepth;
        params.scenePosition = hasWorldPos ? writer.sampledImageHandle(scenePos.view()) : params.sourceColor;
        params.sceneNormal = hasWorldNormal ? writer.sampledImageHandle(sceneNrm.view()) : params.sourceColor;
        params.outColor = writer.storageImageHandle(outColor.view());
        params.tlas = tlasHandle;
        params.streamInstances = streamInstancesHandle;
        params.materials = materialsHandle;
        params.width = width;
        params.height = height;
        params.flags = (enabled ? kToonCompositeFlagEnabled : 0u) |
                       (bangsShadowEnabled ? kToonCompositeFlagBangsShadow : 0u) |
                       (seeThroughEnabled ? kToonCompositeFlagSeeThrough : 0u) |
                       (hasOverlay ? kToonCompositeFlagHasOverlay : 0u) |
                       (isOrtho ? kToonCompositeFlagOrtho : 0u) |
                       (useRayQuery3D ? kToonCompositeFlagRayQuery3D : 0u) |
                       (hasWorldPos ? kToonCompositeFlagHasWorldPos : 0u) |
                       (hasWorldNormal ? kToonCompositeFlagHasWorldNormal : 0u);
        params.frameIndex = static_cast<uint32_t>(context.frameIndex());
        params.streamInstanceCount = streamInstanceCount;
        params.materialCount = materialCount;
        params.rayQuerySamples = static_cast<uint32_t>(std::clamp(props.value("bangsShadowRaySamples", 8), 1, 16));

        params.camRight[0] = camRight.x;
        params.camRight[1] = camRight.y;
        params.camRight[2] = camRight.z;
        params.camRight[3] = tanHalfFovX;
        params.camUp[0] = camUp.x;
        params.camUp[1] = camUp.y;
        params.camUp[2] = camUp.z;
        params.camUp[3] = tanHalfFovY;
        params.camFwd[0] = camFwd.x;
        params.camFwd[1] = camFwd.y;
        params.camFwd[2] = camFwd.z;
        params.camFwd[3] = zNear;
        params.camEye[0] = camEye.x;
        params.camEye[1] = camEye.y;
        params.camEye[2] = camEye.z;
        params.camEye[3] = zFar;

        params.lightDirAndOffset[0] = lightToKey.x;
        params.lightDirAndOffset[1] = lightToKey.y;
        params.lightDirAndOffset[2] = lightToKey.z;
        params.lightDirAndOffset[3] = std::clamp(props.value("bangsShadowOffsetM", 0.014f), 0.0f, 0.10f);

        params.bangsShadowParams[0] = std::clamp(props.value("bangsShadowMaxDepthDeltaM", 0.085f), 0.005f, 0.50f);
        params.bangsShadowParams[1] = std::clamp(props.value("bangsShadowSoftnessPx", 1.15f), 0.25f, 6.0f);
        params.bangsShadowParams[2] = std::clamp(props.value("bangsShadowStrength", 0.78f), 0.0f, 1.0f);
        params.bangsShadowParams[3] = std::clamp(props.value("bangsShadowMaxPx", 22.0f), 2.0f, 64.0f);

        params.bangsShadowTint[0] = tintWorking[0];
        params.bangsShadowTint[1] = tintWorking[1];
        params.bangsShadowTint[2] = tintWorking[2];
        params.bangsShadowTint[3] = std::clamp(props.value("bangsShadowMinPx", 2.0f), 0.5f, 16.0f);

        params.seeThroughParams[0] = std::clamp(props.value("seeThroughMaxDepthDeltaM", 0.085f), 0.005f, 0.50f);
        params.seeThroughParams[1] = std::clamp(props.value("eyeSeeThrough", 0.36f), 0.0f, 1.0f);
        params.seeThroughParams[2] = std::clamp(props.value("eyebrowSeeThrough", 0.64f), 0.0f, 1.0f);
        params.seeThroughParams[3] = std::clamp(props.value("eyelashSeeThrough", 0.78f), 0.0f, 1.0f);

        const float coneDeg = std::clamp(props.value("bangsShadowConeDegrees", 3.2f), 0.0f, 18.0f);
        params.rayQueryParams[0] = coneDeg * (std::numbers::pi_v<float> / 180.0f);
        params.rayQueryParams[1] = std::clamp(props.value("bangsShadowMinElevation", 0.30f), 0.0f, 0.85f);
        params.rayQueryParams[2] = std::clamp(props.value("bangsShadowRayBiasM", 0.0018f), 0.0005f, 0.015f);
        params.rayQueryParams[3] = std::clamp(props.value("bangsShadowMaxRayDistM", 0.14f), 0.02f, 0.50f);

        const auto encoded = writer.encode(params, kToonFaceCompositeABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        using Access = RenderGraphResourceAccess;
        std::vector<RenderGraphStageUse> uses{
            {"sourceColor", Access::TextureSampleRead},
            {"sceneDepth", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
        };
        if (hasMask) {
            uses.push_back({"toonSurfaceMask", Access::TextureSampleRead});
        }
        if (hasOverlay) {
            uses.push_back({"toonOverlayLayer", Access::TextureSampleRead});
            uses.push_back({"toonOverlayDepth", Access::TextureSampleRead});
        }
        if (hasWorldPos) {
            uses.push_back({"scenePosition", Access::TextureSampleRead});
        }
        if (hasWorldNormal) {
            uses.push_back({"sceneNormal", Access::TextureSampleRead});
        }
        if (useRayQuery3D) {
            uses.push_back({"accelerationStructure", Access::AccelerationStructureShaderRead});
        }

        const uint32_t gx = (width + 7u) / 8u;
        const uint32_t gy = (height + 7u) / 8u;
        const RenderGraphStage stages[] = {
            {"ToonFaceComposite",
             uses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "ToonFaceComposite");
                 return compositeKernel_.dispatch(cmd, *encoded, gx, gy, 1u);
             }},
        };
        return context.executeStages(stages);
    }

private:
    Device* device_ = nullptr;
    bool supportsRayQuery_ = false;
    ComputeKernel compositeKernel_;
};
