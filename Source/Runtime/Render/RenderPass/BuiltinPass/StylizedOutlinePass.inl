// Included inside metallic::render::builtin_pass anonymous namespace in StrandPass.cpp.

class StylizedOutlinePass final : public ComputePass
{
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        auto& sourceColor = r.addTextureInput("sourceColor", "Pre-DLSS HDR scene color")
                                .sampledRead();
        sourceColor.format = hdrFormat;
        auto& sceneDepth = r.addTextureInput("sceneDepth", "VBuffer reversed-Z depth (D32Sfloat)")
                               .sampledRead();
        sceneDepth.format = Format::D32Sfloat;
        auto& toonMask = r.addTextureInput("toonSurfaceMask", "Optional packed 8-bit stylized toon surface mask (R8Uint)")
                             .sampledRead()
                             .setOptional();
        toonMask.format = Format::R8Uint;
        auto& sceneNormal = r.addTextureInput("sceneNormal", "Optional world shading normal (Deferred.lumenNormal, RGBA16F)")
                                .sampledRead()
                                .setOptional();
        sceneNormal.format = Format::RGBA16Sfloat;
        auto& diffuseAlbedo = r.addTextureInput("diffuseAlbedo", "Optional diffuse albedo (Deferred.lumenDiffuseAlbedo, RGBA16F)")
                                  .sampledRead()
                                  .setOptional();
        diffuseAlbedo.format = Format::RGBA16Sfloat;

        auto& outColor = r.addTextureOutput("color", "HDR scene with distance-adaptive Depth-Offset Blade Rim and chromatic stylized ink outlines")
                             .storageWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = hdrFormat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* sourceColor = context.input("sourceColor");
        if (auto* color = context.output("color")) {
            color->hdrPreExposure = (preExposedHdrEnabled() && sourceColor != nullptr)
                ? sourceColor->hdrPreExposure : 1.0f;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Enable Stylized Toon Outline & Blade Rim", true),
            runtimeFloatSetting("outlineWidthPx", "Base Outline Width (px)", 1.48f, 0.4f, 3.0f),
            runtimeFloatSetting("faceWidthScale", "Face Fine-Line Width Scale", 0.56f, 0.25f, 1.0f),
            runtimeFloatSetting("outlineOpacity", "Outline Ink Opacity", 0.90f, 0.0f, 1.0f),
            runtimeFloatSetting("distanceRefM", "Distance-Adaptive Reference (m)", 1.65f, 0.5f, 5.0f),
            runtimeFloatSetting("depthThreshold", "Relative Depth Edge Threshold", 0.013f, 0.003f, 0.06f),
            runtimeFloatSetting("normalThreshold", "Crease Normal Threshold", 0.54f, 0.15f, 1.4f),
            runtimeFloatSetting("groupEdgeStrength", "OutlineGroup Seam Strength", 0.84f, 0.0f, 1.0f),
            runtimeFloatSetting("colorDarken", "Chromatic Ink Darkness", 0.18f, 0.08f, 0.70f),
            runtimeBoolSetting("rimEnabled", "Enable Depth-Offset Blade Rim", true),
            runtimeBoolSetting("useSceneRimLights", "Track Scene Key & Back-Rim Lights", true),
            runtimeFloatSetting("rimWidthPx", "Blade Rim Width (px)", 3.85f, 0.8f, 6.0f),
            runtimeFloatSetting("rimStrength", "Blade Rim Intensity", 1.15f, 0.0f, 2.5f),
            runtimeFloatSetting("rimDepthThreshold", "Blade Rim Depth Threshold", 0.020f, 0.005f, 0.08f),
            runtimeFloatSetting("rimFaceScale", "Face Blade Rim Scale", 0.48f, 0.0f, 1.0f),
            runtimeFloatSetting("rimAlbedoMix", "Blade Rim Albedo Tint Mix", 0.52f, 0.0f, 1.0f),
            runtimeFloatSetting("rimBackLightWeight", "Back-Rim Light Authority", 0.96f, 0.0f, 1.2f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device) {
            log = "StylizedOutlinePass requires an RHI device";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "StylizedOutlinePass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        const auto abi = parameterAbi<StylizedOutlineParams>(kStylizedOutlineABI);
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Toon/StylizedOutline",
             .entryPointName = "stylizedOutlineMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = abi, .debugName = "StylizedOutline.Main"},
            outlineKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto sourceColor = context.inputTexture("sourceColor");
        auto sceneDepth = context.inputTexture("sceneDepth");
        auto toonMask = context.inputTexture("toonSurfaceMask");
        auto sceneNormal = context.inputTexture("sceneNormal");
        auto diffuseAlbedo = context.inputTexture("diffuseAlbedo");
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
        const bool hasNormal = sceneNormal.valid() && sceneNormal.view() != nullptr;
        const bool hasAlbedo = diffuseAlbedo.valid() && diffuseAlbedo.view() != nullptr;
        const bool enabled = hasMask && props.value("enabled", true);
        const bool rimEnabled = enabled && hasNormal && props.value("rimEnabled", true);

        const auto norm3 = [](float3 v, float3 fb) -> float3 {
            const float l2 = dot(v, v);
            return l2 > 1e-12f ? (v * (1.0f / std::sqrt(l2))) : fb;
        };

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

        // Resolve primary key light + strongest camera-opposing back-rim light from RenderWorld.
        float3 keyLightDir{0.48f, 0.36f, 0.80f};
        float3 backRimDir{-0.58f, 0.28f, -0.76f};
        float backRimWeight = 0.0f;
        const float maxBackRimWeight = std::clamp(props.value("rimBackLightWeight", 0.92f), 0.0f, 1.2f);
        if (props.value("useSceneRimLights", true)) {
            if (const RenderWorld* world = context.world()) {
                std::vector<StrandSceneLight> sceneLights;
                std::vector<StrandDomLightCandidate> domLights;
                const float3 bodyApprox{0.0f, 1.25f, 0.0f};
                collectStrandSceneLights(world, bodyApprox, 4u, sceneLights, &domLights);
                if (!domLights.empty()) {
                    keyLightDir = norm3(domLights[0].toLight, keyLightDir);
                    float bestBackScore = -1.0f;
                    for (size_t i = 1; i < domLights.size(); ++i) {
                        const float3 cand = norm3(domLights[i].toLight, backRimDir);
                        // Prefer lights positioned behind/lateral relative to camera and opposite the key light.
                        const float behindCam = dot(cand, camFwd);
                        const float oppKey = 1.0f - std::clamp(dot(cand, keyLightDir), -1.0f, 1.0f);
                        if (behindCam > 0.05f || oppKey > 1.15f) {
                            const float s = domLights[i].weight * (0.65f + std::max(behindCam, 0.0f) + 0.55f * oppKey);
                            if (s > bestBackScore) {
                                bestBackScore = s;
                                backRimDir = cand;
                                // Scale gently by relative light power vs key light so weak fill never fakes a rim.
                                const float relRatio = std::clamp(domLights[i].weight / std::max(domLights[0].weight, 0.05f), 0.0f, 1.0f);
                                backRimWeight = maxBackRimWeight * std::clamp(0.45f + 0.85f * relRatio, 0.0f, 1.0f);
                            }
                        }
                    }
                }
            }
        } else {
            backRimWeight = maxBackRimWeight * 0.75f;
        }

        const auto readTint = [&](const char* key, float3 fallbackRec709) -> std::array<float, 3> {
            float3 rec = fallbackRec709;
            if (props.contains(key) && props[key].is_array() && props[key].size() >= 3) {
                const auto& arr = props[key];
                rec = {
                    std::clamp(arr[0].get<float>(), 0.04f, 1.5f),
                    std::clamp(arr[1].get<float>(), 0.04f, 1.5f),
                    std::clamp(arr[2].get<float>(), 0.04f, 1.5f),
                };
            }
            return color::fromLinearRec709({rec.x, rec.y, rec.z});
        };

        // Warm chestnut-rose skin ink vs cool royal-plum hair/cloth ink + luminous ivory-lavender rim tint.
        const auto skinBiasWorking = readTint("skinInkBias", {0.24f, 0.105f, 0.125f});
        const auto clothBiasWorking = readTint("clothInkBias", {0.135f, 0.085f, 0.245f});
        const auto rimTintWorking = readTint("rimTint", {1.00f, 0.94f, 1.00f});

        StylizedOutlineParams params{};
        params.sourceColor = writer.sampledImageHandle(sourceColor.view());
        params.sceneDepth = writer.sampledImageHandle(sceneDepth.view());
        params.toonSurfaceMask = hasMask ? writer.sampledImageHandle(toonMask.view()) : params.sourceColor;
        params.sceneNormal = hasNormal ? writer.sampledImageHandle(sceneNormal.view()) : params.sourceColor;
        params.diffuseAlbedo = hasAlbedo ? writer.sampledImageHandle(diffuseAlbedo.view()) : params.sourceColor;
        params.outColor = writer.storageImageHandle(outColor.view());
        params.width = width;
        params.height = height;
        const bool preExposed = preExposedHdrEnabled();
        const auto* sourceColorResource = context.input("sourceColor");
        const float hdrPreExposure = (preExposed && sourceColorResource != nullptr &&
            std::isfinite(sourceColorResource->hdrPreExposure) && sourceColorResource->hdrPreExposure > 0.0f)
            ? sourceColorResource->hdrPreExposure : 1.0f;
        params.flags = (enabled ? kStylizedOutlineFlagEnabled : 0u) |
                       (hasNormal ? kStylizedOutlineFlagHasNormal : 0u) |
                       (hasAlbedo ? kStylizedOutlineFlagHasAlbedo : 0u) |
                       (isOrtho ? kStylizedOutlineFlagOrtho : 0u) |
                       (rimEnabled ? kStylizedOutlineFlagRimEnabled : 0u) |
                       (preExposed ? kStylizedOutlineFlagPreExposedHdr : 0u);
        params.hdrPreExposure = hdrPreExposure;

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

        params.widthParams[0] = std::clamp(props.value("outlineWidthPx", 1.48f), 0.35f, 3.0f);
        params.widthParams[1] = std::clamp(props.value("faceWidthScale", 0.56f), 0.20f, 1.0f);
        params.widthParams[2] = std::clamp(props.value("distanceRefM", 1.65f), 0.25f, 10.0f);
        params.widthParams[3] = std::clamp(props.value("outlineOpacity", 0.90f), 0.0f, 1.0f);

        params.edgeParams[0] = std::clamp(props.value("depthThreshold", 0.013f), 0.002f, 0.10f);
        params.edgeParams[1] = std::clamp(props.value("normalThreshold", 0.54f), 0.10f, 1.80f);
        params.edgeParams[2] = std::clamp(props.value("groupEdgeStrength", 0.84f), 0.0f, 1.0f);
        params.edgeParams[3] = std::clamp(props.value("colorDarken", 0.18f), 0.05f, 0.75f);

        params.skinInkBias[0] = skinBiasWorking[0];
        params.skinInkBias[1] = skinBiasWorking[1];
        params.skinInkBias[2] = skinBiasWorking[2];
        params.skinInkBias[3] = std::clamp(props.value("minWidthPx", 0.55f), 0.35f, 1.5f);

        params.clothInkBias[0] = clothBiasWorking[0];
        params.clothInkBias[1] = clothBiasWorking[1];
        params.clothInkBias[2] = clothBiasWorking[2];
        params.clothInkBias[3] = std::clamp(props.value("maxWidthPx", 2.25f), 1.0f, 3.5f);

        params.rimKeyLightDirAndWidth[0] = keyLightDir.x;
        params.rimKeyLightDirAndWidth[1] = keyLightDir.y;
        params.rimKeyLightDirAndWidth[2] = keyLightDir.z;
        params.rimKeyLightDirAndWidth[3] = std::clamp(props.value("rimWidthPx", 3.85f), 0.6f, 6.5f);

        params.rimBackLightDirAndScale[0] = backRimDir.x;
        params.rimBackLightDirAndScale[1] = backRimDir.y;
        params.rimBackLightDirAndScale[2] = backRimDir.z;
        params.rimBackLightDirAndScale[3] = backRimWeight;

        params.rimParams[0] = std::clamp(props.value("rimStrength", 1.15f), 0.0f, 2.5f);
        params.rimParams[1] = std::clamp(props.value("rimDepthThreshold", 0.020f), 0.004f, 0.10f);
        params.rimParams[2] = std::clamp(props.value("rimFaceScale", 0.48f), 0.0f, 1.0f);
        params.rimParams[3] = std::clamp(props.value("rimBackCoolMix", 0.42f), 0.0f, 1.0f);

        params.rimTintAndAlbedoMix[0] = rimTintWorking[0];
        params.rimTintAndAlbedoMix[1] = rimTintWorking[1];
        params.rimTintAndAlbedoMix[2] = rimTintWorking[2];
        params.rimTintAndAlbedoMix[3] = std::clamp(props.value("rimAlbedoMix", 0.52f), 0.0f, 1.0f);

        const auto encoded = writer.encode(params, kStylizedOutlineABI);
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
        if (hasNormal) {
            uses.push_back({"sceneNormal", Access::TextureSampleRead});
        }
        if (hasAlbedo) {
            uses.push_back({"diffuseAlbedo", Access::TextureSampleRead});
        }

        const uint32_t gx = (width + 7u) / 8u;
        const uint32_t gy = (height + 7u) / 8u;
        const RenderGraphStage stages[] = {
            {"StylizedOutline",
             uses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "StylizedOutline");
                 return outlineKernel_.dispatch(cmd, *encoded, gx, gy, 1u);
             }},
        };
        return context.executeStages(stages);
    }

private:
    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }
    Device* device_ = nullptr;
    ComputeKernel outlineKernel_;
};
