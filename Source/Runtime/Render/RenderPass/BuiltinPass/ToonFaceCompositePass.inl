// Included inside metallic::render::builtin_pass anonymous namespace in StrandPass.cpp.

class ToonFaceCompositePass final : public UnsafePass
{
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures};
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input,
                .inputs = {"sceneDepth"},
                .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
    }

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
        auto& overlayLayer = r.addTextureInput("toonOverlayLayer", "Optional shaded HDR eye/eyebrow/eyelash overlay layer (RGBA16F)")
                                 .sampledRead()
                                 .setOptional();
        overlayLayer.format = Format::RGBA16Sfloat;
        auto& overlayDepth = r.addTextureInput("toonOverlayDepth", "Optional reversed-Z depth of toon overlay features (D32Sfloat)")
                                 .sampledRead()
                                 .setOptional();
        overlayDepth.format = Format::D32Sfloat;
        auto& scenePos = r.addTextureInput("scenePosition", "Optional world position (Deferred.lumenPosition, RGBA32F) for 3D bangs shadow")
                             .sampledRead()
                             .setOptional();
        scenePos.format = Format::RGBA32Sfloat;
        auto& sceneNrm = r.addTextureInput("sceneNormal", "Optional world normal (Deferred.lumenNormal, RGBA16F) for 3D bangs shadow")
                             .sampledRead()
                             .setOptional();
        sceneNrm.format = Format::RGBA16Sfloat;
        r.addAccelerationStructureInput("accelerationStructure", "Optional live skinned CLAS TLAS for 3D RayQuery Ground-Truth bangs shadow")
            .accelerationStructureRead()
            .setOptional();

        auto& outColor = r.addTextureOutput("color", "HDR scene with face-only bangs shadow (RayQuery GT / Ortho Hair SM / SS) and eye/eyebrow/eyelash see-through")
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
            runtimeBoolSetting("enabled", "Enable Toon Face Composite", true),
            runtimeBoolSetting("bangsShadowEnabled", "Face-Only Bangs Shadow", true),
            runtimeIntSetting("bangsShadowMode", "Bangs Shadow Mode (0=RayQuery3D GT, 1=ScreenSpace, 2=OrthoHairSM)", 0, 0, 2),
            runtimeBoolSetting("useSceneKeyLight", "Track Scene Primary Key Light", true),
            runtimeIntSetting("bangsShadowRaySamples", "RayQuery GT Cone Samples", 8, 1, 16),
            runtimeIntSetting("bangsShadowMapRes", "Ortho Hair SM Resolution (px)", 1024, 256, 2048),
            runtimeFloatSetting("bangsShadowOrthoHalfExtentM", "Ortho Hair SM Half Extent (m)", 0.24f, 0.12f, 0.60f),
            runtimeFloatSetting("bangsShadowOrthoDepthSpanM", "Ortho Hair SM Depth Span (m)", 0.64f, 0.20f, 2.00f),
            runtimeIntSetting("bangsShadowPcssSamples", "Ortho Hair SM PCSS Taps", 12, 1, 16),
            runtimeFloatSetting("bangsShadowConeDegrees", "Soft Penumbra Half-Angle (deg)", 2.6f, 0.0f, 15.0f),
            runtimeFloatSetting("bangsShadowMinElevation", "Min Light Elevation Floor (sin)", 0.30f, 0.0f, 0.80f),
            runtimeFloatSetting("bangsShadowRayBiasM", "Origin Normal Bias (m)", 0.0018f, 0.0005f, 0.01f),
            runtimeFloatSetting("bangsShadowMaxRayDistM", "Max Bangs Distance (m)", 0.14f, 0.02f, 0.50f),
            runtimeFloatSetting("bangsShadowStrength", "Bangs Shadow Strength", 0.82f, 0.0f, 1.0f),
            runtimeFloatSetting("bangsShadowOffsetM", "Legacy SS Offset (m)", 0.016f, 0.002f, 0.06f),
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
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "ToonFaceCompositePass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        if (auto r = history_.initialize(*device_); !r) {
            return r;
        }
        supportsRayQuery_ = device_->capabilities().rayQuery &&
                            device_->capabilities().rayTracingAccelerationStructure;

        // 1. Hardware depth-only Hair-Bangs-Only orthographic shadow raster pipeline (zero RT required).
        {
            auto compileStage = [&](const char* entry, std::unique_ptr<ShaderModule>& outMod) -> Result<> {
                auto compiled = ShaderRegistry::instance().getShader(
                    {.moduleName = "Features/Toon/ToonFaceComposite",
                     .entryPointName = entry,
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    log);
                if (!compiled) {
                    return makeError(compiled.error());
                }
                auto mod = ShaderRegistry::instance().getShaderModule(
                    *device_, {.spirv = compiled->spirv, .debugName = entry});
                if (!mod) {
                    return makeError(mod.error());
                }
                outMod = std::move(*mod);
                return {};
            };
            if (auto r = compileStage("toonBangsShadowDepthVertexMain", shadowDepthVS_); !r) { return r; }
            if (auto r = compileStage("toonBangsShadowDepthFragmentMain", shadowDepthFS_); !r) { return r; }
            auto pipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, {
                .vertexShader = {shadowDepthVS_.get()},
                .fragmentShader = {shadowDepthFS_.get()},
                .colorAttachmentCount = 0u,
                .depthStencilFormat = Format::D32Sfloat,
                .topology = PrimitiveTopology::TriangleList,
                .rasterization = {.cullMode = CullMode::None},
                .depthStencil = {.depthTestEnable = true,
                                 .depthWriteEnable = true,
                                 .depthCompareOp = CompareOp::LessEqual},
                .usesBindlessHeap = true,
            });
            if (!pipe) {
                log += resultMessage("createGraphicsPipeline(ToonBangsShadowDepth)", makeError(pipe.error()));
                log += '\n';
                return makeError(pipe.error());
            }
            shadowDepthPipeline_ = std::move(*pipe);
        }

        // 2. Main compute composite kernel (supports RayQuery GT, Ortho Hair SM PCSS, and ScreenSpace).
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
        const uint32_t bangsShadowMode = static_cast<uint32_t>(std::clamp(props.value("bangsShadowMode", 0), 0, 2));

        const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        const scene::Scene* scene =
            (context.preparedScene() && context.preparedScene()->sourceScene)
                ? context.preparedScene()->sourceScene
                : (context.world() ? context.world()->scene() : context.runtimeScene());
        const uint64_t sceneIdentity = scene ? scene->resourceIdentity() : 0u;

        // Resolve live skinned CLAS TLAS + stream instance buffer + SceneMaterialData buffer for Mode 0 (RayQuery GT).
        bool useRayQuery3D = false;
        ShaderAccelerationStructure tlasHandle{};
        ShaderBuffer streamInstancesHandle{};
        ShaderBuffer materialsHandle{};
        uint32_t streamInstanceCount = 0u;
        uint32_t materialCount = 0u;
        if (enabled && bangsShadowEnabled && supportsRayQuery_ &&
            bangsShadowMode == kToonBangsShadowModeRayQuery3D && tlas != nullptr) {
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

        const float coneDeg = std::clamp(props.value("bangsShadowConeDegrees", 2.6f), 0.0f, 18.0f);
        const float coneRad = coneDeg * (std::numbers::pi_v<float> / 180.0f);
        const float minElevation = std::clamp(props.value("bangsShadowMinElevation", 0.30f), 0.0f, 0.85f);
        const float originBiasM = std::clamp(props.value("bangsShadowRayBiasM", 0.0018f), 0.0005f, 0.015f);
        const float maxRayDistM = std::clamp(props.value("bangsShadowMaxRayDistM", 0.14f), 0.02f, 0.50f);

        // Prepare Mode 2: Local Head-Focused Orthographic Hair-Bangs-Only Shadow Map + Blocker-Aware PCSS.
        constexpr const char* kBangsShadowName = "toonBangsShadowDepth";
        const uint32_t shadowMapRes = static_cast<uint32_t>(std::clamp(props.value("bangsShadowMapRes", 1024), 256, 2048));
        const uint32_t pcssSamples = static_cast<uint32_t>(std::clamp(props.value("bangsShadowPcssSamples", 12), 1, 16));
        const float orthoHalfExtentM = std::clamp(props.value("bangsShadowOrthoHalfExtentM", 0.24f), 0.12f, 0.60f);
        const float orthoDepthSpanM = std::clamp(props.value("bangsShadowOrthoDepthSpanM", 0.64f), 0.20f, 2.00f);

        bool useOrthoShadowMap = false;
        std::optional<EncodedParameters> rasterEncoded;
        HistoryTextureRef shadowTex{};
        uint32_t rasterVertexCount = 0u;
        float orthoRightRow[4]{};
        float orthoUpRow[4]{};
        float orthoDepthRow[4]{};
        float orthoMeta[4]{};

        if (enabled && bangsShadowEnabled && !useRayQuery3D &&
            bangsShadowMode == kToonBangsShadowModeOrthoHairSM &&
            shadowDepthPipeline_ && gpuScene != nullptr && scene != nullptr) {
            const MeshletStreamShadowGeometryView* shadowStream =
                gpuScene->latestShadowGeometry(context.frameIndex(), sceneIdentity);
            if (shadowStream != nullptr && shadowStream->valid() && shadowStream->owner->sceneReady()) {
                const scene::MeshletStreamAsset& asset = *shadowStream->asset;
                const bool cacheStale =
                    !cachedBangsClustersBuf_ ||
                    cachedBangsSceneId_ != sceneIdentity ||
                    cachedBangsGeometryRev_ != shadowStream->geometryRevision ||
                    cachedBangsInstanceRev_ != shadowStream->instanceStateRevision;
                bool wroteTransfer = false;
                if (cacheStale) {
                    cachedBangsClustersBuf_.reset();
                    cachedBangsClusterCount_ = 0u;
                    cachedMaxClusterTris_ = std::max(asset.maxClusterTriangles(), 1u);
                    cachedBangsSceneId_ = sceneIdentity;
                    cachedBangsGeometryRev_ = shadowStream->geometryRevision;
                    cachedBangsInstanceRev_ = shadowStream->instanceStateRevision;

                    std::vector<std::array<uint32_t, 4>> clusters;
                    float3 bbMin{1e9f, 1e9f, 1e9f};
                    float3 bbMax{-1e9f, -1e9f, -1e9f};
                    bool hasBounds = false;

                    const size_t instCount = std::min(asset.instances().size(), shadowStream->runtimeRenderNodeIndices.size());
                    const auto& renderNodes = scene->renderNodes();
                    const auto& materials = scene->materials();
                    for (uint32_t instIdx = 0u; instIdx < instCount; ++instIdx) {
                        if (!shadowStream->publishedRegionInstances.empty() &&
                            !shadowStream->publishedRegionInstances[instIdx]) {
                            continue;
                        }
                        const uint32_t nodeIdx = shadowStream->runtimeRenderNodeIndices[instIdx];
                        if (nodeIdx >= renderNodes.size()) {
                            continue;
                        }
                        const scene::RenderNode& node = renderNodes[nodeIdx];
                        if (!node.visible || node.materialIndex < 0 ||
                            static_cast<size_t>(node.materialIndex) >= materials.size()) {
                            continue;
                        }
                        const uint32_t matMask = materials[static_cast<size_t>(node.materialIndex)].toonSurfaceMask;
                        if ((matMask & kToonSurfaceClassMask) != kToonSurfaceClassHairBangs) {
                            continue;
                        }
                        const auto& inst = asset.instances()[instIdx];
                        if (inst.primitiveIndex < asset.primitives().size()) {
                            const auto& lb = asset.primitives()[inst.primitiveIndex].bounds;
                            if (lb.valid != 0u) {
                                const float3 corners[2] = {
                                    {lb.min[0], lb.min[1], lb.min[2]},
                                    {lb.max[0], lb.max[1], lb.max[2]},
                                };
                                for (int c = 0; c < 8; ++c) {
                                    const float4 lp{
                                        corners[(c >> 0) & 1].x,
                                        corners[(c >> 1) & 1].y,
                                        corners[(c >> 2) & 1].z,
                                        1.0f,
                                    };
                                    const float4 wp = node.worldMatrix * lp;
                                    bbMin.x = std::min(bbMin.x, wp.x);
                                    bbMin.y = std::min(bbMin.y, wp.y);
                                    bbMin.z = std::min(bbMin.z, wp.z);
                                    bbMax.x = std::max(bbMax.x, wp.x);
                                    bbMax.y = std::max(bbMax.y, wp.y);
                                    bbMax.z = std::max(bbMax.z, wp.z);
                                    hasBounds = true;
                                }
                            }
                        }
                        // Select full-detail LOD-0 clusters (matching VBuffer & CLAS RayQuery GT)
                        // instead of coarsest terminal fallback groups that simplify thin bangs gaps.
                        if (inst.primitiveIndex < asset.primitives().size()) {
                            const auto& prim = asset.primitives()[inst.primitiveIndex];
                            const size_t beforeCount = clusters.size();
                            const auto groups = asset.groups();
                            for (uint32_t gLocal = 0u; gLocal < prim.groupCount; ++gLocal) {
                                const uint32_t groupIdx = prim.groupOffset + gLocal;
                                if (groupIdx >= groups.size()) {
                                    continue;
                                }
                                const auto& grp = groups[groupIdx];
                                if (grp.lodLevel != 0u) {
                                    continue;
                                }
                                for (uint32_t ci = 0u; ci < grp.clusterCount; ++ci) {
                                    clusters.push_back({instIdx, grp.pageIndex, ci, 0u});
                                }
                            }
                            if (clusters.size() == beforeCount) {
                                for (uint32_t groupIdx : asset.primitiveTerminalGroups(inst.primitiveIndex)) {
                                    const auto& grp = groups[groupIdx];
                                    for (uint32_t ci = 0u; ci < grp.clusterCount; ++ci) {
                                        clusters.push_back({instIdx, grp.pageIndex, ci, 0u});
                                    }
                                }
                            }
                        }
                    }

                    if (hasBounds) {
                        cachedBangsFallbackCenter_ = (bbMin + bbMax) * 0.5f;
                    }
                    if (!clusters.empty()) {
                        const uint64_t bytes = clusters.size() * sizeof(std::array<uint32_t, 4>);
                        auto bufRes = device_->createBuffer(BufferDesc{
                            .size = bytes,
                            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                            .memoryLocation = MemoryLocation::Device,
                        });
                        if (!bufRes || !*bufRes) {
                            return makeError(bufRes ? Error::Failure : bufRes.error());
                        }
                        if (auto r = stageAndCopy(*device_, commands, bufRes->get(), 0,
                                                  clusters.data(), static_cast<size_t>(bytes), wroteTransfer);
                            !r) {
                            return r;
                        }
                        cachedBangsClustersBuf_ = std::move(*bufRes);
                        cachedBangsClusterCount_ = static_cast<uint32_t>(clusters.size());
                    }
                }

                if (wroteTransfer) {
                    if (auto r = transferToShadersBarrier(commands); !r) {
                        return r;
                    }
                }

                if (cachedBangsClustersBuf_ && cachedBangsClusterCount_ > 0u) {
                    if (auto r = shadowStream->owner->cmdPrepareShadowGeometry(commands); !r) {
                        return r;
                    }
                    if (auto* frameCtx = RenderFrameContext::from(commands)) {
                        frameCtx->retain(shadowStream->owner);
                    }
                    if (auto r = commands.retainResource(cachedBangsClustersBuf_); !r) {
                        return r;
                    }

                    const TextureDesc shadowDesc{
                        .type = TextureType::Texture2D,
                        .usage = TextureUsageBits::Sampled | TextureUsageBits::DepthStencilAttachment,
                        .format = Format::D32Sfloat,
                        .width = shadowMapRes,
                        .height = shadowMapRes,
                        .depth = 1,
                        .mipCount = 1,
                        .layerCount = 1,
                        .memoryLocation = MemoryLocation::Device,
                    };
                    history_.beginFrame(context.frameIndex());
                    if (auto r = history_.ensureTexture(
                            kBangsShadowName, shadowDesc, TextureViewDesc{.format = Format::D32Sfloat});
                        !r) {
                        return r;
                    }
                    shadowTex = history_.texture(kBangsShadowName, HistorySlot::Current);
                    if (shadowTex.texture != nullptr && shadowTex.view != nullptr) {
                        // Exact same light elevation floor as RayQuery GT.
                        float3 lEff = lightToKey;
                        if (lEff.y < minElevation) {
                            lEff.y = minElevation;
                            lEff = norm3(lEff, float3{0.45f, 0.45f, 0.77f});
                        }
                        const float3 refAxis =
                            (std::abs(lEff.y) < 0.95f) ? float3{0.0f, 1.0f, 0.0f} : float3{1.0f, 0.0f, 0.0f};
                        const float3 lightRight = norm3(cross(refAxis, lEff), float3{1.0f, 0.0f, 0.0f});
                        const float3 lightUp = cross(lEff, lightRight);

                        // Live animated head/face anchor (tracks walk, root motion, head turn with zero lag).
                        float3 headCenterWS = cachedBangsFallbackCenter_;
                        if (const auto* rig = context.subsystem<CharacterRigSubsystem>();
                            rig && rig->hasActiveRigForScene(scene)) {
                            CharacterEyeAutoFocusResult eyeRes{};
                            if (rig->getLiveEyeAutoFocusWorldPos(scene, camEye, camFwd, eyeRes)) {
                                if (eyeRes.hasExactEyeRig) {
                                    headCenterWS = (eyeRes.leftCorneaWorldPos + eyeRes.rightCorneaWorldPos) * 0.5f;
                                    headCenterWS.y += 0.03f;
                                } else {
                                    headCenterWS = eyeRes.anchorWorldPos;
                                }
                            }
                        }

                        // Texel-snap ortho origin in light plane to eliminate sub-texel shadow edge shimmer.
                        const float texelWorld = (2.0f * orthoHalfExtentM) / float(shadowMapRes);
                        const float uSnap = std::floor(dot(headCenterWS, lightRight) / texelWorld) * texelWorld;
                        const float vSnap = std::floor(dot(headCenterWS, lightUp) / texelWorld) * texelWorld;
                        const float wOrig = dot(headCenterWS, lEff);
                        const float3 orthoCenter = lightRight * uSnap + lightUp * vSnap + lEff * wOrig;

                        const float invHalf = 1.0f / orthoHalfExtentM;
                        const float invDepth = 1.0f / orthoDepthSpanM;

                        ToonBangsShadowRasterParams rp{};
                        rp.clusters = writer.buffer(cachedBangsClustersBuf_.get());
                        rp.streamInstances = writer.buffer(shadowStream->instanceBuffer);
                        rp.pages = writer.buffer(shadowStream->pageBuffer);
                        rp.pageTable = writer.buffer(shadowStream->pageTableBuffer);
                        rp.clusterCount = cachedBangsClusterCount_;
                        rp.maxClusterTriangles = cachedMaxClusterTris_;
                        rp.pageWordCount = shadowStream->pageBufferBytes / sizeof(uint32_t);
                        rp.streamInstanceCount = static_cast<uint32_t>(std::min<uint64_t>(
                            shadowStream->instanceBuffer->desc().size / sizeof(MeshletStreamGPUInstance), UINT32_MAX));

                        rp.orthoClipRow0[0] = lightRight.x * invHalf;
                        rp.orthoClipRow0[1] = lightRight.y * invHalf;
                        rp.orthoClipRow0[2] = lightRight.z * invHalf;
                        rp.orthoClipRow0[3] = -dot(lightRight, orthoCenter) * invHalf;

                        rp.orthoClipRow1[0] = lightUp.x * invHalf;
                        rp.orthoClipRow1[1] = lightUp.y * invHalf;
                        rp.orthoClipRow1[2] = lightUp.z * invHalf;
                        rp.orthoClipRow1[3] = -dot(lightUp, orthoCenter) * invHalf;

                        rp.orthoClipRow2[0] = -lEff.x * invDepth;
                        rp.orthoClipRow2[1] = -lEff.y * invDepth;
                        rp.orthoClipRow2[2] = -lEff.z * invDepth;
                        rp.orthoClipRow2[3] = 0.5f + dot(lEff, orthoCenter) * invDepth;

                        auto encRaster = writer.encode(rp, kToonBangsShadowRasterABI);
                        if (!encRaster) {
                            return makeError(encRaster.error());
                        }
                        rasterEncoded = std::move(*encRaster);
                        rasterVertexCount = cachedBangsClusterCount_ * cachedMaxClusterTris_ * 3u;

                        for (int i = 0; i < 3; ++i) {
                            orthoRightRow[i] = 0.5f * rp.orthoClipRow0[i];
                            orthoUpRow[i] = 0.5f * rp.orthoClipRow1[i];
                            orthoDepthRow[i] = rp.orthoClipRow2[i];
                        }
                        orthoRightRow[3] = 0.5f * rp.orthoClipRow0[3] + 0.5f;
                        orthoUpRow[3] = 0.5f * rp.orthoClipRow1[3] + 0.5f;
                        orthoDepthRow[3] = rp.orthoClipRow2[3];

                        const float tanCone = std::tan(coneRad);
                        orthoMeta[0] = orthoDepthSpanM;
                        orthoMeta[1] = 0.5f * invHalf; // 1 / (2 * orthoHalfExtentM)
                        orthoMeta[2] = 1.0f / float(shadowMapRes);
                        orthoMeta[3] = std::clamp(maxRayDistM * 0.72f * tanCone, 0.0015f, 0.015f);

                        useOrthoShadowMap = true;
                    }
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
        const bool preExposed = preExposedHdrEnabled();
        const auto* sourceColorResource = context.input("sourceColor");
        const float hdrPreExposure = (preExposed && sourceColorResource != nullptr &&
            std::isfinite(sourceColorResource->hdrPreExposure) && sourceColorResource->hdrPreExposure > 0.0f)
            ? sourceColorResource->hdrPreExposure : 1.0f;
        params.flags = (enabled ? kToonCompositeFlagEnabled : 0u) |
                       (bangsShadowEnabled ? kToonCompositeFlagBangsShadow : 0u) |
                       (seeThroughEnabled ? kToonCompositeFlagSeeThrough : 0u) |
                       (hasOverlay ? kToonCompositeFlagHasOverlay : 0u) |
                       (isOrtho ? kToonCompositeFlagOrtho : 0u) |
                       (useRayQuery3D ? kToonCompositeFlagRayQuery3D : 0u) |
                       (hasWorldPos ? kToonCompositeFlagHasWorldPos : 0u) |
                       (hasWorldNormal ? kToonCompositeFlagHasWorldNormal : 0u) |
                       (useOrthoShadowMap ? kToonCompositeFlagOrthoShadowMap : 0u) |
                       (preExposed ? kToonCompositeFlagPreExposedHdr : 0u);
        params.frameIndex = static_cast<uint32_t>(context.frameIndex());
        params.streamInstanceCount = streamInstanceCount;
        params.materialCount = materialCount;
        params.rayQuerySamples = static_cast<uint32_t>(std::clamp(props.value("bangsShadowRaySamples", 8), 1, 16));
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

        params.lightDirAndOffset[0] = lightToKey.x;
        params.lightDirAndOffset[1] = lightToKey.y;
        params.lightDirAndOffset[2] = lightToKey.z;
        params.lightDirAndOffset[3] = std::clamp(props.value("bangsShadowOffsetM", 0.016f), 0.0f, 0.10f);

        params.bangsShadowParams[0] = std::clamp(props.value("bangsShadowMaxDepthDeltaM", 0.085f), 0.005f, 0.50f);
        params.bangsShadowParams[1] = std::clamp(props.value("bangsShadowSoftnessPx", 1.15f), 0.25f, 6.0f);
        params.bangsShadowParams[2] = std::clamp(props.value("bangsShadowStrength", 0.82f), 0.0f, 1.0f);
        params.bangsShadowParams[3] = std::clamp(props.value("bangsShadowMaxPx", 22.0f), 2.0f, 64.0f);

        params.bangsShadowTint[0] = tintWorking[0];
        params.bangsShadowTint[1] = tintWorking[1];
        params.bangsShadowTint[2] = tintWorking[2];
        params.bangsShadowTint[3] = std::clamp(props.value("bangsShadowMinPx", 2.0f), 0.5f, 16.0f);

        params.seeThroughParams[0] = std::clamp(props.value("seeThroughMaxDepthDeltaM", 0.085f), 0.005f, 0.50f);
        params.seeThroughParams[1] = std::clamp(props.value("eyeSeeThrough", 0.36f), 0.0f, 1.0f);
        params.seeThroughParams[2] = std::clamp(props.value("eyebrowSeeThrough", 0.64f), 0.0f, 1.0f);
        params.seeThroughParams[3] = std::clamp(props.value("eyelashSeeThrough", 0.78f), 0.0f, 1.0f);

        params.rayQueryParams[0] = coneRad;
        params.rayQueryParams[1] = minElevation;
        params.rayQueryParams[2] = originBiasM;
        params.rayQueryParams[3] = maxRayDistM;

        params.bangsShadowMap = useOrthoShadowMap ? writer.sampledImageHandle(shadowTex.view) : params.sourceColor;
        params.bangsShadowSampler = writer.samplerHandle(
            {.minFilter = SamplerFilter::Nearest, .magFilter = SamplerFilter::Nearest});
        params.bangsShadowMapRes = shadowMapRes;
        params.pcssSamples = pcssSamples;
        for (int i = 0; i < 4; ++i) {
            params.orthoRightRow[i] = orthoRightRow[i];
            params.orthoUpRow[i] = orthoUpRow[i];
            params.orthoDepthRow[i] = orthoDepthRow[i];
            params.orthoMeta[i] = orthoMeta[i];
        }

        const auto encoded = writer.encode(params, kToonFaceCompositeABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        using Access = RenderGraphResourceAccess;
        std::vector<RenderGraphStageUse> compUses{
            {"sourceColor", Access::TextureSampleRead},
            {"sceneDepth", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
        };
        if (hasMask) {
            compUses.push_back({"toonSurfaceMask", Access::TextureSampleRead});
        }
        if (hasOverlay) {
            compUses.push_back({"toonOverlayLayer", Access::TextureSampleRead});
            compUses.push_back({"toonOverlayDepth", Access::TextureSampleRead});
        }
        if (hasWorldPos) {
            compUses.push_back({"scenePosition", Access::TextureSampleRead});
        }
        if (hasWorldNormal) {
            compUses.push_back({"sceneNormal", Access::TextureSampleRead});
        }
        if (useRayQuery3D) {
            compUses.push_back({"accelerationStructure", Access::AccelerationStructureShaderRead});
        }

        const uint32_t gx = (width + 7u) / 8u;
        const uint32_t gy = (height + 7u) / 8u;

        if (useOrthoShadowMap) {
            compUses.push_back({kBangsShadowName, Access::TextureSampleRead});
            const std::vector<RenderGraphTextureImport> texImports{
                {kBangsShadowName, shadowTex.texture, shadowTex.view, shadowTex.state, ResourceState::ShaderRead},
            };
            const std::vector<RenderGraphStageUse> shadowUses{
                {kBangsShadowName, Access::TextureDepthStencilWrite},
            };
            const RenderGraphStage stages[] = {
                {"ToonBangsShadowMap",
                 shadowUses,
                 [&](CommandBuffer& cmd) -> Result<> {
                     auto scope = context.profileScope(cmd, "ToonBangsShadowMap");
                     const RenderingAttachmentDesc depthAttachment{
                         .view = shadowTex.view,
                         .layout = TextureLayout::DepthStencilAttachment,
                         .loadOp = LoadOp::Clear,
                         .storeOp = StoreOp::Store,
                         .clearDepth = 1.0f,
                     };
                     if (auto r = cmd.beginRendering(RenderingDesc{
                             .renderArea = {0, 0, shadowMapRes, shadowMapRes},
                             .depthStencilAttachment = &depthAttachment,
                         });
                         !r) {
                         return r;
                     }
                     Result<> drawRes;
                     if (drawRes = cmd.setViewport({0.0f, 0.0f, float(shadowMapRes), float(shadowMapRes), 0.0f, 1.0f});
                         drawRes) {
                         cmd.setScissor({0, 0, shadowMapRes, shadowMapRes});
                         if (drawRes = rasterEncoded->bindResources(cmd); drawRes) {
                             const auto root = rasterEncoded->root();
                             if (drawRes = cmd.bindExecution(shadowDepthPipeline_->execution(), &root, sizeof(root));
                                 drawRes) {
                                 drawRes = cmd.draw(rasterVertexCount);
                             }
                         }
                     }
                     cmd.endRendering();
                     return drawRes;
                 }},
                {"ToonFaceComposite",
                 compUses,
                 [&](CommandBuffer& cmd) {
                     auto scope = context.profileScope(cmd, "ToonFaceComposite");
                     return compositeKernel_.dispatch(cmd, *encoded, gx, gy, 1u);
                 }},
            };
            if (auto r = context.executeStages(stages, {}, texImports); !r) {
                return r;
            }
            return history_.publishTextureState(commands, kBangsShadowName, HistorySlot::Current, ResourceState::ShaderRead, false);
        }

        const RenderGraphStage stages[] = {
            {"ToonFaceComposite",
             compUses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "ToonFaceComposite");
                 return compositeKernel_.dispatch(cmd, *encoded, gx, gy, 1u);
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
    bool supportsRayQuery_ = false;
    std::unique_ptr<ShaderModule> shadowDepthVS_;
    std::unique_ptr<ShaderModule> shadowDepthFS_;
    std::unique_ptr<GraphicsPipeline> shadowDepthPipeline_;
    ComputeKernel compositeKernel_;
    HistoryResourceManager history_;

    // Cached Hair-Bangs-Only terminal LOD-0 cluster table (rebuilt only on scene/stream revision change).
    std::shared_ptr<Buffer> cachedBangsClustersBuf_;
    uint32_t cachedBangsClusterCount_ = 0u;
    uint32_t cachedMaxClusterTris_ = 128u;
    uint64_t cachedBangsSceneId_ = 0u;
    uint64_t cachedBangsGeometryRev_ = 0u;
    uint64_t cachedBangsInstanceRev_ = 0u;
    float3 cachedBangsFallbackCenter_{0.0f, 1.56f, 0.08f};
};
