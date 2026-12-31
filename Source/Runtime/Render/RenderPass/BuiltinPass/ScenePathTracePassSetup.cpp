#include "Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassInternal.h"

namespace metallic::render::builtin_pass {

using namespace openpbr;
using namespace scene_path_trace_detail;

namespace scene_path_trace_detail {

bool deferredAtmosphereFastPathCoversScene(
    const GPUAtmosphereParameters& p,
    const scene::Bounds& bounds,
    bool hasCloudShadowView)
{
    if (!bounds.valid || p.settings[1] <= 0.5f) { return false; }
    const float maxAerialKm = p.settings[0];
    const float topRadiusKm = p.observerWorldTop[3];
    if (maxAerialKm <= 0.1f || topRadiusKm <= 0.1f) { return false; }

    // Verify all 8 scene AABB corners are strictly within aerial volume range and below atmosphere top.
    for (uint32_t corner = 0; corner < 8u; ++corner) {
        const float wx = (corner & 1u) ? bounds.max.x : bounds.min.x;
        const float wy = (corner & 2u) ? bounds.max.y : bounds.min.y;
        const float wz = (corner & 4u) ? bounds.max.z : bounds.min.z;
        const float dxKm = (wx - p.observerWorldTop[0]) * 0.001f;
        const float dyKm = (wy - p.observerWorldTop[1]) * 0.001f;
        const float dzKm = (wz - p.observerWorldTop[2]) * 0.001f;
        const float distKm = std::sqrt(dxKm * dxKm + dyKm * dyKm + dzKm * dzKm);
        if (distKm >= maxAerialKm - 0.1f) { return false; }
        const float pxKm = p.observerPlanetBottom[0] + dxKm;
        const float pyKm = p.observerPlanetBottom[1] + dyKm;
        const float pzKm = p.observerPlanetBottom[2] + dzKm;
        const float radiusKm = std::sqrt(pxKm * pxKm + pyKm * pyKm + pzKm * pzKm);
        if (radiusKm >= topRadiusKm - 0.1f) { return false; }
    }

    // When clouds are active, verify the cloud shadow map covers every scene AABB corner for each active light.
    const bool cloudsActive = p.cloudOptics[3] > 0.5f && p.cloudLayer[2] > 0.0f &&
        p.cloudLayer[3] > 0.0f && p.cloudOptics[0] > 0.0f;
    if (!cloudsActive) { return true; }
    if (!hasCloudShadowView) { return false; }
    const uint32_t shadowMask = static_cast<uint32_t>(p.cloudShadowBudget[2]);
    const float halfWidthKm = p.cloudShadowCentre[3];
    if (halfWidthKm <= 0.0f) { return false; }
    for (uint32_t slot = 0; slot < 2u; ++slot) {
        const auto& source = slot == 0u ? p.sunIrradianceEnabled : p.moonIrradianceEnabled;
        if (source[3] <= 0.0f || (source[0] <= 0.0f && source[1] <= 0.0f && source[2] <= 0.0f)) { continue; }
        if ((shadowMask & (1u << slot)) == 0u) { return false; }
        const auto& dir = slot == 0u ? p.sunDirectionRadius : p.moonDirectionRadius;
        const auto& anchor = slot == 0u ? p.cloudShadowCentre : p.cloudShadowMoonAnchor;
        const float3 forward{-dir[0], -dir[1], -dir[2]};
        const float3 upRef = std::abs(forward.y) > 0.99f ? float3{1.0f, 0.0f, 0.0f} : float3{0.0f, 1.0f, 0.0f};
        const float3 right = normalize(cross(forward, upRef));
        const float3 up = cross(right, forward);
        const float nearExt = p.cloudShadowNearExtensionKm[slot];
        const float farKm = 2.0f * halfWidthKm + nearExt;
        for (uint32_t corner = 0; corner < 8u; ++corner) {
            const float wx = (corner & 1u) ? bounds.max.x : bounds.min.x;
            const float wy = (corner & 2u) ? bounds.max.y : bounds.min.y;
            const float wz = (corner & 4u) ? bounds.max.z : bounds.min.z;
            const float3 posKm{
                p.observerPlanetBottom[0] + (wx - p.observerWorldTop[0]) * 0.001f,
                p.observerPlanetBottom[1] + (wy - p.observerWorldTop[1]) * 0.001f,
                p.observerPlanetBottom[2] + (wz - p.observerWorldTop[2]) * 0.001f,
            };
            const float3 delta{posKm.x - anchor[0], posKm.y - anchor[1], posKm.z - anchor[2]};
            const float u = 0.5f + dot(delta, right) * (0.5f / halfWidthKm);
            const float v = 0.5f - dot(delta, up) * (0.5f / halfWidthKm);
            const float z = dot(delta, forward) + halfWidthKm + nearExt;
            if (u <= 0.005f || u >= 0.995f || v <= 0.005f || v >= 0.995f || z <= 0.0f || z >= farKm) {
                return false;
            }
        }
    }
    return true;
}

bool isTerrainOnlyMaterial(const SceneMaterialData& material)
{
    return material.terrainLayerBinding[0] != 0u &&
        material.baseColorTexture.textureIndex == UINT32_MAX &&
        material.metallicRoughnessTexture.textureIndex == UINT32_MAX &&
        material.normalTexture.textureIndex == UINT32_MAX &&
        material.occlusionTexture.textureIndex == UINT32_MAX &&
        material.emissiveTexture.textureIndex == UINT32_MAX &&
        material.specularTexture.textureIndex == UINT32_MAX &&
        material.specularColorTexture.textureIndex == UINT32_MAX;
}

bool allMaterialsTerrainOnly(std::span<const SceneMaterialData> materials)
{
    if (materials.empty()) { return false; }
    return std::ranges::all_of(materials, isTerrainOnlyMaterial);
}

bool anyMaterialsHaveTerrainLayers(std::span<const SceneMaterialData> materials)
{
    return std::ranges::any_of(materials, [](const SceneMaterialData& material) {
        return material.terrainLayerBinding[0] != 0u;
    });
}

bool allTerrainLayerMaterialsUseTerrainOnlyBin(
    const MaterialGeneration& generation,
    const MaterialValueProgramSet* values)
{
    const auto& instances = generation.instances();
    const auto& features = generation.features();
    const auto& params = generation.parameters();
    for (size_t index = 0; index < instances.size(); ++index) {
        const auto& param = params[instances[index].parameterIndex];
        if (param.terrainLayerBinding[0] == 0u) { continue; }
        const uint32_t valueId = (values != nullptr && index < values->instances().size())
            ? values->instances()[index].programId : 0u;
        if (valueId != 0u ||
            static_cast<uint32_t>(features[instances[index].parameterIndex].surfaceProgram) != 1u ||
            !isTerrainOnlyMaterial(param)) {
            return false;
        }
    }
    return true;
}

} // namespace scene_path_trace_detail

RenderPassReflection ScenePathTracePass::reflect(const RenderGraphCompileContext&) const
{
    const bool exportGuides = PathTracePlan::readExportGuides(properties(), planMode());
    RenderPassReflection reflection;
    if (diagnosticUsesVisibilityStream()) {
        reflection.addAccelerationStructureInput("accelerationStructure", "Visibility producer's current CLAS TLAS")
            .accelerationStructureRead();
        auto& info = reflection.addBufferInput("rasterInfo", "Visibility producer's camera and scene identity")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        info.memoryLocation = MemoryLocation::HostUpload;
    } else if (!visibilityDeferred_) {
        reflection.addAccelerationStructureInput("accelerationStructure", "Optional external scene TLAS (e.g. SceneAccelerationStructurePass with Groom Curve BLAS)")
            .accelerationStructureRead().setOptional();
    }
    if (!visibilityDeferred_) {
        reflection.addBufferInput("simulatedSegments", "Optional GPU-simulated StrandSegmentHot/Cold buffer for Groom ray tracing")
            .buffer(0, 0).shaderRead().setOptional();
    }
    if (visibilityDeferred_) {
        reflection.addTextureInput("visibility", "Streamed GPUScene visibility IDs").sampledRead().format = Format::R32Uint;
        if (boolProperty(properties(), "independentViewClouds", false)) {
            constexpr uint32_t size = AtmosphereResourcesGPU::kAerialSize;
            reflection.addBufferOutput("cameraAerial", "Camera gas radiance and transmittance for view cloud compositing")
                .buffer(uint64_t(size) * size * size * 2 * 16, 16).storageReadWrite();
            if (reusesCameraAerial()) {
                reflection.addBufferOutput("cameraAerialCache", "Aerial LUT indirect dispatch and last sampled shadow versions")
                    .buffer(kAerialPerspectiveCacheStateBytes, sizeof(uint32_t)).storageReadWrite()
                    .stageAccess(RenderGraphResourceAccess::BufferIndirectRead);
            }
        }
        reflection.addTextureInput("depth", "Depth from the same visibility raster").sampledRead().format = Format::D32Sfloat;
        auto& domain = reflection.addTextureInput("domain", "Optional displaced barycentrics and geometric normal").sampledRead().setOptional();
        domain.format = Format::Unknown; // R32G32B32A32 when active, inexpensive dummy when disabled.
        reflection.addBufferInput("rasterInfo", "CPU-authored raster camera and scene identity")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        reflection.addTextureInput("shadow", "Optional SIGMA-encoded light visibility")
            .sampledRead().setOptional().format = Format::R8Unorm;
        reflection.addBufferInput("shadowParameters", "Matching shadow light and visibility metadata")
            .buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).shaderRead().setOptional();
        reflection.addTextureInput("moonShadow", "Optional Moon visibility")
            .sampledRead().setOptional().format = Format::R8Unorm;
        reflection.addBufferInput("moonShadowParameters", "Matching Moon identity and visibility metadata")
            .buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).shaderRead().setOptional();
        auto& virtualShadows = reflection.addTextureInput("virtualShadows", "Optional per-light linear VSM visibility array")
            .sampledRead().setOptional();
        virtualShadows.format = Format::R8Unorm;
        virtualShadows.layerCount = 0;
        reflection.addBufferInput("virtualShadowLights", "Matching VSM source identities, layers and admission")
            .buffer(0, 0).shaderRead().setOptional();
        if (boolProperty(properties(), "directionalAtmosphereShadows", false)) {
            reflection.addBufferInput("worldShadowFaces", "VSM pages for directional atmosphere shadows")
                .buffer(0, sizeof(VirtualShadowMapWorldFace)).bufferLayout("VirtualShadowMapWorldFace")
                .storageRead().sharedProducerInput = "rasterInfo";
        }
        if (boolProperty(properties(), "shadeOitAlphaBlend", false)) {
            reflection.addBufferInput("oitHead", "Optional ALPHA_BLEND OIT per-pixel linked-list heads from VBuffer")
                .buffer(0, sizeof(uint32_t)).storageRead().setOptional();
            reflection.addBufferInput("oitNodes", "Optional ALPHA_BLEND OIT per-pixel linked-list nodes (16 B/node) from VBuffer")
                .buffer(0, 16u).storageRead().setOptional();
        }
        if (boolProperty(properties(), "shadeToonOverlay", false)) {
            reflection.addTextureInput("toonOverlayVisibility", "Optional nearest eye/eyebrow/eyelash visibility ID from VBuffer")
                .sampledRead().setOptional().format = Format::R32Uint;
            reflection.addTextureInput("toonOverlayDepth", "Optional reversed-Z depth of nearest toon overlay feature")
                .sampledRead().setOptional().format = Format::D32Sfloat;
        }
    }
    auto& color = reflection.addTextureOutput("color", visibilityDeferred_ ? "OpenPBR deferred physical HDR" :
        (realtime_ ? "Real-time physical lighting and SH GI" : "Path-traced glTF scene"))
        .storageReadWrite();
    color.colorEncoding = DisplayColorEncoding::SceneLinear;
    // Preserve absolute solar disk radiance before exposure (~1e9 cd/m2) by
    // default; opt-in preExposedHdr scales into FP16 using a power-of-two
    // scene pre-exposure multiplier propagated via RenderGraphResource::hdrPreExposure.
    color.format = (visibilityDeferred_ && boolProperty(properties(), "preExposedHdr", false))
        ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
    if (PathTracePlan::readDiagnosticPixels(properties())) {
        auto& diagnostic = reflection.addTextureOutput("pathDiagnostics", "Selected path samples; uint fields bitcast into RGBA32float")
            .texture2D().storageWrite();
        diagnostic.format = Format::RGBA32Sfloat;
    }
    if (planMode() == PathTracePlan::Mode::PathTrace && PathTracePlan::readRayMaterialQueue(properties())) {
        auto& queueStatus = reflection.addBufferOutput("rayMaterialQueueStatus",
            "M8 RayMaterialQueue frame-level classification status")
            .buffer(sizeof(RayMaterialQueueFrameStatus), sizeof(uint32_t))
            .storageReadWrite();
        queueStatus.memoryLocation = MemoryLocation::HostReadback;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false)) {
        reflection.addTextureOutput("motionVectors", "Unjittered current-to-previous UV motion")
            .storageReadWrite().format = Format::RG16Sfloat;
        reflection.addTextureOutput("deviceDepth", "Raster hardware depth for DLSS-SR")
            .storageReadWrite().format = Format::R32Sfloat;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "exportAlphaBlendMask", false)) {
        reflection.addTextureOutput("alphaBlendMask", "Per-pixel stochastic ALPHA_BLEND coverage flag for upscaler anti-ghosting")
            .storageWrite().format = Format::R8Unorm;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "exportToonSurfaceMask", false)) {
        auto& toonMask = reflection.addTextureOutput("toonSurfaceMask", "Per-pixel packed 8-bit stylized toon surface class/flag/outline group")
            .storageReadWrite();
        toonMask.format = Format::R8Uint;
        toonMask.usage = toonMask.usage | TextureUsageBits::Sampled;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "exportLumenReceivers", false)) {
        const bool compactReceivers = boolProperty(properties(), "compactLumenReceivers", false);
        for (const auto& receiver : lumenReceiverOutputs(properties())) {
            Format fmt = receiver.format;
            if (compactReceivers) {
                if (std::string_view(receiver.name) == "lumenNormal") {
                    fmt = Format::RGBA8Snorm;
                } else if (std::string_view(receiver.name) == "lumenDiffuseAlbedo") {
                    fmt = Format::RGBA8Unorm;
                }
            }
            reflection.addTextureOutput(receiver.name, receiver.description).storageWrite().format = fmt;
        }
    }
    if (visibilityDeferred_ && boolProperty(properties(), "exportSubsurfaceBuffers", false)) {
        auto& sssDiffuse = reflection.addTextureOutput("subsurfaceDiffuse", "Split skin diffuse HDR radiance (RGB) and SSSS radius (A)")
            .storageWrite();
        sssDiffuse.format = Format::RGBA16Sfloat;
        sssDiffuse.colorEncoding = DisplayColorEncoding::SceneLinear;
        reflection.addTextureOutput("subsurfaceNormalDepth", "World shading normal (XYZ) and linear view depth (W) for SSSS")
            .storageWrite().format = Format::RGBA16Sfloat;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "shadeOitAlphaBlend", false)) {
        auto& transparentLayer = reflection.addTextureOutput("transparentLayer", "Analytical PPLL OIT premultiplied HDR radiance (RGB) + transmittance (A)")
            .storageWrite();
        transparentLayer.format = Format::RGBA16Sfloat;
        transparentLayer.colorEncoding = DisplayColorEncoding::SceneLinear;
        transparentLayer.usage = transparentLayer.usage | TextureUsageBits::Sampled;
        auto& transparentDepth = reflection.addTextureOutput("transparentDepth", "Nearest analytical OIT fragment reversed-Z depth (0 = empty)")
            .storageWrite();
        transparentDepth.format = Format::R32Sfloat;
        transparentDepth.usage = transparentDepth.usage | TextureUsageBits::Sampled;
    }
    if (visibilityDeferred_ && boolProperty(properties(), "shadeToonOverlay", false)) {
        auto& toonOverlayLayer = reflection.addTextureOutput("toonOverlayLayer", "Shaded HDR eye/eyebrow/eyelash radiance (RGB) + feature class code (A) occluded behind bangs")
            .storageWrite();
        toonOverlayLayer.format = Format::RGBA16Sfloat;
        toonOverlayLayer.colorEncoding = DisplayColorEncoding::SceneLinear;
        toonOverlayLayer.usage = toonOverlayLayer.usage | TextureUsageBits::Sampled;
    }
    if (exportGuides) {
        reflection.addTextureOutput("albedo", "DLSS-RR diffuse albedo guide")
            .storageReadWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("specularAlbedo", "DLSS-RR specular albedo guide")
            .storageReadWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("normalRoughness", "DLSS-RR packed normal and roughness guide")
            .storageReadWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("motionVectors", "DLSS-RR motion vector guide")
            .storageReadWrite()
            .format = Format::RG16Sfloat;
        reflection.addTextureOutput("linearDepth", "DLSS-RR linear depth guide")
            .storageReadWrite()
            .format = Format::R32Sfloat;
        reflection.addTextureOutput("specularHitDistance", "DLSS-RR specular hit distance guide")
            .storageReadWrite()
            .format = Format::R32Sfloat;
        reflection.addTextureOutput("depth", "DLSS normalized hardware depth")
            .storageReadWrite()
            .format = Format::R32Sfloat;
    }
    if (!realtime_) {
        auto& historyPrevious = reflection.addTextureInput("historyPrevious", "Previous frame path-trace accumulation")
            .storageRead().setOptional().temporalRead("accumulation", -1);
        historyPrevious.format = Format::RGBA32Sfloat;
        auto& historyCurrent = reflection.addTextureOutput("historyCurrent", "Current frame path-trace accumulation")
            .storageReadWrite().setOptional().temporalWrite("accumulation");
        historyCurrent.format = Format::RGBA32Sfloat;
    }
    return reflection;
}

bool ScenePathTracePass::shouldAllocateTemporalField(
    const RenderGraphProperties& properties,
    std::string_view fieldName) const
{
    if (fieldName == "historyPrevious" || fieldName == "historyCurrent") {
        const bool debugViewEnabled = PathTracePlan::readBsdf(properties, planMode()) == PathTracePlan::BSDF::OpenPBR &&
            debugViewFromProperties(properties) != kScenePathTraceDebugViewFinal;
        return !realtime_ && !debugViewEnabled && boolProperty(properties, "accumulate", true);
    }
    return true;
}

void ScenePathTracePass::prepareResourceMetadata(RenderGraphExecutionContext& context) const
{
    if (auto* color = context.output("color")) {
        const auto debug = debugViewFromProperties(context.properties());
        const bool displayDebug = PathTracePlan::readBsdf(context.properties(), planMode()) == PathTracePlan::BSDF::OpenPBR &&
            debug != kScenePathTraceDebugViewFinal;
        color->colorEncoding = !displayDebug ? DisplayColorEncoding::SceneLinear :
            (debug == kScenePathTraceDebugViewBaseColor || debug == kScenePathTraceDebugViewShadowTransmittance
                ? DisplayColorEncoding::DisplayLinearRec709 : DisplayColorEncoding::sRGB);
        color->hdrPreExposure = (visibilityDeferred_ && !displayDebug &&
            boolProperty(context.properties(), "preExposedHdr", false))
            ? computeSceneHdrPreExposure(context.world(), context.runtimeScene()) : 1.0f;
    }
}

std::vector<RenderGraphRuntimeSetting> ScenePathTracePass::runtimeSettings() const
{
    if (realtime_) {
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeBoolSetting("flipBitangent", "Flip Bitangent", false, true),
            runtimeBoolSetting("debugDisableShadows", "Disable Shadows", false, true),
            runtimeIntSetting("samples", "Advanced IBL Samples", kDefaultRealtimeEnvironmentSamples,
                1, kMaxRealtimeEnvironmentSamples, true),
        };
        if (visibilityDeferred_) {
            settings.erase(settings.begin()); // Deferred resolve always exports physical HDR.
            auto guides = runtimeBoolSetting("exportUpscalerGuides", "Export DLSS-SR Guides", false, true);
            guides.rebuildGraph = true;
            settings.push_back(guides);
            auto sssBuffers = runtimeBoolSetting("exportSubsurfaceBuffers", "Export Split Skin Subsurface Buffers", false, true);
            sssBuffers.rebuildGraph = true;
            settings.push_back(sssBuffers);
            auto binning = runtimeBoolSetting("materialBinning", "Wave32 Material Tile Classification", true, true);
            binning.rebuildGraph = true;
            settings.push_back(binning);
            settings.push_back(runtimeBoolSetting("decalFullScan", "Decals: Full List Reference", false));
            settings.push_back(runtimeBoolSetting("programBinning", "Sparse Material Program Bins", true, true));
            settings.push_back(runtimeEnumSetting("materialBinningMode", "Material Binning Mode", "auto",
                {{"Auto (Tile / Pixel)", "auto"}, {"Tile (8x4 Wave)", "tile"}, {"Scalarized Pixel", "pixel"}}));
            settings.push_back(runtimeEnumSetting("deviceGeneratedCommands", "GPU Device-Generated Dispatch (DGC)", "auto",
                {{"Auto (>=32 Bins)", "auto"}, {"On", "on"}, {"Off", "off"}}));
            auto halfPrecision = runtimeBoolSetting("halfPrecision", "FP16 Material Weights", true, true);
            halfPrecision.rebuildGraph = true;
            settings.push_back(halfPrecision);
            settings.push_back(runtimeBoolSetting("debugDisableTransmission", "Disable Transmission", false, true));
            auto stochasticTextureFiltering = runtimeBoolSetting("stochasticTextureFiltering", "Stochastic Texture Filtering", false, true);
            stochasticTextureFiltering.rebuildGraph = true;
            settings.push_back(stochasticTextureFiltering);
            if (usesTerrainVirtualTexture()) {
                constexpr auto budget = TerrainVirtualTextureCache::kPageBudget;
                settings.push_back(runtimeIntSetting("terrainVTPageBudget", "Terrain VT Pages per Frame",
                    budget, 0, budget));
            }
            settings.push_back(runtimeEnumSetting("debugView", "Surface Debug", "final",
                {{"Final", "final"}, {"Base Color", "baseColor"}, {"Roughness", "roughness"},
                    {"Geometry Normal", "geometryNormal"}, {"Shading Normal", "shadingNormal"},
                    {"Normal Mapped", "mappedNormal"}, {"Tangent", "tangent"}, {"Material ID", "material"}}));
            return settings; // Camera is supplied by rasterInfo, not a second editable camera.
        }
        settings.push_back(runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f));
        settings.push_back(runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f));
        appendStreamRayLODRuntimeSettings(settings);
        appendCameraRuntimeSettings(settings, {0.0f, 0.2f, 2.5f}, {0.0f, 0.0f, 0.0f}, 50.0f, true);
        return settings;
    }
    std::vector<RenderGraphRuntimeSetting> settings{
        runtimeEnumSetting("bsdf", "Path Tracing BSDF", "standard",
            {{"Standard", "standard"}, {"OpenPBR", "openpbr"}, {"vk_glTF (Experimental)", "vkGltf"},
                {"SimpleBSDF (Generic Experiment)", "simple"}}, true, true),
        runtimeEnumSetting("traversalBackend", "Path Tracing Backend", "rayQuery",
            {{"Ray Query", "rayQuery"}, {"Ray Pipeline (Experimental, Cache Off)", "rayPipeline"}}, true, true),
        runtimeBoolSetting("shaderExecutionReorder", "EXT Shader Execution Reordering (glTF Experiments)", false, true),
        runtimeBoolSetting("shaderExecutionReorderShadow", "EXT SER on Shadow Queries (glTF Experiments)", true, true),
        runtimeBoolSetting("rayMaterialQueue", "M8 Ray Material Classification Queue", false, true),
        runtimeIntSetting(
            "maxDepth",
            "Path Depth Limit (Including Fallback)",
            static_cast<int32_t>(kDefaultPathTraceMaxDepth),
            1,
            static_cast<int32_t>(kMaxPathTraceMaxDepth),
            true),
        runtimeIntSetting(
            "samples",
            "Camera Rays Per Pixel",
            static_cast<int32_t>(kDefaultPathTraceSamples),
            1,
            static_cast<int32_t>(kMaxPathTraceSamples),
            true),
        runtimeBoolSetting("accumulate", "Accumulate", true, true),
        runtimeBoolSetting("flipBitangent", "Flip Bitangent", false, true),
        runtimeEnumSetting(
            "debugView",
            "OpenPBR Debug View",
            "final",
            {
                {"Final", "final"},
                {"Geometry Normal", "geometryNormal"},
                {"Shading Normal", "shadingNormal"},
                {"Normal Mapped", "mappedNormal"},
                {"Tangent", "tangent"},
                {"Bitangent", "bitangent"},
                {"Tangent Handedness", "tangentHandedness"},
                {"Texcoord", "texcoord"},
                {"Front Face", "frontFace"},
                {"Material ID", "material"},
                {"Instance ID", "instance"},
                {"Triangle ID", "triangle"},
                {"Base Color", "baseColor"},
                {"Roughness", "roughness"},
                {"Normal Texture", "normalTexture"},
                {"Shadow Transmittance", "shadowTransmittance"},
                {"Shading Side", "shadingSide"},
            },
            true),
        runtimeBoolSetting("debugDisableNormalMap", "Debug: Disable Normal Map", false, true),
        runtimeBoolSetting("debugForceGeometryNormal", "Debug: Force Geometry Normal", false, true),
        runtimeBoolSetting("debugDisableMaterialTextures", "Debug: Disable Material Textures", false, true),
        runtimeBoolSetting("debugDisableDirectLighting", "Debug: Disable Direct Lighting", false, true),
        runtimeBoolSetting("debugUseOpaqueShadows", "Debug: Use Opaque Shadows", false, true),
        runtimeBoolSetting("debugDisableShadows", "Debug: Disable Shadows", false, true),
        runtimeBoolSetting("debugDisableVolumeAttenuation", "Debug: Disable Volume Attenuation", false, true),
        runtimeBoolSetting("debugDisableTransmission", "Debug: Disable Transmission", false, true),
        runtimeEnumSetting(
            "cacheMode",
            "Radiance Cache",
            "sharc",
            {
                {"Off", "off"},
                {"SHaRC (RTXGI)", "sharc"},
            },
            true,
            true),
        runtimeIntSetting(
            "sharc.entriesLog2",
            "SHaRC Entries (log2)",
            static_cast<int32_t>(kSharcDefaultEntriesLog2),
            static_cast<int32_t>(kSharcMinEntriesLog2),
            static_cast<int32_t>(kSharcMaxEntriesLog2),
            true),
        runtimeFloatSetting("sharc.sceneScale", "SHaRC Scene Scale", 0.0f, 0.0f, 1000.0f, true),
        runtimeIntSetting("sharc.updateMaxDepth", "SHaRC Training Depth Limit", kDefaultSharcUpdateMaxDepth, 1, 32, true),
        runtimeIntSetting("sharc.queryMinDepth", "SHaRC First Indirect Query", kDefaultSharcQueryMinDepth, 1, 32, true),
        runtimeFloatSetting("sharc.minRoughness", "SHaRC Specular Minimum Roughness", 0.25f, 0.2f, 1.0f, true),
        runtimeIntSetting("sharc.lobeMask", "SHaRC Components (1 Diffuse, 2 Specular, 3 Both)", 3, 1, 3, true),
        runtimeIntSetting(
            "sharc.maxAccumulatedFrames",
            "SHaRC Max Accumulated Frames",
            static_cast<int32_t>(kSharcDefaultMaxAccumulatedFrames),
            1,
            1024,
            false),
        runtimeIntSetting(
            "sharc.staleFrameNum",
            "SHaRC Stale Frame Num",
            static_cast<int32_t>(kSharcDefaultStaleFrameNum),
            8,
            1024,
            false),
        runtimeIntSetting(
            "sharc.updateStride",
            "SHaRC Update Stride",
            static_cast<int32_t>(kSharcDefaultUpdateStride),
            1,
            16,
            false),
    };
    const bool specializeSamples = PathTracePlan::specializesGuideSamples(
        PathTracePlan::readBsdf(properties(), planMode()), PathTracePlan::readExportGuides(properties(), planMode()));
    for (auto& setting : settings) {
        if (setting.key == "shaderExecutionReorder" || setting.key == "shaderExecutionReorderShadow" ||
            setting.key == "rayMaterialQueue" || (setting.key == "samples" && specializeSamples)) {
            setting.rebuildGraph = true;
        }
    }
    settings.push_back(runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f));
    settings.push_back(runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f));
    appendStreamRayLODRuntimeSettings(settings);
    appendCameraRuntimeSettings(
        settings,
        std::array<float, 3>{0.0f, 0.2f, 2.5f},
        std::array<float, 3>{0.0f, 0.0f, 0.0f},
        50.0f,
        true);
    return settings;
}

Result<> ScenePathTracePass::materializeMaterialIncludes(
    const MaterialValueProgramSet& valuePrograms, std::string& log) const
{
    const bool classified = visibilityDeferred_ && materialBinningEnabled(properties());
    const bool programBinning = classified && boolProperty(properties(), "programBinning", true);
    const bool baseUsesCustomMaterials = programBinning ? false : (valuePrograms.programCount() != 0);
    std::filesystem::path directory;
    if (baseUsesCustomMaterials && !valuePrograms.writeInclude(
            PROJECT_SOURCE_DIR "/.cache/materials", directory, log)) {
        return makeError(Error::Failure);
    }
    if (valuePrograms.coverageProgramCount() != 0 && !valuePrograms.writeCoverageInclude(
            PROJECT_SOURCE_DIR "/.cache/materials", directory, log)) {
        return makeError(Error::Failure);
    }
    if (classified && programBinning) {
        for (const auto& manifest : valuePrograms.manifests()) {
            if (!valuePrograms.writeProgramInclude(
                    PROJECT_SOURCE_DIR "/.cache/materials", manifest.programId, directory, log)) {
                return makeError(Error::Failure);
            }
        }
    }
    return {};
}

Result<> ScenePathTracePass::prepare(const RenderGraphCompileContext& context, std::string& log)
{
    const auto options = PathTracePlan::parse(properties(), planMode(), context.width, context.height, log);
    if (!options) { return makeError(options.error()); }
    if (context.preparedScene) { preparedScene_ = context.preparedScene; }
    // Materialize generated material includes during the serial prepare() phase
    // before RenderGraphExecutor launches parallel pass compile() tasks, so
    // writing new .cache/materials files cannot invalidate concurrent Slang
    // source epoch snapshots (e.g. VisibilityBufferPass).
    if (preparedScene_ && preparedScene_->snapshot && preparedScene_->snapshot->pathTraceResources) {
        if (const auto binding = preparedScene_->snapshot->pathTraceResources->materialBinding()) {
            if (const auto values = binding->values()) {
                if (auto r = materializeMaterialIncludes(*values, log); !r) { return r; }
            }
        }
    }
    // Brand-new passes have not compiled yet; let RenderGraphExecutor run
    // compile() in its parallel TaskGraph + deferPipelineCacheSaves scope.
    if (compiledShaderKey_.empty()) { return {}; }
    const auto plan = PathTracePlan::resolve(*options, context, log);
    if (!plan) { return makeError(plan.error()); }
    if (*plan != compiledPlan_ || (usesCameraAtmosphere() && (!shadowedSkyKernel_.valid() || !skyDispatchKernel_.valid()))) {
        return compilePlan(context, *plan, log);
    }
    const scene::Scene* recompileScene = context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
    const auto* recompileRigSub = context.subsystem<CharacterRigSubsystem>();
    const bool currentCharacterWrinkles = visibilityDeferred_ && recompileRigSub != nullptr &&
        (recompileRigSub->status().loaded || recompileRigSub->dynamicWrinklesBuffer(recompileScene) != nullptr);
    const bool currentProgramBinning = visibilityDeferred_ && materialBinningEnabled(properties()) &&
        boolProperty(properties(), "programBinning", true);
    const auto* prepareResources = (preparedScene_ && preparedScene_->snapshot && preparedScene_->snapshot->pathTraceResources)
        ? &(*preparedScene_->snapshot->pathTraceResources)
        : &sceneResources_;
    const auto prepareMaterialGen = prepareResources->materialGeneration();
    const auto prepareBinding = prepareResources->materialBinding();
    const auto prepareMaterialValues = prepareBinding
        ? prepareBinding->values()
        : std::shared_ptr<const MaterialValueProgramSet>{};
    const bool currentFastPathNoTerrainLayers = prepareMaterialGen != nullptr &&
        (!anyMaterialsHaveTerrainLayers(prepareMaterialGen->parameters())
            ? (!usesTerrainVirtualTexture() || currentProgramBinning)
            : (currentProgramBinning && allTerrainLayerMaterialsUseTerrainOnlyBin(*prepareMaterialGen, prepareMaterialValues.get())));
    // Resource-only graph rebuilds reuse compiled passes. Deferred compile-time
    // settings must rebuild their matching shader and descriptor variants.
    if (visibilityDeferred_ && programs_[static_cast<size_t>(PathTracePermutation::Base)].valid() &&
        (compiledMaterialBinning_ != boolProperty(properties(), "materialBinning", true) ||
            compiledProgramBinning_ != boolProperty(properties(), "programBinning", true) ||
            compiledCharacterWrinkles_ != currentCharacterWrinkles ||
            compiledHalfPrecision_ != boolProperty(properties(), "halfPrecision", true) ||
            compiledStochasticFiltering_ != boolProperty(properties(), "stochasticTextureFiltering", false) ||
            compiledTerrainVirtualTexture_ != usesTerrainVirtualTexture() ||
            compiledTerrainVirtualTextureCompression_ != usesTerrainVirtualTextureCompression() ||
            compiledFastPathNoTerrainLayers_ != currentFastPathNoTerrainLayers ||
            compiledExportUpscalerGuides_ != boolProperty(properties(), "exportUpscalerGuides", false) ||
            compiledExportLumenReceivers_ != boolProperty(properties(), "exportLumenReceivers", false) ||
            compiledExportLumenPosition_ != boolProperty(properties(), "exportLumenPosition", true) ||
            compiledExportLumenDiffuse_ != boolProperty(properties(), "exportLumenDiffuse", true) ||
            compiledExportSubsurfaceBuffers_ != boolProperty(properties(), "exportSubsurfaceBuffers", false) ||
            compiledShadeOitAlphaBlend_ != boolProperty(properties(), "shadeOitAlphaBlend", false) ||
            compiledExportToonSurfaceMask_ != boolProperty(properties(), "exportToonSurfaceMask", false) ||
            compiledShadeToonOverlay_ != boolProperty(properties(), "shadeToonOverlay", false) ||
            compiledRetainEnvironmentDiffuse_ != boolProperty(properties(), "retainEnvironmentDiffuse", false) ||
            compiledExportLumenPreviousPosition_ != boolProperty(properties(), "exportLumenPreviousPosition", false) ||
            compiledExportLumenDiffuseAlbedo_ != boolProperty(properties(), "exportLumenDiffuseAlbedo", false) ||
            compiledExportLumenSpecular_ != boolProperty(properties(), "exportLumenSpecular", false))) {
        return compilePlan(context, *plan, log);
    }
    return {};
}

Result<> ScenePathTracePass::recordTerrainVirtualTextureFeedback(CommandBuffer& commands, TerrainVirtualTextureCache& cache,
    TerrainVirtualTextureCache::FeedbackSlot& slot, const GPUCompletionPoint& completion, uint64_t frame)
{
    const BufferBarrierDesc countersReady{.buffer = cache.feedback.get(),
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
    auto result = commands.synchronize({.buffers = {&countersReady, 1}});
    if (!result) { return result; }
    const std::array bindings{
        ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
            .buffer = cache.feedback.get()},
        ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedbackReadback),
            .buffer = slot.readback.get()},
    };
    commands.beginDebugLabel({.name = "Terrain VT feedback compaction"});
    result = dispatchResources(terrainVTFeedbackKernel_, terrainVTFeedbackEncoder_, {
        .commandBuffer = &commands, .bindings = bindings,
    });
    commands.endDebugLabel();
    if (!result) { return result; }
    const BufferBarrierDesc hostReady{.buffer = slot.readback.get(),
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
    result = commands.synchronize({.buffers = {&hostReady, 1}});
    if (!result) { return result; }

    // The parent frame can accept a prefix even if the epilogue fails.
    auto submission = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    result = commands.addSubmissionTransaction(submission);
    if (!result) { return result; }
    slot.completion = completion;
    slot.frame = frame;
    slot.submission = std::move(submission);
    spdlog::debug("[Terrain VT] feedback tail frame={}", frame);
    return {};
}

Result<std::shared_ptr<TerrainVirtualTextureCache>> ScenePathTracePass::acquireTerrainVirtualTexture(const scene::Scene& scene,
    const ScenePathTracePush& push)
{
    if (terrainVT_ && terrainVT_->sceneIdentity == scene.resourceIdentity() &&
        terrainVT_->materialRevision == scene.materialRevision() &&
        terrainVT_->textureRevision == sceneResources_.materialTexturePublicationRevision() &&
        terrainVTBitangentFlip_ == push.bitangentFlip) { return terrainVT_; }

    const auto& materials = scene.materials();
    const auto source = std::ranges::find_if(materials, [](const auto& material) { return bool(material.terrainLayers); });
    if (source == materials.end() || std::ranges::any_of(materials, [&](const auto& material) {
            return material.terrainLayers && *material.terrainLayers != *source->terrainLayers;
        })) { return std::shared_ptr<TerrainVirtualTextureCache>{}; }
    const auto materialIndex = static_cast<uint32_t>(source - materials.begin());
    const auto generation = sceneResources_.materialGeneration();
    if (materialIndex >= generation->parameters().size() ||
        generation->parameters()[materialIndex].terrainLayerBinding[0] == 0) {
        return std::shared_ptr<TerrainVirtualTextureCache>{};
    }

    const auto path = properties().value("terrainVTHeightfield", std::string{});
    std::string error;
    auto heightfield = scene::TerrainHeightField::load(path, error);
    if (!heightfield) {
        spdlog::error("[Terrain VT] {}", error);
        return makeError(Error::InvalidArgument);
    }
    auto cache = std::make_shared<TerrainVirtualTextureCache>();
    auto result = initializeTerrainVirtualTexture(*device_, *heightfield, materialIndex,
        compiledTerrainVirtualTextureCompression_, *cache);
    if (!result) { return makeError(result.error()); }
    cache->sceneIdentity = scene.resourceIdentity();
    cache->materialRevision = scene.materialRevision();
    cache->textureRevision = sceneResources_.materialTexturePublicationRevision();
    terrainVTBitangentFlip_ = push.bitangentFlip;
    terrainVT_ = cache;
    spdlog::info("[Terrain VT] Allocated {} physical slots for {} virtual pages, source material {} ({})",
        TerrainVirtualTextureCache::kPageCount, TerrainVirtualTextureCache::kVirtualPageCount, materialIndex,
        compiledTerrainVirtualTextureCompression_ ? "BC1 + BC3" : "RGBA16F");
    return cache;
}

Result<> ScenePathTracePass::prepareDecals(const scene::Scene& scene, const ViewConstants& viewConstants, uint32_t width, uint32_t height,
    bool fullScan, CPUProfileRecorder* profiler)
{
    if (scene.decals().empty()) {
        decalViewKey_.reset();
        decalBuffers_ = {};
        return {};
    }
    const DecalViewKey key{cameraSnapshotFromView(viewConstants.current), scene.resourceIdentity(), scene.decalRevision(),
        sceneResources_.revision(), width, height, viewConstants.frame[2] != 0u, fullScan};
    if (decalViewKey_ == key) { return {}; }

    CPUProfileScope buildProfile(profiler, "Build decal candidates");
    const auto view = buildRealtimeDecalView(scene.decals(), viewConstants, sceneResources_, fullScan);
    buildProfile.end();
    std::vector<uint32_t> receiverMasks;
    if (!view.records.empty() && std::ranges::any_of(scene.materials(),
            [](const scene::RenderMaterial& material) { return material.decalReceiverMask != 1u; })) {
        receiverMasks.reserve(scene.materials().size());
        for (const auto& material : scene.materials()) { receiverMasks.push_back(material.decalReceiverMask); }
    }
    const std::array data{std::as_bytes(std::span(view.records)), std::as_bytes(std::span(view.tileRanges)),
        std::as_bytes(std::span(view.tileIndices)), std::as_bytes(std::span(view.materials)),
        std::as_bytes(std::span(receiverMasks))};
    const std::array strides{sizeof(view.records.front()), sizeof(view.tileRanges.front()), sizeof(uint32_t),
        sizeof(view.materials.front()), sizeof(uint32_t)};
    decltype(decalBuffers_) buffers;
    for (size_t i = 0; i < data.size(); ++i) {
        if (data[i].empty()) { continue; }
        auto buffer = device_->createBuffer({.size = data[i].size(), .structureStride = uint32_t(strides[i]),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
        if (!buffer) { return makeError(buffer.error()); }
        void* mapped = (*buffer)->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, data[i].data(), data[i].size());
        (*buffer)->flush();
        (*buffer)->unmap();
        buffers[i] = std::move(*buffer);
    }
    // Recorded frames retain their buffer allocations through the stage and resource encoder.
    decalBuffers_ = std::move(buffers);
    decalViewKey_ = key;
    return {};
}

Result<const ClusterLightGridSnapshot*> ScenePathTracePass::buildRayQueryLightGrid(RenderGraphExecutionContext& context,
    const scene::Scene& scene, const scene::LightingSettings& lighting, const ViewConstants& viewConstants,
    uint32_t width, uint32_t height)
{
    const auto rectLights = buildRectLightRecords(lighting.rectLights);
    if (!rectLights) { return makeError(rectLights.error()); }
    // This pass owns its camera and source. Its view has no geometry DrawSet.
    rayLightScene_.syncLights(scene.lights(), lighting.lights);
    if (!rayLightView_.valid()) { rayLightView_ = rayLightScene_.createView(); }
    const ViewCameraConstants& cam = viewConstants.current;
    const ClusterLightGridDesc desc{
        .width = width,
        .height = height,
        .eye = {cam.eye[0], cam.eye[1], cam.eye[2]},
        .center = {cam.center[0], cam.center[1], cam.center[2]},
        .up = {cam.upProjection[0], cam.upProjection[1], cam.upProjection[2]},
        .aspect = cam.viewport[0],
        .fovRadians = cam.viewport[3],
        .zNear = cam.clipOrtho[0],
        .zFar = cam.clipOrtho[1],
        .orthoHeight = cam.upProjection[3] > 0.5f ? cam.clipOrtho[2] : 0.0f,
        .jitterGuardPixels = viewConstants.frame[2] != 0u ? 1.0f : 0.0f,
    };
    const float guardX = 1.0f + 2.0f * desc.jitterGuardPixels / desc.width;
    const float guardY = 1.0f + 2.0f * desc.jitterGuardPixels / desc.height;
    if (!rayLightScene_.prepareView(rayLightView_, 0, {
        .width = desc.width, .height = desc.height,
        .lightFrustumPlanes = gpuSceneLightFrustumPlanes(desc.eye, desc.center, desc.up,
            desc.aspect * guardX / guardY, 2.0f * std::atan(std::tan(desc.fovRadians * 0.5f) * guardY),
            desc.zNear, desc.zFar, desc.orthoHeight * guardY)})) {
        return makeError(Error::Failure);
    }
    std::string log;
    auto result = rayLightGrid_.record(*device_, context.commandBuffer(), *context.subsystems(),
        rayLightScene_, rayLightView_, 0, desc, log, *rectLights);
    if (!result) {
        spdlog::error("[SceneRealtimeLightingPass] {}", log);
        return makeError(result.error());
    }
    return rayLightGrid_.snapshot(rayLightScene_);
}

PathTracePlan::BSDF PathTracePlan::readBsdf(const RenderGraphProperties& properties, Mode mode)
{
    const std::string bsdf = stringProperty(properties, "bsdf", "standard");
    if (bsdf == "vkGltf") { return BSDF::VkGltf; }
    if (bsdf == "simple") { return BSDF::Simple; }
    if (mode != Mode::PathTrace || bsdf == "openpbr" || bsdf == "OpenPBR") { return BSDF::OpenPBR; }
    return BSDF::Standard;
}

PathTracePlan::Traversal PathTracePlan::readBackend(const RenderGraphProperties& properties)
{
    const auto backend = stringProperty(properties, "traversalBackend", "rayQuery");
    if (backend == "rayQuery") { return Traversal::RayQuery; }
    if (backend == "rayPipeline") { return Traversal::RayPipeline; }
    return Traversal::Invalid;
}

bool PathTracePlan::readExportGuides(const RenderGraphProperties& properties, Mode mode)
{
    return mode == Mode::PathTrace && boolProperty(&properties, "exportDenoiserGuides", false);
}

bool PathTracePlan::specializesGuideSamples(BSDF bsdf, bool exportGuides)
{
    return exportGuides && bsdf != BSDF::Standard;
}

const RenderGraphProperties* PathTracePlan::readDiagnosticPixels(const RenderGraphProperties& properties)
{
    const auto it = properties.find("diagnosticPixels");
    return it == properties.end() ? nullptr : &*it;
}

bool PathTracePlan::readRayMaterialQueue(const RenderGraphProperties& properties)
{
    return boolProperty(&properties, "rayMaterialQueue", false);
}

bool PathTracePlan::readVisibilityStream(const RenderGraphProperties& properties)
{
    return boolProperty(&properties, "diagnosticUseVisibilityStream", false);
}

SceneShaderProgram PathTracePlan::Options::shaderProgram(bool classified) const
{
    if (mode == Mode::VisibilityDeferred) {
        return classified ? SceneShaderProgram::DeferredBinned : SceneShaderProgram::Deferred;
    }
    if (mode == Mode::RealtimeLighting) { return SceneShaderProgram::RealtimeLighting; }
    if (openPBR()) {
        return exportGuides ? SceneShaderProgram::OpenPBRPathTraceGuides : SceneShaderProgram::OpenPBRPathTrace;
    }
    return exportGuides ? SceneShaderProgram::PathTraceGuides : SceneShaderProgram::PathTrace;
}

ShaderRequest PathTracePlan::Options::rayPipelineRequest(OpenPBRRayPipelineStage stage,
    const SceneShaderOptions& shaderOptions, std::span<const SlangMacroDefine> defines) const
{
    if (openPBR()) {
        return makeOpenPBRRayPipelineShaderRequest(shaderProgram(false), shaderOptions, defines, stage);
    }
    auto request = bsdf == BSDF::Simple
        ? makeSimpleBSDFRayPipelineShaderRequest(exportGuides, singleSampleGuides, invocationReorder, stage, invocationReorderShadow)
        : makeVkGltfRayPipelineShaderRequest(exportGuides, singleSampleGuides, invocationReorder, stage, invocationReorderShadow);
    appendMaterialCoverageShaderRequest(request, shaderOptions);
    return request;
}

Result<PathTracePlan::Options> PathTracePlan::parse(const RenderGraphProperties& properties, Mode mode,
    uint32_t width, uint32_t height, std::string& log)
{
    Options options;
    options.mode = mode;
    options.bsdf = readBsdf(properties, mode);
    const bool standalone = mode == Mode::PathTrace;
    options.traversal = readBackend(properties);
    options.invocationReorder = boolProperty(&properties, "shaderExecutionReorder", false);
    options.invocationReorderShadow = boolProperty(&properties, "shaderExecutionReorderShadow", true);
    const bool split = boolProperty(&properties, "splitPrimaryGuides", false);
    const bool wavefront = boolProperty(&properties, "wavefrontPathTrace", false);
    const bool materialQueue = readRayMaterialQueue(properties);
    const std::string cacheMode = stringProperty(properties, "cacheMode", "sharc");
    const bool requestsSharc = cacheMode == "sharc" || cacheMode == "SHaRC";
    options.exportGuides = readExportGuides(properties, mode);
    options.singleSampleGuides = specializesGuideSamples(options.bsdf, options.exportGuides) &&
        uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) == 1;
    options.sharc = standalone && requestsSharc && (!options.exportGuides || options.openPBR());
    if (requestsSharc && options.exportGuides && !options.openPBR()) {
        log += "ScenePathTracePass radiance cache with denoiser guides requires OpenPBR; cache disabled\n";
    }
    options.diagnosticVisibilityStream = readVisibilityStream(properties);

    if (const auto* diagnosticPixels = readDiagnosticPixels(properties)) {
        const auto& pixels = *diagnosticPixels;
        if (!standalone || !options.openPBR() || options.rayPipeline() || requestsSharc ||
            boolProperty(&properties, "accumulate", true) || options.exportGuides ||
            debugViewFromProperties(properties) != kScenePathTraceDebugViewFinal ||
            uintProperty(properties, "maxDepth", kDefaultPathTraceMaxDepth, 1, kMaxPathTraceMaxDepth) > 3u ||
            !pixels.is_array() || pixels.empty() || pixels.size() > options.diagnosticPixels.size() ||
            width < 104u || height < 16u * pixels.size()) {
            log = "Path diagnostics require standalone OpenPBR ray-query, final view, cache/accumulation/guides off, <=3 vertices and 1..8 pixels";
            return makeError(Error::InvalidArgument);
        }
        for (const auto& pixel : pixels) {
            if (!pixel.is_array() || pixel.size() != 2u || !pixel[0].is_number_unsigned() || !pixel[1].is_number_unsigned() ||
                pixel[0].get<uint64_t>() >= width || pixel[1].get<uint64_t>() >= height) {
                log = "Path diagnostic pixel is outside the render extent";
                return makeError(Error::InvalidArgument);
            }
            if (std::count(pixels.begin(), pixels.end(), pixel) != 1) {
                log = "Path diagnostic pixels must be unique";
                return makeError(Error::InvalidArgument);
            }
            options.diagnosticPixels[options.diagnosticPixelCount++] = {pixel[0].get<uint32_t>(), pixel[1].get<uint32_t>()};
        }
    }
    if (options.diagnosticVisibilityStream && (!standalone || requestsSharc ||
            boolProperty(&properties, "accumulate", true) || options.exportGuides)) {
        log = "Visibility-stream diagnostics require standalone path tracing with cache, accumulation and guides disabled";
        return makeError(Error::InvalidArgument);
    }

    if (!options.invocationReorderShadow && !options.invocationReorder) {
        log += "shaderExecutionReorderShadow=false requires shaderExecutionReorder=true\n";
        return makeError(Error::Unsupported);
    }
    if ((options.gltfExperiment() && !options.rayPipeline()) ||
        (options.invocationReorder && !options.gltfExperiment())) {
        log += "vkGltf/simple BSDF and SER require the experimental rayPipeline backend; SER requires vkGltf or simple\n";
        return makeError(Error::Unsupported);
    }
    if (options.gltfExperiment() && stringProperty(properties, "debugView", "final") != "final") {
        log += "vkGltf/simple experiments currently support debugView=final only\n";
        return makeError(Error::Unsupported);
    }
    if (options.traversal != Traversal::RayQuery && (!options.rayPipeline() || !standalone || options.bsdf == BSDF::Standard ||
            requestsSharc || split || wavefront || materialQueue)) {
        log += "traversalBackend=rayPipeline requires OpenPBR, vkGltf or simple path tracing, cacheMode=off, splitPrimaryGuides=false, wavefrontPathTrace=false and rayMaterialQueue=false\n";
        return makeError(Error::Unsupported);
    }

    const bool supportsInlineRoot = mode != Mode::RealtimeLighting && !options.rayPipeline();
    // Preserve authored graphs that still use the experimental property name.
    options.inlineComputeRoot = boolProperty(&properties, "inlineComputeRoot",
        boolProperty(&properties, "experimentalInlineComputeRoot", supportsInlineRoot));
    options.trustedSceneParameters = boolProperty(&properties, "trustedSceneParameters",
        !options.pathDiagnostics() && supportsInlineRoot && options.inlineComputeRoot);
    if (options.inlineComputeRoot && !supportsInlineRoot) {
        log += "inlineComputeRoot requires the compute path tracer or visibility-buffer Deferred\n";
        return makeError(Error::Unsupported);
    }
    if (options.trustedSceneParameters && (options.pathDiagnostics() || !supportsInlineRoot || !options.inlineComputeRoot)) {
        log += "trustedSceneParameters requires inlineComputeRoot on the compute path tracer or visibility-buffer Deferred without path diagnostics\n";
        return makeError(Error::Unsupported);
    }
    options.textureFeedbackWaveRequested = boolProperty(&properties, "textureFeedbackWave", false);
    options.textureFeedbackWaveHistogram = boolProperty(&properties, "diagnosticTextureFeedbackWaveHistogram", false);
    if (options.textureFeedbackWaveHistogram && (!standalone || !supportsInlineRoot || !options.textureFeedbackWaveRequested)) {
        log += "diagnosticTextureFeedbackWaveHistogram requires textureFeedbackWave on the compute path tracer\n";
        return makeError(Error::Unsupported);
    }

    const bool supportsGuideSchedule = options.openPBR() && options.singleSampleGuides &&
        (cacheMode == "off" || cacheMode == "sharc");
    if (split && !supportsGuideSchedule) {
        log += "splitPrimaryGuides requires OpenPBR path tracing, exportDenoiserGuides=true, samples=1 and cacheMode=off|sharc\n";
        return makeError(Error::Unsupported);
    }
    if (wavefront && (!supportsGuideSchedule || split)) {
        log += "wavefrontPathTrace requires OpenPBR path tracing, exportDenoiserGuides=true, samples=1, splitPrimaryGuides=false and cacheMode=off|sharc\n";
        return makeError(Error::Unsupported);
    }
    if (materialQueue) {
        if (!standalone || !options.openPBR() || options.rayPipeline() || options.exportGuides || split || wavefront ||
            requestsSharc || debugViewFromProperties(properties) != kScenePathTraceDebugViewFinal || options.pathDiagnostics()) {
            log += "rayMaterialQueue requires standalone OpenPBR rayQuery path tracing with cacheMode=off, debugView=final, exportDenoiserGuides=false, splitPrimaryGuides=false, wavefrontPathTrace=false and no path diagnostics\n";
            return makeError(Error::Unsupported);
        }
        if (const auto iter = properties.find("rayMaterialQueueCapacity"); iter != properties.end()) {
            if (!iter->is_number_integer() && !iter->is_number_unsigned()) {
                log += "rayMaterialQueueCapacity must be a non-negative integer\n";
                return makeError(Error::Unsupported);
            }
            if (iter->is_number_integer() && iter->get<int64_t>() < 0) {
                log += "rayMaterialQueueCapacity must be non-negative\n";
                return makeError(Error::Unsupported);
            }
            if (iter->get<uint64_t>() > 65535ull * 64ull) {
                log += "rayMaterialQueueCapacity exceeds RayMaterialQueue dispatch bound (4194240)\n";
                return makeError(Error::Unsupported);
            }
        }
    }
    options.schedule = split ? Schedule::SplitPrimaryGuides : wavefront ? Schedule::Wavefront :
        materialQueue ? Schedule::RayMaterialQueue : Schedule::Fused;
    return options;
}

Result<> PathTracePlan::Options::validateMaterialTarget(const MaterialBindingGeneration* binding, std::string& log) const
{
    if (!binding) {
        log = "Missing material generation";
        return makeError(Error::Unsupported);
    }
    if (!openPBR() && binding->values() && binding->values()->programCount() != 0) {
        log = "Custom Value programs currently require OpenPBR PT or VBuffer shading";
        return makeError(Error::Unsupported);
    }
    const auto& generation = *binding->generation();
    if (gltfExperiment() && std::any_of(generation.parameters().begin(), generation.parameters().end(),
            [](const SceneMaterialData& material) { return uint32_t(material.textureParams[2]) != uint32_t(MaterialProgramId::OpenPBRComposite); })) {
        log = "vkGltf/simple experiments require builtin surface materials; Fiber and custom closures are unsupported";
        return makeError(Error::Unsupported);
    }
    const auto target = mode == Mode::VisibilityDeferred ? MaterialEvaluationTarget::VisibilityBuffer :
        MaterialEvaluationTarget::RayHitWithFiber;
    // supports() clears its diagnostic output, including on success.
    std::string diagnostics;
    if (!generation.supports(target, diagnostics)) {
        log = std::move(diagnostics);
        return makeError(Error::Unsupported);
    }
    return {};
}

Result<bool> PathTracePlan::Options::useGroom(const scene::Scene* scene, std::string& log) const
{
    // Only inspect strand assets for routes that consume or explicitly reject them.
    if (mode != Mode::PathTrace || rayPipeline() || splitPrimaryGuides() ||
        (pathDiagnostics() && diagnosticVisibilityStream)) {
        return false;
    }
    if (GroomSubsystem::peekSceneSegmentCount(scene) == 0u) { return false; }
    if (pathDiagnostics()) {
        log = "Standalone path diagnostics do not include groom ray tracing";
        return makeError(Error::InvalidArgument);
    }
    if (rayMaterialQueue()) {
        log = "rayMaterialQueue does not support procedural Groom curve segments";
        return makeError(Error::Unsupported);
    }
    return true;
}

Result<PathTracePlan> PathTracePlan::resolve(const Options& options, const RenderGraphCompileContext& context,
    std::string& log)
{
    if (context.device == nullptr || context.graphicsQueue == nullptr) {
        log = "ScenePathTracePass requires a device and graphics queue";
        return makeError(Error::InvalidArgument);
    }
    const auto& caps = context.device->capabilities();
    if (options.wavefront() && !caps.computeSubgroupBallotArithmetic) {
        log = "wavefrontPathTrace requires computeSubgroupBallotArithmetic capability";
        return makeError(Error::Unsupported);
    }
    if (options.mode != Mode::VisibilityDeferred && (!caps.rayTracingAccelerationStructure || !caps.rayQuery)) {
        log = "ScenePathTracePass requires rayTracingAccelerationStructure and rayQuery capabilities";
        return makeError(Error::Unsupported);
    }
    if (options.rayPipeline() && !caps.rayTracingPipeline) {
        log += "Ray-pipeline path tracing requires the rayTracingPipeline capability\n";
        return makeError(Error::Unsupported);
    }
    if (options.invocationReorder && !caps.rayTracingInvocationReorder) {
        log += "SER requires enabled VK_EXT_ray_tracing_invocation_reorder\n";
        return makeError(Error::Unsupported);
    }

    // A requested diagnostic wave permutation is effective only on supported compute paths.
    const bool feedbackWave = options.textureFeedbackWaveRequested && options.mode == Mode::PathTrace &&
        !options.rayPipeline() && caps.shaderMaximalReconvergence && caps.computeSubgroupBallotArithmetic;
    if (options.textureFeedbackWaveHistogram && !feedbackWave) {
        log = "diagnosticTextureFeedbackWaveHistogram requires textureFeedbackWave, shaderMaximalReconvergence, and computeSubgroupBallotArithmetic";
        return makeError(Error::Unsupported);
    }
    if (!context.preparedScene || !context.preparedScene->snapshot ||
        !context.preparedScene->snapshot->pathTraceResources) {
        log = "Scene resources were not prepared by StreamerSubsystem";
        return makeError(Error::InvalidArgument);
    }
    const scene::Scene* scene = context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
    const auto binding = context.preparedScene->snapshot->pathTraceResources->materialBinding();
    if (auto result = options.validateMaterialTarget(binding.get(), log); !result) { return makeError(result.error()); }
    const auto groom = options.useGroom(scene, log);
    if (!groom) { return makeError(groom.error()); }
    return PathTracePlan{
        .options = options,
        .textureFeedbackWave = feedbackWave,
        .physicalAtmosphere = (context.runtimeScene == nullptr && context.world() == nullptr) ||
            resolveWorldEnvironment(context.runtimeScene, context.world()).source == environment::EnvironmentSource::PhysicalAtmosphere,
        .groomRayTracing = *groom,
        .sceneHasFiber = binding->hasFiberMaterials() || *groom,
        // An editable world may acquire transmission after the first upload.
        .sceneStrictlyOpaque = !context.dynamicMaterialParameters && binding->strictlyOpaqueSurface() && !*groom,
        .sceneHasAlphaCoverage = binding->hasAlphaCoverage(),
    };
}

PathTracePlan::ResourceLayout PathTracePlan::resourceLayout() const
{
    if (options.mode != Mode::PathTrace) { return {Layout::Realtime, sizeof(SceneRealtimeResourceParameters)}; }
    if (options.pathDiagnostics()) { return {Layout::Diagnostic, sizeof(ScenePathDiagnosticResourceParameters)}; }
    if (options.splitPrimaryGuides()) { return {Layout::PrimarySplit, sizeof(ScenePrimarySplitResourceParameters)}; }
    if (options.wavefront()) {
        ResourceLayout layout{Layout::Wavefront, sizeof(SceneWavefrontResourceParameters)};
        if (groomRayTracing) {
            layout.groomSegments = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomSegments);
            layout.groomMaterials = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomMaterials);
        }
        return layout;
    }
    if (options.rayMaterialQueue()) { return {Layout::RayMaterialQueue, sizeof(SceneRayMaterialResourceParameters)}; }
    if (groomRayTracing) {
        return {Layout::Groom, sizeof(SceneGroomResourceParameters),
            METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments),
            METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials)};
    }
    return {Layout::Scene, sizeof(SceneResourceParameters)};
}

void ScenePathTracePass::registerMaterialExecutable(ComputeKernel* kernel, std::shared_ptr<const MaterialExecutableArtifact> artifact)
{
    if (kernel == nullptr || artifact == nullptr) { return; }
    const MaterialProgramKey key = artifact->programKey;
    for (auto& entry : materialExecutables_) {
        if (entry.kernel == kernel) {
            entry.key = key;
            entry.artifact = std::move(artifact);
            return;
        }
    }
    materialExecutables_.push_back({kernel, key, std::move(artifact)});
}

const ComputeResourceEncoder& ScenePathTracePass::encoderFor(const ComputeKernel& kernel) const
{
    for (const auto& entry : materialExecutables_) {
        if (entry.kernel == &kernel) { return entry.artifact->encoder; }
    }
    // An unregistered executable fails resource encoding without recording work.
    static const ComputeResourceEncoder invalid;
    return invalid;
}

Result<> ScenePathTracePass::ensureCacheParamsBuffer(Device& device)
{
    if (cacheParamsBuffer_ != nullptr) {
        return {};
    }
    BufferDesc desc{
        .size = sizeof(ScenePathTraceCacheParams),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload,
    };
    std::unique_ptr<Buffer> buffer;
    Result<> result = device.createBuffer(desc).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
    if (!result || buffer == nullptr) {
        spdlog::warn("[ScenePathTracePass] failed to create cache parameter buffer: {}",
            result ? "null buffer" : resultToString(result));
        return result ? makeError(Error::Failure) : result;
    }
    cacheParamsBuffer_ = std::move(buffer);
    return {};
}

Result<> ScenePathTracePass::writeCacheParamsBuffer(CommandBuffer& commandBuffer, const ScenePathTraceCacheParams& params)
{
    if (cacheParamsBuffer_ == nullptr) {
        return makeError(Error::Failure);
    }
    if (RenderFrameContext* frame = metallic::render::RenderFrameContext::from(commandBuffer)) {
        auto allocation = std::find_if(cacheParamsAllocations_.begin(), cacheParamsAllocations_.end(),
            [](const auto& candidate) { return candidate.completion.isComplete(); });
        if (allocation == cacheParamsAllocations_.end()) {
            std::unique_ptr<Buffer> buffer;
            Result<> result = device_->createBuffer(cacheParamsBuffer_->desc()).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!result) {
                return result;
            }
            cacheParamsAllocations_.push_back({std::move(buffer), frame->completion()});
            allocation = std::prev(cacheParamsAllocations_.end());
        }
        allocation->completion = frame->completion();
        cacheParamsBuffer_ = allocation->buffer;
        frame->retain(cacheParamsBuffer_);
    }
    void* mapped = cacheParamsBuffer_->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, &params, sizeof(params));
    cacheParamsBuffer_->flush({0, sizeof(params)});
    cacheParamsBuffer_->unmap();
    return {};
}

Result<> ScenePathTracePass::ensureSharcBuffers(Device& device, uint32_t entryCount)
{
    if (sharcHashEntriesBuffer_ != nullptr && sharcAccumulationBuffer_ != nullptr &&
        sharcResolvedBuffer_ != nullptr && entryCount == sharcEntryCount_) {
        return {};
    }

    struct SharcBufferDesc {
        uint64_t elementSize;
        std::unique_ptr<Buffer>* target;
        const char* label;
    };
    const std::array<SharcBufferDesc, 3> descs{
        SharcBufferDesc{sizeof(uint64_t), &sharcHashEntriesBuffer_, "hash entries"},
        SharcBufferDesc{sizeof(uint32_t) * 4, &sharcAccumulationBuffer_, "accumulation"},
        SharcBufferDesc{sizeof(uint32_t) * 4, &sharcResolvedBuffer_, "resolved"},
    };
    for (const SharcBufferDesc& desc : descs) {
        BufferDesc bufferDesc{
            .size = static_cast<uint64_t>(entryCount) * desc.elementSize,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
        };
        std::unique_ptr<Buffer> buffer;
        Result<> result = device.createBuffer(bufferDesc).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result || buffer == nullptr) {
            spdlog::warn("[ScenePathTracePass] failed to create SHaRC {} buffer: {}",
                desc.label,
                result ? "null buffer" : resultToString(result));
            for (const SharcBufferDesc& cleanup : descs) {
                cleanup.target->reset();
            }
            sharcEntryCount_ = 0;
            return result ? makeError(Error::Failure) : result;
        }
        *desc.target = std::move(buffer);
    }
    sharcEntryCount_ = entryCount;
    sharcClearPending_ = true;
    return {};
}

const RenderGraphProperties* scene_path_trace_detail::numericProperty(const RenderGraphProperties& properties, const char* key)
{
    if (!properties.is_object()) { return nullptr; }
    // Runtime dotted settings are nested objects; old graph assets may use
    // literal dotted keys. A runtime override takes precedence.
    const std::string_view path(key);
    const auto dot = path.find('.');
    if (dot != std::string_view::npos) {
        const auto group = properties.find(std::string(path.substr(0, dot)));
        if (group != properties.end() && group->is_object()) {
            const auto value = group->find(std::string(path.substr(dot + 1)));
            if (value != group->end() && value->is_number()) { return &*value; }
        }
    }
    const auto value = properties.find(key);
    return value != properties.end() && value->is_number() ? &*value : nullptr;
}

uint32_t scene_path_trace_detail::uintProperty(
    const RenderGraphProperties& properties,
    const char* key,
    uint32_t fallback,
    uint32_t minimum,
    uint32_t maximum)
{
    const auto* iter = numericProperty(properties, key);
    if (iter == nullptr) {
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

bool ScenePathTracePass::boolProperty(const RenderGraphProperties& properties, const char* key, bool fallback)
{
    return builtin_pass::boolProperty(&properties, key, fallback);
}

float ScenePathTracePass::floatProperty(const RenderGraphProperties& properties, const char* key, float fallback)
{
    const auto* iter = numericProperty(properties, key);
    if (iter == nullptr) {
        return fallback;
    }
    return finiteOr(iter->get<float>(), fallback);
}

std::string scene_path_trace_detail::stringProperty(
    const RenderGraphProperties& properties,
    const char* key,
    std::string_view fallback)
{
    if (!properties.is_object()) {
        return std::string(fallback);
    }
    auto iter = properties.find(key);
    if (iter == properties.end() || !iter->is_string()) {
        return std::string(fallback);
    }
    return iter->get<std::string>();
}

void ScenePathTracePass::updateMaterialProgramBins()
{
    const auto generation = sceneResources_.materialGeneration();
    if (materialProgramBinGeneration_ == generation->classificationSerial()) { return; }
    // The current built-in compiler selects conservative OpenPBR variants.
    // Binning/dispatch use their complete compiled ProgramKey and handle,
    // not a BSDF class or a source instance number.
    const auto executableKey = [&](ComputeKernel* program) {
        return std::find_if(materialExecutables_.begin(), materialExecutables_.end(),
            [program](const auto& entry) { return entry.kernel == program; })->key;
    };
    materialProgramBins_.clear();
    materialProgramBins_.push_back({executableKey(&classifiedPrograms_[0]), &classifiedPrograms_[0], std::nullopt, false});
    materialInstanceProgramBins_.resize(generation->instances().size());
    const auto& params = generation->parameters();
    const auto& values = sceneResources_.materialBinding()->values();
    for (size_t index = 0; index < generation->instances().size(); ++index) {
        const auto& instance = generation->instances()[index];
        const auto& features = generation->features()[instance.parameterIndex];
        const auto permutation = static_cast<uint32_t>(features.surfaceProgram);
        auto* program = permutation < classifiedPrograms_.size() ? &classifiedPrograms_[permutation]
            : &programs_[static_cast<size_t>(PathTracePermutation::Base)];
        auto family = MaterialClosureFamily::OpenPBRCompositeClosure;
        const auto valueId = values->instances()[index].programId;
        if (valueId != 0) {
            family = values->manifests()[valueId - 1].closureFamily;
            if (valueId < closurePrograms_.size() && closurePrograms_[valueId].valid()) {
                program = &closurePrograms_[valueId];
            }
        }
        // Isolate terrain-only dielectric materials into a dedicated bin so fast-path
        // non-terrain dielectric/general meshes compile with METALLIC_DEFERRED_NO_TERRAIN_LAYERS=1
        // and without TerrainVT VGPR bloat, while terrain dispatches terrainFastPathProgram_.
        const bool terrainOnly = valueId == 0u &&
            program == &classifiedPrograms_[1] &&
            isTerrainOnlyMaterial(params[instance.parameterIndex]);
        const auto key = executableKey(program);
        auto found = std::find_if(materialProgramBins_.begin() + 1, materialProgramBins_.end(),
            [&](const auto& bin) { return bin.key == key && bin.terrainOnly == terrainOnly; });
        if (found == materialProgramBins_.end()) {
            materialInstanceProgramBins_[index] = uint32_t(materialProgramBins_.size());
            materialProgramBins_.push_back({key, program, family, terrainOnly});
        } else { materialInstanceProgramBins_[index] = uint32_t(found - materialProgramBins_.begin()); }
    }
    std::vector<std::optional<MaterialClosureFamily>> families;
    for (const auto& bin : materialProgramBins_) { families.push_back(bin.family); }
    materialClosureClassification_ = MaterialClosureClassification::create(families);
    spdlog::info("[MaterialClosureClassification] generation={} programs={} families={} backgroundPrograms=1 mode=fused",
        generation->classificationSerial(), materialClosureClassification_.programCount, materialClosureClassification_.closureFamilyCount);
    materialProgramBinGeneration_ = generation->classificationSerial();
}

uint32_t scene_path_trace_detail::debugViewFromProperties(const RenderGraphProperties& properties)
{
    const std::string view = stringProperty(properties, "debugView", "final");
    if (view == "geometryNormal") {
        return kScenePathTraceDebugViewGeometryNormal;
    }
    if (view == "shadingNormal") {
        return kScenePathTraceDebugViewShadingNormal;
    }
    if (view == "mappedNormal") {
        return kScenePathTraceDebugViewMappedNormal;
    }
    if (view == "tangent") {
        return kScenePathTraceDebugViewTangent;
    }
    if (view == "bitangent") {
        return kScenePathTraceDebugViewBitangent;
    }
    if (view == "tangentHandedness") {
        return kScenePathTraceDebugViewTangentHandedness;
    }
    if (view == "texcoord") {
        return kScenePathTraceDebugViewTexcoord;
    }
    if (view == "frontFace") {
        return kScenePathTraceDebugViewFrontFace;
    }
    if (view == "material") {
        return kScenePathTraceDebugViewMaterial;
    }
    if (view == "instance") {
        return kScenePathTraceDebugViewInstance;
    }
    if (view == "triangle") {
        return kScenePathTraceDebugViewTriangle;
    }
    if (view == "baseColor") {
        return kScenePathTraceDebugViewBaseColor;
    }
    if (view == "normalTexture") {
        return kScenePathTraceDebugViewNormalTexture;
    }
    if (view == "shadowTransmittance") {
        return kScenePathTraceDebugViewShadowTransmittance;
    }
    if (view == "shadingSide") {
        return kScenePathTraceDebugViewShadingSide;
    }
    if (view == "roughness") {
        return kScenePathTraceDebugViewRoughness;
    }
    return kScenePathTraceDebugViewFinal;
}

const RenderGraphProperties* ScenePathTracePass::cameraPropertiesFrom(const RenderGraphProperties& properties)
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

float ScenePathTracePass::cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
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

float3 ScenePathTracePass::cameraVec3(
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

bool ScenePathTracePass::cameraIsOrthographic(const RenderGraphProperties* camera)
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

ScenePathTraceCameraSnapshot ScenePathTracePass::cameraSnapshotFromView(const ViewCameraConstants& camera)
{
    ScenePathTraceCameraSnapshot snapshot;
    copyFloat4(camera.eye, snapshot.eye);
    copyFloat4(camera.center, snapshot.center);
    copyFloat4(camera.upProjection, snapshot.upProjection);
    copyFloat4(camera.viewport, snapshot.viewport);
    copyFloat4(camera.clipOrtho, snapshot.clipOrtho);
    return snapshot;
}

void ScenePathTracePass::applyCameraSnapshot(
    const ScenePathTraceCameraSnapshot& snapshot,
    ViewCameraConstants& camera)
{
    copyFloat4(snapshot.eye, camera.eye);
    copyFloat4(snapshot.center, camera.center);
    copyFloat4(snapshot.upProjection, camera.upProjection);
    copyFloat4(snapshot.viewport, camera.viewport);
    copyFloat4(snapshot.clipOrtho, camera.clipOrtho);
}

ViewCameraConstants ScenePathTracePass::buildCameraConstants(
    uint32_t width,
    uint32_t height,
    const RenderGraphProperties& properties,
    const scene::Bounds& drawBounds)
{
    ViewCameraConstants camera{};
    const float3 center = drawBounds.center();
    const float3 halfExtent = (drawBounds.max - drawBounds.min) * 0.5f;
    const float radius = std::max(drawBounds.radius(), 0.01f);
    const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
    const float frameHalfHeight = std::max(halfExtent.y, halfExtent.x / std::max(aspect, 0.001f));
    const RenderGraphProperties* cameraProperties = cameraPropertiesFrom(properties);
    constexpr float kPi = 3.14159265358979323846f;
    const float fovDegrees = std::clamp(
        cameraFloat(cameraProperties, "fovDegrees", 50.0f),
        1.0f,
        179.0f);
    const float fovRadians = fovDegrees * (kPi / 180.0f);
    const float defaultDistance = std::max(
        frameHalfHeight > 0.000001f
            ? frameHalfHeight / (0.72f * std::tan(fovRadians * 0.5f)) + radius
            : radius * 2.5f,
        0.05f);
    const float3 defaultEye(center.x, center.y + radius * 0.12f, center.z + defaultDistance);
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

    writeParamVec3(eye, camera.eye, 0.0f);
    writeParamVec3(target, camera.center, 0.0f);
    writeParamVec3(up, camera.upProjection, cameraIsOrthographic(cameraProperties) ? 1.0f : 0.0f);
    camera.viewport[0] = aspect;
    camera.viewport[1] = static_cast<float>(width);
    camera.viewport[2] = static_cast<float>(height);
    camera.viewport[3] = fovRadians;
    camera.clipOrtho[0] = zNear;
    camera.clipOrtho[1] = zFar;
    camera.clipOrtho[2] = orthoHeight;
    camera.clipOrtho[3] = 1.0f;
    return camera;
}

void ScenePathTracePass::buildPush(
    uint32_t width,
    uint32_t height,
    const RenderGraphProperties& properties,
    const EnvironmentSettings& environment,
    bool environmentMapAvailable,
    ScenePathTracePush& outPush)
{
    outPush = ScenePathTracePush{};
    constexpr float kPi = 3.14159265358979323846f;
    outPush.width = width;
    outPush.height = height;
    outPush.maxDepth = uintProperty(properties, "maxDepth", kDefaultPathTraceMaxDepth, 1, kMaxPathTraceMaxDepth);
    outPush.samples = uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples);
    outPush.bitangentFlip = metallic::render::builtin_pass::boolProperty(&properties, "flipBitangent", false)
        ? -1.0f
        : 1.0f;
    outPush.debugView = debugViewFromProperties(properties);
    if (boolProperty(properties, "debugDisableNormalMap", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableNormalMap;
    }
    if (boolProperty(properties, "debugForceGeometryNormal", false)) {
        outPush.debugFlags |= kScenePathTraceDebugForceGeometryNormal;
    }
    if (boolProperty(properties, "debugDisableMaterialTextures", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableMaterialTextures;
    }
    if (boolProperty(properties, "debugDisableDirectLighting", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableDirectLighting;
    }
    if (boolProperty(properties, "debugUseOpaqueShadows", false)) {
        outPush.debugFlags |= kScenePathTraceDebugUseOpaqueShadows;
    }
    if (boolProperty(properties, "debugDisableShadows", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableShadows;
    }
    if (boolProperty(properties, "debugDisableVolumeAttenuation", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableVolumeAttenuation;
    }
    if (boolProperty(properties, "debugDisableTransmission", false)) {
        outPush.debugFlags |= kScenePathTraceDebugDisableTransmission;
    }
    if (boolProperty(properties, "stochasticTextureFiltering", false)) {
        outPush.debugFlags |= kScenePathTraceDebugStochasticTextureFiltering;
    }

    outPush.environmentIntensity = std::max(environment.intensity, 0.0f);
    outPush.environmentRotationRadians = environment.rotationDegrees * (kPi / 180.0f);
    outPush.environmentMode = kScenePathTraceEnvironmentModeProcedural;
    outPush.environmentVisible = environment.visible ? 1u : 0u;
    if (!environment.enabled) {
        outPush.environmentMode = kScenePathTraceEnvironmentModeDisabled;
    } else if (environmentMapAvailable) {
        outPush.environmentMode = kScenePathTraceEnvironmentModeMap;
    }
}

} // namespace metallic::render::builtin_pass
