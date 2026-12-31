#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/AncientRiftValleyDaylightGraph.h"
#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>
#include <utility>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#ifndef METALLIC_RTXCR_ASSETS_ROOT
#define METALLIC_RTXCR_ASSETS_ROOT ""
#endif

namespace metallic::render {
namespace {

std::filesystem::path projectPath(std::string_view path)
{
    std::filesystem::path resolved(path);
    if (resolved.is_relative()) {
        resolved = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
    }
    return resolved;
}

bool graphHasTextureOutput(const RenderGraph& graph, std::string_view outputName)
{
    std::string passName;
    std::string fieldName;
    if (!splitRenderGraphFieldName(outputName, passName, fieldName)) {
        return false;
    }
    const RenderGraphNode* node = graph.findNode(passName);
    std::unique_ptr<RenderGraphPass> pass = node != nullptr ? createRenderGraphPass(node->type) : nullptr;
    if (pass == nullptr) {
        return false;
    }
    pass->setProperties(node->properties);
    const RenderPassReflection reflection = pass->reflect(RenderGraphCompileContext{});
    const RenderGraphField* field = reflection.findField(fieldName, RenderGraphFieldVisibility::Output);
    return field != nullptr && field->resourceType == RenderGraphResourceType::Texture2D;
}

bool applySampleScenePath(RenderGraph& graph, const RenderSampleDesc& desc, std::string& outMessage)
{
    std::vector<uint32_t> targets;
    for (const auto& node : graph.nodes()) {
        const bool sampleTarget = std::find(desc.scenePathTargets.begin(), desc.scenePathTargets.end(), node.name)
            != desc.scenePathTargets.end();
        if (sampleTarget || (renderGraphPassSceneDependency(node.type).source != RenderGraphSceneSource::None &&
            node.properties.value("sceneBinding", "world") != "asset")) {
            targets.push_back(node.id);
        }
    }
    for (const uint32_t target : targets) {
        RenderGraphNode* node = graph.findNode(target);
        RenderGraphProperties properties = node->properties;
        if (!properties.is_object()) {
            properties = RenderGraphProperties::object();
        }
        properties["path"] = desc.scenePath;
        if (!graph.setNodeProperties(node->id, std::move(properties))) {
            outMessage = "Sample failed to update node properties: " + node->name;
            return false;
        }
    }
    return true;
}

class HDRCalibrationSample final : public RenderSample {
public:
    std::string_view id() const override { return "hdr-calibration"; }
    std::string_view name() const override { return "HDR / scRGB Calibration"; }
    std::string_view category() const override { return "Display"; }
    std::string_view description() const override { return "80 / 203 / 400 / 1000 nit patches and gray/RGB ramps; no scene required."; }
    std::string scenePath() const override { return {}; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/hdr_calibration.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{.enabled = false};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LightGridDebugSample final : public RenderSample {
public:
    std::string_view id() const override { return "light-grid-debug"; }
    std::string_view name() const override { return "LightGrid / Coverage Heatmap"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Asset-free clustered-light test bench with deterministic point/spot lights, depth slices and overflow diagnostics.";
    }
    std::string scenePath() const override { return {}; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/light_grid_debug.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{.enabled = false};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class RealtimeLightingSample : public RenderSample {
public:
    std::string_view id() const override { return "realtime-lighting"; }
    std::string_view name() const override { return "Real-time / Physical Lighting"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Raster visibility, clustered OpenPBR lighting, scene-authored realtime GI, ray-traced main-light shadows with NRD SIGMA, auto exposure and DLSS-SR. Supports HDRI lighting and optional DLSS-NR.";
    }
    std::string scenePath() const override { return "Asset/meet_mat.glb"; }
    std::string graphPath() const override { return "Pipelines/Samples/realtime_lighting.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{.enabled = true, .path = "Asset/ABeautifulGame/environment.hdr"};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class RealtimeLightingVSMSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "realtime-lighting-vsm"; }
    std::string_view name() const override { return "Real-time / VSM Candidate"; }
    std::string_view description() const override
    {
        return "Realtime template with cached SMRT virtual shadows, temporal stabilization, LOD 0 visibility, and scene-authored realtime GI. "
            "Candidate pending representative scene, memory and performance acceptance; the RT template remains available.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/realtime_lighting_vsm.metallic_graph.json"; }
};

class RealtimeLightingHWRTReSTIRSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "realtime-lighting-hwrt-restir"; }
    std::string_view name() const override { return "Real-time / Pure HWRT Lumen ReSTIR"; }
    std::string_view description() const override
    {
        return "Pure hardware ray-traced Lumen flagship template (zero Global Distance Field) combining RayQuery Surface Cache, "
            "HWRT Radiosity, HWRT World Radiance Cache, LumenReSTIRGatherPass, HWRT Reflections, ShortRangeAO, "
            "enhanced TemporalGather (neighborhoodClamp + varianceGuidedBilateral), NRD SIGMA shadows, and DLSS-SR.";
    }
    std::string scenePath() const override { return "Asset/Sponza/SponzaGI.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/realtime_lighting_hwrt_restir.metallic_graph.json"; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override { return std::nullopt; }
};

class GPUDrivenVSMSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "gpu-driven-vsm"; }
    std::string_view name() const override { return "GPUDriven / MiniZorah VSM Candidate"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "MiniZorah VSM acceptance candidate using the existing adaptive primary visibility settings. "
            "The shadow caster uses the complete resident terminal cut; no CLAS or shadow TLAS is built.";
    }
    std::string scenePath() const override { return "Asset/MiniZorah/zorah_main_public.v2.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_realtime_vsm.metallic_graph.json"; }
};

class GPUDrivenZorahFullVSMSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "gpu-driven-zorah-full-vsm"; }
    std::string_view name() const override { return "GPUDriven / ZorahFull VSM Candidate"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Full Zorah VSM acceptance candidate with bounded geometry and texture streaming. "
            "Requires the completed Z5 cook; the shadow caster uses the complete resident terminal cut.";
    }
    std::string scenePath() const override { return "Asset/ZorahFull/zorah_textured_public.v1.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_zorah_full_vsm.metallic_graph.json"; }
};

class GPUDrivenTessellationVSMSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "gpu-driven-tessellation-vsm"; }
    std::string_view name() const override { return "GPU Driven / Displacement VSM Candidate"; }
    std::string_view category() const override { return "GPU Driven"; }
    std::string_view description() const override
    {
        return "Adaptive displaced primary geometry with independent factor-8, two-level shadow tessellation "
            "and 16K virtual resolution. This quality candidate has 16 times the factor-8 caster microtriangles.";
    }
    std::string scenePath() const override { return "Asset/Tessellation/DisplacedPlane.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_tessellation_vsm.metallic_graph.json"; }
};

class MeshDistanceFieldSample : public RenderSample {
public:
    std::string_view id() const override { return "mesh-distance-field"; }
    std::string_view name() const override { return "Mesh Distance Fields"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Trace a shared mesh distance field on two transformed instances.";
    }
    std::string scenePath() const override { return "Asset/MeshDistanceField/BoxInstances.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/mesh_distance_field_debug.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GlobalDistanceFieldSample : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "global-distance-field"; }
    std::string_view name() const override { return "Global Distance Field"; }
    std::string_view description() const override
    {
        return "Compose and trace a fixed world-space distance field built from mesh instances.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/global_distance_field.metallic_graph.json"; }
};

class GlobalDistanceFieldPagesSample final : public GlobalDistanceFieldSample {
public:
    std::string_view id() const override { return "global-distance-field-pages"; }
    std::string_view name() const override { return "Global Distance Field / Sparse Pages"; }
    std::string_view description() const override
    {
        return "Trace a fixed global distance field stored in a paged atlas.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/global_distance_field_pages.metallic_graph.json"; }
};

class QuantizedGlobalDistanceFieldSample final : public GlobalDistanceFieldSample {
public:
    std::string_view id() const override { return "global-distance-field-r8"; }
    std::string_view name() const override { return "Global Distance Field / R8 and Coarse Mip"; }
    std::string_view description() const override
    {
        return "Trace an R8 page atlas with the propagated coarse distance field.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/global_distance_field_r8.metallic_graph.json"; }
};

class GlobalDistanceFieldClipmapsSample final : public GlobalDistanceFieldSample {
public:
    std::string_view id() const override { return "global-distance-field-clipmaps"; }
    std::string_view name() const override { return "Global Distance Field / Camera Clipmaps"; }
    std::string_view description() const override
    {
        return "Trace camera-centered distance field levels and visualize the hit level.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/global_distance_field_clipmaps.metallic_graph.json"; }
};

class LumenSurfaceCacheSample : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-surface-cache"; }
    std::string_view name() const override { return "Lumen / Surface Cache"; }
    std::string_view description() const override { return "Inspect the lighting and material atlases captured by Mesh Cards."; }
    std::string scenePath() const override { return "Asset/Lumen/SurfaceCacheBoxes.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_surface_cache.metallic_graph.json"; }
};

class LumenGlobalTracingSample final : public LumenSurfaceCacheSample {
public:
    std::string_view id() const override { return "lumen-global-tracing"; }
    std::string_view name() const override { return "Lumen / Global Tracing"; }
    std::string_view description() const override { return "Trace fixed world rays and inspect Surface Cache radiance."; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_global_tracing.metallic_graph.json"; }
};

class LumenSingleBounceSample final : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-single-bounce"; }
    std::string_view name() const override { return "Lumen / Single Bounce"; }
    std::string_view description() const override { return "Gather diffuse bounce lighting from offscreen Mesh Cards."; }
    std::string scenePath() const override { return "Asset/Lumen/SingleBounce.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_single_bounce.metallic_graph.json"; }
};

class GIPlaygroundSample final : public RenderSample {
public:
    GIPlaygroundSample(std::string_view id, std::string_view name, std::string_view description,
        std::string_view scenePath, std::string_view graphPath, bool requiresStreamline = false)
        : id_(id), name_(name), description_(description), scenePath_(scenePath), graphPath_(graphPath),
          requiresStreamline_(requiresStreamline)
    {}

    std::string_view id() const override { return id_; }
    std::string_view name() const override { return name_; }
    std::string_view category() const override { return "GI Playground"; }
    std::string_view description() const override { return description_; }
    std::string scenePath() const override { return std::string(scenePath_); }
    std::string graphPath() const override { return std::string(graphPath_); }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return requiresStreamline_; }

private:
    std::string_view id_;
    std::string_view name_;
    std::string_view description_;
    std::string_view scenePath_;
    std::string_view graphPath_;
    bool requiresStreamline_;
};

class SponzaTechnologyShowcaseAdvancedSample final : public RenderSample {
public:
    std::string_view id() const override { return "sponza-technology-showcase-advanced"; }
    std::string_view name() const override { return "Sponza / Technology Showcase - Advanced"; }
    std::string_view category() const override { return "GI Playground"; }
    std::string_view description() const override
    {
        return "Intel SuperSponza main atrium with the extra Curtains add-on, volumetric clouds and fog, VSM, "
            "projected decals, rectangular lights and IES spotlights. Requires manual asset download from "
            "Intel GPU Research Samples into Asset/SuperSponza/.";
    }
    std::string scenePath() const override { return "Asset/Sponza/SponzaTechnologyShowcaseAdvanced.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/sponza_technology_showcase_advanced.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
    bool configureGraph(RenderGraph&, std::string& outMessage) const override
    {
        constexpr std::array<std::string_view, 2> kRequiredAssets{
            "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf",
            "Asset/SuperSponza/pkg_a_curtains/NewSponza_Curtains_glTF.gltf",
        };
        std::vector<std::string_view> missing;
        for (std::string_view asset : kRequiredAssets) {
            std::error_code error;
            if (!std::filesystem::is_regular_file(projectPath(asset), error)) {
                missing.push_back(asset);
            }
        }
        if (!missing.empty()) {
            outMessage = "Missing manually downloaded Intel SuperSponza asset(s): ";
            for (size_t i = 0; i < missing.size(); ++i) {
                if (i != 0) { outMessage += ", "; }
                outMessage += missing[i];
            }
            outMessage += ". Download Intel Sponza Main Scene and Curtains add-on from "
                "https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html "
                "and extract them into Asset/SuperSponza/.";
            return false;
        }
        return true;
    }
};

class LumenLargeSceneSample final : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-large-scene"; }
    std::string_view name() const override { return "Lumen / Large Scene"; }
    std::string_view description() const override { return "Test Lumen in emissive rooms across four camera-centered GDF clipmaps."; }
    std::string scenePath() const override { return "Asset/Lumen/LargeScene.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_large_scene.metallic_graph.json"; }
};

class LumenReflectionSample final : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-reflections"; }
    std::string_view name() const override { return "Lumen / Reflections"; }
    std::string_view description() const override { return "Trace mirror and rough reflections in the Lumen rooms."; }
    std::string scenePath() const override { return "Asset/Lumen/Reflections.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_large_scene.metallic_graph.json"; }
};

class LumenRadianceCacheSample final : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-radiance-cache"; }
    std::string_view name() const override { return "Lumen / World Radiance Cache"; }
    std::string_view description() const override { return "Test persistent world probes and diffuse cache queries in the Lumen rooms."; }
    std::string scenePath() const override { return "Asset/Lumen/LargeScene.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_radiance_cache.metallic_graph.json"; }
};

class LumenDetailTracingSample final : public MeshDistanceFieldSample {
public:
    std::string_view id() const override { return "lumen-detail-tracing"; }
    std::string_view name() const override { return "Lumen / Detail Tracing"; }
    std::string_view description() const override { return "Trace individual Mesh Distance Fields before the global Lumen scene."; }
    std::string scenePath() const override { return "Asset/Lumen/LargeScene.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lumen_detail_tracing.metallic_graph.json"; }
};

class VirtualShadowMapSponzaSample : public RenderSample {
public:
    std::string_view id() const override { return kVSMSponzaSampleId; }
    std::string_view name() const override { return "Virtual Shadow Maps / Sponza"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Sponza courtyard with GPU-driven raster visibility and cached virtual shadows, "
            "framed to compare shadow detail from foreground to distance.";
    }
    std::string scenePath() const override { return "Asset/Sponza/SponzaVSM.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Shadows", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class VirtualShadowMapSponzaDLSSSample final : public VirtualShadowMapSponzaSample {
public:
    std::string_view id() const override { return "virtual-shadow-map-sponza-dlss"; }
    std::string_view name() const override { return "Virtual Shadow Maps / Sponza (DLSS-SR)"; }
    std::string_view description() const override
    {
        return "Sponza courtyard with cached virtual shadows and DLSS temporal reconstruction.";
    }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_sponza_dlss.metallic_graph.json"; }
    bool requiresStreamline() const override { return true; }
};

class VirtualShadowMapSample final : public RenderSample {
public:
    std::string_view id() const override { return "virtual-shadow-map-p1"; }
    std::string_view name() const override { return "Virtual Shadow Maps / Sun Clipmaps"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Experimental single-Sun hard shadows with receiver-driven virtual pages, camera-centered clipmaps "
            "and complete coarse fallback. Pages rebuild each frame; no ray tracing or temporal shadow cache.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/OpenPbrDefault/OpenPbrVSMSun.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_p1.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Shadows", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class VirtualShadowMapCacheSample final : public RenderSample {
public:
    std::string_view id() const override { return "virtual-shadow-map-p2"; }
    std::string_view name() const override { return "Virtual Shadow Maps / Sun and Moon Cache"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Experimental Sun and Moon hard shadows with independent page caches and budgets. "
            "The fixed LOD 0 receiver matches full resident casters; no ray tracing or default pipeline changes.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/OpenPbrDefault/OpenPbrVSMCache.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_p2.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "SunShadows", "MoonShadows", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class VirtualShadowMapLightsSample final : public RenderSample {
public:
    std::string_view id() const override { return "virtual-shadow-map-p3"; }
    std::string_view name() const override { return "Virtual Shadow Maps / Local Lights"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "Experimental cached Sun, Moon, spot and six-face point shadows with a shared page budget. "
            "Uses fixed LOD 0 receivers and full scene casters; existing default pipelines are unchanged.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/OpenPbrDefault/OpenPbrVSMLights.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_p3.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Shadows", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class VirtualShadowMapQualitySample final : public RenderSample {
public:
    std::string_view id() const override { return "virtual-shadow-map-p4"; }
    std::string_view name() const override { return "Virtual Shadow Maps / Soft Shadows"; }
    std::string_view category() const override { return "Lighting"; }
    std::string_view description() const override
    {
        return "SMRT soft shadows for Sun, Moon, spot and six-face point lights. "
            "Hard and PCF controls provide comparison baselines; local emitter radii use meters.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/OpenPbrDefault/OpenPbrVSMQuality.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/virtual_shadow_map_p4.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Shadows", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenTessellationSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "gpu-driven-tessellation"; }
    std::string_view name() const override { return "GPU Driven / Material Displacement"; }
    std::string_view category() const override { return "GPU Driven"; }
    std::string_view description() const override
    {
        return "GPU adaptive triangle patches with an authored height texture, displaced CLAS ray-traced shadows, deferred lighting and DLSS-SR. "
            "Geometry streams automatically; see Documentation/GPUDrivenTessellation.md for cooking details.";
    }
    std::string scenePath() const override { return "Asset/Tessellation/DisplacedPlane.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_tessellation.metallic_graph.json"; }
};

class OpenPBRLookDevSample final : public RenderSample {
public:
    std::string_view id() const override { return "openpbr-lookdev"; }
    std::string_view name() const override { return "LookDev / OpenPBR Default"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "MaterialX reference shaderball under calibrated White Studio 02 HDRI, fixed exposure and sRGB display. "
            "Progressive OpenPBR path tracing; see Documentation/OpenPbrLookDev.md.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/OpenPBRDefault/OpenPbrDefault.gltf";
    }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/openpbr_lookdev.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevShadingCompareSample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-shading-compare"; }
    std::string_view name() const override { return "LookDev / Shading Comparison"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "OpenPBR / Standard BSDF comparison with a draggable divider, linked cameras and shared HDR exposure. "
            "See Documentation/SliderDebugPass.md.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPBRDefault/OpenPbrDefault.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_shading_compare.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"OpenPBR", "Standard"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevVisibilityBufferSample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-vbuffer"; }
    std::string_view name() const override { return "LookDev / VBuffer vs Path Tracing"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "OpenPBR on both paths: GPUDriven visibility and deferred lighting versus progressive path tracing, "
            "with linked cameras and shared exposure. See Documentation/VisibilityBufferDeferred.md.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPBRDefault/OpenPbrDefault.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevSubstanceLibrarySample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-substance-library"; }
    std::string_view name() const override { return "LookDev / Substance PBR Library (12 Materials)"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "Twelve representative PBR materials ported from Adobe Substance 3D Painter starter archetypes "
            "onto Metallic physical Slab MaterialGraphs (SingleSlab, DualSlab Mix/Layer, and 3-Slab trees), "
            "compared across VBuffer deferred lighting and progressive path tracing under calibrated WhiteStudio02 lighting.";
    }
    std::string scenePath() const override { return "Asset/LookDev/SubstanceShowcase/SubstanceShowcase.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevClothLibrarySample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-cloth-library"; }
    std::string_view name() const override { return "LookDev / Cloth & Fabric Library (8 Fabrics)"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "Eight high-order draped cloth materials ported from Adobe Substance 3D Painter fabric archetypes "
            "(Velvet Charlie sheen, shot-silk anisotropy, twill denim, slub linen, wool knit jersey, alpha-cutout lace, "
            "dual-normal coated tarpaulin, and 3-Slab gold silk brocade) across VBuffer deferred and path tracing.";
    }
    std::string scenePath() const override { return "Asset/LookDev/ClothShowcase/ClothShowcase.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevClearcoatLibrarySample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-clearcoat-library"; }
    std::string_view name() const override { return "LookDev / Clearcoat & Lacquer Showcase (8 Coats)"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "Eight automotive and luxury clearcoat materials on sculpted Speedforms showcasing DualSlab Layer, "
            "Beer-Lambert optical-depth tinting, dual independent normal bases (orange-peel/swirl/frost coat over "
            "metallic flake/carbon twill/walnut burl/celadon glaze), high-IOR lacquer, and 3-Slab chipped anodized coat.";
    }
    std::string scenePath() const override { return "Asset/LookDev/ClearcoatShowcase/ClearcoatShowcase.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class LookDevABeautifulGameSample final : public RenderSample {
public:
    std::string_view id() const override { return "lookdev-abeautiful-game"; }
    std::string_view name() const override { return "LookDev / ABeautifulGame / Material Binning"; }
    std::string_view category() const override { return "LookDev"; }
    std::string_view description() const override
    {
        return "OpenPBR VBuffer deferred lighting with GPU material bins and glass ray continuation, "
            "compared with path tracing under the same HDRI and exposure.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_abeautiful_game.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{.enabled = true, .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f, .rotationDegrees = 0.0f, .visible = true};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class PhysicalAtmosphereLookDevSample final : public RenderSample {
public:
    std::string_view id() const override { return "physical-atmosphere-lookdev"; }
    std::string_view name() const override { return "Physical Atmosphere / OpenPBR LookDev"; }
    std::string_view category() const override { return "Environment"; }
    std::string_view description() const override
    {
        return "Physical sky, atmospheric solar irradiance and aerial perspective on the OpenPBR shaderball, "
            "with linked raster/path-traced views and fixed EV100 14 exposure.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/PhysicalAtmosphere/PhysicalAtmosphere.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_atmosphere.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class DynamicWorldLookDevSample final : public RenderSample {
public:
    std::string_view id() const override { return "dynamic-world-lookdev"; }
    std::string_view name() const override { return "Dynamic World / OpenPBR LookDev"; }
    std::string_view category() const override { return "Environment"; }
    std::string_view description() const override
    {
        return "Day/night astronomy, lunar phase and weather-driven atmosphere/clouds on the OpenPBR shaderball, "
            "with linked raster/path-traced views and authoring controls for clock, location and weather.";
    }
    std::string scenePath() const override
    {
        return "Asset/LookDev/DynamicWorld/DynamicWorld.metallic_scene.json";
    }
    std::string graphPath() const override { return "Pipelines/Samples/lookdev_atmosphere.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class PathTracingMeetMatSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-meet-mat"; }
    std::string_view name() const override { return "Path Tracing / meet_mat"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "Path tracing validation sample using the meet_mat glTF scene.";
    }
    std::string scenePath() const override { return "Asset/meet_mat.glb"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_meet_mat.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"RTAS", "PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class PathTracingSharcMeetMatSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-sharc-meet-mat"; }
    std::string_view name() const override { return "Path Tracing / meet_mat / SHaRC"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "meet_mat path tracing accelerated with the RTXGI SHaRC spatial hash radiance cache.";
    }
    std::string scenePath() const override { return "Asset/meet_mat.glb"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_meet_mat_sharc.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class PathTracingSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-sample"; }
    std::string_view name() const override { return "PathTracingSample"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "OpenPBR RayQuery path tracing sample using the ABeautifulGame glTF scene and HDRI environment.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_abeautiful_game_openpbr.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class PathTracingDLSSRRSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-sample-dlss-rr"; }
    std::string_view name() const override { return "PathTracingSample / DLSS-RR"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "OpenPBR RayQuery path tracing sample using NVIDIA DLSS Ray Reconstruction as the denoiser.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class PathTracingDLSSSRSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-sample-dlss-sr"; }
    std::string_view name() const override { return "PathTracingSample / DLSS-SR"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "OpenPBR RayQuery path tracing sample upscaled with NVIDIA DLSS Super Resolution.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_sr.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class PathTracingDLSSNRSample final : public RenderSample {
public:
    std::string_view id() const override { return "pathtracing-sample-dlss-nr"; }
    std::string_view name() const override { return "PathTracingSample / DLSS-NR (Experimental)"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string_view description() const override
    {
        return "Experimental native-resolution DLSS Neural Rendering after DLSS-RR in DLAA mode. "
            "Requires a user-provided DLSS-NR runtime; passes through with a warning when unavailable.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_nr.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true, .path = "Asset/ABeautifulGame/environment.hdr"};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class RTXDISample final : public RenderSample {
public:
    std::string_view id() const override { return "rtxdi-sample"; }
    std::string_view name() const override { return "RTXDI / ReSTIR DI"; }
    std::string_view category() const override { return "RTXDI"; }
    std::string_view description() const override
    {
        return "Fused spatiotemporal ReSTIR DI with hierarchical local-light and environment importance sampling, denoised with NRD RELAX.";
    }
    std::string scenePath() const override { return "Asset/meet_mat.glb"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/rtxdi_meet_mat.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"RTXDI"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class RTXCRMaterialSample final : public RenderSample {
public:
    std::string_view id() const override { return "rtxcr-material-sample"; }
    std::string_view name() const override { return "RTXCR Claire Ponytail"; }
    std::string_view category() const override { return "RTXCR"; }
    std::string_view description() const override
    {
        return "NVIDIA Claire reference groom rendered with RTXCR DOTS geometry and the Chiang hair BSDF.";
    }
    std::string scenePath() const override
    {
        return std::string(METALLIC_RTXCR_ASSETS_ROOT) + "/Claire/ponyTail_15vtx.gltf";
    }
    bool loadSceneInEditor() const override { return true; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/rtxcr_material_showcase.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = std::string(METALLIC_RTXCR_ASSETS_ROOT) +
                "/EnvironmentMaps/studio_small_09_1k.hdr",
            .intensity = 1.5f,
            .rotationDegrees = 25.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class MaterialVisualizationABeautifulGameSample final : public RenderSample {
public:
    std::string_view id() const override { return "material-visualization-abeautiful-game"; }
    std::string_view name() const override { return "Material Visualization / ABeautifulGame"; }
    std::string_view category() const override { return "Material"; }
    std::string_view description() const override
    {
        return "RayQuery material parameter visualization for the ABeautifulGame glTF scene.";
    }
    std::string scenePath() const override { return "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/material_visualization_abeautiful_game.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"MaterialViz"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return kDefaultGPUDrivenSampleId; }
    std::string_view name() const override { return "GPUDrivenSample"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "MiniZorah streamed through GPU-driven visibility and realtime deferred OpenPBR lighting, SH/HDRI, auto exposure and DLSS-SR. Optional DLSS-NR.";
    }
    std::string scenePath() const override { return "Asset/MiniZorah/zorah_main_public.v2.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_realtime.metallic_graph.json"; }
};

class GPUDrivenZorahFullSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return kGPUDrivenZorahFullSampleId; }
    std::string_view name() const override { return "GPUDriven / ZorahFull"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Full textured Zorah with bounded geometry/CLAS streaming, 512 mip tails and realtime OpenPBR. Requires the completed Z5 cook.";
    }
    std::string scenePath() const override { return "Asset/ZorahFull/zorah_textured_public.v1.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_zorah_full.metallic_graph.json"; }
};

class GPUDrivenForestSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return kGPUDrivenForestSampleId; }
    std::string_view name() const override { return "GPUDriven / Forest"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "2.2 km NVIDIA alpine canyon Forest with full-canopy SpeedTree Nanite Assemblies, 4x4x4 Nanite Voxels, physical morning atmosphere, aerial perspective, volumetric height fog, RT shadows, auto exposure and DLSS-SR.";
    }
    std::string scenePath() const override { return "Asset/Forest/ForestScene.metallic_scene.json"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_forest.metallic_graph.json"; }
};

class GPUDrivenForestVSMSample final : public RealtimeLightingSample {
public:
    std::string_view id() const override { return "gpu-driven-forest-vsm"; }
    std::string_view name() const override { return "GPUDriven / Forest (VSM)"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "2.2 km NVIDIA alpine canyon Forest with Nanite Assemblies, 4x4x4 Voxels, Virtual Shadow Maps, physical atmosphere, volumetric height fog and auto exposure (no Streamline required).";
    }
    std::string scenePath() const override { return "Asset/Forest/ForestScene.metallic_scene.json"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_forest_vsm.metallic_graph.json"; }
    bool requiresStreamline() const override { return false; }
};

class GPUDrivenVisibilitySample final : public RenderSample {
public:
    std::string_view id() const override { return kGPUDrivenVisibilitySampleId; }
    std::string_view name() const override { return "GPUDrivenSample / Visibility Buffer"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Repository Sponza visibility/depth with Wave32 AS/MS culling and optional ID/depth diagnostics.";
    }
    std::string scenePath() const override { return "Asset/Sponza/glTF/Sponza.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_sponza.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenUSDSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-usd"; }
    std::string_view name() const override { return "GPUDrivenSample / USD"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Super Sponza loaded from its Y-up USDA scene, including Preview Surface materials and GeomSubset bindings.";
    }
    std::string scenePath() const override
    {
        return "Asset/SuperSponza/NewSponza_Main_USD_Yup_003.usda";
    }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_sponza.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenRtasVisualizationSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-rtas-visualization"; }
    std::string_view name() const override { return "GPUDrivenSample / RTAS Visualization"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "GPUDrivenSample variant dedicated to RayQuery acceleration-structure visualization.";
    }
    std::string scenePath() const override { return "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_sponza_rtas_visualization.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{
            .enabled = true,
            .path = "Asset/ABeautifulGame/environment.hdr",
            .intensity = 1.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenStreamAssetSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-streamasset"; }
    std::string_view name() const override { return "GPUDrivenSample / StreamAsset"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "GPUDrivenSample variant using GPUDrivenStreamAssetPass and the meshlet streamasset prototype.";
    }
    std::string scenePath() const override { return "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_sponza_streamasset.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenMiniZorahSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-minizorah"; }
    std::string_view name() const override { return "GPUDriven / MiniZorah"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Complete MiniZorah cooked geometry with bounded streaming and the authored camera.";
    }
    std::string scenePath() const override { return "Asset/MiniZorah/zorah_main_public.v2.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_minizorah.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        return RenderSampleEnvironmentDesc{.enabled = false};
    }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenMiniZorahVBufferSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-minizorah-vbuffer"; }
    std::string_view name() const override { return "GPUDriven / MiniZorah VBuffer"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override { return "MiniZorah streamed geometry with global GPUScene identity and scalar material resolve."; }
    std::string scenePath() const override { return "Asset/MiniZorah/zorah_main_public.v2.gltf"; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/gpu_driven_minizorah_vbuffer.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override { return RenderSampleEnvironmentDesc{.enabled = false}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenTerrainP0Sample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-p0"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain P0"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Houdini height-field vertical slice using the generic MeshletStreamAsset mesh-shader path.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf";
    }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_terrain_p0_streamasset.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenTerrainP1UnifiedSample final : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-p1-unified"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain P1 Unified"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "Houdini height-field StreamAsset rendered through the unified GPUScene visibility-buffer pipeline.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf";
    }
    bool loadSceneInEditor() const override { return true; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_terrain_p1_unified.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"GPUDriven"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenTerrainVSMSample : public RenderSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain OpenPBR + VSM"; }
    std::string_view category() const override { return "GPUDriven"; }
    std::string_view description() const override
    {
        return "A Houdini heightfield, survey tower and bridge sharing streamed visibility, OpenPBR and virtual shadow maps.";
    }
    std::string scenePath() const override { return "Asset/MeshletCache/TerrainVSM/terrain_vsm.gltf"; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GPUDrivenTerrainBlocksVSMSample final : public GPUDrivenTerrainVSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-blocks-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Blocks + VSM"; }
    std::string_view description() const override
    {
        return "Four independently simplified heightfield blocks sharing boundary samples, with OpenPBR and VSM.";
    }
    std::string scenePath() const override { return "Asset/MeshletCache/TerrainBlocks/terrain_blocks.gltf"; }
};

class GPUDrivenTerrainBlocks4x4VSMSample final : public GPUDrivenTerrainVSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-blocks-4x4-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Blocks 4x4 + VSM"; }
    std::string_view description() const override
    {
        return "Sixteen independently simplified heightfield blocks sharing boundary samples, with OpenPBR and VSM.";
    }
    std::string scenePath() const override { return "Asset/MeshletCache/TerrainBlocks4x4/terrain_blocks_4x4.gltf"; }
};

class GPUDrivenTerrainBlocks8x8VSMSample final : public GPUDrivenTerrainVSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-blocks-8x8-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Blocks 8x8 + VSM"; }
    std::string_view description() const override
    {
        return "Sixty-four independently simplified heightfield blocks sharing boundary samples, with OpenPBR and VSM.";
    }
    std::string scenePath() const override { return "Asset/MeshletCache/TerrainBlocks8x8/terrain_blocks_8x8.gltf"; }
};

class GPUDrivenTerrainBlocks16x16VSMSample : public GPUDrivenTerrainVSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-blocks-16x16-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Blocks 16x16 + VSM"; }
    std::string_view description() const override
    {
        return "256 independently simplified heightfield blocks sharing boundary samples, with OpenPBR and VSM.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainBlocks16x16/terrain_blocks_16x16.gltf";
    }
    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        const auto* visibility = graph.findNode("VBuffer");
        if (visibility == nullptr || visibility->type != "VisibilityBufferPass") {
            outMessage = "Terrain Blocks 16x16 requires the VBuffer visibility pass";
            return false;
        }
        RenderGraphProperties properties = visibility->properties;
        // The complete terminal cut takes 257 pages and streaming needs detail page slots.
        properties["maxResidentPages"] = 512;
        graph.setNodeProperties(visibility->id, std::move(properties));
        return true;
    }
};

class GPUDrivenTerrainLayers16x16VSMSample final : public GPUDrivenTerrainBlocks16x16VSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-layers-16x16-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Rock and Grass + VSM"; }
    std::string_view description() const override
    {
        return "OpenPBR rock and grass across 256 terrain blocks, blended with a global Houdini weight map.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainLayers16x16/terrain_layers_16x16.gltf";
    }
};

class GPUDrivenTerrainMultilayer16x16VSMSample final : public GPUDrivenTerrainBlocks16x16VSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-multilayer-16x16-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Four Layers + VSM"; }
    std::string_view description() const override
    {
        return "Four OpenPBR terrain layers with explicit per-layer textures and global RGBA weights across 256 blocks.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainMultilayer16x16/terrain_multilayer_16x16.gltf";
    }
};

class GPUDrivenTerrainPlacement16x16VSMSample final : public GPUDrivenTerrainBlocks16x16VSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-placement-16x16-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Placement + VSM"; }
    std::string_view description() const override
    {
        return "Place rocks and vegetation on the source heightfield with editable world-space anchors.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainPlacement16x16/terrain_placement_16x16.gltf";
    }
};

class GPUDrivenTerrainRegionsVSMSample final : public GPUDrivenTerrainVSMSample {
public:
    std::string_view id() const override { return "gpu-driven-terrain-regions-vsm"; }
    std::string_view name() const override { return "GPUDrivenSample / Terrain Regions + VSM"; }
    std::string_view description() const override
    {
        return "Fly across two independently cooked terrain regions with OpenPBR and VSM.";
    }
    std::string scenePath() const override
    {
        return "Asset/MeshletCache/TerrainRegions/terrain_regions.gltf";
    }
    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        const auto* visibility = graph.findNode("VBuffer");
        if (visibility == nullptr || visibility->type != "VisibilityBufferPass") {
            outMessage = "Terrain Regions requires the VBuffer visibility pass";
            return false;
        }

        std::ifstream source(projectPath(scenePath()));
        if (!source) {
            outMessage = "Bake MetallicTerrainRegionsSample to generate " + scenePath();
            return false;
        }
        RenderGraphProperties properties = visibility->properties;
        try {
            const auto document = nlohmann::json::parse(source);
            const auto& regions = document.at("extras").at("metallicTerrainRegions").at("regions");
            if (!regions.is_array() || regions.empty()) {
                outMessage = "Terrain Regions requires a nonempty region list in " + scenePath();
                return false;
            }
            properties["streamRegions"] = regions;
        } catch (const nlohmann::json::exception& error) {
            outMessage = "Terrain Regions could not read the region list from " + scenePath() + ": " + error.what();
            return false;
        }
        properties["initialStreamRegions"] = nlohmann::json::array({0});
        properties["geometryRegionLoadDistance"] = 44.0;
        properties["geometryRegionUnloadDistance"] = 56.0;
        // Fits detail pages from both independent cooks during overlap.
        properties["maxResidentPages"] = 512;
        // Keep the receiver surface close to the finely selected VSM casters.
        properties["lodPixelError"] = 0.05f;
        properties["compactShadingAttributes"] = false;
        graph.setNodeProperties(visibility->id, std::move(properties));
        const auto* shadows = graph.findNode("Shadows");
        if (shadows == nullptr || shadows->type != "VirtualShadowMapLightsPass") {
            outMessage = "Terrain Regions requires the VSM lights pass";
            return false;
        }
        auto shadowProperties = shadows->properties;
        // Allow for PCF receiver-plane error across steep heightfield facets.
        shadowProperties["shadowBias"] = 0.008f;
        graph.setNodeProperties(shadows->id, std::move(shadowProperties));
        return true;
    }
};

enum class TerrainVTMode {
    Disabled,
    Uncompressed,
    BlockCompressed,
};

class GPUDrivenAncientRiftValleyVSMSample final : public GPUDrivenTerrainVSMSample {
public:
    struct Configuration {
        std::string_view id;
        std::string_view name;
        std::string_view description;
        std::string_view scenePath;
        std::string_view bakeTarget;
        bool fullWorld;
        std::string_view daylightScenePath{};
        TerrainVTMode terrainVT = TerrainVTMode::Disabled;
    };

    explicit GPUDrivenAncientRiftValleyVSMSample(Configuration configuration)
        : configuration_(configuration) {}

    std::string_view id() const override { return configuration_.id; }
    std::string_view name() const override { return configuration_.name; }
    std::string_view description() const override { return configuration_.description; }
    std::string scenePath() const override
    {
        const auto configuredPath = isDaylight() ? configuration_.daylightScenePath : configuration_.scenePath;
        if (!configuration_.fullWorld) { return std::string(configuredPath); }

        const std::filesystem::path directory(METALLIC_ANCIENT_RIFT_VALLEY_4X4_DIRECTORY);
        const auto generated = directory / std::filesystem::path(configuredPath).filename();
        auto stream = directory / std::filesystem::path(configuration_.scenePath).filename();
        stream += scene::kMeshletStreamAssetSuffix;
        const bool generatedReady = std::filesystem::is_regular_file(stream) && std::filesystem::is_regular_file(generated);
        if (!generatedReady && std::filesystem::is_regular_file(projectPath(configuredPath))) {
            return std::string(configuredPath);
        }
        return generated.generic_string();
    }
    std::string graphPath() const override
    {
        return isDaylight() ? "Pipelines/Samples/sponza_gi_atmosphere.metallic_graph.json" :
            GPUDrivenTerrainVSMSample::graphPath();
    }
    bool requiresStreamline() const override { return isDaylight() && configuration_.terrainVT == TerrainVTMode::Disabled; }
    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        if (isDaylight() && !detail::configureAncientRiftValleyDaylightGraph(
                graph, projectPath(GPUDrivenTerrainVSMSample::graphPath()), outMessage)) {
            return false;
        }
        const auto* visibility = graph.findNode("VBuffer");
        const auto* shadows = graph.findNode("Shadows");
        if (visibility == nullptr || visibility->type != "VisibilityBufferPass" ||
            shadows == nullptr || shadows->type != "VirtualShadowMapLightsPass") {
            outMessage = "Ancient Rift Valley requires the VBuffer and VSM lights passes";
            return false;
        }

        const auto selectedPath = scenePath();
        const auto sourcePath = projectPath(selectedPath).parent_path() /
            std::filesystem::path(configuration_.scenePath).filename();
        std::ifstream source(sourcePath);
        if (!source) {
            outMessage = "Bake " + std::string(configuration_.bakeTarget) + " to generate " + selectedPath;
            return false;
        }
        RenderGraphProperties properties = visibility->properties;
        properties["asyncSoftwareRaster"] = false;
        if (configuration_.terrainVT != TerrainVTMode::Disabled) {
            const auto* deferred = graph.findNode("Deferred");
            const auto* dlss = graph.findNode("DLSSSR");
            if (deferred == nullptr || dlss == nullptr) {
                outMessage = "Ancient Rift Valley Terrain VT requires the Daylight Deferred and DLSSSR passes";
                return false;
            }
            auto heightfieldPath = sourcePath;
            heightfieldPath.replace_extension(".heightfield.bin");
            auto deferredProperties = deferred->properties;
            deferredProperties["terrainVirtualTexture"] = true;
            if (configuration_.terrainVT == TerrainVTMode::BlockCompressed) {
                deferredProperties["terrainVirtualTextureCompression"] = true;
            }
            deferredProperties["terrainVTHeightfield"] = heightfieldPath.generic_string();
            auto dlssProperties = dlss->properties;
            dlssProperties["mode"] = "Off";
            graph.setNodeProperties(deferred->id, std::move(deferredProperties));
            graph.setNodeProperties(dlss->id, std::move(dlssProperties));
        }
        const uint32_t regionCount = configuration_.fullWorld ? 16u : 4u;
        try {
            const auto document = nlohmann::json::parse(source);
            const auto& regions = document.at("extras").at("metallicTerrainRegions").at("regions");
            if (!regions.is_array() || regions.size() != regionCount) {
                outMessage = "Ancient Rift Valley requires a directory for all " + std::to_string(regionCount) + " sample regions";
                return false;
            }
            properties["streamRegions"] = regions;
        } catch (const nlohmann::json::exception& error) {
            outMessage = "Could not read the Ancient Rift Valley region directory: " + std::string(error.what());
            return false;
        }
        // The overview starts with the complete terminal cut. The central sample keeps
        // that cut for reference and the 4x4 sample selects regions as the camera moves.
        auto initialRegions = nlohmann::json::array();
        for (uint32_t region = 0; region < regionCount; ++region) {
            initialRegions.push_back(region);
        }
        properties["initialStreamRegions"] = std::move(initialRegions);
        properties["geometryRegionLoadDistance"] = 2500.0;
        properties["geometryRegionUnloadDistance"] = 2500.0;
        properties["maxResidentBytes"] = 256u * 1024u * 1024u;
        properties["maxResidentPages"] = 4096;
        properties["maxLockedFallbackPages"] = 4096;
        properties["maxActiveGroups"] = 32768;
        properties["lodPixelError"] = 0.05f;
        properties["compactShadingAttributes"] = false;
        auto shadowProperties = shadows->properties;
        shadowProperties["shadowBias"] = 0.008f;
        if (configuration_.fullWorld) {
            properties["geometryRegionSelectionMode"] = "viewAndDirectionalCasters";
            properties["geometryRegionLoadDistance"] = 44.0;
            properties["geometryRegionUnloadDistance"] = 56.0;
            // Extend the far clipmaps while preserving the existing near texel size.
            shadowProperties["clipmapCount"] = 9;
            shadowProperties["physicalPageBudget"] = 1024;
            shadowProperties["packedRasterWork"] = true;
            shadowProperties["packedCoarseRaster"] = isDaylight();
            // The 4 mm half-bias depth budget forces the finest terrain cut in every
            // view; 1/16 texel keeps added caster error below the existing
            // receiver-plane error at the selected clipmap texel.
            shadowProperties["shadowLODWorldErrorTexels"] = 0.0625;
            shadowProperties["shadowLODFineWorldErrorTexels"] = 0.0625;
        }
        const auto shadowId = shadows->id;
        graph.setNodeProperties(visibility->id, std::move(properties));
        graph.setNodeProperties(shadowId, std::move(shadowProperties));
        return true;
    }

private:
    bool isDaylight() const { return !configuration_.daylightScenePath.empty(); }

    Configuration configuration_;
};

const RenderSample& pathTracingMeetMatSample()
{
    static const PathTracingMeetMatSample sample;
    return sample;
}

const RenderSample& pathTracingSharcMeetMatSample()
{
    static const PathTracingSharcMeetMatSample sample;
    return sample;
}

const RenderSample& pathTracingSample()
{
    static const PathTracingSample sample;
    return sample;
}

const RenderSample& pathTracingDlssRrSample()
{
    static const PathTracingDLSSRRSample sample;
    return sample;
}

const RenderSample& pathTracingDlssSrSample()
{
    static const PathTracingDLSSSRSample sample;
    return sample;
}

const RenderSample& materialVisualizationABeautifulGameSample()
{
    static const MaterialVisualizationABeautifulGameSample sample;
    return sample;
}

const RenderSample& rtxdiSample()
{
    static const RTXDISample sample;
    return sample;
}

const RenderSample& rtxcrMaterialSample()
{
    static const RTXCRMaterialSample sample;
    return sample;
}

const RenderSample& gpuDrivenSample()
{
    static const GPUDrivenSample sample;
    return sample;
}

const RenderSample& gpuDrivenUsdSample()
{
    static const GPUDrivenUSDSample sample;
    return sample;
}

const RenderSample& gpuDrivenRtasVisualizationSample()
{
    static const GPUDrivenRtasVisualizationSample sample;
    return sample;
}

const RenderSample& gpuDrivenStreamAssetSample()
{
    static const GPUDrivenStreamAssetSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainP0Sample()
{
    static const GPUDrivenTerrainP0Sample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainP1UnifiedSample()
{
    static const GPUDrivenTerrainP1UnifiedSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainVSMSample()
{
    static const GPUDrivenTerrainVSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainBlocksVSMSample()
{
    static const GPUDrivenTerrainBlocksVSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainBlocks4x4VSMSample()
{
    static const GPUDrivenTerrainBlocks4x4VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainBlocks8x8VSMSample()
{
    static const GPUDrivenTerrainBlocks8x8VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainBlocks16x16VSMSample()
{
    static const GPUDrivenTerrainBlocks16x16VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainLayers16x16VSMSample()
{
    static const GPUDrivenTerrainLayers16x16VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainMultilayer16x16VSMSample()
{
    static const GPUDrivenTerrainMultilayer16x16VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainPlacement16x16VSMSample()
{
    static const GPUDrivenTerrainPlacement16x16VSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenTerrainRegionsVSMSample()
{
    static const GPUDrivenTerrainRegionsVSMSample sample;
    return sample;
}

const RenderSample& gpuDrivenAncientRiftValley2x2VSMSample()
{
    static const GPUDrivenAncientRiftValleyVSMSample sample({
        .id = "gpu-driven-ancient-rift-valley-2x2-vsm",
        .name = "GPUDrivenSample / Ancient Rift Valley 2x2 + VSM",
        .description = "Four central Ancient Rift Valley regions with eight shared OpenPBR layers.",
        .scenePath = "Asset/MeshletCache/AncientRiftValley2x2/ancient_rift_valley_2x2.gltf",
        .bakeTarget = "MetallicAncientRiftValley2x2Sample",
        .fullWorld = false,
    });
    return sample;
}

const RenderSample& gpuDrivenAncientRiftValley4x4VSMSample()
{
    static const GPUDrivenAncientRiftValleyVSMSample sample({
        .id = "gpu-driven-ancient-rift-valley-4x4-vsm",
        .name = "GPUDrivenSample / Ancient Rift Valley 4x4 + VSM",
        .description = "Sixteen independently cooked Ancient Rift Valley regions across 1 km with eight shared OpenPBR layers.",
        .scenePath = "Asset/MeshletCache/AncientRiftValley4x4/ancient_rift_valley_4x4.gltf",
        .bakeTarget = "MetallicAncientRiftValley4x4Sample",
        .fullWorld = true,
    });
    return sample;
}

const RenderSample& gpuDrivenAncientRiftValley4x4DaylightSample(TerrainVTMode terrainVT = TerrainVTMode::Disabled)
{
    static constexpr GPUDrivenAncientRiftValleyVSMSample::Configuration daylight{
        .id = kPCGWorldSampleId.data(),
        .name = "GPUDrivenSample / Ancient Rift Valley 4x4 Daylight",
        .description = "The full Ancient Rift Valley with physical morning daylight, Lumen, volumetric clouds, auto exposure and solar lens flare.",
        .scenePath = "Asset/MeshletCache/AncientRiftValley4x4/ancient_rift_valley_4x4.gltf",
        .bakeTarget = "MetallicAncientRiftValley4x4DaylightSample",
        .fullWorld = true,
        .daylightScenePath = "Asset/MeshletCache/AncientRiftValley4x4/ancient_rift_valley_4x4_daylight.metallic_scene.json",
    };
    static const GPUDrivenAncientRiftValleyVSMSample sample(daylight);
    static const GPUDrivenAncientRiftValleyVSMSample terrainVTSample([] {
        auto configuration = daylight;
        configuration.id = "gpu-driven-ancient-rift-valley-4x4-daylight-vt";
        configuration.name = "GPUDrivenSample / Ancient Rift Valley 4x4 Daylight Terrain VT";
        configuration.description = "The Daylight scene with an experimental terrain material cache at native 720p.";
        configuration.terrainVT = TerrainVTMode::Uncompressed;
        return configuration;
    }());
    static const GPUDrivenAncientRiftValleyVSMSample compressedTerrainVTSample([] {
        auto configuration = daylight;
        configuration.id = "gpu-driven-ancient-rift-valley-4x4-daylight-vt-bc";
        configuration.name = "GPUDrivenSample / Ancient Rift Valley 4x4 Daylight Terrain VT BC";
        configuration.description = "The Daylight scene with BC1 and BC3 compressed terrain material pages at native 720p.";
        configuration.terrainVT = TerrainVTMode::BlockCompressed;
        return configuration;
    }());
    if (terrainVT == TerrainVTMode::BlockCompressed) { return compressedTerrainVTSample; }
    return terrainVT == TerrainVTMode::Uncompressed ? terrainVTSample : sample;
}

class LocalLookDevSample final : public RenderSample
{
public:
    LocalLookDevSample(const nlohmann::json& value, std::string category) :
        id_(value.at("id")), name_(value.at("name")), description_(value.at("description")),
        scene_(value.at("scenePath")), graph_(value.at("graphPath")), environment_(value.at("environment")), category_(std::move(category)) {}
    std::string_view id() const override { return id_; }
    std::string_view name() const override { return name_; }
    std::string_view category() const override { return category_; }
    std::string_view description() const override { return description_; }
    std::string scenePath() const override { return scene_; }
    std::string graphPath() const override { return graph_; }
    std::vector<std::string> scenePathTargets() const override { return {"Reference", "VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    std::optional<RenderSampleEnvironmentDesc> environment() const override
    {
        // Studio sidecars own the explicit source color tag and lighting settings.
        if (category_ == "Studio LookDev") { return std::nullopt; }
        return RenderSampleEnvironmentDesc{.path = environment_};
    }
private:
    std::string id_, name_, description_, scene_, graph_, environment_, category_;
};

class NativeStrandSample final : public RenderSample
{
public:
    std::string_view id() const override { return "native-strands"; }
    std::string_view name() const override { return "Native Strand Groom"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override { return "Layered native curves, Fiber materials, motion, density LOD and explicit overflow"; }
    std::string scenePath() const override { return {}; }
    bool loadSceneInEditor() const override { return false; }
    std::string graphPath() const override { return "Pipelines/Samples/native_strands.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GroomRealtimeStrandSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands"; }
    std::string_view name() const override { return "Strands / Unreal Groom Real-Time Hair (Chestnut Lob)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Real-time strand-based hair rendering (15,442 strands / 249,117 segments including eyelashes) "
            "composited with the sculpted BisquePortrait bust (VBuffer Reversed-Z depth occlusion & Deferred OpenPBR "
            "shading), GPU 16x16 tiled visibility binning, 512x512 Deep Opacity Map (DOM) self-shadowing, UE5 "
            "split-lobe HDRI IBL, and shared real-time studio scene lights (Rect softboxes & Spot accent).";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GroomRealtimeStrandNeuralLssSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands-neural-lss"; }
    std::string_view name() const override
    {
        return "Strands / Neural Hair MS v4.2 + LSS Soft Shadows + Online CoopVec Train";
    }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Full Schema v4.2 Neural Hair Multiple Scattering showcase pairing 48^3 optical volume mask "
            "(signed back-ray transmittance + non-vanishing skull umbra), Blackwell hardware LSS soft-sun "
            "RayQuery shadows with spatio-temporal edge-stopping filter, optional warp-uniform Rim Neural MS, "
            "and opt-in full-GPU VK_NV_cooperative_vector online fine-tuning.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }

    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        graph.setName("Groom Real-Time Neural Hair MS v4.2 + LSS Soft Shadows");
        RenderGraphProperties asProps{
            {"path", scenePath()},
            {"groomCurveMode", "auto"},
            {"groomBlasRefit", true},
            {"AsyncComputePreferred", false},
        };
        if (const auto* vb = graph.findNode("VBuffer"); vb != nullptr && vb->properties.contains("camera")) {
            asProps["camera"] = vb->properties["camera"];
        }
        auto* asNode = graph.addNode("SceneAccelerationStructurePass", "SceneAS", std::move(asProps), 340.0f, 540.0f);
        if (!asNode) {
            outMessage = "Failed to add SceneAS node for groom-realtime-strands-neural-lss";
            return false;
        }
        if (graph.findNode("InterpStrands") != nullptr) {
            if (!graph.addEdge("InterpStrands.segments", "SceneAS.simulatedSegments")) {
                outMessage = "Failed to wire InterpStrands.segments -> SceneAS.simulatedSegments";
                return false;
            }
        }
        if (!graph.addEdge("SceneAS.accelerationStructure", "Fiber.accelerationStructure")) {
            outMessage = "Failed to wire SceneAS.accelerationStructure -> Fiber.accelerationStructure";
            return false;
        }
        auto* fiber = graph.findNode("Fiber");
        if (!fiber) {
            outMessage = "Missing Fiber node in groom_realtime_strands graph";
            return false;
        }
        auto props = fiber->properties;
        props["multiScatterMode"] = "neural";
        props["neuralProfile"] = "balanced";
        props["neuralBackend"] = "auto";
        props["neuralRimMs"] = true;
        props["shadowMode"] = "lssRayQuery";
        props["lssFilterMode"] = "spatiotemporal";
        props["lssSunAngleAuto"] = true;
        if (!graph.setNodeProperties(fiber->id, std::move(props))) {
            outMessage = "Failed to configure Fiber properties for groom-realtime-strands-neural-lss";
            return false;
        }
        return true;
    }
};

bool configureOrangeTabbyGraph(RenderGraph& graph, bool enableNeural, bool enableLumen, std::string& outMessage)
{
    constexpr std::array assets{
        "Asset/Characters/OrangeTabby/OrangeTabby.glb",
        "Asset/Characters/OrangeTabby/BoguShelf.glb",
        "Asset/Characters/OrangeTabby/Groom/CoatDense.mgrm",
    };
    for (const auto* asset : assets) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(projectPath(asset), error)) {
            if (error && error != std::errc::no_such_file_or_directory) {
                outMessage = std::string("Cannot access ") + asset + ": " + error.message();
            } else {
                outMessage = std::string("Missing Orange Tabby asset: ") + asset + ". Run python Tools/FetchOrangeTabby.py.";
            }
            return false;
        }
    }

    // Keep the authored short coat at rest, without the portrait graph's human head colliders.
    constexpr int segments = 327680 * 3;
    const RenderGraphProperties perch = {
        {"eye", {0.3404193, 0.2650897, 1.1848294}}, {"center", {0.0020177, 0.19, 0.0046828}},
        {"up", {0.0, 1.0, 0.0}}, {"fovDegrees", 24.55}, {"projection", "perspective"}, {"znear", 0.01}, {"zfar", 20.0},
    };
    RenderGraphProperties fiberProps = enableLumen
        ? RenderGraphProperties{
            {"envIntensity", 1.0}, {"strandVariation", 0.24}, {"envSpecularScale", 1.0},
            {"envTransmissionScale", 1.0}, {"sceneLightScale", 1.0}, {"envMultiScatterScale", 1.0},
            {"lumenGiIntensity", 1.0},
          }
        : RenderGraphProperties{
            {"envIntensity", 0.70}, {"strandVariation", 0.24}, {"envSpecularScale", 0.72},
            {"sceneLightScale", 0.98}, {"envMultiScatterScale", 0.79},
          };
    if (enableNeural) {
        fiberProps["multiScatterMode"] = "neural";
        fiberProps["neuralProfile"] = "balanced";
        fiberProps["neuralBackend"] = "auto";
        fiberProps["neuralLayerStrategy"] = "cached";
        fiberProps["neuralSplitPos"] = 0.50;
        fiberProps["useAutoHeadColliders"] = false;
    }
    const RenderGraphProperties overrides = {
        {"VBuffer", {{"camera", perch}}},
        {"SkinSSS", {{"sssStrength", 0.0}, {"headSelfShadow", 0.0}, {"hairOnOpaqueShadow", 0.0},
                     {"contactShadowStrength", 0.26}, {"lumenIndirectScale", 1.0}}},
        {"SimGuides", {{"wind", {0.0, 0.0, 0.0}}, {"windTurbulence", 0.0}, {"gravity", {0.0, 0.0, 0.0}},
                       {"autoHeadColliders", false}}},
        {"InterpStrands", {{"autoHeadColliders", false}, {"clumpScale", 0.0}, {"maxSegments", segments}}},
        {"Strands", {{"path", "Asset/Characters/OrangeTabby/Groom/CoatDense.strands.json"},
                     {"camera", perch}, {"maxSegments", segments}, {"temporalJitter", true}}},
        {"Fiber", std::move(fiberProps)},
    };
    graph.setName(enableLumen ? "Orange Tabby / Neural MS + HWRT Lumen GI (327K Fur)"
        : (enableNeural ? "Orange Tabby / Neural Multiple Scattering (327K Fur)"
                        : "Orange Tabby / Advanced Short Coat"));
    if (enableLumen || !graph.viewProperties().empty()) {
        RenderGraphProperties viewProps = graph.viewProperties();
        viewProps["camera"] = perch;
        viewProps["temporalJitter"] = true;
        graph.setViewProperties(std::move(viewProps));
    }
    for (const auto& [pass, settings] : overrides.items()) {
        const auto* node = graph.findNode(pass);
        if (!node) {
            outMessage = "Orange Tabby requires the groom pass: " + pass;
            return false;
        }
        auto properties = node->properties;
        properties.update(settings);
        if (!graph.setNodeProperties(node->id, std::move(properties))) {
            outMessage = "Orange Tabby failed to configure pass: " + pass;
            return false;
        }
    }
    return true;
}

class GroomOrangeTabbySample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-orange-tabby"; }
    std::string_view name() const override { return "Fur / Orange Tabby on a Bogu Shelf (Advanced)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Short fur on a round walnut display shelf. 327,680 strands, eight RTXCR fiber materials, mesh shader PPLL, "
            "deep opacity shadows and temporal resolve. Install with python Tools/FetchOrangeTabby.py.";
    }
    std::string scenePath() const override { return "Asset/Characters/OrangeTabby/OrangeTabbyBogu.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }

    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        return configureOrangeTabbyGraph(graph, false, false, outMessage);
    }
};

class GroomOrangeTabbyNeuralSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-orange-tabby-neural"; }
    std::string_view name() const override { return "Fur / Orange Tabby Neural Multiple Scattering (327K Strands)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "327,680-strand Orange Tabby short fur on the walnut Bogu shelf rendered with single-pass S3-equivariant "
            "Neural Hair/Fur Multiple Scattering (48^3 Lebedev-14 optical context LUT, CoopVec FP16 / Portable HFMA2). "
            "Switch Fiber multiScatterMode to splitCompare to inspect Dual-Scattering vs Neural MS live. "
            "Install with python Tools/FetchOrangeTabby.py.";
    }
    std::string scenePath() const override { return "Asset/Characters/OrangeTabby/OrangeTabbyBogu.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }

    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        return configureOrangeTabbyGraph(graph, true, false, outMessage);
    }
};

class GroomOrangeTabbyNeuralLumenSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-orange-tabby-neural-lumen"; }
    std::string_view name() const override { return "Fur / Orange Tabby Neural MS + HWRT Lumen GI (327K Strands)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "327,680-strand Orange Tabby short fur on the walnut Bogu shelf rendered with S3-equivariant Neural "
            "Multiple Scattering and HWRT Lumen GI (auto-generated SurfaceCache cards, multi-bounce Radiosity, "
            "world-space Radiance Cache, Translucency Volume, ReSTIR opaque GI, and VSM shadows) capturing warm "
            "walnut and limewash indirect bounce from the enclosing Bogu shelf. "
            "Install with python Tools/FetchOrangeTabby.py.";
    }
    std::string scenePath() const override { return "Asset/Characters/OrangeTabby/OrangeTabbyBogu.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands_hwrt_lumen.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }

    bool configureGraph(RenderGraph& graph, std::string& outMessage) const override
    {
        return configureOrangeTabbyGraph(graph, true, true, outMessage);
    }
};

class GroomRealtimeStrandDLSSSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands-dlss"; }
    std::string_view name() const override { return "Strands / Groom Real-Time Hair + DLSS-DLAA Post-Fringe"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Full P1 Groom pipeline: GroomSubsystem (.mgrm v2 guides + scalp bindings), GPU real-time scalp "
            "deformation, XPBD wind physics, optimized 16B Task+Mesh Shader PPLL, Core/Fringe temporal layering "
            "resolved through NVIDIA Streamline DLSS-SR/DLAA with post-DLSS flyaway fringe compositing.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands_dlss.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class GroomRealtimeStrandLumenSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands-lumen"; }
    std::string_view name() const override { return "Strands / Groom Real-Time Hair + Lumen Bidirectional GI"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Full MeshShader+PPLL Groom pipeline coupled with Lumen Phase L1/L2/L3 bidirectional GI: "
            "DeformScalp -> XPBD SimGuides -> InterpStrands -> Task+Mesh+PPLL Strands (exportFrontPosition & "
            "exportStrandDepth) -> Lumen TranslucencyVolume + World RadianceCache + ScreenTrace feedback -> "
            "StrandLightingPass (publishing composited HDR hair history) -> AutoExposure -> ACES2 FinalBlit.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands_lumen.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class ShellFurDeferredLookDevSample final : public RenderSample
{
public:
    std::string_view id() const override { return "shell-fur-deferred-lookdev"; }
    std::string_view name() const override { return "Shell-Fur / Deferred Stochastic + DLAA"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Task/Mesh Shader shell-fur extrusion with position-welded smooth normals, inter-shell micro-parallax, "
            "STBN stochastic Early-Z Fur V-Buffer, O(1) deferred RTXCR FarField / Kajiya-Kay+Fuzz lighting, and DLSS-DLAA.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/shell_fur_deferred_lookdev.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class ShellFurBlendLookDevSample final : public RenderSample
{
public:
    std::string_view id() const override { return "shell-fur-blend-lookdev"; }
    std::string_view name() const override { return "Shell-Fur / Hardware Alpha-Blended Shells"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Traditional back-to-front hardware premultiplied alpha-blended shells rendered via Task/Mesh Shaders "
            "and RHI ColorBlendState with welded smooth normals, micro-parallax, and RTXCR FarField shading.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/shell_fur_blend_lookdev.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class ShellFurCompareLookDevSample final : public RenderSample
{
public:
    std::string_view id() const override { return "shell-fur-compare-lookdev"; }
    std::string_view name() const override { return "Shell-Fur / Deferred vs Alpha-Blend Compare"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Interactive side-by-side Slider comparison of Deferred Stochastic Cutout Shell-Fur (left) "
            "against Hardware Premultiplied Alpha-Blended Shell-Fur (right) on the LookDev Shaderball.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/shell_fur_compare_lookdev.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class ShellFurVSMLumenLookDevSample final : public RenderSample
{
public:
    std::string_view id() const override { return "shell-fur-vsm-lumen-lookdev"; }
    std::string_view name() const override { return "Shell-Fur / World VSM + Lumen GI + Bindless Maps"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Shell-Fur M1 LookDev pipeline combining Bindless Length/Density, Comb/Flow, and Color Tint maps "
            "with VirtualShadowMapLightsPass (worldShadowFaces) and LumenTranslucencyVolumePass indirect GI "
            "across both Deferred Stochastic and Hardware Alpha-Blend paths.";
    }
    std::string scenePath() const override { return "Asset/LookDev/OpenPbrDefault/ShellFurVsmLumen.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/shell_fur_vsm_lumen_lookdev.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GroomRealtimeStrandLumenDLSSSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands-lumen-dlss"; }
    std::string_view name() const override { return "Strands / Groom Flagship (Lumen GI + SkinSSS + DLSS-DLAA)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Flagship real-time portrait hair & skin pipeline combining GroomSubsystem (.mgrm v2), "
            "16.8M zero-copy Task+Mesh+PPLL strands, Lumen Phase L1/L2/L3 bidirectional GI (TranslucencyVolume + "
            "World RadianceCache + ScreenTrace hair bounce + ShortRangeAO), unified Lumen+SkinSSS with "
            "split-albedo & hairline contact AO, and NVIDIA Streamline DLSS-DLAA with Post-Fringe compositing.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands_lumen_dlss.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class GroomRealtimeStrandLumenDLSSNRSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-realtime-strands-lumen-dlss-nr"; }
    std::string_view name() const override { return "Strands / Groom Flagship + DLSS-NR (Experimental)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Flagship Groom portrait pipeline (Lumen GI + SkinSSS + 16.8M Mesh+PPLL + DLSS-DLAA Post-Fringe) "
            "followed by display-referred NVIDIA DLSS Neural Rendering (DLSS-NR) with skin/local-structure controls "
            "and interactive Before/After slider debug. Passes through cleanly if the DLSS-NR runtime is unavailable.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_realtime_strands_lumen_dlss_nr.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "DLSSNR.color"; }
    bool requiresStreamline() const override { return true; }
};

class GroomPathTracingLssSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-pathtracing-lss"; }
    std::string_view name() const override { return "Strands / Groom Dynamic Hardware LSS Path Tracing"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Dynamic hardware Linear Swept Spheres (LSS) path tracing for 15K GroomLookDev hair: "
            "DeformScalp -> XPBD SimGuides -> InterpStrands -> SceneAccelerationStructurePass (in-place LSS BLAS Update refit) "
            "-> OpenPBR + RTXCRChiang multi-bounce ScenePathTracePass -> AutoExposure -> ACES2 FinalBlit.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_pathtracing_lss.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"SceneAS", "PathTrace"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GroomPathTracingLssDLSSRRSample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-pathtracing-lss-dlss-rr"; }
    std::string_view name() const override { return "Strands / Groom Dynamic Hardware LSS Path Tracing + DLSS-RR"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Real-time denoised dynamic hardware LSS path tracing for 15K GroomLookDev hair: "
            "DeformScalp -> XPBD SimGuides -> InterpStrands -> SceneAS (in-place LSS BLAS Refit) "
            "-> 1 spp 6-bounce OpenPBR+RTXCRChiang PathTrace (with per-strand animated motion vectors & guides) "
            "-> NVIDIA Streamline DLSS Ray Reconstruction -> AutoExposure -> ACES2 FinalBlit.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomShowcase/GroomLookDev.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_pathtracing_lss_dlss_rr.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"SceneAS", "PathTrace"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }
};

class GroomHairLibrarySample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-hair-library"; }
    std::string_view name() const override { return "Strands / Groom Hair Library (6 Archetypes)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "3x2 LookDev Groom Hair Material Library comparing 6 physically distinct Chiang 2016 fiber presets "
            "(Jet Black, Chestnut Brown, Golden Blonde, Copper Auburn Red, Silver White, and Wet Dark Hair) "
            "across 23,040 strands (253,440 segments) draped over 6 sculpted opaque head busts with shared "
            "WhiteStudio02 HDRI IBL, studio Rect/Spot lights, and Reversed-Z depth occlusion.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomHairLibrary/GroomHairLibrary.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_hair_library.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

class GroomFurLibrarySample final : public RenderSample
{
public:
    std::string_view id() const override { return "groom-fur-library"; }
    std::string_view name() const override { return "Fur / Groom Animal Fur Library (6 Coats, Neural MS)"; }
    std::string_view category() const override { return "Material LookDev"; }
    std::string_view description() const override
    {
        return "Self-contained 3x2 LookDev Animal Fur Material Library comparing 6 dense native-strand fur coats "
            "(Arctic Fox White, Red Fox Copper, Golden Retriever, Sable Mink Black, Snow Leopard Rosette, and "
            "Sakura Plush Pink) across 84,000 strands (252,000 segments, 8 RTXCRFarField fiber materials) with "
            "single-pass S3-equivariant Neural Multiple Scattering, 48^3 Lebedev-14 optical context LUT, DOM "
            "self-shadowing, and shared WhiteStudio02 HDRI/Rect/Spot lighting.";
    }
    std::string scenePath() const override { return "Asset/LookDev/GroomFurLibrary/GroomFurLibrary.metallic_scene.json"; }
    std::string graphPath() const override { return "Pipelines/Samples/groom_fur_library.metallic_graph.json"; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
};

std::vector<LocalLookDevSample> loadLocalLookDevSamples(const char* path, const char* category, const char* prefix)
{
    std::vector<LocalLookDevSample> result;
    std::ifstream file(projectPath(path));
    if (!file) { return result; }
    try {
        const auto catalog = nlohmann::json::parse(file);
        if (catalog.at("version") != 1 || !catalog.at("samples").is_array() || catalog.at("samples").size() > 64) { return result; }
        for (const auto& entry : catalog.at("samples")) {
            LocalLookDevSample sample(entry, category);
            if (!sample.id().starts_with(prefix) ||
                std::any_of(result.begin(), result.end(), [&](const auto& other) { return other.id() == sample.id(); }) ||
                !std::filesystem::is_regular_file(sample.scenePath()) ||
                !std::filesystem::is_regular_file(sample.graphPath())) { return {}; }
            result.push_back(std::move(sample));
        }
    } catch (const std::exception&) { result.clear(); }
    return result;
}

class LocalHighQualityCharacterSample final : public RenderSample {
public:
    LocalHighQualityCharacterSample(std::string id, std::string name, std::string description,
        std::string scenePath, std::string graphPath)
        : id_(std::move(id))
        , name_(std::move(name))
        , description_(std::move(description))
        , scenePath_(std::move(scenePath))
        , graphPath_(std::move(graphPath))
    {
    }

    std::string_view id() const override { return id_; }
    std::string_view name() const override { return name_; }
    std::string_view category() const override { return "HighQualityCharacter"; }
    std::string_view description() const override { return description_; }
    std::string scenePath() const override { return scenePath_; }
    std::string graphPath() const override { return graphPath_; }
    std::vector<std::string> scenePathTargets() const override { return {"VBuffer", "Deferred"}; }
    std::string previewOutput() const override { return "FinalBlit.color"; }
    bool requiresStreamline() const override { return true; }

private:
    std::string id_;
    std::string name_;
    std::string description_;
    std::string scenePath_;
    std::string graphPath_;
};

std::string slugifyCharacterToken(std::string_view text)
{
    std::string slug;
    slug.reserve(text.size());
    bool lastDash = false;
    for (const unsigned char ch : text) {
        if (std::isalnum(ch)) {
            slug.push_back(static_cast<char>(std::tolower(ch)));
            lastDash = false;
        } else if (!slug.empty() && !lastDash) {
            slug.push_back('-');
            lastDash = true;
        }
    }
    while (!slug.empty() && slug.back() == '-') { slug.pop_back(); }
    return slug;
}

std::vector<LocalHighQualityCharacterSample> loadLocalHighQualityCharacterSamples()
{
    std::vector<LocalHighQualityCharacterSample> result;
    const std::string flagshipGraph = "Pipelines/Samples/groom_realtime_strands_lumen_dlss.metallic_graph.json";
    const std::string metricGraphCandidate = "Pipelines/Samples/character_metric_lumen_dlss.metallic_graph.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(projectPath(flagshipGraph), ec)) { return result; }
    const std::string metricFlagshipGraph =
        std::filesystem::is_regular_file(projectPath(metricGraphCandidate), ec) ? metricGraphCandidate : flagshipGraph;

    auto addIfPresent = [&](std::string id, std::string name, std::string description, std::string scenePath,
                            const std::string& graphPath) {
        std::error_code fileEc;
        const std::filesystem::path absScene = projectPath(scenePath);
        if (!std::filesystem::is_regular_file(absScene, fileEc)) { return; }
        const bool duplicate = std::any_of(result.begin(), result.end(), [&](const auto& existing) {
            if (existing.id() == id) { return true; }
            std::error_code eqEc;
            return std::filesystem::equivalent(projectPath(existing.scenePath()), absScene, eqEc);
        });
        if (duplicate) { return; }
        result.emplace_back(std::move(id), std::move(name), std::move(description),
            std::move(scenePath), graphPath);
    };

    // Curated local Annie reconstructed character & groom presets (ignored in git, absent in CI).
    addIfPresent(
        kDefaultHighQualityCharacterSampleId,
        "HighQualityCharacter / Annie (KoralinaWolfCut)",
        "Local reconstructed Annie portrait with KoralinaWolfCut obsidian 3D groom on the flagship Lumen GI + SkinSSS + DLSS-DLAA pipeline.",
        "Asset/LookDev/GroomShowcase/GroomLookDev_Annie_KoralinaWolfCut.metallic_scene.json",
        flagshipGraph);
    addIfPresent(
        "high-quality-character-annie-fullbody",
        "HighQualityCharacter / Annie FullBody 3BA (Metric 1:1m)",
        "Local canonical metric 1:1m Annie full body (CBBE 3BA + Hands Redone + CBBE Feet + XPMSSE rig/morph sidecar + metric KoralinaWolfCut/Lashes/Brows) on the metric Lumen GI + SkinSSS + DLSS-DLAA pipeline.",
        "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_KoralinaWolfCut.metallic_scene.json",
        metricFlagshipGraph);
    addIfPresent(
        "high-quality-character-annie-fullbody-base",
        "HighQualityCharacter / Annie FullBody 3BA Base (Metric 1:1m)",
        "Local canonical metric 1:1m Annie full body base (Head + 3BA Body + Hands Redone + CBBE Feet) without hair groom.",
        "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody.metallic_scene.json",
        metricFlagshipGraph);
    addIfPresent(
        "high-quality-character-annie-coven",
        "HighQualityCharacter / Annie (AnnieCoven)",
        "Local reconstructed Annie portrait with AnnieCoven 3D groom on the flagship Lumen GI + SkinSSS + DLSS-DLAA pipeline.",
        "Asset/LookDev/GroomShowcase/GroomLookDev_Annie_AnnieCoven.metallic_scene.json",
        flagshipGraph);
    addIfPresent(
        "high-quality-character-annie-bae",
        "HighQualityCharacter / Annie (KoralinaBae)",
        "Local reconstructed Annie portrait with KoralinaBae 3D groom on the flagship Lumen GI + SkinSSS + DLSS-DLAA pipeline.",
        "Asset/LookDev/GroomShowcase/GroomLookDev_Annie_KoralinaBae.metallic_scene.json",
        flagshipGraph);
    addIfPresent(
        "high-quality-character-annie-portrait",
        "HighQualityCharacter / Annie (Portrait Base)",
        "Local reconstructed Annie head/bust portrait (OpenPBR skin, wet cornea, alpha-masked lashes) without hair groom.",
        "Asset/LookDev/GroomShowcase/GroomLookDev_AnniePortrait.metallic_scene.json",
        flagshipGraph);

    // Auto-discover additional local reconstructed character scenes under GroomShowcase/LocalCharacters/
    // and any extra GroomLookDev_Annie*.metallic_scene.json files kept locally.
    const auto collectLocalScenes = [&](const std::filesystem::path& dir, bool anniePrefixOnly) {
        std::error_code dirEc;
        if (!std::filesystem::is_directory(dir, dirEc)) { return; }
        std::vector<std::filesystem::path> found;
        for (const auto& entry : std::filesystem::directory_iterator(dir, dirEc)) {
            if (!entry.is_regular_file(dirEc)) { continue; }
            const std::string filename = entry.path().filename().string();
            constexpr std::string_view kSuffix = ".metallic_scene.json";
            if (!filename.ends_with(kSuffix)) { continue; }
            if (anniePrefixOnly && !filename.starts_with("GroomLookDev_Annie")) { continue; }
            found.push_back(entry.path());
        }
        std::sort(found.begin(), found.end());
        const std::filesystem::path rootPath = projectPath(".");
        for (const auto& path : found) {
            std::error_code relEc;
            std::string rel = std::filesystem::relative(path, rootPath, relEc).generic_string();
            if (relEc || rel.empty()) { rel = path.generic_string(); }
            std::string stem = path.filename().string();
            constexpr std::string_view kSuffix = ".metallic_scene.json";
            stem.resize(stem.size() - kSuffix.size());
            if (stem.starts_with("GroomLookDev_")) { stem.erase(0, std::string_view("GroomLookDev_").size()); }
            const std::string slug = slugifyCharacterToken(stem);
            if (slug.empty()) { continue; }
            const bool isMetricFullBody = slug.find("fullbody") != std::string::npos ||
                slug.find("metric") != std::string::npos;
            addIfPresent(
                "high-quality-character-" + slug,
                "HighQualityCharacter / " + stem,
                "Auto-discovered local reconstructed character LookDev scene.",
                std::move(rel),
                isMetricFullBody ? metricFlagshipGraph : flagshipGraph);
        }
    };
    collectLocalScenes(projectPath("Asset/LookDev/GroomShowcase"), true);
    collectLocalScenes(projectPath("Asset/LookDev/GroomShowcase/LocalCharacters"), false);
    return result;
}

const std::vector<LocalHighQualityCharacterSample>& localHighQualityCharacterSamples()
{
    static const auto samples = loadLocalHighQualityCharacterSamples();
    return samples;
}

std::vector<const RenderSample*> builtInRenderSamples()
{
    static const MeshDistanceFieldSample meshDistanceField;
    static const GlobalDistanceFieldSample globalDistanceField;
    static const GlobalDistanceFieldPagesSample globalDistanceFieldPages;
    static const QuantizedGlobalDistanceFieldSample quantizedGlobalDistanceField;
    static const LumenSurfaceCacheSample lumenSurfaceCache;
    static const LumenGlobalTracingSample lumenGlobalTracing;
    static const LumenSingleBounceSample lumenSingleBounce;
    constexpr std::string_view cornellBoxScene = "Asset/Lumen/CornellBox.metallic_scene.json";
    constexpr std::string_view sponzaGIScene = "Asset/Sponza/SponzaGI.metallic_scene.json";
    static const GIPlaygroundSample cornellBoxPathTracing{"cornell-box-path-tracing", "Cornell Box / Path Tracing",
        "Progressive path tracing of the Cornell Box with its emissive ceiling panel.",
        cornellBoxScene, "Pipelines/Samples/cornell_box_path_tracing.metallic_graph.json"};
    static const GIPlaygroundSample cornellBoxRealtime{"lumen-cornell-box", "Cornell Box / Realtime GI",
        "Rasterized Cornell Box with Lumen screen probes and multi-bounce card lighting.",
        cornellBoxScene, "Pipelines/Samples/lumen_cornell_box.metallic_graph.json"};
    static const GIPlaygroundSample cornellBoxCompare{"cornell-box-compare", "Cornell Box / GI Comparison",
        "Compare path tracing and realtime GI with a draggable divider and a shared camera and exposure.",
        cornellBoxScene, "Pipelines/Samples/cornell_box_compare.metallic_graph.json"};
    static const GIPlaygroundSample sponzaGIRealtime{"sponza-gi-realtime", "Sponza with GI / Realtime GI + VSM",
        "Rasterized Sponza with Virtual Shadow Maps and Lumen indirect lighting.",
        sponzaGIScene, "Pipelines/Samples/sponza_gi_realtime.metallic_graph.json"};
    static const GIPlaygroundSample sponzaGIAtmosphere{kDefaultEditorSampleId, "Sponza with GI / Physical Atmosphere",
        "Sponza with Lumen GI, virtual shadows, physical daylight, DLSS Super Resolution, and auto exposure.",
        "Asset/Sponza/SponzaGIAtmosphere.metallic_scene.json",
        "Pipelines/Samples/sponza_gi_atmosphere.metallic_graph.json", true};
    static const GIPlaygroundSample sponzaVolumetricFog{"sponza-volumetric-fog", "Sponza / Volumetric Fog",
        "Sun shafts, a shadowed arcade lamp and Lumen indirect lighting in the atrium fog.",
        "Asset/Sponza/SponzaVolumetricFog.metallic_scene.json", "Pipelines/Samples/sponza_volumetric_fog.metallic_graph.json"};
    static const GIPlaygroundSample sponzaTechnologyShowcase{"sponza-technology-showcase", "Sponza / Technology Showcase",
        "Volumetric clouds cast shadows across the Sponza atrium, with projected decals, fog, rectangular lights and IES spotlights.",
        "Asset/Sponza/SponzaTechnologyShowcase.metallic_scene.json",
        "Pipelines/Samples/sponza_technology_showcase.metallic_graph.json", true};
    static const GIPlaygroundSample sponzaTechnologyShowcaseHWRT{"sponza-technology-showcase-hwrt", "Sponza / Technology Showcase (HWRT)",
        "Hardware ray-traced Lumen Sponza showcase combining RayQuery Surface Cache, HWRT Radiosity, LumenReSTIRGatherPass, "
        "HWRT Reflections, enhanced TemporalGather (neighborhoodClamp + varianceGuidedBilateral), volumetric clouds and fog, "
        "VSM, projected decals, rectangular lights and IES spotlights.",
        "Asset/Sponza/SponzaTechnologyShowcase.metallic_scene.json",
        "Pipelines/Samples/sponza_technology_showcase_hwrt.metallic_graph.json", true};
    static const SponzaTechnologyShowcaseAdvancedSample sponzaTechnologyShowcaseAdvanced;
    static const GIPlaygroundSample sponzaGIPathTracing{"sponza-gi-path-tracing", "Sponza with GI / Path Tracing",
        "Progressive OpenPBR path tracing of the sunlit Sponza atrium.",
        sponzaGIScene, "Pipelines/Samples/sponza_gi_path_tracing.metallic_graph.json"};
    static const GIPlaygroundSample sponzaGICompare{"sponza-gi-compare", "Sponza with GI / GI Comparison",
        "Compare path tracing and realtime GI with VSM in the same view.",
        sponzaGIScene, "Pipelines/Samples/sponza_gi_compare.metallic_graph.json"};
    static const GIPlaygroundSample sponzaGIHWRTReSTIRRelaxCompare{"sponza-gi-hwrt-restir-relax-compare",
        "Sponza with GI / HWRT ReSTIR vs NRD RELAX",
        "Side-by-side comparison of pure HWRT ReSTIR (2x2 spiral + enhanced LumenTemporalGatherPass) vs "
        "full-res passthrough HWRT ReSTIR denoised with NRD RELAX using live viewConstants.",
        sponzaGIScene, "Pipelines/Samples/sponza_gi_hwrt_restir_relax_compare.metallic_graph.json"};
    static const LumenLargeSceneSample lumenLargeScene;
    static const LumenReflectionSample lumenReflection;
    static const LumenRadianceCacheSample lumenRadianceCache;
    static const LumenDetailTracingSample lumenDetailTracing;
    static const GlobalDistanceFieldClipmapsSample globalDistanceFieldClipmaps;
    static const RealtimeLightingSample realtimeLighting;
    static const RealtimeLightingVSMSample realtimeLightingVSM;
    static const RealtimeLightingHWRTReSTIRSample realtimeLightingHWRTReSTIR;
    static const GPUDrivenVSMSample gpuDrivenVSM;
    static const GPUDrivenZorahFullVSMSample gpuDrivenZorahFullVSM;
    static const GPUDrivenTessellationVSMSample gpuDrivenTessellationVSM;
    static const VirtualShadowMapSponzaSample virtualShadowMapSponza;
    static const VirtualShadowMapSponzaDLSSSample virtualShadowMapSponzaDLSS;
    static const VirtualShadowMapSample virtualShadowMap;
    static const VirtualShadowMapCacheSample virtualShadowMapCache;
    static const VirtualShadowMapLightsSample virtualShadowMapLights;
    static const VirtualShadowMapQualitySample virtualShadowMapQuality;
    static const NativeStrandSample nativeStrands;
    static const GroomRealtimeStrandSample groomRealtimeStrands;
    static const GroomRealtimeStrandNeuralLssSample groomRealtimeStrandsNeuralLss;
    static const GroomOrangeTabbySample groomOrangeTabby;
    static const GroomOrangeTabbyNeuralSample groomOrangeTabbyNeural;
    static const GroomOrangeTabbyNeuralLumenSample groomOrangeTabbyNeuralLumen;
    static const GroomRealtimeStrandDLSSSample groomRealtimeStrandsDlss;
    static const GroomRealtimeStrandLumenSample groomRealtimeStrandsLumen;
    static const ShellFurDeferredLookDevSample shellFurDeferredLookDev;
    static const ShellFurBlendLookDevSample shellFurBlendLookDev;
    static const ShellFurCompareLookDevSample shellFurCompareLookDev;
    static const ShellFurVSMLumenLookDevSample shellFurVsmLumenLookDev;
    static const GroomRealtimeStrandLumenDLSSSample groomRealtimeStrandsLumenDlss;
    static const GroomRealtimeStrandLumenDLSSNRSample groomRealtimeStrandsLumenDlssNr;
    static const GroomPathTracingLssSample groomPathTracingLss;
    static const GroomPathTracingLssDLSSRRSample groomPathTracingLssDlssRr;
    static const GroomHairLibrarySample groomHairLibrary;
    static const GroomFurLibrarySample groomFurLibrary;
    static const GPUDrivenTessellationSample gpuDrivenTessellation;
    static const LightGridDebugSample lightGridDebug;
    static const HDRCalibrationSample hdrCalibration;
    static const OpenPBRLookDevSample openPbrLookDev;
    static const LookDevShadingCompareSample lookDevShadingCompare;
    static const LookDevVisibilityBufferSample lookDevVisibilityBuffer;
    static const LookDevSubstanceLibrarySample lookDevSubstanceLibrary;
    static const LookDevClothLibrarySample lookDevClothLibrary;
    static const LookDevClearcoatLibrarySample lookDevClearcoatLibrary;
    static const LookDevABeautifulGameSample lookDevABeautifulGame;
    static const PhysicalAtmosphereLookDevSample physicalAtmosphereLookDev;
    static const DynamicWorldLookDevSample dynamicWorldLookDev;
    static const PathTracingDLSSNRSample pathTracingDlssNr;
    static const GPUDrivenVisibilitySample gpuDrivenVisibility;
    static const GPUDrivenZorahFullSample gpuDrivenZorahFull;
    static const GPUDrivenForestSample gpuDrivenForest;
    static const GPUDrivenForestVSMSample gpuDrivenForestVSM;
    static const GPUDrivenMiniZorahSample gpuDrivenMiniZorah;
    static const GPUDrivenMiniZorahVBufferSample gpuDrivenMiniZorahVBuffer;
    std::vector<const RenderSample*> samples{
        &cornellBoxPathTracing,
        &cornellBoxRealtime,
        &cornellBoxCompare,
        &lumenLargeScene,
        &lumenDetailTracing,
        &lumenReflection,
        &sponzaGIRealtime,
        &sponzaGIAtmosphere,
        &sponzaVolumetricFog,
        &sponzaTechnologyShowcase,
        &sponzaTechnologyShowcaseHWRT,
        &sponzaTechnologyShowcaseAdvanced,
        &sponzaGIPathTracing,
        &sponzaGICompare,
        &sponzaGIHWRTReSTIRRelaxCompare,
        &realtimeLighting,
        &realtimeLightingVSM,
        &realtimeLightingHWRTReSTIR,
        &gpuDrivenVSM,
        &gpuDrivenZorahFullVSM,
        &gpuDrivenTessellationVSM,
        &virtualShadowMapSponza,
        &virtualShadowMapSponzaDLSS,
        &virtualShadowMap,
        &virtualShadowMapCache,
        &virtualShadowMapLights,
        &virtualShadowMapQuality,
        &nativeStrands,
        &groomRealtimeStrands,
        &groomRealtimeStrandsNeuralLss,
        &groomOrangeTabby,
        &groomOrangeTabbyNeural,
        &groomOrangeTabbyNeuralLumen,
        &groomRealtimeStrandsDlss,
        &groomRealtimeStrandsLumen,
        &shellFurDeferredLookDev,
        &shellFurBlendLookDev,
        &shellFurCompareLookDev,
        &shellFurVsmLumenLookDev,
        &groomRealtimeStrandsLumenDlss,
        &groomRealtimeStrandsLumenDlssNr,
        &groomPathTracingLss,
        &groomPathTracingLssDlssRr,
        &groomHairLibrary,
        &groomFurLibrary,
        &gpuDrivenTessellation,
        &lightGridDebug,
        &hdrCalibration,
        &openPbrLookDev,
        &lookDevShadingCompare,
        &lookDevVisibilityBuffer,
        &lookDevSubstanceLibrary,
        &lookDevClothLibrary,
        &lookDevClearcoatLibrary,
        &lookDevABeautifulGame,
        &physicalAtmosphereLookDev,
        &dynamicWorldLookDev,
        &pathTracingMeetMatSample(),
        &pathTracingSharcMeetMatSample(),
        &pathTracingSample(),
        &pathTracingDlssSrSample(),
        &pathTracingDlssRrSample(),
        &pathTracingDlssNr,
        &rtxdiSample(),
        &rtxcrMaterialSample(),
        &materialVisualizationABeautifulGameSample(),
        &gpuDrivenSample(),
        &gpuDrivenZorahFull,
        &gpuDrivenForest,
        &gpuDrivenForestVSM,
        &gpuDrivenVisibility,
        &gpuDrivenUsdSample(),
        &gpuDrivenStreamAssetSample(),
        &gpuDrivenMiniZorah,
        &gpuDrivenMiniZorahVBuffer,
        &gpuDrivenTerrainP0Sample(),
        &gpuDrivenTerrainP1UnifiedSample(),
        &gpuDrivenTerrainVSMSample(),
        &gpuDrivenTerrainBlocksVSMSample(),
        &gpuDrivenTerrainBlocks4x4VSMSample(),
        &gpuDrivenTerrainBlocks8x8VSMSample(),
        &gpuDrivenTerrainBlocks16x16VSMSample(),
        &gpuDrivenTerrainLayers16x16VSMSample(),
        &gpuDrivenTerrainMultilayer16x16VSMSample(),
        &gpuDrivenTerrainPlacement16x16VSMSample(),
        &gpuDrivenTerrainRegionsVSMSample(),
        &gpuDrivenAncientRiftValley2x2VSMSample(),
        &gpuDrivenAncientRiftValley4x4DaylightSample(),
        &gpuDrivenAncientRiftValley4x4DaylightSample(TerrainVTMode::Uncompressed),
        &gpuDrivenAncientRiftValley4x4DaylightSample(TerrainVTMode::BlockCompressed),
        &gpuDrivenAncientRiftValley4x4VSMSample(),
        &gpuDrivenRtasVisualizationSample(),
    };
    const bool hasBoxDistanceField = std::filesystem::is_regular_file(projectPath(".cache/mesh-distance-field/BoxInstances.meshdf"));
    if (hasBoxDistanceField) {
        samples.push_back(&meshDistanceField);
        samples.push_back(&globalDistanceField);
        samples.push_back(&globalDistanceFieldPages);
        samples.push_back(&quantizedGlobalDistanceField);
        samples.push_back(&globalDistanceFieldClipmaps);
    }
    if (std::filesystem::is_regular_file(projectPath(".cache/mesh-distance-field/SurfaceCacheBoxes.meshcards"))) {
        samples.push_back(&lumenSurfaceCache);
        if (hasBoxDistanceField) {
            samples.push_back(&lumenGlobalTracing);
        }
    }
    constexpr std::array singleBounceMeshes{"SingleBounceReceiver", "SingleBounceEmitter", "SingleBounceBlocker"};
    constexpr std::array cornellBoxMeshes{"CornellBoxFloor", "CornellBoxCeiling", "CornellBoxBackWall",
        "CornellBoxLeftWall", "CornellBoxRightWall", "CornellBoxShortBlock", "CornellBoxTallBlock", "CornellBoxCeilingEmitter"};
    const auto hasLumenMeshCache = [](std::string_view mesh) {
        const auto base = ".cache/mesh-distance-field/" + std::string(mesh);
        return std::filesystem::is_regular_file(projectPath(base + ".meshdf")) &&
            std::filesystem::is_regular_file(projectPath(base + ".meshcards"));
    };
    if (std::ranges::all_of(singleBounceMeshes, hasLumenMeshCache)) {
        samples.push_back(&lumenSingleBounce);
    }
    if (std::ranges::all_of(cornellBoxMeshes, hasLumenMeshCache)) {
        samples.push_back(&lumenRadianceCache);
    }
    // Optional local assets are read once, not on every ImGui frame.
    static const auto painter = loadLocalLookDevSamples("build/MaterialValidation/PainterLookDev/Catalog.json", "Painter Validation", "painter-");
    static const auto studio = loadLocalLookDevSamples("build/MaterialValidation/WhiteStudio02/Catalog.json", "Studio LookDev", "studio-white-");
    for (const auto& sample : painter) { samples.push_back(&sample); }
    for (const auto& sample : studio) { samples.push_back(&sample); }
    for (const auto& sample : localHighQualityCharacterSamples()) { samples.push_back(&sample); }
    return samples;
}

} // namespace

RenderSampleDesc RenderSample::desc() const
{
    return RenderSampleDesc{
        .id = std::string(id()),
        .name = std::string(name()),
        .category = std::string(category()),
        .description = std::string(description()),
        .scenePath = scenePath(),
        .loadSceneInEditor = loadSceneInEditor(),
        .graphPath = graphPath(),
        .scenePathTargets = scenePathTargets(),
        .environment = environment(),
        .previewOutput = previewOutput(),
        .requiresStreamline = requiresStreamline(),
    };
}

bool loadRenderSample(
    const RenderSample& sample,
    RenderSampleLoadResult& outResult,
    std::string& outMessage)
{
    outResult = RenderSampleLoadResult{};
    outMessage.clear();

    RenderSampleDesc desc = sample.desc();
    if (desc.id.empty()) {
        outMessage = "Sample id is required";
        return false;
    }
    if (desc.graphPath.empty()) {
        outMessage = "Sample graphPath is required";
        return false;
    }
    if (desc.scenePath.empty() && (desc.loadSceneInEditor || !desc.scenePathTargets.empty())) {
        outMessage = "Sample scenePath is required";
        return false;
    }

    const std::filesystem::path graphPath = projectPath(desc.graphPath);
    RenderGraph graph;
    std::string graphMessage;
    if (!loadRenderGraphFromFile(graphPath, graph, graphMessage)) {
        outMessage = "Sample failed to load RenderGraph: " + graphMessage;
        return false;
    }

    if (!applySampleScenePath(graph, desc, outMessage) || !sample.configureGraph(graph, outMessage)) {
        return false;
    }
    if (desc.previewOutput.empty()) {
        desc.previewOutput = graph.firstOutputName();
    }
    if (!graphHasTextureOutput(graph, desc.previewOutput)) {
        outMessage = "Sample previewOutput is not a texture output: " + desc.previewOutput;
        return false;
    }

    graph.clearDirty();
    outResult = RenderSampleLoadResult{
        .desc = std::move(desc),
        .graph = std::move(graph),
        .graphFilePath = graphPath,
    };
    outMessage = "Loaded Sample";
    return true;
}

bool supportsLookDevRenderPaths(const RenderGraph& graph)
{
    const auto hasType = [&](const char* name, const char* type) {
        const auto* node = graph.findNode(name);
        return node && node->type == type;
    };
    const auto hasEdge = [&](const char* source, const char* destination) {
        return std::any_of(graph.edges().begin(), graph.edges().end(), [&](const auto& edge) {
            return makeRenderGraphFieldName(edge.srcPass, edge.srcField) == source &&
                makeRenderGraphFieldName(edge.dstPass, edge.dstField) == destination;
        });
    };
    const bool rasterBranch = graph.findNode("CloudView")
        ? hasType("CloudView", "VolumetricCloudViewPass") && hasEdge("Deferred.color", "CloudView.sceneColor") &&
            hasEdge("CloudView.color", "Slider.sourceB")
        : hasEdge("Deferred.color", "Slider.sourceB");
    return hasType("Reference", "ScenePathTracePass") &&
        hasType("VBuffer", "VisibilityBufferPass") &&
        hasType("Deferred", "VisibilityBufferDeferredPass") &&
        hasType("Slider", "SliderDebugPass") &&
        hasEdge("Reference.color", "Slider.sourceA") && rasterBranch;
}

bool makeLookDevRenderGraph(const RenderGraph& comparison, LookDevRenderPath path,
    RenderGraph& result, std::string& message)
{
    if (!supportsLookDevRenderPaths(comparison)) {
        message = "Render paths require a LookDev Reference/VBuffer/Deferred comparison graph";
        return false;
    }
    RenderGraph graph = comparison;
    if (path != LookDevRenderPath::Comparison) {
        const char* sliderInput = path == LookDevRenderPath::PathTraceOnly ? "sourceA" : "sourceB";
        std::string source;
        std::vector<std::string> destinations;
        for (const auto& edge : graph.edges()) {
            if (edge.dstPass == "Slider" && edge.dstField == sliderInput) {
                source = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
            } else if (edge.srcPass == "Slider" && edge.srcField == "color") {
                destinations.push_back(makeRenderGraphFieldName(edge.dstPass, edge.dstField));
            }
        }
        const bool sliderOutput = std::any_of(graph.outputs().begin(), graph.outputs().end(), [](const auto& output) {
            return output.passName == "Slider" && output.fieldName == "color";
        });
        graph.removeNode(graph.findNode("Slider")->id);
        if (path == LookDevRenderPath::PathTraceOnly) {
            if (const auto* cloudView = graph.findNode("CloudView")) { graph.removeNode(cloudView->id); }
            graph.removeNode(graph.findNode("Deferred")->id);
            graph.removeNode(graph.findNode("VBuffer")->id);
        } else {
            graph.removeNode(graph.findNode("Reference")->id);
        }
        for (const auto& destination : destinations) {
            if (!graph.addEdge(source, destination)) {
                message = "Failed to reconnect LookDev display input: " + destination;
                return false;
            }
        }
        if (sliderOutput) { graph.markOutput(source); }
        graph.setName(comparison.name() + (path == LookDevRenderPath::PathTraceOnly ?
            " / Path Trace Only" : " / Deferred Only"));
    }
    if (!graph.validate(message)) { return false; }
    result = std::move(graph);
    message.clear();
    return true;
}

std::vector<RenderSampleDesc> listBuiltInRenderSamples()
{
    std::vector<RenderSampleDesc> samples;
    for (const RenderSample* sample : builtInRenderSamples()) {
        samples.push_back(sample->desc());
    }
    return samples;
}

std::vector<RenderSampleDesc> listLocalHighQualityCharacterSamples()
{
    std::vector<RenderSampleDesc> samples;
    for (const LocalHighQualityCharacterSample& sample : localHighQualityCharacterSamples()) {
        samples.push_back(sample.desc());
    }
    return samples;
}

std::vector<RenderSampleDesc> listGPUDrivenSceneSamples()
{
    auto samples = listBuiltInRenderSamples();
    std::erase_if(samples, [](const auto& sample) { return !isGPUDrivenSceneSample(sample.id); });
    for (auto& sample : samples) {
        if (sample.id == kDefaultGPUDrivenSampleId) {
            sample.name = "MiniZorah";
        } else if (sample.id == kGPUDrivenZorahFullSampleId) {
            sample.name = "ZorahFull";
        } else if (sample.id == kGPUDrivenForestSampleId) {
            sample.name = "Forest";
        }
    }
    return samples;
}

const char* gpuDrivenSceneSampleIdForPath(const std::filesystem::path& path)
{
    if (path.empty()) { return nullptr; }
    const auto normalized = normalizedScenePath(path);
    for (const auto& sample : listGPUDrivenSceneSamples()) {
        std::error_code error;
        const auto source = normalizedScenePath(sample.scenePath);
        if (normalized == source || std::filesystem::equivalent(normalized, source, error)) {
            if (sample.id == kDefaultGPUDrivenSampleId) { return kDefaultGPUDrivenSampleId; }
            if (sample.id == kGPUDrivenZorahFullSampleId) { return kGPUDrivenZorahFullSampleId; }
            if (sample.id == kGPUDrivenForestSampleId) { return kGPUDrivenForestSampleId; }
        }
    }
    return nullptr;
}

bool loadBuiltInRenderSample(
    std::string_view id,
    RenderSampleLoadResult& outResult,
    std::string& outMessage)
{
    for (const RenderSample* sample : builtInRenderSamples()) {
        if (sample->id() == id) {
            return loadRenderSample(*sample, outResult, outMessage);
        }
    }

    outResult = RenderSampleLoadResult{};
    outMessage = std::string("Unknown built-in Sample: ") + std::string(id);
    return false;
}

bool queryBuiltInRenderSampleStreamlineRequirement(
    std::string_view id,
    bool& outRequiresStreamline)
{
    outRequiresStreamline = false;
    for (const RenderSample* sample : builtInRenderSamples()) {
        if (sample->id() == id) {
            outRequiresStreamline = sample->requiresStreamline();
            return true;
        }
    }
    return false;
}

bool setRenderSampleScenePath(
    RenderSampleLoadResult& sample,
    std::string scenePath,
    std::string& outMessage)
{
    outMessage.clear();
    if (scenePath.empty()) {
        outMessage = "Sample scene path override is empty";
        return false;
    }

    sample.desc.scenePath = std::move(scenePath);
    if (!applySampleScenePath(sample.graph, sample.desc, outMessage)) {
        return false;
    }
    sample.graph.clearDirty();
    return true;
}

} // namespace metallic::render
