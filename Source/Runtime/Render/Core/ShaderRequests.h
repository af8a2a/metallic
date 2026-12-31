#pragma once

#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/ShaderSpecialization.h"

#include <algorithm>
#include <bit>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace metallic::render {

struct ShaderLinkProvider {
    std::string module;
    std::string sourcePath;
    std::string sourceCode;
    uint64_t contentHash = 0;

    static ShaderLinkProvider fromModule(std::string moduleName)
    {
        return {.module = std::move(moduleName)};
    }

    static ShaderLinkProvider fromSource(
        std::string moduleName, std::string source, std::string virtualPath = {})
    {
        const uint64_t digest = slangLinkProviderContentHash(source);
        return {.module = std::move(moduleName), .sourcePath = std::move(virtualPath),
            .sourceCode = std::move(source), .contentHash = digest};
    }

    bool operator==(const ShaderLinkProvider&) const = default;
};

// Own all request strings. A view is created only at the synchronous compiler
// boundary, so copying/moving a request never leaves spans pointing at old data.
struct ShaderRequest {
    std::string module;
    std::string entry;
    std::vector<std::string> capabilities;
    std::vector<std::pair<std::string, std::string>> defines;
    std::vector<std::string> searchPaths;
    std::string searchPath = PROJECT_SOURCE_DIR "/Shaders";
    std::string profile = kDefaultSlangProfileName;
    SlangDescriptorHeapMode descriptorHeapMode = SlangDescriptorHeapMode::Default;
    DescriptorHeapShaderStrides descriptorHeapStrides;
    SlangShaderOptimizationLevel optimizationLevel = SlangShaderOptimizationLevel::Default;
    std::vector<ShaderLinkProvider> linkProviders;

    bool operator==(const ShaderRequest&) const = default;
};

class ShaderRequestView {
public:
    explicit ShaderRequestView(const ShaderRequest& request) : request_(request)
    {
        for (const auto& capability : request.capabilities) { capabilities_.push_back(capability.c_str()); }
        for (const auto& path : request.searchPaths) { paths_.push_back(path.c_str()); }
        for (const auto& [name, value] : request.defines) { defines_.push_back({name.c_str(), value.c_str()}); }
        for (const auto& provider : request.linkProviders) {
            linkProviders_.push_back({
                .moduleName = provider.module.c_str(),
                .sourcePath = provider.sourcePath.empty() ? nullptr : provider.sourcePath.c_str(),
                .sourceCode = provider.sourceCode.empty() ? nullptr : provider.sourceCode.c_str(),
                .contentHash = provider.contentHash,
            });
        }
    }
    ShaderRequestView(ShaderRequest&&) = delete;

    SlangShaderDesc desc() const
    {
        return {.moduleName = request_.module.c_str(), .entryPointName = request_.entry.c_str(),
            .searchPath = request_.searchPath.c_str(), .additionalSearchPaths = paths_,
            .profileName = request_.profile.c_str(), .capabilities = capabilities_, .macroDefines = defines_,
            .descriptorHeapMode = request_.descriptorHeapMode,
            .descriptorHeapStrides = request_.descriptorHeapStrides,
            .optimizationLevel = request_.optimizationLevel,
            .linkProviders = linkProviders_};
    }

private:
    const ShaderRequest& request_;
    std::vector<const char*> capabilities_;
    std::vector<const char*> paths_;
    std::vector<SlangMacroDefine> defines_;
    std::vector<SlangLinkProviderDesc> linkProviders_;
};

enum class SceneShaderProgram {
    PathTrace, PathTraceGuides, OpenPBRPathTrace, OpenPBRPathTraceGuides,
    RealtimeLighting, Deferred, DeferredBinned, SharcClear, SharcResolve, OpenPBRSharcResolve,
};

struct ShaderProgramIdentity {
    const char* module;
    const char* entry;
};

inline ShaderProgramIdentity sceneShaderIdentity(SceneShaderProgram program)
{
    switch (program) {
    case SceneShaderProgram::PathTrace: return {"Features/PathTracing/ScenePathTrace", "scenePathTraceMain"};
    case SceneShaderProgram::PathTraceGuides: return {"Features/PathTracing/ScenePathTraceGuides", "scenePathTraceGuidesMain"};
    case SceneShaderProgram::OpenPBRPathTrace: return {"Features/PathTracing/OpenPBRRayQueryPathTrace", "openPbrRayQueryPathTraceMain"};
    case SceneShaderProgram::OpenPBRPathTraceGuides: return {"Features/PathTracing/OpenPBRRayQueryPathTraceGuides", "openPbrRayQueryPathTraceGuidesMain"};
    case SceneShaderProgram::RealtimeLighting: return {"Features/Lighting/SceneRealtimeLighting", "sceneRealtimeLightingMain"};
    case SceneShaderProgram::Deferred: return {"Features/VisibilityBuffer/VisibilityBufferDeferred", "visibilityBufferDeferredMain"};
    case SceneShaderProgram::DeferredBinned: return {"Features/VisibilityBuffer/VisibilityBufferDeferred", "visibilityBufferDeferredBinnedMain"};
    case SceneShaderProgram::SharcClear: return {"Features/PathTracing/SceneSharcMaintenance", "sharcClearMain"};
    case SceneShaderProgram::OpenPBRSharcResolve:
    case SceneShaderProgram::SharcResolve: return {"Features/PathTracing/SceneSharcMaintenance", "sharcResolveMain"};
    }
    std::unreachable();
}

struct SceneShaderOptions {
    bool customMaterials = false;
    bool hasRTXCR = false;
    bool deferredFloat16 = true;
    bool deferredStochasticFiltering = false;
    bool terrainVirtualTexture = false;
    bool upscalerGuides = false; // Output policy; Deferred shader identity is shared.
    std::string materialInclude;
    std::string rtxcrInclude;
    bool customCoverage = false;
    std::string coverageInclude;
};

// Coverage is compiled independently of Surface, including Coverage-only graphs.
inline void appendMaterialCoverageShaderRequest(ShaderRequest& request, const SceneShaderOptions& options)
{
    if (options.customCoverage) {
        request.defines.emplace_back("METALLIC_CUSTOM_COVERAGE", "1");
        request.searchPaths.push_back(options.coverageInclude);
    }
}

// -1 preserves the original static request; 0/1 share source but keep native policy.
inline int32_t openPBRCacheQuerySpecializationValue(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines)
{
    if ((program != SceneShaderProgram::OpenPBRPathTrace && program != SceneShaderProgram::OpenPBRPathTraceGuides) ||
        options.customMaterials || !options.hasRTXCR ||
        sceneWorkingColorSpace() != SceneWorkingColorSpace::ACEScg) { return -1; }
    if (extraDefines.empty()) { return 0; }
    return extraDefines.size() == 1 && std::string_view(extraDefines[0].name) == "SHARC_QUERY" &&
        std::string_view(extraDefines[0].value) == "1" ? 1 : -1;
}

// Standard Plain OFF stays static; Plain QUERY and Guide OFF share one source.
inline int32_t standardPathCacheQuerySpecializationValue(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines)
{
    if ((program != SceneShaderProgram::PathTrace && program != SceneShaderProgram::PathTraceGuides) ||
        options.customMaterials || !options.hasRTXCR ||
        sceneWorkingColorSpace() != SceneWorkingColorSpace::ACEScg) { return -1; }
    if (extraDefines.empty()) { return program == SceneShaderProgram::PathTrace ? -1 : 0; }
    return program == SceneShaderProgram::PathTrace && extraDefines.size() == 1 && std::string_view(extraDefines[0].name) == "SHARC_QUERY" &&
        std::string_view(extraDefines[0].value) == "1" ? 1 : -1;
}

// The independently qualified Single Guides pair; SINGLE remains static 1.
inline int32_t singleGuideCacheQuerySpecializationValue(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines)
{
    if (program != SceneShaderProgram::OpenPBRPathTraceGuides || options.customMaterials ||
        !options.hasRTXCR || sceneWorkingColorSpace() != SceneWorkingColorSpace::ACEScg) { return -1; }
    const auto single = [](const SlangMacroDefine& define) {
        return std::string_view(define.name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(define.value) == "1";
    };
    if (extraDefines.size() == 1 && single(extraDefines[0])) { return 0; }
    return extraDefines.size() == 2 && std::string_view(extraDefines[0].name) == "SHARC_QUERY" &&
        std::string_view(extraDefines[0].value) == "1" && single(extraDefines[1]) ? 1 : -1;
}

inline bool isDeferredLumenDefine(const SlangMacroDefine& define)
{
    if (!define.name || !define.value || std::string_view(define.value) != "1") { return false; }
    const std::string_view name(define.name);
    return name == "METALLIC_DEFERRED_LUMEN_RECEIVERS" ||
        name == "METALLIC_DEFERRED_RETAIN_ENVIRONMENT_DIFFUSE" ||
        name == "METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION" ||
        name == "METALLIC_DEFERRED_LUMEN_SPECULAR" ||
        name == "METALLIC_DEFERRED_LUMEN_AO_ALBEDO";
}

// Return zero for every shape outside the closed built-in class family.
// Lumen receiver export macros stay orthogonal to material class specialization
// so classes 1..4 still share one compiled SPIR-V module under Lumen.
inline uint32_t deferredSpecializedMaterialClass(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines)
{
    if (program != SceneShaderProgram::DeferredBinned || options.customMaterials ||
        sceneWorkingColorSpace() != SceneWorkingColorSpace::ACEScg) { return 0; }
    uint32_t materialClass = 0;
    uint32_t classCount = 0;
    for (const auto& define : extraDefines) {
        if (!define.name || !define.value) { return 0; }
        const std::string_view name(define.name);
        if (name == "MATERIAL_CLASS") {
            const std::string_view value(define.value);
            if (value.size() != 1 || value[0] < '1' || value[0] > '4') { return 0; }
            materialClass = static_cast<uint32_t>(value[0] - '0');
            ++classCount;
        } else if (!isDeferredLumenDefine(define)) {
            return 0;
        }
    }
    return classCount == 1 ? materialClass : 0;
}

// -1 keeps the original static request; 0/1 select the closed native precision policy.
inline int32_t deferredPrecisionSpecializationValue(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines)
{
    if (options.customMaterials || sceneWorkingColorSpace() != SceneWorkingColorSpace::ACEScg) { return -1; }
    const bool onlyLumenDefines = std::all_of(extraDefines.begin(), extraDefines.end(), isDeferredLumenDefine);
    if ((program == SceneShaderProgram::Deferred && onlyLumenDefines) ||
        deferredSpecializedMaterialClass(program, options, extraDefines) != 0u) {
        return options.deferredFloat16 ? 1 : 0;
    }
    return -1;
}

// The source request deliberately excludes pipeline values. Each native program
// owns the policy tuple separately; the arrays outlive borrowed creation spans.
// IDs match the closed original-SDK auto-ID source gate; native creation validates them.
inline std::span<const ShaderSpecializationConstant> sceneShaderSpecializationConstants(
    SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines = {})
{
    // Bound to the exact four-way source module: cache Bool0, guide Bool1.
    // Other modules, including Deferred's precision/class tuples, keep their own IDs.
    static constexpr ShaderSpecializationConstant cachePolicies[4][2] = {
        {{0, ShaderSpecializationType::Bool32, 0}, {1, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Bool32, 0}, {1, ShaderSpecializationType::Bool32, 1}},
        {{0, ShaderSpecializationType::Bool32, 1}, {1, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Bool32, 1}, {1, ShaderSpecializationType::Bool32, 1}},
    };
    const int32_t cacheQuery = openPBRCacheQuerySpecializationValue(program, options, extraDefines);
    if (cacheQuery >= 0) {
        const uint32_t guide = program == SceneShaderProgram::OpenPBRPathTraceGuides ? 1u : 0u;
        return std::span<const ShaderSpecializationConstant>(cachePolicies[uint32_t(cacheQuery) * 2u + guide]);
    }
    // Single's independently closed source has only cache Bool0, not Quad's guide Bool1.
    static constexpr ShaderSpecializationConstant singleGuideCachePolicies[2] = {
        {0, ShaderSpecializationType::Bool32, 0}, {0, ShaderSpecializationType::Bool32, 1},
    };
    const int32_t singleGuideCacheQuery = singleGuideCacheQuerySpecializationValue(program, options, extraDefines);
    if (singleGuideCacheQuery >= 0) { return {&singleGuideCachePolicies[singleGuideCacheQuery], 1}; }
    // Bound to Std3's actual source: cache Bool0 and guide Bool1, independent of Quad.
    // Guide QUERY is excluded by the strict predicate; it has no fourth native tuple.
    static constexpr ShaderSpecializationConstant standardCacheGuidePolicies[3][2] = {
        {{0, ShaderSpecializationType::Bool32, 0}, {1, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Bool32, 1}, {1, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Bool32, 0}, {1, ShaderSpecializationType::Bool32, 1}},
    };
    const int32_t standardCacheQuery = standardPathCacheQuerySpecializationValue(program, options, extraDefines);
    if (standardCacheQuery >= 0) {
        const uint32_t policy = program == SceneShaderProgram::PathTraceGuides ? 2u : uint32_t(standardCacheQuery);
        return std::span<const ShaderSpecializationConstant>(standardCacheGuidePolicies[policy]);
    }
    const int32_t precision = deferredPrecisionSpecializationValue(program, options, extraDefines);
    if (precision < 0) { return {}; }
    // Observed flat source: precision Bool0. Always supply the selected value.
    static constexpr ShaderSpecializationConstant precisionPolicies[2] = {
        {0, ShaderSpecializationType::Bool32, 0}, {0, ShaderSpecializationType::Bool32, 1},
    };
    if (program == SceneShaderProgram::Deferred) { return {&precisionPolicies[precision], 1}; }
    // Observed binned source: fixed metalness Int0, opaque Bool1, precision Bool2.
    // Each of the eight complete tuples owns storage for the borrowed span.
    static constexpr ShaderSpecializationConstant policies[8][3] = {
        {{0, ShaderSpecializationType::Int32, 0}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Int32, 0}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 1}},
        {{0, ShaderSpecializationType::Int32, 1}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Int32, 1}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 1}},
        {{0, ShaderSpecializationType::Int32, 0xffffffffu}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Int32, 0xffffffffu}, {1, ShaderSpecializationType::Bool32, 1}, {2, ShaderSpecializationType::Bool32, 1}},
        {{0, ShaderSpecializationType::Int32, 0xffffffffu}, {1, ShaderSpecializationType::Bool32, 0}, {2, ShaderSpecializationType::Bool32, 0}},
        {{0, ShaderSpecializationType::Int32, 0xffffffffu}, {1, ShaderSpecializationType::Bool32, 0}, {2, ShaderSpecializationType::Bool32, 1}},
    };
    const uint32_t materialClass = deferredSpecializedMaterialClass(program, options, extraDefines);
    return materialClass ? std::span<const ShaderSpecializationConstant>(policies[(materialClass - 1) * 2u + uint32_t(precision)])
        : std::span<const ShaderSpecializationConstant>{};
}

inline ShaderRequest makeSceneShaderRequest(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines = {})
{
    if ((program == SceneShaderProgram::OpenPBRPathTrace || program == SceneShaderProgram::OpenPBRPathTraceGuides) &&
        std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "METALLIC_PT_CACHE_QUERY_SPECIALIZATION" ||
                std::string_view(define.name) == "METALLIC_PT_GUIDE_SPECIALIZATION" ||
                std::string_view(define.name) == "METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION";
        })) {
        throw std::invalid_argument("OpenPBR cache/guide specialization markers are reserved by the request factory");
    }
    if (program == SceneShaderProgram::PathTrace &&
        std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION";
        })) {
        throw std::invalid_argument("METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION is reserved by the standard PathTrace request factory");
    }
    if ((program == SceneShaderProgram::PathTrace || program == SceneShaderProgram::PathTraceGuides) &&
        std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION";
        })) {
        throw std::invalid_argument("METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION is reserved by the standard PathTrace request factory");
    }
    const int32_t standardCacheQuery = standardPathCacheQuerySpecializationValue(program, options, extraDefines);
    const int32_t cacheQuery = openPBRCacheQuerySpecializationValue(program, options, extraDefines);
    const int32_t singleGuideCacheQuery = singleGuideCacheQuerySpecializationValue(program, options, extraDefines);
    if (standardCacheQuery >= 0) { program = SceneShaderProgram::PathTrace; }
    if (cacheQuery >= 0) { program = SceneShaderProgram::OpenPBRPathTrace; }
    if (program == SceneShaderProgram::OpenPBRPathTraceGuides) {
        const auto update = std::find_if(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "SHARC_UPDATE";
        });
        const auto updateCount = std::count_if(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "SHARC_UPDATE";
        });
        // Sparse training bypasses guide evaluation and calls the same path
        // dispatcher. Preserve duplicate definitions for Slang to interpret.
        if (updateCount == 1 && std::string_view(update->value) == "1") {
            program = SceneShaderProgram::OpenPBRPathTrace;
        }
    }
    const bool deferred = program == SceneShaderProgram::Deferred || program == SceneShaderProgram::DeferredBinned;
    const uint32_t specializedClass = deferredSpecializedMaterialClass(program, options, extraDefines);
    const auto identity = sceneShaderIdentity(program);
    ShaderRequest request{.module = identity.module, .entry = identity.entry,
        .capabilities = {"spvGroupNonUniformBallot"}};
    if (!deferred) {
        request.capabilities.insert(request.capabilities.begin(),
            {"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV"});
    }
    if (program == SceneShaderProgram::OpenPBRSharcResolve) {
        // OpenPBR's lobe/direction keys cannot be decoded as SHaRC grid positions.
        request.defines.emplace_back("SHARC_BLEND_ADJACENT_LEVELS", "0");
        return request;
    }
    if (program == SceneShaderProgram::SharcClear || program == SceneShaderProgram::SharcResolve) { return request; }

    const auto flag = [](bool value) { return value ? "1" : "0"; };
    request.defines = {
        {"METALLIC_CUSTOM_MATERIALS", flag(options.customMaterials)},
        {"METALLIC_HAS_RTXCR", flag(!deferred && options.hasRTXCR)},
        {"METALLIC_DEFERRED_LIGHT_GRID", flag(deferred)},
        {"METALLIC_REALTIME_DEFERRED", flag(deferred)},
    };
    // Preserve non-Deferred descriptors; Deferred guides are a runtime output policy.
    if (!deferred) { request.defines.emplace_back("METALLIC_DEFERRED_UPSCALER_GUIDES", "0"); }
    if (deferred) {
        const bool explicitRuntimePrecision = std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
            return std::string_view(define.name) == "METALLIC_DEFERRED_RUNTIME_PRECISION";
        });
        // The runtime selector is factory-owned; explicit static overrides stay ordered.
        if (explicitRuntimePrecision) {
            throw std::invalid_argument("METALLIC_DEFERRED_RUNTIME_PRECISION is reserved by the Deferred request factory");
        }
        if (std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
                return std::string_view(define.name) == "METALLIC_DEFERRED_CLASS_SPECIALIZATION";
            })) {
            throw std::invalid_argument("METALLIC_DEFERRED_CLASS_SPECIALIZATION is reserved by the Deferred request factory");
        }
        // Only the closed builtin shapes are independent of the old precision macro.
        // Arbitrary values/custom sources may reference METALLIC_DEFERRED_FP16.
        const bool backgroundOnly = program == SceneShaderProgram::DeferredBinned &&
            std::count_if(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
                return std::string_view(define.name) == "MATERIAL_CLASS";
            }) == 1 &&
            std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
                return std::string_view(define.name) == "MATERIAL_CLASS" && std::string_view(define.value) == "0";
            });
        if (deferredPrecisionSpecializationValue(program, options, extraDefines) >= 0) {
            request.defines.emplace_back("METALLIC_DEFERRED_RUNTIME_PRECISION", "1");
        } else {
            bool deferredFloat16 = options.deferredFloat16;
            if (program == SceneShaderProgram::DeferredBinned) {
                const bool explicitPrecision = std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
                    return std::string_view(define.name) == "METALLIC_DEFERRED_FP16";
                });
                // Class zero only shades the environment and never evaluates the
                // deferred FP16 lighting path. Preserve ambiguous/explicit overrides.
                if (backgroundOnly && !explicitPrecision) { deferredFloat16 = false; }
            }
            request.defines.emplace_back("METALLIC_DEFERRED_FP16", flag(deferredFloat16));
        }
        if (options.terrainVirtualTexture && !options.deferredStochasticFiltering && !backgroundOnly) {
            request.defines.emplace_back("METALLIC_TERRAIN_VT", "1");
        }
        if (options.deferredStochasticFiltering) {
            const bool explicitStochastic = std::any_of(extraDefines.begin(), extraDefines.end(), [](const auto& define) {
                return std::string_view(define.name) == "METALLIC_DEFERRED_STOCHASTIC_FILTERING";
            });
            if (!backgroundOnly || explicitStochastic) {
                request.defines.emplace_back("METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1");
            }
        }
    }
    if (cacheQuery >= 0) {
        request.defines.emplace_back("SHARC_QUERY", "1");
        request.defines.emplace_back("METALLIC_PT_CACHE_QUERY_SPECIALIZATION", "1");
        request.defines.emplace_back("METALLIC_PT_GUIDE_SPECIALIZATION", "1");
    } else if (singleGuideCacheQuery >= 0) {
        request.defines.emplace_back("SHARC_QUERY", "1");
        request.defines.emplace_back("METALLIC_PT_SINGLE_SAMPLE", "1");
        request.defines.emplace_back("METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION", "1");
    } else if (standardCacheQuery >= 0) {
        request.defines.emplace_back("SHARC_QUERY", "1");
        request.defines.emplace_back("METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION", "1");
        request.defines.emplace_back("METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION", "1");
    } else if (specializedClass) {
        request.defines.emplace_back("METALLIC_DEFERRED_CLASS_SPECIALIZATION", "1");
        for (const auto& define : extraDefines) {
            if (isDeferredLumenDefine(define)) {
                request.defines.emplace_back(define.name, define.value);
            }
        }
    } else {
        for (const auto& define : extraDefines) { request.defines.emplace_back(define.name, define.value); }
    }
    if (options.customMaterials) { request.searchPaths.push_back(options.materialInclude); }
    appendMaterialCoverageShaderRequest(request, options);
    if (!deferred && options.hasRTXCR) { request.searchPaths.push_back(options.rtxcrInclude); }
    return request;
}

enum class OpenPBRRayPipelineStage { RayGeneration, Miss, ClosestHit, AnyHit };

// A separate material model and integrator. Do not inherit the OpenPBR cache,
// LUT, native specialization constants, or custom-material source policy.
inline ShaderRequest makeVkGltfRayPipelineShaderRequest(bool guides, bool singleSample, bool reorder,
    OpenPBRRayPipelineStage stage = OpenPBRRayPipelineStage::RayGeneration, bool shadowReorder = true)
{
    ShaderRequest request;
    request.module = stage == OpenPBRRayPipelineStage::RayGeneration
        ? "Features/PathTracing/VkGltfRayPipelinePathTrace" : "Features/PathTracing/VkGltfRayPipelineHit";
    switch (stage) {
    case OpenPBRRayPipelineStage::RayGeneration: request.entry = "vkGltfRayPipelinePathTraceMain"; break;
    case OpenPBRRayPipelineStage::Miss: request.entry = "vkGltfRayPipelineMiss"; break;
    case OpenPBRRayPipelineStage::ClosestHit: request.entry = "vkGltfRayPipelineClosestHit"; break;
    case OpenPBRRayPipelineStage::AnyHit: request.entry = "vkGltfRayPipelineAnyHit"; break;
    default: throw std::invalid_argument("Unknown glTF ray-pipeline shader stage");
    }
    const bool rayGeneration = stage == OpenPBRRayPipelineStage::RayGeneration;
    request.defines = {{"METALLIC_CUSTOM_MATERIALS", "0"},
        {"METALLIC_HAS_RTXCR", "0"}, {"METALLIC_VKGLTF_GUIDES", guides && rayGeneration ? "1" : "0"},
        {"METALLIC_PT_SINGLE_SAMPLE", singleSample && rayGeneration ? "1" : "0"},
        {"METALLIC_VKGLTF_SER", reorder && rayGeneration ? "1" : "0"}};
    if (reorder && !shadowReorder && rayGeneration) {
        request.defines.emplace_back("METALLIC_VKGLTF_SER_NO_SHADOW", "1");
    }
    request.capabilities.emplace_back("spvRayTracingKHR");
    if (reorder && rayGeneration) { request.capabilities.emplace_back("spvShaderInvocationReorderEXT"); }
    return request;
}

// Same glTF material and integrator, through the compile-time BSDF interface.
// Keep the direct factory and all hit-stage identities unchanged for controlled A/Bs.
inline ShaderRequest makeSimpleBSDFRayPipelineShaderRequest(bool guides, bool singleSample, bool reorder,
    OpenPBRRayPipelineStage stage = OpenPBRRayPipelineStage::RayGeneration, bool shadowReorder = true)
{
    auto request = makeVkGltfRayPipelineShaderRequest(guides, singleSample, reorder, stage, shadowReorder);
    if (stage == OpenPBRRayPipelineStage::RayGeneration) {
        request.defines.emplace_back("METALLIC_SIMPLE_BSDF", "1");
    }
    return request;
}

// Experimental traversal backend; preserve the canonical source policy and its
// separately owned sceneShaderSpecializationConstants tuple on ray generation.
// This first path supports cache off only. An empty source policy can still use
// SHARC_QUERY=1 internally with the original native cache Bool set to false.
inline ShaderRequest makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines = {}, OpenPBRRayPipelineStage stage = OpenPBRRayPipelineStage::RayGeneration)
{
    const bool singleGuide = program == SceneShaderProgram::OpenPBRPathTraceGuides && extraDefines.size() == 1 &&
        std::string_view(extraDefines[0].name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(extraDefines[0].value) == "1";
    if ((program != SceneShaderProgram::OpenPBRPathTrace && program != SceneShaderProgram::OpenPBRPathTraceGuides) ||
        (!extraDefines.empty() && !singleGuide)) {
        throw std::invalid_argument("OpenPBR ray pipeline requires cache off and a supported OpenPBR source policy");
    }
    auto request = makeSceneShaderRequest(program, options, extraDefines);
    switch (stage) {
    case OpenPBRRayPipelineStage::RayGeneration:
        // Guide policies can canonicalize to the shared plain source. Choose
        // the wrapper from that source, not from the requested output policy.
        if (request.module == "Features/PathTracing/OpenPBRRayQueryPathTrace") {
            request.module = "Features/PathTracing/OpenPBRRayPipelinePathTrace";
            request.entry = "openPbrRayPipelinePathTraceMain";
        } else {
            request.module = "Features/PathTracing/OpenPBRRayPipelinePathTraceGuides";
            request.entry = "openPbrRayPipelinePathTraceGuidesMain";
        }
        break;
    case OpenPBRRayPipelineStage::Miss:
        request.module = "Features/PathTracing/OpenPBRRayPipelineHit";
        request.entry = "openPbrRayPipelineMiss";
        break;
    case OpenPBRRayPipelineStage::ClosestHit:
        request.module = "Features/PathTracing/OpenPBRRayPipelineHit";
        request.entry = "openPbrRayPipelineClosestHit";
        break;
    case OpenPBRRayPipelineStage::AnyHit:
        request.module = "Features/PathTracing/OpenPBRRayPipelineHit";
        request.entry = "openPbrRayPipelineAnyHit";
        break;
    default:
        throw std::invalid_argument("Unknown OpenPBR ray-pipeline shader stage");
    }
    request.defines.emplace_back("METALLIC_PT_RAY_PIPELINE", "1");
    request.capabilities.emplace_back("spvRayTracingKHR");
    return request;
}

// Opt-in kernel split. Keep the original Single source policy and specialization
// ownership; only the entry point and the continuation's primary-hit source differ.
// Supports both cache-off ({SINGLE=1}) and SHaRC query ({SHARC_QUERY=1, SINGLE=1}).
inline ShaderRequest makeOpenPBRPrimarySplitShaderRequest(const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines, bool primaryStage)
{
    const bool singleOnly = extraDefines.size() == 1 &&
        std::string_view(extraDefines[0].name) == "METALLIC_PT_SINGLE_SAMPLE" &&
        std::string_view(extraDefines[0].value) == "1";
    const bool sharcQuerySingle = extraDefines.size() == 2 &&
        ((std::string_view(extraDefines[0].name) == "SHARC_QUERY" && std::string_view(extraDefines[0].value) == "1" &&
          std::string_view(extraDefines[1].name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(extraDefines[1].value) == "1") ||
         (std::string_view(extraDefines[0].name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(extraDefines[0].value) == "1" &&
          std::string_view(extraDefines[1].name) == "SHARC_QUERY" && std::string_view(extraDefines[1].value) == "1"));
    if (!singleOnly && !sharcQuerySingle) {
        throw std::invalid_argument("Primary guides split requires single-sample guides with cache off or SHaRC query");
    }
    // Primary guides never read SHaRC; canonicalize primaryStage to single-only so
    // cache-off and SHaRC share one primary-guides SPIR-V and pipeline.
    const SlangMacroDefine singleDefine{"METALLIC_PT_SINGLE_SAMPLE", "1"};
    const auto effectiveDefines = primaryStage ? std::span<const SlangMacroDefine>(&singleDefine, 1) : extraDefines;
    auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, effectiveDefines);
    request.module = primaryStage ? "Features/PathTracing/OpenPBRPrimaryGuides" : "Features/PathTracing/OpenPBRPathContinuation";
    request.entry = primaryStage ? "openPbrPrimaryGuidesMain" : "openPbrPathContinuationMain";
    if (!primaryStage) { request.defines.emplace_back("METALLIC_PT_SPLIT_PRIMARY", "1"); }
    return request;
}

enum class OpenPBRWavefrontStage { Primary, Intersect, ShadeOpaque, ShadeComplex };

inline ShaderRequest makeOpenPBRWavefrontShaderRequest(const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> extraDefines, OpenPBRWavefrontStage stage)
{
    const bool singleOnly = extraDefines.size() == 1 &&
        std::string_view(extraDefines[0].name) == "METALLIC_PT_SINGLE_SAMPLE" &&
        std::string_view(extraDefines[0].value) == "1";
    const bool sharcQuerySingle = extraDefines.size() == 2 &&
        ((std::string_view(extraDefines[0].name) == "SHARC_QUERY" && std::string_view(extraDefines[0].value) == "1" &&
          std::string_view(extraDefines[1].name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(extraDefines[1].value) == "1") ||
         (std::string_view(extraDefines[0].name) == "METALLIC_PT_SINGLE_SAMPLE" && std::string_view(extraDefines[0].value) == "1" &&
          std::string_view(extraDefines[1].name) == "SHARC_QUERY" && std::string_view(extraDefines[1].value) == "1"));
    if (!singleOnly && !sharcQuerySingle) {
        throw std::invalid_argument("Wavefront path tracing requires single-sample guides with cache off or SHaRC query");
    }
    // Primary and Intersect never read SHaRC; canonicalize both to single-only so
    // cache-off and SHaRC share one Primary and one Intersect SPIR-V/pipeline.
    const SlangMacroDefine singleDefine{"METALLIC_PT_SINGLE_SAMPLE", "1"};
    const bool cacheIndependent = stage == OpenPBRWavefrontStage::Primary || stage == OpenPBRWavefrontStage::Intersect;
    const auto effectiveDefines = cacheIndependent ? std::span<const SlangMacroDefine>(&singleDefine, 1) : extraDefines;
    auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, effectiveDefines);
    switch (stage) {
    case OpenPBRWavefrontStage::Primary:
        request.module = "Features/PathTracing/OpenPBRWavefrontPrimary";
        request.entry = "openPbrWavefrontPrimaryMain";
        break;
    case OpenPBRWavefrontStage::Intersect:
        request.module = "Features/PathTracing/OpenPBRWavefrontIntersect";
        request.entry = "openPbrWavefrontIntersectMain";
        break;
    case OpenPBRWavefrontStage::ShadeOpaque:
        request.module = "Features/PathTracing/OpenPBRWavefrontShadeOpaque";
        request.entry = "openPbrWavefrontShadeOpaqueMain";
        request.defines.emplace_back("METALLIC_PT_OPAQUE_ONLY", "1");
        break;
    case OpenPBRWavefrontStage::ShadeComplex:
        request.module = "Features/PathTracing/OpenPBRWavefrontShadeComplex";
        request.entry = "openPbrWavefrontShadeComplexMain";
        request.defines.emplace_back("METALLIC_PT_WAVEFRONT_COMPLEX", "1");
        break;
    }
    return request;
}

enum class OpenPBRRayMaterialStage { Primary, Trace, Shade, Resolve };

inline ShaderRequest makeOpenPBRRayMaterialShaderRequest(const SceneShaderOptions& options,
    OpenPBRRayMaterialStage stage)
{
    auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options);
    // The M8 RayMaterialQueue consumer is cache-off and guides-off; drop any
    // four-way cache/guide specialization wrappers inherited from OpenPBRPathTrace.
    std::erase_if(request.defines, [](const auto& entry) {
        return entry.first == "SHARC_QUERY" ||
            entry.first == "METALLIC_PT_CACHE_QUERY_SPECIALIZATION" ||
            entry.first == "METALLIC_PT_GUIDE_SPECIALIZATION";
    });
    request.module = "Features/PathTracing/OpenPBRRayMaterialQueue";
    switch (stage) {
    case OpenPBRRayMaterialStage::Primary:
        request.entry = "openPbrRayMaterialPrimaryMain";
        break;
    case OpenPBRRayMaterialStage::Trace:
        request.entry = "openPbrRayMaterialTraceMain";
        break;
    case OpenPBRRayMaterialStage::Shade:
        request.entry = "openPbrRayMaterialShadeMain";
        break;
    case OpenPBRRayMaterialStage::Resolve:
        request.entry = "openPbrRayMaterialResolveMain";
        break;
    }
    return request;
}

enum class SceneRayQueryProgram { RTXDI, MaterialVisualization };

inline ShaderRequest makeSceneRayQueryRequest(SceneRayQueryProgram program, const SceneShaderOptions& options = {})
{
    ShaderRequest request;
    if (program == SceneRayQueryProgram::RTXDI) {
        request.module = "Features/ReSTIR/SceneRTXDI";
        request.entry = "sceneRtxdiMain";
    } else {
        request.module = "Features/Debug/SceneMaterialVisualize";
        request.entry = "sceneMaterialVisualizeMain";
    }
    request.capabilities = {"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV"};
    appendMaterialCoverageShaderRequest(request, options);
    return request;
}

inline ShaderRequest makeColorResizeShaderRequest()
{
    return {.module = "Features/PostProcess/ColorResize", .entry = "colorResizeMain"};
}

inline ShaderRequest makeTemporalAAShaderRequest()
{
    return {.module = "Features/PostProcess/TemporalAA", .entry = "temporalAAMain"};
}

inline ShaderRequest makeEditorDisplayShaderRequest(const char* entry, bool hdr,
    bool scRgbImage, bool sRGBAttachment, const std::string& whiteNits)
{
    if (std::string_view(entry) == "editorOutputVertex" || std::string_view(entry) == "editorOutputPQFragment") {
        return {.module = "Features/PostProcess/EditorOutput", .entry = entry,
            .descriptorHeapMode = SlangDescriptorHeapMode::Native};
    }
    if (std::string_view(entry) == "editorDisplayVertex") {
        // Display conversion only runs in the fragment entry. Share the vertex
        // request across all display settings in runtime and startup warmup.
        return {.module = "Features/PostProcess/EditorDisplay", .entry = entry,
            .descriptorHeapMode = SlangDescriptorHeapMode::Mapped};
    }
    std::string canonicalWhiteNits = whiteNits;
    if (std::string_view(entry) == "editorDisplayFragment") {
        // At exactly 80 nits, HDR conversion of an sRGB image is the same
        // identity conversion as SDR output to an sRGB attachment.
        if (hdr && !scRgbImage && whiteNits == "80.000000") {
            hdr = false;
            sRGBAttachment = true;
        } else if (hdr) {
            sRGBAttachment = false;
        }
        // Paper white only scales SDR scRGB previews and HDR sRGB images.
        if (hdr == scRgbImage) { canonicalWhiteNits = "203.000000"; }
    }
    return {.module = "Features/PostProcess/EditorDisplay", .entry = entry,
        .defines = {{"DISPLAY_HDR", hdr ? "1" : "0"},
            {"DISPLAY_SCRGB_IMAGE", scRgbImage ? "1" : "0"},
            {"DISPLAY_SRGB_ATTACHMENT", sRGBAttachment ? "1" : "0"},
            {"DISPLAY_WHITE_NITS", canonicalWhiteNits}},
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped};
}

inline ShaderRequest makeShadowShaderRequest()
{
    ShaderRequest request{.module = "Features/Lighting/ScreenSpaceShadows", .entry = "rayTracedShadowsMain",
        .capabilities = {"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV"}};
    return request;
}

struct VirtualShadowMapShaderOptions {
    bool directional = true;
    bool receiverMask = true;
    bool staticPageHZB = true;
    bool compactBuild = false;
    bool instanceBuild = false;
    bool dirtyPageHierarchy = false;
    bool groupedFineRaster = false;
    bool pageWindowRaster = false;
    bool refinedReceiver = true;
    bool adaptiveRayCount = true;
    bool gpuLOD = false;
    uint32_t clipmapCount = 8;
    uint32_t pageSize = 128;
    std::string coverageInclude;
};

inline const char* virtualShadowMapStageModule(std::string_view entry)
{
    if (entry == "vsmDepthFragmentMain") {
        return "Features/VirtualShadowMaps/VSMDepthFragment";
    }
    if (entry == "vsmMarkMain" || entry == "vsmMarkViewMain") {
        return "Features/VirtualShadowMaps/VSMMark";
    }
    if (entry == "vsmProjectMain" || entry == "vsmProjectOnePassMain") {
        return "Features/VirtualShadowMaps/VSMProject";
    }
    if (entry == "vsmResetMain" || entry == "vsmAllocateMain" || entry == "vsmCountMain" ||
        entry == "vsmAdmitMain" || entry == "vsmPhysicalMain" || entry == "vsmAssignMain" ||
        entry == "vsmProjectChangedBoundsMain" || entry == "vsmSharedPoolPrepareMain" ||
        entry == "vsmSharedPoolPhysicalMain" || entry == "vsmSharedPoolPublishMain" ||
        entry == "vsmBatchPrepareMain") {
        return "Features/VirtualShadowMaps/VSMPageAlloc";
    }
    if (entry == "vsmClearMeshMain" || entry == "vsmClearFragmentMain" || entry == "vsmRasterMeshMain" ||
        entry == "vsmRasterPackedMeshMain" || entry == "vsmRasterWindowMeshMain" ||
        entry == "vsmHybridClearMain" || entry == "vsmHybridRasterMain" || entry == "vsmRetestRasterHZBMain") {
        return "Features/VirtualShadowMaps/VSMRaster";
    }
    if (entry == "vsmBuildMain" || entry == "vsmCompactMain" || entry == "vsmFinalizeMain" ||
        entry == "vsmPropagateMappingMain" || entry == "vsmBuildPageHierarchyMain" ||
        entry == "vsmLODSelectMain" || entry == "vsmBuildStaticPageHZBMain" ||
        entry == "vsmCullDynamicClustersHZBMain" || entry == "vsmBuildCoarseWorkMain" ||
        entry == "vsmBuildRasterHZBMain" || entry == "vsmPrepareHierarchyHZBMain" ||
        entry == "vsmResetHierarchyPostMain" || entry == "vsmRetestHierarchyHZBMain" ||
        entry == "vsmFinalizeHierarchyPostMain") {
        return "Features/VirtualShadowMaps/VSMBuild";
    }
    return "Features/VirtualShadowMaps/VirtualShadowMaps";
}

// Keep the warmup and live permutations aligned. The static page HZB
// builder counts generated pages when workload diagnostics are enabled.
inline bool virtualShadowMapUsesWorkloadDiagnostics(std::string_view entry)
{
    return entry != "vsmDepthFragmentMain" && entry != "vsmClearFragmentMain" &&
        entry != "vsmProjectChangedBoundsMain" && entry != "vsmLODSelectMain" &&
        entry != "vsmBuildRasterHZBMain";
}

inline std::vector<ShaderRequest> makeVirtualShadowMapRequests(const VirtualShadowMapShaderOptions& options)
{
    const char* entries[]{"vsmResetMain", "vsmMarkMain", "vsmAllocateMain", "vsmBuildMain", "vsmFinalizeMain", "vsmProjectMain",
        "vsmRasterMeshMain", "vsmDepthFragmentMain", "vsmClearMeshMain", "vsmClearFragmentMain",
        "vsmCountMain", "vsmAdmitMain", "vsmPhysicalMain", "vsmAssignMain", "vsmCompactMain", "vsmPropagateMappingMain",
        "vsmBuildPageHierarchyMain", "vsmBuildStaticPageHZBMain", "vsmCullDynamicClustersHZBMain", "vsmProjectChangedBoundsMain",
        options.pageWindowRaster ? "vsmRasterWindowMeshMain" : "vsmRasterPackedMeshMain", "vsmLODSelectMain"};

    const std::vector<std::string> meshCapabilities{"spvMeshShadingEXT"};
    std::vector<std::string> coverageSearchPaths;
    if (!options.coverageInclude.empty()) {
        coverageSearchPaths.push_back(options.coverageInclude);
    }

    const uint32_t markCacheLevels = options.directional ? options.clipmapCount : 12u;
    const int markPageShift = options.directional ? std::countr_zero(options.pageSize) : -1;
    const std::string markCacheLevelsDefine = std::to_string(markCacheLevels);
    const std::string markPageShiftDefine = std::to_string(markPageShift);

    std::vector<ShaderRequest> requests;
    for (size_t index = 0; index < std::size(entries); ++index) {
        if (index == 14 && !options.compactBuild) { continue; }
        if (index == 16 && !options.dirtyPageHierarchy) { continue; }
        if (index == 17 && !options.staticPageHZB) { continue; }
        if (index == 18 && !options.staticPageHZB) { continue; }
        if (index == 20 && !options.groupedFineRaster) { continue; }
        if (index == 21 && !options.gpuLOD) { continue; }

        const bool buildEntry = index == 3 || index == 14;
        const bool compactEntry = index == 0 || buildEntry;
        const bool depthFragmentEntry = index == 7;
        const bool meshEntry = index == 6 || index == 8 || index == 20;
        const bool usesGpuLod = index == 0 || index == 3 || index == 6 || index == 14 || index == 18 || index == 20 || index == 21;
        const bool usesWorkloadDiag = virtualShadowMapUsesWorkloadDiagnostics(entries[index]);
        const bool usesReceiverMask = index == 0 || index == 1 || index == 2 || index == 3 || index == 4 ||
            (index >= 10 && index <= 14) || index == 16;
        const bool usesClusterBitset = index == 0 || index == 2 || (index >= 10 && index <= 13);

        std::vector<std::pair<std::string, std::string>> entryMacros;
        if (depthFragmentEntry) {
            entryMacros.emplace_back("METALLIC_CUSTOM_COVERAGE", "0");
        } else {
            if (usesGpuLod) { entryMacros.emplace_back("VSM_GPU_LOD", options.gpuLOD ? "1" : "0"); }
            if (usesWorkloadDiag) { entryMacros.emplace_back("VSM_WORKLOAD_DIAGNOSTICS", "0"); }
            if (index == 5) { entryMacros.emplace_back("VSM_OPTIMIZE_PROJECTION_STATISTICS", "0"); }
            if (index == 1) { entryMacros.emplace_back("VSM_LOCAL_MARK", options.directional ? "0" : "1"); }
            if (usesReceiverMask) { entryMacros.emplace_back("VSM_RECEIVER_MASK", options.receiverMask ? "1" : "0"); }
            if (usesClusterBitset) { entryMacros.emplace_back("VSM_CLUSTER_PAGE_BITSET", "1"); }
        }

        if (options.staticPageHZB && (index == 0 || buildEntry || index == 4 || index == 17 || index == 18 || index == 19)) {
            entryMacros.emplace_back("VSM_STATIC_PAGE_HZB", "1");
        }
        if (options.staticPageHZB && (index == 4 || index == 6 || index == 18 || index == 20)) {
            entryMacros.emplace_back("VSM_CLUSTER_HZB", "1");
        }
        if (options.groupedFineRaster && (index == 0 || index == 3 || index == 4 || index == 20)) {
            entryMacros.emplace_back(options.pageWindowRaster ? "VSM_PAGE_WINDOW_RASTER" : "VSM_CLUSTER_PAGE_RASTER", "1");
        }
        if (options.dirtyPageHierarchy && (compactEntry || index == 16)) {
            entryMacros.emplace_back("VSM_DIRTY_PAGE_HIERARCHY", "1");
        }
        if (index == 1) {
            entryMacros.emplace_back("VSM_DIRECTIONAL_MARK", options.directional ? "1" : "0");
            entryMacros.emplace_back("VSM_MARK_CACHE_LEVELS", markCacheLevelsDefine);
            entryMacros.emplace_back("VSM_MARK_PAGE_SHIFT", markPageShiftDefine);
        }
        if (index == 5) {
            entryMacros.emplace_back("VSM_REFINED_RECEIVER", options.refinedReceiver ? "1" : "0");
            entryMacros.emplace_back("VSM_DIRECTIONAL_PROJECTION", options.directional ? "1" : "0");
            entryMacros.emplace_back("VSM_PROJECTION_PAGE_SHIFT", markPageShiftDefine);
            entryMacros.emplace_back("VSM_ADAPTIVE_RAY_COUNT", options.adaptiveRayCount ? "1" : "0");
            if (!options.directional) { entryMacros.emplace_back("VSM_LOCAL_SMRT_STATE_REUSE", "1"); }
        }
        if (buildEntry) { entryMacros.emplace_back("VSM_DIRECTIONAL_BUILD", options.directional ? "1" : "0"); }
        if (options.instanceBuild && compactEntry) { entryMacros.emplace_back("VSM_INSTANCE_BUILD", "1"); }
        if (compactEntry) { entryMacros.emplace_back("VSM_COMPACT_BUILD", options.compactBuild ? "1" : "0"); }

        requests.push_back({
            .module = virtualShadowMapStageModule(entries[index]),
            .entry = entries[index],
            .capabilities = meshEntry ? meshCapabilities : std::vector<std::string>{},
            .defines = std::move(entryMacros),
            .searchPaths = depthFragmentEntry ? coverageSearchPaths : std::vector<std::string>{},
        });
    }
    return requests;
}

inline ShaderRequest makeVirtualShadowMapTemporalRequest()
{
    return {.module = "Features/VirtualShadowMaps/VirtualShadowMapTemporal",
            .entry = "vsmTemporalMain"};
}

enum class VolumetricCloudShaderEntry : uint32_t {
    FullResolution, // volumetricCloudViewMain
    TemporalTrace,  // cloudTraceTemporalMain
    SplitTrace,     // cloudTraceSplitMain
    SplitCompose,   // cloudComposeSplitMain
};

struct VolumetricCloudShaderOptions {
    VolumetricCloudShaderEntry entry = VolumetricCloudShaderEntry::TemporalTrace;
    bool neural = false;        // METALLIC_CLOUD_SHADING_MODE: 0=Analytical, 1=Neural PerSample, 2=Neural Froxel
    bool coopVec = false;       // METALLIC_CLOUD_NEURAL_COOPVEC (ignored when !neural || froxel)
    uint32_t hiddenDim = 32u;   // METALLIC_CLOUD_NEURAL_HIDDEN_DIM (ignored when !neural || froxel)
    uint32_t hiddenLayers = 2u; // METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS (ignored when !neural || froxel)
    bool shellOnly = true;      // METALLIC_CLOUD_SHELL_ONLY (FullResolution only; Temporal/Split/Froxel are shell-only)
    bool froxel = false;        // true => METALLIC_CLOUD_SHADING_MODE=2 (ultra-light Froxel trace, zero MLP/CoopVec)
};

inline ShaderRequest makeVolumetricCloudShaderRequest(const VolumetricCloudShaderOptions& options)
{
    if (options.froxel && (!options.neural || options.entry == VolumetricCloudShaderEntry::SplitCompose)) {
        throw std::invalid_argument("Volumetric cloud Froxel trace requires neural shading and a trace entry");
    }
    ShaderRequest request;
    request.module = "Features/Environment/VolumetricCloudView";
    switch (options.entry) {
    case VolumetricCloudShaderEntry::FullResolution: request.entry = "volumetricCloudViewMain"; break;
    case VolumetricCloudShaderEntry::TemporalTrace: request.entry = "cloudTraceTemporalMain"; break;
    case VolumetricCloudShaderEntry::SplitTrace: request.entry = "cloudTraceSplitMain"; break;
    case VolumetricCloudShaderEntry::SplitCompose: request.entry = "cloudComposeSplitMain"; break;
    default: throw std::invalid_argument("Unknown volumetric cloud shader entry");
    }
    if (options.froxel) {
        request.defines.emplace_back("METALLIC_CLOUD_SHADING_MODE", "2");
        if (options.entry == VolumetricCloudShaderEntry::FullResolution) {
            request.defines.emplace_back("METALLIC_CLOUD_SHELL_ONLY", "1");
        }
        return request;
    }
    request.defines.emplace_back("METALLIC_CLOUD_SHADING_MODE", options.neural ? "1" : "0");
    if (options.entry == VolumetricCloudShaderEntry::FullResolution) {
        request.defines.emplace_back("METALLIC_CLOUD_SHELL_ONLY", options.shellOnly ? "1" : "0");
    }
    if (options.neural) {
        request.defines.emplace_back("METALLIC_CLOUD_NEURAL_COOPVEC", options.coopVec ? "1" : "0");
        request.defines.emplace_back("METALLIC_CLOUD_NEURAL_HIDDEN_DIM", std::to_string(options.hiddenDim));
        request.defines.emplace_back("METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS", std::to_string(options.hiddenLayers));
        if (options.coopVec) {
            request.capabilities.emplace_back("spvCooperativeVectorNV");
        }
    }
    return request;
}

struct VolumetricCloudFroxelShadeShaderOptions {
    bool coopVec = false;       // METALLIC_CLOUD_NEURAL_COOPVEC
    uint32_t hiddenDim = 64u;   // METALLIC_CLOUD_NEURAL_HIDDEN_DIM (16|32|48|64)
    uint32_t hiddenLayers = 4u; // METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS (2|3|4)
};

inline ShaderRequest makeVolumetricCloudFroxelShadeShaderRequest(
    const VolumetricCloudFroxelShadeShaderOptions& options)
{
    ShaderRequest request;
    request.module = "Features/Environment/VolumetricCloudFroxelShade";
    request.entry = "cloudFroxelShadeMain";
    request.defines.emplace_back("METALLIC_CLOUD_NEURAL_COOPVEC", options.coopVec ? "1" : "0");
    request.defines.emplace_back("METALLIC_CLOUD_NEURAL_HIDDEN_DIM", std::to_string(options.hiddenDim));
    request.defines.emplace_back("METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS", std::to_string(options.hiddenLayers));
    if (options.coopVec) {
        request.capabilities.emplace_back("spvCooperativeVectorNV");
    }
    return request;
}

struct StrandLightingShaderOptions {
    bool neural = false;        // METALLIC_HAIR_NEURAL_ENABLED
    bool coopVec = false;       // METALLIC_HAIR_NEURAL_COOPVEC (ignored when !neural)
    uint32_t hiddenDim = 32u;   // METALLIC_HAIR_NEURAL_HIDDEN_DIM (16|32|48|64)
    uint32_t hiddenLayers = 2u; // METALLIC_HAIR_NEURAL_HIDDEN_LAYERS (2|3|4)
};

inline ShaderRequest makeStrandLightingShaderRequest(const StrandLightingShaderOptions& options)
{
    ShaderRequest request;
    request.module = "Features/Strands/NativeStrands";
    request.entry = "strandLightingMain";
    if (!options.neural) {
        return request;
    }
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_ENABLED", "1");
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_COOPVEC", options.coopVec ? "1" : "0");
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_HIDDEN_DIM", std::to_string(options.hiddenDim));
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_HIDDEN_LAYERS", std::to_string(options.hiddenLayers));
    request.capabilities.emplace_back("spvGroupNonUniformVote");
    request.capabilities.emplace_back("spvGroupNonUniformArithmetic");
    if (options.coopVec) {
        request.capabilities.emplace_back("spvCooperativeVectorNV");
    }
    return request;
}

inline ShaderRequest makeStrandLssShadowTraceShaderRequest()
{
    ShaderRequest request;
    request.module = "Features/Strands/StrandLssShadowTrace";
    request.entry = "strandLssShadowTraceMain";
    request.capabilities.emplace_back("spvRayQueryKHR");
    return request;
}

inline ShaderRequest makeStrandLssTemporalShaderRequest()
{
    return {
        .module = "Features/Strands/StrandLssTemporal",
        .entry = "strandLssTemporalMain",
    };
}

inline ShaderRequest makeStrandLssSpatialShaderRequest()
{
    return {
        .module = "Features/Strands/StrandLssSpatial",
        .entry = "strandLssSpatialMain",
    };
}

inline ShaderRequest makeStrandNeuralPtTrainSampleShaderRequest()
{
    ShaderRequest request;
    request.module = "Features/Strands/StrandNeuralPtTrainSample";
    request.entry = "strandNeuralPtTrainSampleMain";
    request.capabilities.emplace_back("spvRayQueryKHR");
    return request;
}

struct StrandNeuralTrainShaderOptions {
    uint32_t hiddenDim = 64u;   // 16 | 32 | 64
    uint32_t hiddenLayers = 4u; // 2 | 4
};

inline ShaderRequest makeStrandNeuralTrainShaderRequest(const StrandNeuralTrainShaderOptions& options)
{
    if ((options.hiddenDim != 16u && options.hiddenDim != 32u && options.hiddenDim != 64u) ||
        (options.hiddenLayers != 2u && options.hiddenLayers != 4u)) {
        throw std::invalid_argument("StrandNeuralTrain requires hiddenDim in {16,32,64} and hiddenLayers in {2,4}");
    }
    ShaderRequest request;
    request.module = "Features/Strands/StrandNeuralTrain";
    request.entry = "strandNeuralTrainMain";
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_HIDDEN_DIM", std::to_string(options.hiddenDim));
    request.defines.emplace_back("METALLIC_HAIR_NEURAL_HIDDEN_LAYERS", std::to_string(options.hiddenLayers));
    request.capabilities.emplace_back("spvGroupNonUniformVote");
    request.capabilities.emplace_back("spvCooperativeVectorNV");
    request.capabilities.emplace_back("spvCooperativeVectorTrainingNV");
    return request;
}

inline ShaderRequest makeStrandNeuralAdamWShaderRequest()
{
    return {
        .module = "Features/Strands/StrandNeuralAdamW",
        .entry = "strandNeuralAdamWMain",
    };
}

} // namespace metallic::render
