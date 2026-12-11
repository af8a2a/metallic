#include "RHITest.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#ifndef TEST_BINARY_DIR
#define TEST_BINARY_DIR "."
#endif

namespace metallic::tests {
namespace {

constexpr const char* kShaderSearchPath = PROJECT_SOURCE_DIR "/Shaders";

// Keep MetallicRHICPUTests' persistent SPIR-V cache separate from MetallicRHITests'
// project-local .cache/shaders/spirv so the two executables never invalidate each
// other's host seal across consecutive rhi-fast runs.
const render::SlangShaderCacheOptions& offlineCpuShaderCacheOptions()
{
    static const std::string kCacheDir = [] {
        const std::filesystem::path dir = std::filesystem::absolute(
            std::filesystem::path(TEST_BINARY_DIR) / "rhi-cpu-offline-shader-cache");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        return dir.string();
    }();
    static const render::SlangShaderCacheOptions kOptions{
        .cacheDirectory = kCacheDir.c_str(),
        .enableDiskCache = true,
    };
    return kOptions;
}
// Offline shader compile tests never create modules or submit these binaries.
// This test ABI is independent of production device descriptor sizes.
constexpr render::DescriptorHeapShaderStrides kOfflineNativeShaderStrides{64, 32};
constexpr uint32_t kSPIRVMagic = 0x07230203u;
constexpr uint32_t kSPIRVVersion16 = 0x00010600u;
constexpr uint16_t kSPIRVOpExtension = 10u;
constexpr uint16_t kSPIRVOpCapability = 17u;
constexpr uint16_t kSPIRVOpRayQueryGetIntersectionClusterIdNv = 5345u;
constexpr uint32_t kSPIRVRayTracingClusterAccelerationStructureNv = 5437u;

// Native DescriptorHandle shaders expose only Slang's unbounded heap arrays.
// ParameterRoot loads BufferSpan<uint> through DR; PushConstant blocks must not
// contain physical storage-buffer pointers. Non-RayQuery shaders forbid
// PhysicalStorageBufferAddresses entirely, while CLAS RayQuery shaders may use
// physical storage-buffer addresses solely for CLAS tessellation sidecar reads.
// A scalar/fixed-array descriptor here would silently restore a per-pass Vulkan
// binding, even if its binding number happened to match a heap's number.
bool hasNativeComputeResourceInterface(
    const std::vector<uint32_t>& words,
    bool allowTessellationDeviceAddresses = false)
{
    if (words.size() < 5 || words[0] != kSPIRVMagic) { return false; }
    bool heapCapability = false, heapBuiltin = false, deviceAddresses = false;
    uint32_t pushBlocks = 0;
    std::unordered_set<uint32_t> physicalStoragePointerTypes;
    std::unordered_map<uint32_t, std::vector<uint32_t>> structMembers;
    std::unordered_map<uint32_t, uint32_t> pushConstantPointees;
    std::vector<uint32_t> pushConstantVarTypes;
    for (size_t offset = 5; offset < words.size();) {
        const uint32_t count = words[offset] >> 16;
        const uint32_t opcode = words[offset] & 0xffff;
        if (count == 0 || count > words.size() - offset) { return false; }
        const uint32_t* instruction = words.data() + offset;
        if (opcode == 17 && count == 2) {
            heapCapability |= instruction[1] == 5128; // DescriptorHeapEXT
            deviceAddresses |= instruction[1] == 5347; // PhysicalStorageBufferAddresses
        }
        if (opcode == 30 && count >= 2) { // OpTypeStruct
            structMembers[instruction[1]].assign(instruction + 2, instruction + count);
        }
        if (opcode == 32 && count == 4) { // OpTypePointer
            if (instruction[2] == 5349) { // PhysicalStorageBuffer
                physicalStoragePointerTypes.insert(instruction[1]);
            } else if (instruction[2] == 9) { // PushConstant
                pushConstantPointees[instruction[1]] = instruction[3];
            }
        }
        if (opcode == 71 && count >= 4) {
            if (instruction[2] == 33 || instruction[2] == 34) { return false; }
            if (instruction[2] == 11 && (instruction[3] == 5122 || instruction[3] == 5123)) {
                heapBuiltin = true; // SamplerHeapEXT / ResourceHeapEXT
            }
        }
        if (opcode == 59 && count >= 4 && instruction[3] == 9) {
            ++pushBlocks;
            pushConstantVarTypes.push_back(instruction[1]);
        }
        offset += count;
    }
    if (!heapCapability || !heapBuiltin || pushBlocks != 1) { return false; }
    if (!allowTessellationDeviceAddresses && deviceAddresses) { return false; }
    // Ensure the PushConstant parameter root never embeds a physical storage-buffer pointer.
    std::vector<uint32_t> stack;
    for (uint32_t varType : pushConstantVarTypes) {
        if (auto it = pushConstantPointees.find(varType); it != pushConstantPointees.end()) {
            stack.push_back(it->second);
        }
    }
    while (!stack.empty()) {
        const uint32_t typeId = stack.back();
        stack.pop_back();
        if (physicalStoragePointerTypes.contains(typeId)) { return false; }
        if (auto it = structMembers.find(typeId); it != structMembers.end()) {
            stack.insert(stack.end(), it->second.begin(), it->second.end());
        }
    }
    return true;
}

bool spirvContainsOpcode(const std::vector<uint32_t>& spirv, uint16_t expectedOpcode)
{
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t instruction = spirv[wordIndex];
        const uint16_t wordCount = static_cast<uint16_t>(instruction >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffu);
        if (wordCount == 0 || wordIndex + wordCount > spirv.size()) {
            return false;
        }
        if (opcode == expectedOpcode) {
            return true;
        }
        wordIndex += wordCount;
    }
    return false;
}

bool spirvContainsCapability(const std::vector<uint32_t>& spirv, uint32_t expectedCapability)
{
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t instruction = spirv[wordIndex];
        const uint16_t wordCount = static_cast<uint16_t>(instruction >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffu);
        if (wordCount == 0 || wordIndex + wordCount > spirv.size()) {
            return false;
        }
        if (opcode == kSPIRVOpCapability && wordCount >= 2 && spirv[wordIndex + 1] == expectedCapability) {
            return true;
        }
        wordIndex += wordCount;
    }
    return false;
}

bool spirvContainsExtension(const std::vector<uint32_t>& spirv, std::string_view expectedExtension)
{
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t instruction = spirv[wordIndex];
        const uint16_t wordCount = static_cast<uint16_t>(instruction >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffu);
        if (wordCount == 0 || wordIndex + wordCount > spirv.size()) {
            return false;
        }
        if (opcode == kSPIRVOpExtension && wordCount >= 2) {
            const char* begin = reinterpret_cast<const char*>(spirv.data() + wordIndex + 1);
            const char* limit = begin + static_cast<size_t>(wordCount - 1) * sizeof(uint32_t);
            const char* end = std::find(begin, limit, '\0');
            if (end != limit && std::string_view(begin, static_cast<size_t>(end - begin)) == expectedExtension) {
                return true;
            }
        }
        wordIndex += wordCount;
    }
    return false;
}

TEST(RHICPU, render_graph_openpbr_pathtracing_shader_compile)
{
    render::ShaderCompileResult compileResult;
    const char* capabilities[] = {"spvRayQueryKHR"};
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
        .moduleName = "Features/PathTracing/OpenPBRRayQueryPathTrace",
        .entryPointName = "openPbrRayQueryPathTraceMain",
        .searchPath = kShaderSearchPath,
        .capabilities = {capabilities, static_cast<uint32_t>(std::size(capabilities))},
        .descriptorHeapMode = render::SlangDescriptorHeapMode::Native,
        .descriptorHeapStrides = kOfflineNativeShaderStrides,
    }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    ASSERT_TRUE(result) << "OpenPBR RayQuery path tracing shader compile returned "
                        << render::resultToString(result) << ": " << compileResult.diagnostics;
    EXPECT_TRUE(hasNativeComputeResourceInterface(compileResult.spirv, true))
        << "OpenPBR shader must use native heaps and a DR parameter root without physical storage-buffer pointers";
}

TEST(RHICPU, render_graph_gpu_driven_preview_shader_compile)
{
    const char* capabilities[] = {"spvMeshShadingEXT", "spvGroupNonUniformBallot"};
    struct Entry { const char* module; const char* entry; bool mesh; };
    constexpr Entry entries[] = {
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationTask", true},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationMesh", true},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationFragment", false},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetMeshMain", true},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetFragmentMain", false},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetCullResetMain", false},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetInstanceCullMain", false},
        {"Features/GPUDriven/GPUDrivenCulling", "gpuDrivenPreviewHzbMain", false},
        {"Features/VisibilityBuffer/VisibilityBufferComposite", "visibilityBufferCompositeVertexMain", false},
        {"Features/VisibilityBuffer/VisibilityBufferComposite", "visibilityBufferCompositeFragmentMain", false},
    };
    for (const auto& entry : entries) {
        for (const char* wave : {"0", "1"}) {
            const render::SlangMacroDefine define{"GPU_DRIVEN_AMPLIFICATION_WAVE_OPS", wave};
            render::ShaderCompileResult compiled;
            auto result = render::compileSlangShaderToSpirv({
                .moduleName = entry.module, .entryPointName = entry.entry,
                .searchPath = kShaderSearchPath,
                .capabilities = {entry.mesh ? capabilities : nullptr, entry.mesh ? 2u : 0u},
                .macroDefines = {&define, 1u},
            }, offlineCpuShaderCacheOptions(), compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
            ASSERT_TRUE(result && !compiled.spirv.empty())
                << entry.entry << " wave=" << wave << ": " << compiled.diagnostics;
        }
    }
}

TEST(RHICPU, render_graph_gpu_driven_streamasset_shader_compile)
{
    render::ShaderCompileResult meshCompile;
    const char* capabilities[] = {"spvMeshShadingEXT"};
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
        .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
        .entryPointName = "gpuDrivenStreamAssetMeshMain",
        .searchPath = kShaderSearchPath,
        .capabilities = {capabilities, static_cast<uint32_t>(std::size(capabilities))},
    }, offlineCpuShaderCacheOptions(), meshCompile.diagnostics).transform([&](auto value) { meshCompile = std::move(value); });
    ASSERT_TRUE(result) << "GPUDrivenStreamAsset mesh shader compile returned "
                        << render::resultToString(result) << ": " << meshCompile.diagnostics;
    ASSERT_FALSE(meshCompile.spirv.empty()) << "GPUDrivenStreamAsset mesh shader produced empty SPIR-V";

    render::ShaderCompileResult fragmentCompile;
    result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
        .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
        .entryPointName = "gpuDrivenStreamAssetFragmentMain",
        .searchPath = kShaderSearchPath,
    }, offlineCpuShaderCacheOptions(), fragmentCompile.diagnostics).transform([&](auto value) { fragmentCompile = std::move(value); });
    ASSERT_TRUE(result) << "GPUDrivenStreamAsset fragment shader compile returned "
                        << render::resultToString(result) << ": " << fragmentCompile.diagnostics;
    ASSERT_FALSE(fragmentCompile.spirv.empty()) << "GPUDrivenStreamAsset fragment shader produced empty SPIR-V";

    constexpr std::array<const char*, 6> kRasterEntryPoints{
        render::kMeshletStreamDeferredEntryPoint,
        render::kMeshletStreamCompositeVertexEntryPoint,
        render::kMeshletStreamCompositeFragmentEntryPoint,
        render::kMeshletStreamCullResetEntryPoint,
        render::kMeshletStreamInstanceCullEntryPoint,
        render::kMeshletStreamHZBEntryPoint,
    };
    for (const char* entryPoint : kRasterEntryPoints) {
        render::ShaderCompileResult rasterCompile;
        result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
            .entryPointName = entryPoint,
            .searchPath = kShaderSearchPath,
        }, offlineCpuShaderCacheOptions(), rasterCompile.diagnostics).transform([&](auto value) { rasterCompile = std::move(value); });
        ASSERT_TRUE(result) << "GPUDrivenStreamAsset shader compile returned "
                            << render::resultToString(result) << " for " << entryPoint << ": " << rasterCompile.diagnostics;
        ASSERT_FALSE(rasterCompile.spirv.empty())
            << "GPUDrivenStreamAsset shader produced empty SPIR-V for " << entryPoint;
    }

    for (const char* entryPoint : {
            "gpuDrivenStreamAssetApplyUpdatesMain",
            "gpuDrivenStreamAssetTraversalMain",
            "gpuDrivenStreamAssetBuildActiveMain"}) {
        render::ShaderCompileResult compile;
        result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
            .entryPointName = entryPoint,
            .searchPath = kShaderSearchPath,
        }, offlineCpuShaderCacheOptions(), compile.diagnostics).transform([&](auto value) { compile = std::move(value); });
        ASSERT_TRUE(result) << "GPUDrivenStreamAsset " << entryPoint << " compile returned "
                            << render::resultToString(result) << ": " << compile.diagnostics;
        ASSERT_FALSE(compile.spirv.empty()) << "GPUDrivenStreamAsset " << entryPoint << " produced empty SPIR-V";
    }
}

#if defined(METALLIC_HAS_RTXCR) && METALLIC_HAS_RTXCR
TEST(RHICPU, render_graph_rtxcr_material_shader_compile)
{
    const char* additionalSearchPaths[] = {METALLIC_RTXCR_SHADER_INCLUDE_DIR};
    render::ShaderCompileResult compileResult;
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
        .moduleName = "Features/Samples/RTXCRMaterialSample",
        .entryPointName = "rtxcrMaterialSampleMain",
        .searchPath = kShaderSearchPath,
        .additionalSearchPaths = {additionalSearchPaths, static_cast<uint32_t>(std::size(additionalSearchPaths))},
    }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    ASSERT_TRUE(result && !compileResult.spirv.empty())
        << "RTXCR material shader compile returned " << render::resultToString(result) << ": " << compileResult.diagnostics;
}
#endif

TEST(RHICPU, render_graph_rtxdi_shader_compile)
{
    const char* capabilities[] = {"spvRayQueryKHR"};
    const struct ShaderEntry {
        const char* moduleName;
        const char* entryPointName;
        bool rayQuery;
    } entries[] = {
        {"Features/Lighting/BuildReGIR", "buildReGIRMain", false},
        {"Features/Lighting/PrepareLightsPdf", "prepareLightsPdfMain", false},
        {"Features/ReSTIR/SceneRTXDI", "sceneRtxdiMain", true},
        {"Features/ReSTIR/RTXDIConfidence", "rtxdiConfidenceMain", false},
        {"Features/ReSTIR/RTXDIComposite", "rtxdiCompositeMain", false},
    };
    for (const ShaderEntry& entry : entries) {
        render::ShaderCompileResult compileResult;
        render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = entry.moduleName,
            .entryPointName = entry.entryPointName,
            .searchPath = kShaderSearchPath,
            .capabilities = {entry.rayQuery ? capabilities : nullptr,
                entry.rayQuery ? static_cast<uint32_t>(std::size(capabilities)) : 0u},
            .descriptorHeapMode = render::SlangDescriptorHeapMode::Native,
            .descriptorHeapStrides = kOfflineNativeShaderStrides,
        }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        ASSERT_TRUE(result) << "RTXDI shader compile returned " << render::resultToString(result)
                            << ": " << compileResult.diagnostics;
        EXPECT_TRUE(hasNativeComputeResourceInterface(compileResult.spirv, entry.rayQuery))
            << entry.moduleName << " retained a fixed descriptor binding or invalid compute resource ABI";
    }
}

TEST(RHICPU, render_graph_pathtracing_guides_shader_compile)
{
    const char* capabilities[] = {
        "spvRayQueryKHR",
        "SPV_NV_cluster_acceleration_structure",
        "spvRayTracingClusterAccelerationStructureNV",
    };
    const struct ShaderEntry {
        const char* moduleName;
        const char* entryPointName;
    } entries[] = {
        {"Features/PathTracing/ScenePathTraceGuides", "scenePathTraceGuidesMain"},
        {"Features/PathTracing/OpenPBRRayQueryPathTraceGuides", "openPbrRayQueryPathTraceGuidesMain"},
        {"Features/Debug/SceneMaterialVisualize", "sceneMaterialVisualizeMain"},
        {"Features/ReSTIR/SceneRTXDI", "sceneRtxdiMain"},
    };
    for (const ShaderEntry& entry : entries) {
        render::ShaderCompileResult compileResult;
        render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = entry.moduleName,
            .entryPointName = entry.entryPointName,
            .searchPath = kShaderSearchPath,
            .capabilities = capabilities,
            .descriptorHeapMode = render::SlangDescriptorHeapMode::Native,
            .descriptorHeapStrides = kOfflineNativeShaderStrides,
        }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        ASSERT_TRUE(result && !compileResult.spirv.empty())
            << "Path tracing guide shader compile failed for "
            << entry.moduleName << "." << entry.entryPointName << ": "
            << render::resultToString(result) << " " << compileResult.diagnostics;
        EXPECT_TRUE(hasNativeComputeResourceInterface(compileResult.spirv, true))
            << entry.moduleName << " must use native compute resources on the CLAS path";
        EXPECT_TRUE(spirvContainsExtension(compileResult.spirv, "SPV_NV_cluster_acceleration_structure") &&
            !spirvContainsExtension(compileResult.spirv, "SPV_KHR_ray_tracing_position_fetch"))
            << "guide shader must use CLAS page decoding without position fetch";
    }
}

TEST(RHICPU, render_graph_streamline_dlss_support_shader_compile)
{
    const char* entryPoints[] = {
        "streamlineDlssDepthVertexMain",
        "streamlineDlssDepthFragmentMain",
        "streamlineDlssAlphaMain",
    };
    for (const char* entryPoint : entryPoints) {
        render::ShaderCompileResult compileResult;
        render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = "Features/PostProcess/StreamlineDLSSSupport",
            .entryPointName = entryPoint,
            .searchPath = kShaderSearchPath,
        }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        ASSERT_TRUE(result) << "Streamline DLSS support shader compile returned "
                            << render::resultToString(result) << " for " << entryPoint << ": " << compileResult.diagnostics;
        ASSERT_FALSE(compileResult.spirv.empty())
            << "Streamline DLSS support shader produced empty SPIR-V for " << entryPoint;
    }
}

TEST(RHICPU, render_graph_scene_rayquery_cluster_shader_compile)
{
    const char* capabilities[] = {
        "spvRayQueryKHR",
        "SPV_NV_cluster_acceleration_structure",
        "spvRayTracingClusterAccelerationStructureNV",
    };
    const render::SlangMacroDefine macros[] = {
        render::SlangMacroDefine{
            .name = "SCENE_RAYQUERY_ENABLE_CLUSTER_ID",
            .value = "1",
        },
    };
    render::ShaderCompileResult compileResult;
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
        .moduleName = "Features/Debug/SceneRayQueryVisualize",
        .entryPointName = "sceneRayQueryVisualizeMain",
        .searchPath = kShaderSearchPath,
        .capabilities = {capabilities, static_cast<uint32_t>(std::size(capabilities))},
        .macroDefines = {macros, static_cast<uint32_t>(std::size(macros))},
    }, offlineCpuShaderCacheOptions(), compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    ASSERT_TRUE(result) << "Cluster ray-query shader compile returned "
                        << render::resultToString(result) << ": " << compileResult.diagnostics;
    ASSERT_TRUE(compileResult.spirv.size() >= 5 &&
        compileResult.spirv[0] == kSPIRVMagic &&
        compileResult.spirv[1] == kSPIRVVersion16)
        << "Cluster ray-query shader did not produce a SPIR-V 1.6 module";
    EXPECT_TRUE(spirvContainsCapability(compileResult.spirv, kSPIRVRayTracingClusterAccelerationStructureNv))
        << "Cluster ray-query shader omitted RayTracingClusterAccelerationStructureNV";
    EXPECT_TRUE(spirvContainsExtension(compileResult.spirv, "SPV_NV_cluster_acceleration_structure"))
        << "Cluster ray-query shader omitted SPV_NV_cluster_acceleration_structure";
    EXPECT_TRUE(spirvContainsOpcode(compileResult.spirv, kSPIRVOpRayQueryGetIntersectionClusterIdNv))
        << "Cluster ray-query shader omitted OpRayQueryGetIntersectionClusterIdNV";
}

TEST(RHICPU, shader_to_human_shader_compile)
{
    struct ShaderEntry {
        const char* module;
        const char* entry;
    };
    constexpr ShaderEntry entries[] = {
        {"Features/Debug/ShaderToHumanExample", "shaderToHumanExampleMain"},
        {"Features/Debug/ShaderToHumanExample", "shaderToHumanExampleFragmentMain"},
        {"Features/Debug/ShaderToHumanScatterExample", "shaderToHumanScatterExampleMain"},
    };
    for (const ShaderEntry& entry : entries) {
        render::ShaderCompileResult shader;
        const auto result = render::compileSlangShaderToSpirv({
            .moduleName = entry.module,
            .entryPointName = entry.entry,
            .searchPath = kShaderSearchPath,
        }, offlineCpuShaderCacheOptions(), shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        ASSERT_TRUE(result && !shader.spirv.empty()) << entry.entry << ": " << shader.diagnostics;
        for (const char* dependency : {"/Modules/ShaderToHuman.slang",
                "/ShaderToHuman/Font.slang", "/ShaderToHuman/Gather.slang",
                "/ShaderToHuman/Geometry.slang", "/ShaderToHuman/Scatter.slang"}) {
            EXPECT_EQ(std::count_if(shader.dependencies.begin(), shader.dependencies.end(),
                    [&](const std::string& path) { return path.ends_with(dependency); }), 1)
                << "Missing or duplicate module dependency: " << dependency;
        }
        EXPECT_FALSE(std::any_of(shader.dependencies.begin(), shader.dependencies.end(),
                [](const std::string& path) { return path.find("/ShaderToHuman/include/") != std::string::npos; }))
            << "Production module still depends on upstream HLSL";
    }
}

} // namespace
} // namespace metallic::tests
