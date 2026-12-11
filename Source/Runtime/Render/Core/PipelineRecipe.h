#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"
#include "Runtime/Render/GAPI/ShaderSpecialization.h"

#include <filesystem>
#include <string>
#include <vector>

namespace metallic::render {

enum class PipelineRecipeType : uint8_t { Compute, Graphics, RayTracing };

struct PipelineRecipeShader {
    std::vector<uint32_t> spirv;
    std::vector<ShaderSpecializationConstant> specializationConstants;
    std::string moduleName;
    std::string sourceEntryPoint;
    std::string debugMode;
    std::string descriptorHeapMode;
    std::string entryPoint = "main";
    uint64_t inputSpirvHash = 0;
    std::string optimizationLevel;
    std::string spirvPostprocess = "none";
    std::string spirvPostprocessToolVersion;
    // Identical bytecode can have several source producers. Concrete metadata
    // remains one candidate and must not be treated as unique provenance.
    bool sourceIdentityAmbiguous = false;
};

// Exported device configuration allows replay to preserve feature-dependent
// SPIR-V rewriting. These are enabled source-device features, not deductions
// from the shader's filename or fabricated render-pass state.
struct PipelineRecipeDevice {
    DeviceCapabilities capabilities;
    std::string deviceName;
    std::string driverName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t driverVersion = 0;
    uint32_t apiVersion = 0;
    std::string pipelineCacheUUID;
    bool validationEnabled = false;
    bool synchronizationValidationEnabled = false;
};

// Owns input bytecode and every currently exposed RHI PSO state. The cache
// handle is intentionally supplied by the experiment when reconstructing.
// Backend implicit state is identified by expectedPsoHash; changes to that
// state's contract require a schema version bump.
struct PipelineRecipe {
    PipelineRecipeType type = PipelineRecipeType::Compute;
    uint64_t expectedPsoHash = 0;
    std::string cacheGroup;
    PipelineRecipeDevice sourceDevice;
    PipelineRecipeShader computeShader;
    PipelineRecipeShader vertexShader;
    PipelineRecipeShader taskShader;
    PipelineRecipeShader meshShader;
    PipelineRecipeShader fragmentShader;
    PipelineRecipeShader rayGenerationShader;
    PipelineRecipeShader missShader;
    PipelineRecipeShader closestHitShader;
    PipelineRecipeShader anyHitShader;
    uint32_t maxRecursionDepth = 1;
    bool clusterAccelerationStructure = true;
    bool enableInvocationReorder = false;
    uint32_t taskRequiredSubgroupSize = 0;
    bool taskRequireFullSubgroups = false;
    std::array<Format, kMaxGraphicsColorAttachments> colorFormats{};
    uint32_t colorAttachmentCount = 0;
    Format depthStencilFormat = Format::Unknown;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    RasterizationState rasterization;
    DepthStencilState depthStencil;
    ColorBlendState colorBlend;
    bool usesBindlessHeap = false;
    bool indirectBindable = false;
    uint32_t bindlessUserPushDataSize = 0;
    bool disableOptimization = false;
    ComputePipelineBackend computeBackend = ComputePipelineBackend::Pipeline;

    ComputePipelineDesc computeDesc(ShaderModule* module, PipelineCache* cache = nullptr) const;
    GraphicsPipelineDesc graphicsDesc(ShaderModule* vertex, ShaderModule* task,
        ShaderModule* mesh, ShaderModule* fragment, PipelineCache* cache = nullptr) const;
    RayTracingPipelineDesc rayTracingDesc(ShaderModule* rayGeneration, ShaderModule* miss,
        ShaderModule* closestHit, ShaderModule* anyHit, PipelineCache* cache = nullptr) const;
};

// A manifest and content-addressed sibling .spv files form one portable recipe.
// Import validates schema, required state, SPIR-V size and input-content hashes.
[[nodiscard]] Result<PipelineRecipe> readPipelineRecipe(const std::filesystem::path& path, std::string& log);
[[nodiscard]] Result<> writePipelineRecipe(const PipelineRecipe& recipe, const std::filesystem::path& path, std::string& log);

} // namespace metallic::render
