#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "Runtime/Material/MaterialClosureIR.h"

namespace metallic::scene { struct RenderMaterial; }

namespace metallic::render {

inline constexpr uint32_t kMaxMaterialValuePrograms = 4096;
inline constexpr size_t kMaxMaterialValueSourceBytes = 16384;

inline constexpr uint32_t kMaterialValueLobeCoat = 1u << 0u;
inline constexpr uint32_t kMaterialValueLobeFuzz = 1u << 1u;
inline constexpr uint32_t kMaterialValueLobeSubsurface = 1u << 2u;
inline constexpr uint32_t kMaterialValueLobeAnisotropy = 1u << 3u;
inline constexpr uint32_t kMaterialValueLobeDiffuseRoughness = 1u << 4u;
inline constexpr uint32_t kMaterialValueLobeNormal = 1u << 5u;
inline constexpr uint32_t kMaterialValueLobeCoatNormal = 1u << 6u;
inline constexpr uint32_t kMaterialValueLobeVolumeColor = 1u << 7u;
inline constexpr uint32_t kMaterialValueLobeCustomLayersMask =
    kMaterialValueLobeCoat | kMaterialValueLobeFuzz | kMaterialValueLobeCoatNormal;
inline constexpr uint32_t kMaterialValueInputViewDirectionTS = 1u << 7u;

// Separate from scene transport data. Program zero preserves its inputs.
struct alignas(16) MaterialValueInstance
{
    uint32_t programId = 0;
    uint32_t coverageOffset = 0; // Coverage program ID; historical field name preserves the header ABI.
    uint32_t coverageCount = 0; // Live IR node count; zero means no custom Coverage.
    uint32_t coverageFlags = 0; // bit 0: requires base-color texture alpha.
    std::array<float, 64> parameters{}; // 16 x float4 parameter slots (0..15).
    std::array<uint32_t, 8> customTextureIndices{
        UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
        UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    std::array<uint32_t, 8> customTextureFlags{};
};
static_assert(sizeof(MaterialValueInstance) == 336);
static_assert(offsetof(MaterialValueInstance, parameters) == 16);
static_assert(offsetof(MaterialValueInstance, customTextureIndices) == 272);
static_assert(offsetof(MaterialValueInstance, customTextureFlags) == 304);

struct MaterialValueManifest
{
    uint32_t programId = 0;
    uint32_t parameterMask = 0;
    // Inputs: position, geometry normal, UV, baseColor, metallic, roughness, emissive.
    uint32_t inputMask = 0;
    // Outputs: baseColor, metallic, roughness, emissive, OpenPBR surface/volume inputs.
    uint32_t outputMask = 0;
    uint32_t expressionNodes = 0;
    uint32_t textureMask = 0, footprintMask = 0, featureMask = 0;
    uint32_t lobeFeatureMask = 0; // Bitmask of kMaterialValueLobe* outputs written by this program.
    uint64_t irHash = 0;
    uint64_t programKey = 0; // Standalone per-program dispatch hash; invariant to scene programId/other materials.
    MaterialClosureFamily closureFamily = MaterialClosureFamily::OpenPBRCompositeClosure;
    MaterialClosureComplexity closureComplexity;
    // Surface slice only; Coverage has independent resource requirements/code.
};

// Closed, read-only expression language. Surface outputs use static Slang
// dispatch; Coverage has an independent generated module and executable key.
class MaterialValueProgramSet final
{
public:
    static std::shared_ptr<const MaterialValueProgramSet> create(
        std::span<const scene::RenderMaterial> materials, std::string& diagnostics,
        std::span<const uint32_t> textureIndexMap = {},
        std::span<const uint32_t> textureFormatFlags = {});
    // Only for edits which preserve the compiled graph, coverage and texture layout.
    // A change to a float4 slot produces a new instance block sharing the same code.
    static std::shared_ptr<const MaterialValueProgramSet> updateParameters(
        const std::shared_ptr<const MaterialValueProgramSet>& previous,
        std::span<const scene::RenderMaterial> materials, std::string& diagnostics);
    uint32_t programCount() const { return programCount_; }
    uint32_t openPBRValueProgramCount() const { return openPBRValueProgramCount_; }
    uint32_t coverageProgramCount() const { return coverageProgramCount_; }
    std::span<const std::byte> inputBytes() const { return std::as_bytes(instances()); }
    uint64_t key() const { return key_; }
    uint64_t openPBRValueKey() const { return openPBRValueKey_; }
    const std::string& source() const { return code_->source; }
    uint64_t coverageKey() const { return coverageKey_; }
    const std::string& coverageSource() const { return code_->coverageSource; }
    std::span<const MaterialValueInstance> instances() const { return instances_; }
    std::span<const MaterialValueManifest> manifests() const { return code_->manifests; }
    const std::string& programSource(uint32_t programId) const { return code_->programSources.at(programId - 1); }
    // Materialize only validated generated code. Detect key collisions/corruption.
    bool writeInclude(const std::filesystem::path& root, std::filesystem::path& directory,
        std::string& diagnostics) const;
    bool writeProgramInclude(const std::filesystem::path& root, uint32_t programId,
        std::filesystem::path& directory, std::string& diagnostics) const;
    bool writeCoverageInclude(const std::filesystem::path& root, std::filesystem::path& directory,
        std::string& diagnostics) const;
private:
    uint32_t programCount_ = 0;
    uint32_t openPBRValueProgramCount_ = 0;
    uint32_t coverageProgramCount_ = 0;
    uint64_t key_ = 0;
    uint64_t openPBRValueKey_ = 0;
    uint64_t coverageKey_ = 0;
    struct GeneratedCode {
        std::string source;
        std::string coverageSource;
        std::vector<std::string> programSources;
        std::vector<MaterialValueManifest> manifests;
    };
    std::shared_ptr<const GeneratedCode> code_;
    std::vector<MaterialValueInstance> instances_;
};

} // namespace metallic::render
