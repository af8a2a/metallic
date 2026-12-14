#pragma once
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Material/MaterialValueIR.h"
#include "Runtime/Scene/Scene.h"
#include <filesystem>
#include <span>

namespace metallic::scene { class SceneDocument; }

namespace metallic::material {

struct MaterialGraphNodeDesc
{
    std::string kind;
    std::vector<std::string> inputs;
    bool surface = false;
};

struct CompiledMaterialFrontend
{
    MaterialDefinition definition;
    nlohmann::json reflection;
    uint64_t signature = 0; // Canonical IR identity; executable keys also include target/ABI.
};

struct MaterialPropertiesSnapshot
{
    int32_t materialIndex = -1;
    scene::RenderMaterial properties;
};

struct MaterialBatchApplyTransaction
{
    std::vector<MaterialPropertiesSnapshot> before;
    std::vector<MaterialPropertiesSnapshot> after;
};

struct SceneMaterialBatchEntryResult
{
    uint32_t materialIndex = 0;
    std::string materialName;
    std::string stem;
    std::filesystem::path definitionPath;
    std::filesystem::path instancePath;
    std::filesystem::path reflectionPath;
    uint64_t signature = 0;
    nlohmann::json reflection;
};

struct SceneMaterialBatchCompileResult
{
    std::filesystem::path inputPath;
    std::filesystem::path outputDirectory;
    std::filesystem::path manifestPath;
    std::vector<SceneMaterialBatchEntryResult> materials;
};

const std::vector<MaterialGraphNodeDesc>& materialGraphNodes();
nlohmann::json makeMaterialGraphNode(std::string_view kind, uint32_t id);
nlohmann::json defaultMaterialGraph(bool slab = false);
// Transactional frontends. Graph positions, labels and parameter defaults are not code identity.
bool compileMaterialGraph(const nlohmann::json& graph, CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile = {});
// Read-only Slang SDK expression profile, not arbitrary Slang modules. Unsupported syntax fails closed.
bool compileSlangMaterial(std::string_view source, const nlohmann::json& parameterDefaults,
    CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile = {});

// Builds the updated RenderMaterial produced by applying `compiled` to `base`.
// Validates lit Surface compatibility and value parameters without mutating `base`.
bool buildAppliedMaterialProperties(
    const scene::RenderMaterial& base,
    const CompiledMaterialFrontend& compiled,
    scene::RenderMaterial& outMaterial,
    std::string& error);

// Atomically applies `compiled` to all target material indices in `document`.
// Validates every target index, compatibility, and the scene-wide 64-program budget
// before mutating `document`; populates `transaction` for atomic undo/redo.
bool applyCompiledMaterialToScene(
    scene::SceneDocument& document,
    std::span<const int32_t> materialIndices,
    const CompiledMaterialFrontend& compiled,
    MaterialBatchApplyTransaction& transaction,
    std::string& error);

bool applyMaterialBatchSnapshots(
    scene::SceneDocument& document,
    std::span<const MaterialPropertiesSnapshot> snapshots,
    std::string& error);

bool undoMaterialBatchApply(
    scene::SceneDocument& document,
    const MaterialBatchApplyTransaction& transaction,
    std::string& error);

bool redoMaterialBatchApply(
    scene::SceneDocument& document,
    const MaterialBatchApplyTransaction& transaction,
    std::string& error);

// Compiles all materials in a scene (.metallic_scene.json, .gltf, .glb) or a
// multi-material batch manifest JSON and atomically exports per-material
// .materialdef, .material, .reflection.json, and SceneMaterials.manifest.json.
// On error, writes zero output files and pinpoints the failing material.
bool compileSceneMaterialsBatch(
    const std::filesystem::path& inputPath,
    const std::filesystem::path& outputDirectory,
    SceneMaterialBatchCompileResult& result,
    std::string& error,
    const render::RealtimeBackendProfile& profile = {});

} // namespace metallic::material
