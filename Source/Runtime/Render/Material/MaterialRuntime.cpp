#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Scene/Scene.h"
#include "Runtime/Material/MaterialValueIR.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <limits>
#include <algorithm>
#include <bit>
#include <cstring>

namespace metallic::render {
namespace {

#define MATERIAL_FIELD(name, type) MaterialParameterSchema{#name, MaterialParameterType::type, \
    offsetof(SceneMaterialData, name), sizeof(SceneMaterialData::name)}

constexpr std::array kParameters{
    MATERIAL_FIELD(baseColor, Float4), MATERIAL_FIELD(emissive, Float4),
    MATERIAL_FIELD(params, Float4), MATERIAL_FIELD(textureParams, Float4),
    MATERIAL_FIELD(glassParams, Float4), MATERIAL_FIELD(attenuationColor, Float4),
    MATERIAL_FIELD(diffuseTransmission, Float4), MATERIAL_FIELD(rtxcrHairBaseColor, Float4),
    MATERIAL_FIELD(rtxcrHairParams0, Float4), MATERIAL_FIELD(rtxcrHairParams1, Float4),
    MATERIAL_FIELD(rtxcrHairDiffuseTint, Float4), MATERIAL_FIELD(baseColorTexture, Texture),
    MATERIAL_FIELD(metallicRoughnessTexture, Texture), MATERIAL_FIELD(normalTexture, Texture),
    MATERIAL_FIELD(occlusionTexture, Texture), MATERIAL_FIELD(emissiveTexture, Texture),
    MATERIAL_FIELD(transmissionTexture, Texture), MATERIAL_FIELD(thicknessTexture, Texture),
    MATERIAL_FIELD(diffuseTransmissionTexture, Texture), MATERIAL_FIELD(diffuseTransmissionColorTexture, Texture),
    MATERIAL_FIELD(specular, Float4), MATERIAL_FIELD(specularTexture, Texture),
    MATERIAL_FIELD(specularColorTexture, Texture), MATERIAL_FIELD(terrainLayerBinding, UInt4),
};
#undef MATERIAL_FIELD

constexpr MaterialSchema kSchema{kSceneMaterialABI, sizeof(SceneMaterialData),
    alignof(SceneMaterialData), kParameters};
constexpr std::array kDefinitions{
    MaterialDefinition{MaterialProgramId::OpenPBRComposite, "OpenPBRComposite.Surface", MaterialDomain::Surface,
        1, {true, true, false, true},
        "Existing glTF mapping; sheen/coat and dispersion disabled; straight transmission shadows"},
    MaterialDefinition{MaterialProgramId::RTXCRChiang, "RTXCRChiang.DOTS", MaterialDomain::Fiber,
        2, {true, false, false, false},
        "Native Slang; projected radiance scattering; DOTS triangle interaction; approximate environment-light MIS PDF"},
    MaterialDefinition{MaterialProgramId::SingleSlab, "Slab.Single", MaterialDomain::Surface,
        1, {true, true, true, true}, "One-sided Slab with diffuse, anisotropic GGX, fuzz and tangent-space normal, reflection only"},
    MaterialDefinition{MaterialProgramId::DualSlab, "Slab.Dual", MaterialDomain::Surface,
        1, {true, true, true, true}, "Mix/Layer with two normal bases or one dielectric coat on diffuse, no multiple inter-layer scattering"},
    MaterialDefinition{MaterialProgramId::RTXCRFarField, "RTXCRFarField.DOTS", MaterialDomain::Fiber,
        1, {true, false, false, false},
        "Native Slang; projected Far Field BCSDF (d'Eon 2022) with diffuse extension and selectable absorption model; approximate environment-light MIS PDF"},
};

constexpr MaterialProgram makeProgram(const MaterialDefinition& definition)
{
    uint64_t key = 14695981039346656037ull;
    for (uint64_t component : {uint64_t(definition.id), uint64_t(definition.domain),
             uint64_t(definition.implementationRevision), kSchema.abi,
             uint64_t(kSchema.byteSize), uint64_t(kSchema.alignment)}) {
        for (uint32_t byte = 0; byte < 8; ++byte) {
            key = (key ^ ((component >> (byte * 8)) & 255u)) * 1099511628211ull;
        }
    }
    return {&definition, &kSchema, {.definitionHash = key, .domain = definition.domain}};
}

constexpr std::array kPrograms{
    makeProgram(kDefinitions[0]),
    makeProgram(kDefinitions[1]),
    makeProgram(kDefinitions[2]),
    makeProgram(kDefinitions[3]),
    makeProgram(kDefinitions[4]),
};
std::atomic<uint64_t> nextGeneration{1};

} // namespace

std::span<const MaterialProgram> builtinMaterialPrograms()
{
    return kPrograms;
}

const MaterialProgram* findMaterialProgram(MaterialProgramId id)
{
    for (const auto& program : kPrograms) {
        if (program.definition->id == id) { return &program; }
    }
    return nullptr;
}

MaterialProgramId sceneMaterialProgramId(const SceneMaterialData& parameters)
{
    if (parameters.rtxcrHairBaseColor[3] > 1.5f) {
        return MaterialProgramId::RTXCRFarField;
    }
    return parameters.rtxcrHairBaseColor[3] > 0.5f
        ? MaterialProgramId::RTXCRChiang : MaterialProgramId::OpenPBRComposite;
}

const MaterialProgram* findMaterialProgram(std::string_view implementation)
{
    for (const auto& program : builtinMaterialPrograms()) {
        if (program.definition->name == implementation) { return &program; }
    }
    return nullptr;
}

bool validateMaterialSchema(const MaterialSchema& schema, std::string& diagnostics)
{
    diagnostics.clear();
    if (schema.abi == 0 || schema.byteSize == 0 || !std::has_single_bit(schema.alignment) ||
        schema.alignment < 4 || schema.byteSize % schema.alignment != 0) {
        diagnostics = "Invalid material layout size, alignment or ABI.";
        return false;
    }
    for (size_t i = 0; i < schema.parameters.size(); ++i) {
        const auto& field = schema.parameters[i];
        uint32_t size = 0;
        switch (field.type) {
        case MaterialParameterType::Float4:
        case MaterialParameterType::UInt4: size = 16; break;
        case MaterialParameterType::Texture: size = sizeof(SceneMaterialData::TextureInfo); break;
        case MaterialParameterType::Float:
        case MaterialParameterType::UInt: size = 4; break;
        }
        if (field.id.empty() || size == 0 || field.size != size || field.offset % 4 != 0 ||
            field.offset > schema.byteSize || field.size > schema.byteSize - field.offset) {
            diagnostics = "Invalid material field: " + std::string(field.id);
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            const auto& other = schema.parameters[j];
            if (field.id == other.id ||
                (field.offset < other.offset + other.size && other.offset < field.offset + field.size)) {
                diagnostics = "Duplicate or overlapping material field: " + std::string(field.id);
                return false;
            }
        }
    }
    return true;
}

bool migrateMaterialParameters(const MaterialSchema& source, std::span<const std::byte> values,
    const MaterialSchema& destination, std::span<const std::byte> defaults,
    std::vector<std::byte>& migrated, std::string& diagnostics)
{
    if (!validateMaterialSchema(source, diagnostics) || !validateMaterialSchema(destination, diagnostics)) { return false; }
    if (values.size() != source.byteSize || defaults.size() != destination.byteSize) {
        diagnostics = "Material parameter byte count does not match schema.";
        return false;
    }
    std::vector<std::byte> candidate(defaults.begin(), defaults.end());
    for (const auto& field : destination.parameters) {
        auto previous = std::find_if(source.parameters.begin(), source.parameters.end(),
            [&](const auto& value) { return value.id == field.id; });
        if (previous == source.parameters.end() || previous->type != field.type || previous->size != field.size) {
            diagnostics += "Defaulted material parameter '" + std::string(field.id) + "' (missing or changed type).\n";
            continue;
        }
        std::memcpy(candidate.data() + field.offset, values.data() + previous->offset, field.size);
    }
    migrated = std::move(candidate);
    return true;
}

std::shared_ptr<const MaterialGeneration> MaterialGeneration::create(
    const MaterialSchema& source, std::span<const std::byte> parameters,
    uint64_t sourceRevision, std::string& diagnostics)
{
    if (!validateMaterialSchema(source, diagnostics)) { return {}; }
    if (parameters.empty() || parameters.size() % source.byteSize != 0 ||
        parameters.size() / source.byteSize > UINT32_MAX) {
        diagnostics = "Material parameter array has an invalid stride or count.";
        return {};
    }
    const SceneMaterialData defaults;
    std::vector<SceneMaterialData> lowered(parameters.size() / source.byteSize);
    std::string warnings;
    for (size_t index = 0; index < lowered.size(); ++index) {
        std::vector<std::byte> migrated;
        if (!migrateMaterialParameters(source, parameters.subspan(index * source.byteSize, source.byteSize),
                kSchema, std::as_bytes(std::span(&defaults, 1)), migrated, diagnostics)) { return {}; }
        // One layout diagnostic rather than repeating it per instance.
        if (index == 0) { warnings = diagnostics; }
        std::memcpy(&lowered[index], migrated.data(), sizeof(SceneMaterialData));
    }
    auto generation = create(lowered, sourceRevision, diagnostics);
    if (generation) { diagnostics = std::move(warnings); }
    return generation;
}

bool MaterialGeneration::supports(MaterialEvaluationTarget target, std::string& diagnostics) const
{
    diagnostics.clear();
    for (const auto& instance : instances_) {
        const auto& definition = *instance.program->definition;
        const bool supported = target == MaterialEvaluationTarget::StrandVisibility
            ? definition.domain == MaterialDomain::Fiber
            : target == MaterialEvaluationTarget::VisibilityBuffer
            ? definition.capabilities.visibilityBuffer
            : definition.capabilities.rayHit && (definition.domain != MaterialDomain::Fiber ||
                target == MaterialEvaluationTarget::RayHitWithFiber);
        if (!supported) {
            diagnostics = "Material " + std::to_string(instance.parameterIndex) + " (" +
                std::string(definition.name) + ") does not support this execution target.";
            return false;
        }
    }
    return true;
}

std::shared_ptr<const MaterialGeneration> MaterialGeneration::create(
    std::span<const SceneMaterialData> parameters,
    uint64_t sourceRevision,
    std::string& diagnostics, std::span<const scene::RenderMaterial> authored)
{
    diagnostics.clear();
    if (!validateMaterialSchema(kSchema, diagnostics)) { return {}; }
    if (parameters.empty() || parameters.size() > std::numeric_limits<uint32_t>::max()) {
        diagnostics = "Material generation requires a nonempty, uint32-indexable parameter array.";
        return {};
    }
    if (!authored.empty() && authored.size() != parameters.size()) {
        diagnostics = "Feature source and parameter snapshot sizes differ.";
        return {};
    }
    auto candidate = std::make_shared<MaterialGeneration>();
    candidate->sourceRevision_ = sourceRevision;
    candidate->parameters_.assign(parameters.begin(), parameters.end());
    candidate->instances_.reserve(parameters.size());
    std::array<bool, kPrograms.size()> used{};
    for (uint32_t index = 0; index < parameters.size(); ++index) {
        auto& payload = candidate->parameters_[index];
        auto id = sceneMaterialProgramId(payload);
        const float encoded = payload.textureParams[2];
        const auto sourceId = id;
        if (!authored.empty() && !authored[index].valueProgram.empty()) {
            try {
                const auto ir = MaterialValueIR::parse(authored[index].valueProgram);
                if (ir.closure()) {
                    if (id == MaterialProgramId::RTXCRChiang || id == MaterialProgramId::RTXCRFarField) {
                        diagnostics = "Fiber cannot contain Surface Closure IR";
                        return {};
                    }
                    id = lowerMaterialClosure(*ir.closure()).family == MaterialClosureFamily::SingleSlabClosure
                        ? MaterialProgramId::SingleSlab : MaterialProgramId::DualSlab;
                }
            } catch (const std::exception& error) { diagnostics = error.what(); return {}; }
        }
        if (!std::isfinite(payload.rtxcrHairBaseColor[3]) ||
            (encoded != 0.0f && encoded != static_cast<float>(sourceId) && encoded != static_cast<float>(id))) {
            diagnostics = "Material " + std::to_string(index) + " has an incompatible program identity.";
            return {};
        }
        const auto* program = findMaterialProgram(id);
        payload.textureParams[2] = static_cast<float>(id);
        candidate->instances_.push_back({program, index});
        scene::RenderMaterial semantic;
        if (!authored.empty()) { semantic = authored[index]; }
        // Use the actual uploaded texture presence, while policy
        // and structural source travel with this same immutable scene revision.
        semantic.metallicFactor = payload.params[0];
        semantic.transmissionFactor = payload.glassParams[0];
        semantic.alphaMode = payload.textureParams[3] > 1.5f ? "BLEND" : payload.textureParams[3] > 0.5f ? "MASK" : "OPAQUE";
        semantic.doubleSided = payload.params[3] > 0.5f;
        semantic.rtxcrHair = id == MaterialProgramId::RTXCRChiang || id == MaterialProgramId::RTXCRFarField;
        semantic.rtxcrHairFarField = id == MaterialProgramId::RTXCRFarField;
        semantic.metallicRoughnessTexture.textureIndex = payload.metallicRoughnessTexture.textureIndex != UINT32_MAX ? 0 : -1;
        if (!material::validFeaturePolicies(semantic.featurePolicies)) {
            diagnostics = "Invalid material feature policy.";
            return {};
        }
        candidate->features_.push_back(material::resolveMaterialFeatures(semantic));
        used[static_cast<uint32_t>(id) - 1] = true;
    }
    for (bool value : used) { candidate->programCount_ += value ? 1u : 0u; }
    candidate->serial_ = nextGeneration.fetch_add(1, std::memory_order_relaxed);
    candidate->classificationSerial_ = candidate->serial_;
    return candidate;
}

std::shared_ptr<const MaterialGeneration> MaterialGeneration::withUpdatedParameters(
    std::span<const SceneMaterialData> parameters, uint64_t sourceRevision,
    std::span<const scene::RenderMaterial> authored) const
{
    // Reuse the lowered closure IDs. Earlier frames can still hold the old payload.
    assert(parameters.size() == parameters_.size());
    assert(authored.size() == parameters.size());
    auto next = std::make_shared<MaterialGeneration>(*this);
    next->sourceRevision_ = sourceRevision;
    next->serial_ = nextGeneration.fetch_add(1, std::memory_order_relaxed);
    for (size_t i = 0; i < parameters.size(); ++i) {
        const auto& old = parameters_[i];
        auto& dst = next->parameters_[i];
        dst = parameters[i];
        dst.textureParams[2] = old.textureParams[2];
        // Only crossing a lobe boundary can select another precompiled class.
        // Track the culling signature independently of the shading bin.
        if ((old.params[0] <= 0) != (dst.params[0] <= 0) ||
            (old.params[0] >= 1) != (dst.params[0] >= 1) ||
            (old.glassParams[0] > 0) != (dst.glassParams[0] > 0) || old.params[3] != dst.params[3]) {
            auto semantic = authored[i];
            semantic.metallicRoughnessTexture.textureIndex = dst.metallicRoughnessTexture.textureIndex != UINT32_MAX ? 0 : -1;
            auto& features = next->features_[i];
            features = material::resolveMaterialFeatures(semantic);
            if (features.surfaceProgram != features_[i].surfaceProgram) {
                next->classificationSerial_ = next->serial_;
            }
        }
    }
    return next;
}

MaterialBindingGeneration::MaterialBindingGeneration(
    std::shared_ptr<const MaterialGeneration> generation, std::unique_ptr<Buffer> buffer,
    std::shared_ptr<const MaterialValueProgramSet> values, std::shared_ptr<Buffer> valueBuffer)
    : generation_(std::move(generation)), buffer_(std::move(buffer)),
      values_(std::move(values)), valueBuffer_(std::move(valueBuffer))
{
    hasFiberMaterials_ = std::any_of(generation_->parameters().begin(), generation_->parameters().end(),
        [](const SceneMaterialData& material) {
            return material.textureParams[2] == static_cast<float>(MaterialProgramId::RTXCRChiang) ||
                material.textureParams[2] == static_cast<float>(MaterialProgramId::RTXCRFarField);
        });
    hasAlphaCoverage_ = (values_ && values_->coverageProgramCount() != 0u) ||
        std::any_of(generation_->parameters().begin(), generation_->parameters().end(),
            [](const SceneMaterialData& material) {
                return material.textureParams[3] != 0.0f;
            });
    strictlyOpaqueSurface_ = !hasAlphaCoverage_ &&
        std::all_of(generation_->parameters().begin(), generation_->parameters().end(),
            [](const SceneMaterialData& material) {
                return material.glassParams[0] == 0.0f && material.diffuseTransmission[3] == 0.0f;
            });
    // An authored Slab can have no separate value program. The immutable
    // generation counts distinct definitions across all instances, so checking
    // the first is sufficient only for a single-program generation.
    const bool onlyOpenPBR = generation_->programCount() == 1u &&
        generation_->instances().front().program->definition->id == MaterialProgramId::OpenPBRComposite;
    strictlyOpaqueShadows_ = onlyOpenPBR && strictlyOpaqueSurface_ &&
        (!values_ || values_->programCount() == 0u);
}

} // namespace metallic::render
