#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Material/MaterialCoverageProgram.h"
#include "Runtime/Scene/scene.h"

#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <cstring>

namespace metallic::render {
namespace {
using Json = nlohmann::json;

void require(bool condition, const char* message)
{
    if (!condition) { throw std::runtime_error(message); }
}

std::string emitProgram(const MaterialValueIR& ir, uint32_t id, MaterialValueManifest& manifest)
{
    manifest.programId = id;
    manifest.parameterMask = ir.usage().parameterMask;
    manifest.inputMask = ir.usage().inputMask;
    manifest.textureMask = ir.usage().textureMask;
    manifest.footprintMask = ir.usage().footprintMask;
    manifest.featureMask = ir.usage().features;
    manifest.irHash = ir.hash();
    manifest.expressionNodes = static_cast<uint32_t>(ir.nodes().size());
    std::string statements;
    for (size_t index = 0; index < ir.nodes().size(); ++index) {
        const auto& node = ir.nodes()[index];
        const auto operand = [&](uint32_t i) { return "v" + std::to_string(node.operands[i]); };
        const auto a = operand(0), b = operand(1), c = operand(2);
        std::string value;
        switch (node.op) {
        case MaterialValueOp::Constant:
            value = "float4(";
            for (uint32_t i = 0; i < 4; ++i) { value += (i ? "," : "") + Json(node.constant[i]).dump(); }
            value += ")"; break;
        case MaterialValueOp::Parameter: value = "instance.parameters[" + std::to_string(node.index) + "]"; break;
        case MaterialValueOp::Position: value = "float4(position,0.0)"; break;
        case MaterialValueOp::GeometryNormal: value = "float4(geometryNormal,0.0)"; break;
        case MaterialValueOp::UV: value = "float4(uv,0.0,0.0)"; break;
        case MaterialValueOp::BaseColor: value = "float4(Metallic.WorkingColor::toLinearRec709(material.baseColor.rgb),material.baseColor.a)"; break;
        case MaterialValueOp::Metallic: value = "float4(material.params.x)"; break;
        case MaterialValueOp::Roughness: value = "float4(material.params.y)"; break;
        case MaterialValueOp::Emissive: value = "float4(Metallic.WorkingColor::toLinearRec709(material.emissive.rgb),material.emissive.a)"; break;
        case MaterialValueOp::Add: value = a + "+" + b; break;
        case MaterialValueOp::Multiply: value = a + "*" + b; break;
        case MaterialValueOp::Dot: value = "float4(dot(" + a + "," + b + "))"; break;
        case MaterialValueOp::Lerp: value = "lerp(" + a + "," + b + ",saturate(" + c + "))"; break;
        case MaterialValueOp::Sin: value = "sin(" + a + ")"; break;
        case MaterialValueOp::Fract: value = "frac(" + a + ")"; break;
        case MaterialValueOp::Abs: value = "abs(" + a + ")"; break;
        case MaterialValueOp::Saturate: value = "saturate(" + a + ")"; break;
        case MaterialValueOp::Clamp: value = "min(max(" + a + "," + b + ")," + c + ")"; break;
        case MaterialValueOp::Normalize: value = "materialValueNormalize(" + a + ")"; break;
        case MaterialValueOp::NormalMap: value = "materialValueNormalize(" + a + "*2.0-1.0)"; break;
        case MaterialValueOp::UVTransform: value = "float4(dot("+a+".xy,"+b+".xy)+"+b+".z,dot("+a+".xy,"+c+".xy)+"+c+".z,0,0)"; break;
        case MaterialValueOp::Swizzle:
            value = a + ".";
            for (uint32_t i = 0; i < 4; ++i) { value += "xyzw"[(node.index >> (2*i)) & 3]; }
            break;
        case MaterialValueOp::Select: value = "(" + a + ".x>0.0?" + b + ":" + c + ")"; break;
        case MaterialValueOp::TextureSample:
        case MaterialValueOp::TextureSampleLinear:
            value = "sampleMaterialValueTexture(instance,materialValueParameters(material)," + std::to_string(node.index) + "u," + a + ".xy," +
                std::to_string(static_cast<uint32_t>(node.footprint)) + "u," + b + "," +
                (node.operandCount == 3 ? c : "float4(0)") + ",textureContext," +
                (node.op == MaterialValueOp::TextureSampleLinear ? "true" : "false") + ")"; break;
        default: throw std::runtime_error("Surface IR cannot consume Coverage alpha input");
        }
        // Preserve authored input semantics; bound arithmetic intermediates.
        if (node.operandCount) { value = "clamp(" + value + ",-1e6,1e6)"; }
        statements += "    float4 v" + std::to_string(index) + " = " + value + ";\n";
    }
    for (const auto& [key, root] : ir.outputs()) {
        const auto value = "v" + std::to_string(root);
        // IR arithmetic stays in its authored Rec.709 basis. Material bounds
        // apply after returning to working RGB so native AP1 colors survive.
        if (key == "baseColor" || key == "surfaceBaseColor") { statements += "    result.baseColor.rgb = saturate(Metallic.WorkingColor::fromLinearRec709(" + value + ".rgb));\n"; manifest.outputMask |= 1; }
        if (key == "metallic" || key == "surfaceMetallic") { statements += "    result.params.x = saturate(" + value + ".x);\n"; manifest.outputMask |= 2; }
        if (key == "roughness" || key == "surfaceRoughness") { statements += "    result.params.y = saturate(" + value + ".x);\n"; manifest.outputMask |= 4; }
        if (key == "emissive" || key == "surfaceEmission") { statements += std::string("    result.") + (ir.closure() ? "emission" : "emissive.rgb") + " = clamp(Metallic.WorkingColor::fromLinearRec709(" + value + ".rgb),0.0,1e6);\n"; manifest.outputMask |= 8; }
        const uint32_t overrideBit = key == "surfaceBaseColor" ? 1 : key == "surfaceMetallic" ? 2 :
            key == "surfaceRoughness" ? 4 : key == "surfaceEmission" ? 8 : 0;
        if (overrideBit) { statements += "    surface.overrideMask |= " + std::to_string(overrideBit) + "u;\n"; }
        if (key == "normalTS") {
            statements += "    surface.normalTS = " + value + ".xyz; surface.hasNormal = true;\n";
            manifest.outputMask |= 16;
        }
        if (key == "coatWeight" || key == "coatRoughness" || key == "fuzzWeight" ||
            key == "fuzzRoughness" || key == "specularAnisotropy") {
            statements += "    surface." + key + " = saturate(" + value + ".x);\n";
            manifest.outputMask |= 16;
        }
        if (key == "coatIOR") {
            statements += "    surface.coatIOR = clamp(" + value + ".x,1.0,3.0);\n";
            manifest.outputMask |= 16;
        }
        if (key == "fuzzColor" || key == "attenuationColor") {
            statements += std::string("    ") + (key == "fuzzColor" ? "surface.fuzzColor" : "result.attenuationColor.rgb") +
                " = saturate(Metallic.WorkingColor::fromLinearRec709(" + value + ".rgb));\n";
            manifest.outputMask |= 16;
            if (key == "attenuationColor") { statements += "    surface.volumeColor = true;\n"; }
        }
        if (key == "anisotropyTangent") {
            statements += "    surface.anisotropyTangent = " + value + ".xy * 2.0 - 1.0;\n";
            manifest.outputMask |= 16;
        }
    }
    if (ir.closure()) {
        const auto lowered = lowerMaterialClosure(*ir.closure());
        manifest.closureFamily = lowered.family;
        manifest.closureComplexity = lowered.complexity;
        const auto nodes = ir.closure()->nodes();
        const auto root = ir.closure()->root();
        const auto& closure = nodes[root];
        const auto value = [&](uint32_t nodeId, const char* field) {
            return "v" + std::to_string(ir.outputs().at("closure" + std::to_string(nodeId) + field));
        };
        const auto slab = [&](uint32_t nodeId, const char* field, const char* normalField) {
            std::string code;
            code += std::string("    result.inputs.") + field + ".diffuseRoughness = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                value(nodeId, "DiffuseAlbedo") + ".rgb)), saturate(" + value(nodeId, "Roughness") + ".x));\n";
            code += std::string("    result.inputs.") + field + ".f0Anisotropy = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                value(nodeId, "F0") + ".rgb)), clamp(" + value(nodeId, "Anisotropy") + ".x, -1.0, 1.0));\n";
            code += std::string("    result.inputs.") + field + ".f90FuzzWeight = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                value(nodeId, "F90") + ".rgb)), saturate(" + value(nodeId, "FuzzWeight") + ".x));\n";
            code += std::string("    result.inputs.") + field + ".opticalDepthFuzzRoughness = float4(clamp(" +
                value(nodeId, "OpticalDepth") + ".rgb, 0.0, 1e6), saturate(" + value(nodeId, "FuzzRoughness") + ".x));\n";
            code += std::string("    result.inputs.") + field + ".fuzzColor = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                value(nodeId, "FuzzColor") + ".rgb)), 0.0);\n";
            const std::string normalKey = "closure" + std::to_string(nodeId) + "NormalTS";
            if (const auto found = ir.outputs().find(normalKey); found != ir.outputs().end()) {
                code += std::string("    result.inputs.") + normalField + " = float4(materialValueNormalize(v" +
                    std::to_string(found->second) + ").xyz, 1.0);\n";
            } else {
                code += std::string("    result.inputs.") + normalField + " = float4(0.0, 0.0, 1.0, 0.0);\n";
            }
            return code;
        };
        const uint32_t firstId = closure.op == MaterialClosureOp::Slab ? root : closure.operands[0];
        statements += slab(firstId, "first", "firstNormalTS");
        if (closure.op != MaterialClosureOp::Slab) {
            statements += slab(closure.operands[1], "second", "secondNormalTS");
        } else {
            statements += "    result.inputs.secondNormalTS = float4(0.0, 0.0, 1.0, 0.0);\n";
        }
        statements += "    result.inputs.control = float4(" + std::to_string(static_cast<uint32_t>(closure.op)) + "," +
            (closure.op == MaterialClosureOp::Mix ? "saturate(" + value(root, "Weight") + ".x)" : "0") + "," +
            std::to_string(lowered.packet.control[2]) + ",0);\n";
        return "SlabMaterialEvaluation materialSlab" + std::to_string(id) +
            "(MaterialValueInstance instance, float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext)\n{\n"
            "    SlabMaterialEvaluation result = (SlabMaterialEvaluation)0;\n" + statements + "    return result;\n}\n";
    }
    return "OpenPBRMaterialParameters materialValue" + std::to_string(id) +
        "(MaterialValueInstance instance, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface)\n{\n"
        "    OpenPBRMaterialParameters result = material;\n" + statements + "    return result;\n}\n";
}
} // namespace

std::shared_ptr<const MaterialValueProgramSet> MaterialValueProgramSet::create(
    std::span<const scene::RenderMaterial> materials, std::string& diagnostics,
    std::span<const uint32_t> textureIndexMap,
    std::span<const uint32_t> textureFormatFlags)
{
    diagnostics.clear();
    try {
        require(materials.size() <= UINT32_MAX / sizeof(MaterialValueInstance), "Material input offsets exceed uint32");
        auto result = std::make_shared<MaterialValueProgramSet>();
        std::map<std::string, uint32_t> programs;
        std::map<std::string, MaterialValueIR> surfaceIR;
        std::vector<std::string> sources;
        std::vector<std::string> coverageSources;
        std::map<std::string, MaterialCoverageSlice> coveragePrograms;
        std::map<std::string, MaterialValueIR> coverageIR;
        for (const auto& material : materials) {
            require(std::all_of(material.valueParameters.begin(), material.valueParameters.end(),
                [](float v) { return std::isfinite(v) && std::abs(v) <= 1e6f; }), "Value parameters must be finite and within +/-1e6");
            if (material.valueProgram.empty()) { sources.emplace_back(); coverageSources.emplace_back(); continue; }
            const auto ir = MaterialValueIR::parse(material.valueProgram);
            const auto coverage = ir.slice(true);
            const auto surface = ir.slice(false);
            std::string coverageSource;
            if (!coverage.outputs().empty()) {
                require(material.alphaMode == "MASK" && !material.rtxcrHair,
                    "Coverage programs require alphaMode MASK on a Surface material");
                coverageSource = coverage.canonical();
                if (!coveragePrograms.contains(coverageSource)) {
                    coveragePrograms.emplace(coverageSource, compileMaterialCoverageSlice(coverage));
                    coverageIR.emplace(coverageSource, coverage);
                }
            }
            coverageSources.push_back(coverageSource);
            std::string source;
            if (!surface.outputs().empty()) {
                require((material.alphaMode == "OPAQUE" || material.alphaMode == "MASK") && !material.rtxcrHair && !material.unlit &&
                    (material.transmissionFactor == 0.0f || (!surface.closure() && surface.outputs().contains("attenuationColor"))) && material.diffuseTransmissionFactor == 0.0f,
                    "Surface Value programs require lit Surface materials; transmission requires explicit OpenPBR attenuationColor, and diffuse transmission is unsupported");
                source = surface.canonical();
                programs.emplace(source, 0);
                surfaceIR.emplace(source, surface);
            }
            require(programs.size() <= kMaxMaterialValuePrograms, "Scene exceeds 64 custom Value programs");
            require(coveragePrograms.size() <= kMaxMaterialValuePrograms, "Scene exceeds 64 Coverage programs");
            sources.push_back(source);
        }
        result->source_ = "#language slang 2026\nimplementing SceneSurface;\n// Material Value IR; generated Surface slice, shared 336-byte instance ABI.\n"
            "import SlabClosure;\n"
            "import OpenPBRMaterialParameters;\n"
            "import Core;\nimport Material;\nimport WorkingColor;\n"
            "namespace Metallic.SceneSurface\n{\nusing Metallic;\nusing Metallic.Material;\n"
            "public struct SlabMaterialEvaluation { public Metallic.Material.SlabMaterialInputs inputs; public float3 emission; };\n"
            "public struct MaterialValueTextureContext { public float normalizedRayLod; public uint textureCount; };\n"
            "public struct MaterialValueOpenPBRInputs { public float coatWeight; public float coatRoughness; public float coatIOR; public float fuzzWeight; public float3 fuzzColor; public float fuzzRoughness; public float specularAnisotropy; public float2 anisotropyTangent; public bool volumeColor; public uint overrideMask; public float3 normalTS; public bool hasNormal; };\n"
            "public MaterialValueOpenPBRInputs defaultMaterialValueOpenPBRInputs() { MaterialValueOpenPBRInputs v = (MaterialValueOpenPBRInputs)0; v.coatIOR=1.5; v.coatRoughness=0.03; v.fuzzRoughness=0.5; v.fuzzColor=1.0; v.anisotropyTangent=float2(1,0); return v; }\n"
            "public struct MaterialValueInstance { public uint programId; public uint coverageOffset; public uint coverageCount; public uint coverageFlags; public float4 parameters[16]; public uint customTextureIndices[8]; public uint customTextureFlags[8]; };\n"
            "float4 materialValueNormalize(float4 v) { return float4(dot(v.xyz,v.xyz)>1e-20?normalize(v.xyz):float3(0,0,1),0); }\n";
        const bool usesTextures = std::any_of(surfaceIR.begin(), surfaceIR.end(), [](const auto& item) { return item.second.usage().textureMask != 0; });
        if (usesTextures) { result->source_ += "internal float4 sampleMaterialValueTexture(MaterialValueInstance instance, MaterialValueParameters material, uint slot, float2 uv, uint policy, float4 dxLod, float4 dy, MaterialValueTextureContext context, bool linearColor);\n"; }
        for (auto& [source, id] : programs) {
            id = ++result->programCount_;
            result->manifests_.emplace_back();
            result->source_ += emitProgram(surfaceIR.at(source), id, result->manifests_.back());
        }
        result->source_ += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface)\n{\n"
            "    MaterialValueInstance instance = resolveBuffer<StructuredBuffer<MaterialValueInstance>>(getResourceParameters<SceneResourceParameters>().materialValues)[materialIndex];\n"
            "    switch (instance.programId) {\n";
        for (const auto& [source, id] : programs) {
            if (surfaceIR.at(source).closure()) { continue; }
            const auto name = std::to_string(id);
            result->source_ += "    case " + name + ": return materialValue" + name + "(instance, position, geometryNormal, uv, material, textureContext, surface);\n";
        }
        result->source_ += "    default: return material;\n    }\n}\n";
        result->source_ += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext = (MaterialValueTextureContext)0) { MaterialValueOpenPBRInputs surface = defaultMaterialValueOpenPBRInputs(); return evaluateMaterialValue(materialIndex,position,geometryNormal,uv,material,textureContext,surface); }\n";
        result->source_ += "public uint materialClosureFamily(uint materialIndex, uint specializedProgram = 0u)\n{\n"
            "    uint id = resolveBuffer<StructuredBuffer<MaterialValueInstance>>(getResourceParameters<SceneResourceParameters>().materialValues)[materialIndex].programId;\n"
            "    switch(specializedProgram != 0u ? specializedProgram : id) {\n";
        for (const auto& manifest : result->manifests_) {
            if (manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure) { continue; }
            result->source_ += "    case " + std::to_string(manifest.programId) + ": return " +
                (manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure ? "1u" : "2u") + ";\n";
        }
        result->source_ += "    default: return 0u; }\n}\n"
            "public SlabMaterialEvaluation evaluateMaterialSlab(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext, uint specializedProgram = 0u)\n{\n"
            "    MaterialValueInstance instance = resolveBuffer<StructuredBuffer<MaterialValueInstance>>(getResourceParameters<SceneResourceParameters>().materialValues)[materialIndex];\n"
            "    switch (specializedProgram != 0u ? specializedProgram : instance.programId) {\n";
        for (const auto& [source, id] : programs) {
            if (!surfaceIR.at(source).closure()) { continue; }
            result->source_ += "    case " + std::to_string(id) + ": return materialSlab" + std::to_string(id) +
                "(instance,position,geometryNormal,uv,material,textureContext);\n";
        }
        result->source_ += "    default: return (SlabMaterialEvaluation)0; }\n}\n";
        result->source_ += "} // namespace Metallic.SceneSurface\n";
        result->key_ = 14695981039346656037ull;
        for (unsigned char c : result->source_) { result->key_ = (result->key_ ^ c) * 1099511628211ull; }
        for (size_t i = 0; i < materials.size(); ++i) {
            MaterialValueInstance instance;
            instance.programId = sources[i].empty() ? 0 : programs.at(sources[i]);
            instance.parameters = materials[i].valueParameters;
            for (size_t slot = 0; slot < scene::kMaterialCustomTextureSlots; ++slot) {
                const auto& customTex = materials[i].customTextures[slot];
                uint32_t gpuIdx = UINT32_MAX;
                if (customTex.textureIndex >= 0) {
                    const auto rawIdx = static_cast<size_t>(customTex.textureIndex);
                    if (!textureIndexMap.empty()) {
                        gpuIdx = rawIdx < textureIndexMap.size() ? textureIndexMap[rawIdx] : UINT32_MAX;
                    } else {
                        gpuIdx = static_cast<uint32_t>(customTex.textureIndex);
                    }
                }
                instance.customTextureIndices[slot] = gpuIdx;
                uint32_t flags = textureColorFlags(customTex.colorMetadata);
                if (gpuIdx < textureFormatFlags.size()) {
                    flags |= textureFormatFlags[gpuIdx];
                }
                instance.customTextureFlags[slot] = flags;
            }
            result->instances_.push_back(instance);
        }
        if (materials.empty()) { result->instances_.emplace_back(); }
        result->inputBytes_.resize(result->instances_.size() * sizeof(MaterialValueInstance));
        std::map<std::string, uint32_t> coverageIds;
        result->coverageSource_ = "#language slang 2026\nmodule MaterialCoverageGenerated;\n"
            "// Independent Coverage IR; no Surface/Closure resources or runtime instruction table.\n"
            "namespace Metallic.MaterialCoverage\n{\n";
        for (const auto& [source, slice] : coveragePrograms) {
            const auto id = ++result->coverageProgramCount_;
            coverageIds[source] = id;
            result->coverageSource_ += emitMaterialCoverageProgram(coverageIR.at(source), id);
        }
        result->coverageSource_ += "public float evaluateGeneratedCoverage(ByteAddressBuffer inputs, uint programId, uint parameterOffset, float2 uv, float baseAlpha)\n{\n"
            "    switch (programId) {\n";
        for (const auto& [source, id] : coverageIds) {
            const auto name = std::to_string(id);
            result->coverageSource_ += "    case " + name + "u: return materialCoverage" + name + "(inputs,parameterOffset,uv,baseAlpha);\n";
        }
        result->coverageSource_ += "    default: return baseAlpha;\n    }\n}\n} // namespace Metallic.MaterialCoverage\n";
        result->coverageKey_ = 14695981039346656037ull;
        for (unsigned char c : result->coverageSource_) { result->coverageKey_ = (result->coverageKey_ ^ c) * 1099511628211ull; }
        for (size_t i = 0; i < coverageSources.size(); ++i) {
            if (coverageSources[i].empty()) { continue; }
            const auto& slice = coveragePrograms.at(coverageSources[i]);
            result->instances_[i].coverageOffset = coverageIds.at(coverageSources[i]);
            result->instances_[i].coverageCount = static_cast<uint32_t>(slice.instructions.size());
            result->instances_[i].coverageFlags = slice.usesBaseAlpha ? 1u : 0u;
        }
        std::memcpy(result->inputBytes_.data(), result->instances_.data(), result->instances_.size() * sizeof(MaterialValueInstance));
        return result;
    } catch (const std::exception& error) {
        diagnostics = std::string("Material Value program: ") + error.what();
        return nullptr;
    }
}

bool MaterialValueProgramSet::writeInclude(const std::filesystem::path& root,
    std::filesystem::path& directory, std::string& diagnostics) const
{
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    try {
        directory = root / std::to_string(key_);
        std::filesystem::create_directories(directory);
        const auto path = directory / "MaterialValueDispatch.slang";
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::binary);
            const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            require(existing == source_, "Generated program cache collision or corruption");
        } else {
            std::ofstream file(path, std::ios::binary);
            file.write(source_.data(), static_cast<std::streamsize>(source_.size()));
            file.close();
            require(bool(file), "Cannot write generated program include");
        }
        return true;
    } catch (const std::exception& error) {
        diagnostics = error.what();
        return false;
    }
}

bool MaterialValueProgramSet::writeCoverageInclude(const std::filesystem::path& root,
    std::filesystem::path& directory, std::string& diagnostics) const
{
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    try {
        directory = root / "coverage" / std::to_string(coverageKey_);
        std::filesystem::create_directories(directory);
        const auto path = directory / "MaterialCoverageGenerated.slang";
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::binary);
            const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            require(existing == coverageSource_, "Generated Coverage cache collision or corruption");
        } else {
            std::ofstream file(path, std::ios::binary);
            file.write(coverageSource_.data(), static_cast<std::streamsize>(coverageSource_.size()));
            file.close();
            require(bool(file), "Cannot write generated Coverage module");
        }
        return true;
    } catch (const std::exception& error) {
        diagnostics = error.what();
        return false;
    }
}
} // namespace metallic::render
