#include "Runtime/Material/MaterialGraph.h"
#include "Runtime/Scene/SceneDocument.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace metallic::material {
namespace {
using Json = nlohmann::json;
constexpr uint32_t kSceneMaxCustomValuePrograms = 64;
constexpr size_t kMaxValueIRBytes = 16384;
constexpr size_t kMaxGraphNodeCount = 128;

void requireMaterialGraph(bool valid, const std::string& message)
{
    if (!valid) { throw std::runtime_error(message); }
}
const MaterialGraphNodeDesc& descriptor(std::string_view kind)
{
    for (const auto& desc : materialGraphNodes()) { if (desc.kind == kind) { return desc; } }
    throw std::runtime_error("Unknown MaterialGraph node: " + std::string(kind));
}
std::string materialLabel(int32_t index, const std::string& name)
{
    return "Material[" + std::to_string(index) + "] '" + (name.empty() ? std::string("<unnamed>") : name) + "'";
}
struct OutputMaterialSettings
{
    std::string alphaMode = "auto";
    double thinFabricGrazing = 1.0;
    double thinFabricDenier = 0.0;
};

std::string findOverflowNodeIdForIRBytes(const Json& irSource)
{
    if (!irSource.is_object() || !irSource.contains("nodes") || !irSource["nodes"].is_object()) {
        return {};
    }
    Json probe = irSource;
    probe["nodes"] = Json::object();
    size_t runningSize = probe.dump().size();
    for (const auto& [key, val] : irSource["nodes"].items()) {
        runningSize += key.size() + val.dump().size() + 4;
        if (runningSize > kMaxValueIRBytes) {
            if (key.size() > 1 && key[0] == 'n' &&
                std::all_of(key.begin() + 1, key.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                return "node #" + key.substr(1);
            }
            return "definition '" + key + "'";
        }
    }
    return {};
}

bool finish(const Json& irSource, const Json& defaults, const Json& parameterMetadata,
    const std::string& materialGraphSource, const OutputMaterialSettings& outputSettings,
    CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile = {},
    const std::map<std::string, uint32_t>* closureSourceNodeIds = nullptr)
{
    try {
        auto source = irSource;
        const std::string initialDump = source.dump();
        if (initialDump.size() > kMaxValueIRBytes) {
            const std::string offending = findOverflowNodeIdForIRBytes(source);
            throw std::runtime_error("Value source exceeds 16 KiB limit (" + std::to_string(initialDump.size()) +
                " > 16384 bytes" + (offending.empty() ? "" : "; first overflow at " + offending) + ")");
        }
        auto ir = render::MaterialValueIR::parse(initialDump, profile, closureSourceNodeIds);
        // Opaque output is the default. Do not publish an unnecessary Coverage
        // program: the runtime deliberately reserves those for MASK surfaces.
        if (const auto coverage = ir.outputs().find("coverage"); coverage != ir.outputs().end()) {
            const auto& node = ir.nodes()[coverage->second];
            if (node.op == render::MaterialValueOp::Constant && node.constant[0] == 1.0f) {
                source["outputs"].erase("coverage");
                ir = render::MaterialValueIR::parse(source.dump(), profile, closureSourceNodeIds);
            }
        }
        CompiledMaterialFrontend candidate;
        candidate.definition = defaultOpenPBRDefinition();
        candidate.definition.implementation = ir.closure() ? "Slab.Surface" : "OpenPBR.Value";
        candidate.definition.surfaceProgram = source.dump();
        candidate.definition.materialGraphSource = materialGraphSource;
        candidate.definition.valueParameters = defaults;
        candidate.definition.valueParameterMetadata = parameterMetadata;
        const auto coverageIR = ir.slice(true), surfaceIR = ir.slice(false);
        for (const auto& node : coverageIR.nodes()) {
            requireMaterialGraph(render::isCoverageSupportedOp(node.op), "Coverage supports arithmetic/UV/parameters/BaseAlpha/Noise2D; general texture and geometry operations require Surface");
        }
        for (const auto& node : surfaceIR.nodes()) {
            requireMaterialGraph(node.op != render::MaterialValueOp::Alpha, "BaseAlpha is a Coverage-only input");
        }
        requireMaterialGraph(outputSettings.alphaMode == "auto" || outputSettings.alphaMode == "opaque" ||
            outputSettings.alphaMode == "mask" || outputSettings.alphaMode == "blend",
            "Output alphaMode must be auto, opaque, mask, or blend");
        requireMaterialGraph(std::isfinite(outputSettings.thinFabricGrazing) &&
            outputSettings.thinFabricGrazing >= 0.0 && outputSettings.thinFabricGrazing <= 4.0,
            "Output thinFabricGrazing must be in [0, 4]");
        requireMaterialGraph(std::isfinite(outputSettings.thinFabricDenier) &&
            outputSettings.thinFabricDenier >= 0.0 && outputSettings.thinFabricDenier <= 120.0,
            "Output thinFabricDenier must be in [0, 120]");
        std::string resolvedAlphaMode = ir.outputs().contains("coverage") ? "mask" : "opaque";
        if (outputSettings.alphaMode == "blend") {
            requireMaterialGraph(!ir.outputs().contains("coverage"),
                "ALPHA_BLEND uses baseColor alpha with thin-fabric grazing controls; custom Coverage IR requires alphaMode mask");
            resolvedAlphaMode = "blend";
        } else if (outputSettings.alphaMode == "mask") {
            resolvedAlphaMode = "mask";
        } else if (outputSettings.alphaMode == "opaque") {
            requireMaterialGraph(!ir.outputs().contains("coverage"),
                "Custom Coverage output requires alphaMode mask or auto");
            resolvedAlphaMode = "opaque";
        }
        for (auto& feature : candidate.definition.schema.features) {
            if (feature.name == "alphaMode") { feature.defaultValue = resolvedAlphaMode; }
        }
        for (auto& param : candidate.definition.schema.parameters) {
            if (param.name == "thinFabricGrazing") { param.defaultValue = outputSettings.thinFabricGrazing; }
            if (param.name == "thinFabricDenier") { param.defaultValue = outputSettings.thinFabricDenier; }
        }
        // Reuse asset schema/range validation before publishing anything.
        MaterialDefinition checked;
        if (!deserializeMaterialDefinition(serializeMaterialDefinition(candidate.definition), checked, error)) { throw std::runtime_error(error); }
        candidate.signature = ir.hash();
        const auto& usage = ir.usage();
        candidate.reflection = {{"signature", ir.hash()}, {"valueNodes", ir.nodes().size()},
            {"parameterMask", usage.parameterMask}, {"textureMask", usage.textureMask},
            {"footprintMask", usage.footprintMask}, {"features", usage.features},
            {"parameterBytes", render::kMaterialValueParameterSlotCount * 16},
            {"parameters", parameterMetadata},
            {"sideEffects", false}, {"sourceColorSpace", "lin_rec709"}};
        Json resources = Json::array();
        constexpr const char* slots[render::kMaterialValueTextureSlotCount] = {
            "baseColor", "metallicRoughness", "normal", "occlusion", "emissive", "specular",
            "custom0", "custom1", "custom2", "custom3", "custom4", "custom5", "custom6", "custom7"};
        for (uint32_t i = 0; i < render::kMaterialValueTextureSlotCount; ++i) {
            if ((usage.textureMask & (1u << i)) != 0) { resources.push_back(slots[i]); }
        }
        candidate.reflection["resources"] = std::move(resources);
        if (resolvedAlphaMode == "blend" || outputSettings.thinFabricGrazing != 1.0 || outputSettings.thinFabricDenier != 0.0) {
            candidate.reflection["thinFabric"] = {
                {"alphaMode", resolvedAlphaMode},
                {"grazing", outputSettings.thinFabricGrazing},
                {"denier", outputSettings.thinFabricDenier},
            };
        }
        if (ir.closure()) {
            const auto lowered = render::lowerMaterialClosure(*ir.closure(), profile);
            candidate.reflection["closureFamily"] = static_cast<uint32_t>(lowered.family);
            candidate.reflection["closureRecords"] = lowered.complexity.closureRecordCount;
            candidate.reflection["operatorCount"] = lowered.complexity.operatorCount;
            candidate.reflection["layerDepth"] = lowered.complexity.layerDepth;
            candidate.reflection["normalBasisCount"] = lowered.complexity.normalBasisCount;
            candidate.reflection["dielectricCoat"] = lowered.packet.control[3] > 0;
            candidate.reflection["reduced"] = lowered.complexity.reduced;
            candidate.reflection["payloadBytes"] = lowered.complexity.payloadBytes;
            if (!ir.customClosures().empty()) {
                candidate.reflection["customClosures"] = ir.customClosures();
            }
        } else { candidate.reflection["closureFamily"] = "OpenPBRComposite"; }
        output = std::move(candidate);
        error.clear();
        return true;
    } catch (const std::exception& exception) { error = exception.what(); return false; }
}

bool validateSceneProgramBudgets(
    std::span<const scene::RenderMaterial> materials,
    std::string& error,
    const render::RealtimeBackendProfile& profile = {})
{
    std::set<std::string> surfacePrograms;
    std::set<std::string> coveragePrograms;
    for (size_t i = 0; i < materials.size(); ++i) {
        const auto& material = materials[i];
        const std::string label = materialLabel(static_cast<int32_t>(i), material.name);
        if (!std::all_of(material.valueParameters.begin(), material.valueParameters.end(),
                [](float v) { return std::isfinite(v) && std::abs(v) <= 1e6f; })) {
            error = label + ": Value parameters must be finite and within +/-1e6";
            return false;
        }
        if (material.valueProgram.empty()) { continue; }
        render::MaterialValueIR ir;
        try {
            ir = render::MaterialValueIR::parse(material.valueProgram, profile);
        } catch (const std::exception& ex) {
            error = label + ": " + ex.what();
            return false;
        }
        const auto coverage = ir.slice(true);
        const auto surface = ir.slice(false);
        if (!coverage.outputs().empty()) {
            if (material.alphaMode != "MASK" || material.rtxcrHair) {
                error = label + ": Coverage programs require alphaMode MASK on a Surface material";
                return false;
            }
            coveragePrograms.insert(coverage.canonical());
            if (coveragePrograms.size() > kSceneMaxCustomValuePrograms) {
                error = label + ": Scene exceeds 64 Coverage programs (" +
                    std::to_string(coveragePrograms.size()) + " > " +
                    std::to_string(kSceneMaxCustomValuePrograms) + ")";
                return false;
            }
        }
        if (!surface.outputs().empty()) {
            const bool validSurface =
                (material.alphaMode == "OPAQUE" || material.alphaMode == "MASK" || material.alphaMode == "BLEND") &&
                !material.rtxcrHair && !material.unlit &&
                (material.transmissionFactor == 0.0f || (!surface.closure() && surface.outputs().contains("attenuationColor"))) &&
                material.diffuseTransmissionFactor == 0.0f &&
                (!surface.closure() || material.alphaMode != "BLEND" || surface.isGF2Toon());
            if (!validSurface) {
                error = label + ": Surface Value programs require compatible lit materials. Only GF2Toon Slabs support BLEND";
                return false;
            }
            surfacePrograms.insert(surface.canonical());
            if (surfacePrograms.size() > kSceneMaxCustomValuePrograms) {
                error = label + ": Scene exceeds 64 custom Value programs (" +
                    std::to_string(surfacePrograms.size()) + " > " +
                    std::to_string(kSceneMaxCustomValuePrograms) + ")";
                return false;
            }
        }
    }
    return true;
}

uint64_t fnv1a64(std::string_view text)
{
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : text) { hash = (hash ^ c) * 1099511628211ull; }
    return hash;
}

std::string makeSafeMaterialStem(uint32_t index, const std::string& name, std::set<std::string>& usedStems)
{
    std::string cleaned;
    cleaned.reserve(name.size());
    for (char ch : name) {
        const auto c = static_cast<unsigned char>(ch);
        if (std::isalnum(c) || ch == '_' || ch == '-') { cleaned.push_back(ch); }
        else if (cleaned.empty() || cleaned.back() != '_') { cleaned.push_back('_'); }
    }
    while (!cleaned.empty() && cleaned.front() == '_') { cleaned.erase(cleaned.begin()); }
    while (!cleaned.empty() && cleaned.back() == '_') { cleaned.pop_back(); }
    if (cleaned.empty()) { cleaned = "Material"; }
    if (cleaned.size() > 48) { cleaned.resize(48); }
    std::ostringstream oss;
    oss << std::setw(2) << std::setfill('0') << index << "_" << cleaned;
    std::string candidate = oss.str();
    uint32_t suffix = 1;
    while (!usedStems.insert(candidate).second) {
        candidate = oss.str() + "_" + std::to_string(suffix++);
    }
    return candidate;
}

std::string readTextFileLimited(const std::filesystem::path& path, size_t maxBytes)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("Cannot open input file: " + path.string()); }
    std::error_code ec;
    const auto fileSize = std::filesystem::file_size(path, ec);
    if (ec || fileSize > maxBytes) {
        throw std::runtime_error("Input file exceeds " + std::to_string(maxBytes) + " byte limit: " + path.string());
    }
    return std::string{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void writeTextFileStrict(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    file.close();
    if (!file) { throw std::runtime_error("Cannot write output file: " + path.string()); }
}
} // namespace

const std::vector<MaterialGraphNodeDesc>& materialGraphNodes()
{
    static const std::vector<MaterialGraphNodeDesc> nodes{
        {"Constant", {}}, {"Parameter", {}}, {"UV", {}}, {"Position", {}}, {"GeometryNormal", {}}, {"BaseAlpha", {}},
        {"Texture", {"uv", "lod"}}, {"Noise2D", {"uv", "scale"}}, {"Math", {"a", "b", "t"}}, {"Swizzle", {"value"}}, {"NormalMap", {"value"}},
        {"OpenPBR", {"baseColor", "metallic", "roughness", "normalTS", "coatWeight", "coatRoughness",
            "coatIOR", "fuzzWeight", "fuzzColor", "fuzzRoughness", "specularAnisotropy", "anisotropyTangent",
            "subsurfaceWeight", "subsurfaceColor", "subsurfaceRadius", "baseDiffuseRoughness"}, true},
        {"Slab", {"diffuseAlbedo", "f0", "f90", "roughness", "anisotropy", "opticalDepth", "fuzzWeight", "fuzzColor", "fuzzRoughness", "normalTS"}, true},
        {"DielectricCoat", {"ior", "roughness", "thickness", "absorption", "normalTS"}, true},
        {"CustomClosure", {"diffuseAlbedo", "roughness", "normalTS"}, true},
        {"Mix", {"a", "b", "weight"}, true},
        {"Layer", {"a", "b"}, true}, {"Output", {"surface", "emissive", "coverage"}, true}};
    return nodes;
}

Json makeMaterialGraphNode(std::string_view kind, uint32_t id)
{
    const auto& desc = descriptor(kind);
    Json node{{"id", id}, {"kind", kind}, {"position", {0, 0}}, {"inputs", Json::object()}};
    for (const auto& input : desc.inputs) { node["inputs"][input] = 0.0; }
    if (kind == "Constant") { node["value"] = Json::array({.18, .18, .18, 1.}); }
    if (kind == "Parameter") {
        node["slot"] = 0;
        node["name"] = "";
        node["paramType"] = "vector";
        node["min"] = 0.0;
        node["max"] = 1.0;
        node["default"] = Json::array({.18, .18, .18, 1.});
    }
    if (kind == "Texture") { node["texture"] = "baseColor"; node["footprint"] = "RayCone"; node["inputs"]["uv"] = Json{{"op", "uv"}}; }
    if (kind == "Noise2D") { node["inputs"]["uv"] = Json{{"op", "uv"}}; node["inputs"]["scale"] = 4.0; }
    if (kind == "Math") { node["operation"] = "multiply"; node["inputs"]["b"] = 1.; }
    if (kind == "NormalMap") { node["inputs"]["value"] = Json::array({.5,.5,1.,0.}); }
    if (kind == "Swizzle") { node["components"] = "xxxx"; }
    if (kind == "OpenPBR") {
        node["inputs"]["baseColor"] = Json::array({.18,.18,.18,1.});
        node["inputs"]["roughness"] = .35;
        node["inputs"]["normalTS"] = Json::array({0.,0.,1.,0.});
        node["inputs"]["coatRoughness"] = .03;
        node["inputs"]["coatIOR"] = 1.5;
        node["inputs"]["fuzzWeight"] = 0.0;
        node["inputs"]["fuzzColor"] = Json::array({1.,1.,1.,0.});
        node["inputs"]["fuzzRoughness"] = .5;
        node["inputs"]["specularAnisotropy"] = 0.0;
        node["inputs"]["anisotropyTangent"] = Json::array({1.,0.5,0.,0.});
        node["inputs"]["subsurfaceWeight"] = 0.0;
        node["inputs"]["subsurfaceColor"] = Json::array({1.0, 0.38, 0.24, 0.0});
        node["inputs"]["subsurfaceRadius"] = 0.5;
        node["inputs"]["baseDiffuseRoughness"] = 0.0;
    }
    if (kind == "DielectricCoat") {
        node["inputs"]["ior"] = 1.5;
        node["inputs"]["roughness"] = .35;
        node["inputs"]["thickness"] = 0.;
        node["inputs"]["absorption"] = Json::array({0., 0., 0., 0.});
        node["inputs"]["normalTS"] = Json::array({0., 0., 1., 0.});
    }
    if (kind == "CustomClosure") {
        node["closure"] = "OrenNayar";
        node["inputs"]["diffuseAlbedo"] = Json::array({.5, .5, .5, 0.});
        node["inputs"]["roughness"] = .6;
        node["inputs"]["normalTS"] = Json::array({0., 0., 1., 0.});
    }
    if (kind == "Slab") {
        node["inputs"]["diffuseAlbedo"] = Json::array({.5, .5, .5, 0.});
        node["inputs"]["f0"] = Json::array({.04, .04, .04, 0.});
        node["inputs"]["f90"] = Json::array({1., 1., 1., 0.});
        node["inputs"]["roughness"] = .35;
        node["inputs"]["anisotropy"] = 0.;
        node["inputs"]["opticalDepth"] = Json::array({0., 0., 0., 0.});
        node["inputs"]["fuzzWeight"] = 0.;
        node["inputs"]["fuzzColor"] = Json::array({1., 1., 1., 0.});
        node["inputs"]["fuzzRoughness"] = .5;
        node["inputs"]["normalTS"] = Json::array({0., 0., 1., 0.});
    }
    if (kind == "Output") {
        node["inputs"]["coverage"] = 1.;
        node["alphaMode"] = "auto";
        node["thinFabricGrazing"] = 1.0;
        node["thinFabricDenier"] = 0.0;
    }
    return node;
}

Json defaultMaterialGraph(bool slab)
{
    auto parameter = makeMaterialGraphNode("Parameter", 1);
    auto surface = makeMaterialGraphNode(slab ? "Slab" : "OpenPBR", 2);
    auto output = makeMaterialGraphNode("Output", 3);
    parameter["position"] = {20, 70}; surface["position"] = {280, 60}; output["position"] = {560, 80};
    surface["inputs"][slab ? "diffuseAlbedo" : "baseColor"] = {{"node", 1}};
    output["inputs"]["surface"] = {{"node", 2}};
    return {{"type", "Metallic.MaterialGraph"}, {"version", 1}, {"nodes", Json::array({parameter, surface, output})}, {"output", 3}};
}

bool compileMaterialGraph(const Json& graph, CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile)
{
    try {
        requireMaterialGraph(graph.is_object() && graph.value("type", "") == "Metallic.MaterialGraph" && graph.at("version") == 1,
            "Unsupported MaterialGraph format");
        requireMaterialGraph(graph.at("nodes").is_array(), "MaterialGraph requires a nodes array");
        if (graph["nodes"].size() > kMaxGraphNodeCount) {
            const auto& overflowNode = graph["nodes"][kMaxGraphNodeCount];
            std::string nodeDetail = "index " + std::to_string(kMaxGraphNodeCount);
            if (overflowNode.is_object() && overflowNode.contains("id") && overflowNode["id"].is_number_integer()) {
                nodeDetail += " (node #" + std::to_string(overflowNode["id"].get<int64_t>());
                if (overflowNode.contains("kind") && overflowNode["kind"].is_string()) {
                    nodeDetail += ", kind '" + overflowNode["kind"].get<std::string>() + "'";
                }
                nodeDetail += ")";
            }
            throw std::runtime_error("MaterialGraph allows at most 128 nodes (got " +
                std::to_string(graph["nodes"].size()) + "; first overflow at " + nodeDetail + ")");
        }
        std::map<uint32_t, Json> nodes;
        Json defaults = Json::object(), definitions = Json::object();
        std::map<uint32_t, Json> parameterMetadataBySlot;
        for (const auto& node : graph["nodes"]) {
            requireMaterialGraph(node.at("id").is_number_integer(), "Graph node ID must be an integer");
            const auto id = node["id"].get<int64_t>();
            requireMaterialGraph(id > 0 && id <= 100000 && !nodes.contains(static_cast<uint32_t>(id)), "Duplicate or invalid graph node ID");
            const auto& desc = descriptor(node.at("kind").get<std::string>());
            requireMaterialGraph(node.at("inputs").is_object(), "Node inputs must be an object");
            if (desc.kind == "CustomClosure") {
                requireMaterialGraph(node.contains("closure") && node["closure"].is_string(),
                    "Node " + std::to_string(id) + ": CustomClosure requires a closure name");
                const auto closureName = node["closure"].get<std::string>();
                const auto registered = render::findCustomSurfaceClosure(closureName);
                requireMaterialGraph(registered.has_value(),
                    "Node " + std::to_string(id) + ": unknown custom closure '" + closureName + "'");
                std::set<std::string> allowedInputs;
                for (const auto& inputDesc : registered->inputs) { allowedInputs.insert(inputDesc.name); }
                for (const auto& [key, value] : node["inputs"].items()) {
                    requireMaterialGraph(allowedInputs.contains(key),
                        "Node " + std::to_string(id) + ": unknown input '" + key + "' for custom closure '" + closureName + "'");
                }
            } else {
                for (const auto& [key, value] : node["inputs"].items()) {
                    const bool legacyReflectance = desc.kind == "Slab" && key == "reflectance";
                    requireMaterialGraph(legacyReflectance || std::find(desc.inputs.begin(), desc.inputs.end(), key) != desc.inputs.end(),
                        "Node " + std::to_string(id) + ": unknown input " + key);
                }
            }
            nodes.emplace(static_cast<uint32_t>(id), node);
        }
        struct ClosureOrigin
        {
            uint32_t graphNodeId = 0;
            uint32_t leftGraphId = 0;
            uint32_t rightGraphId = 0;
            bool isOperator = false;
        };
        std::map<uint32_t, ClosureOrigin> closureOrigins;
        std::set<uint32_t> active, done;
        std::map<uint32_t, Json> surfaces;
        static const std::map<std::string, std::pair<const char*, int>> kMathOps{
            {"add", {"add", 2}}, {"subtract", {"sub", 2}}, {"multiply", {"mul", 2}}, {"divide", {"div", 2}},
            {"pow", {"pow", 2}}, {"min", {"min", 2}}, {"max", {"max", 2}}, {"step", {"step", 2}},
            {"dot", {"dot", 2}}, {"cross", {"cross", 2}}, {"reflect", {"reflect", 2}}, {"distance", {"distance", 2}},
            {"append", {"append", 2}},
            {"lerp", {"mix", 3}}, {"clamp", {"clamp", 3}}, {"smoothstep", {"smoothstep", 3}},
            {"select", {"select", 3}}, {"vec3", {"vec3", 3}},
            {"sin", {"sin", 1}}, {"cos", {"cos", 1}}, {"sqrt", {"sqrt", 1}}, {"exp", {"exp", 1}},
            {"floor", {"floor", 1}}, {"oneMinus", {"oneMinus", 1}}, {"fract", {"fract", 1}},
            {"abs", {"abs", 1}}, {"saturate", {"saturate", 1}}, {"normalize", {"normalize", 1}},
            {"length", {"length", 1}}};
        static const std::array<const char*, 6> kOpenPbrCoreKeys{
            "baseColor", "metallic", "roughness", "normalTS", "coatWeight", "coatRoughness"};
        static const std::array<const char*, 10> kOpenPbrOptionalKeys{
            "coatIOR", "fuzzWeight", "fuzzColor", "fuzzRoughness", "specularAnisotropy", "anisotropyTangent",
            "subsurfaceWeight", "subsurfaceColor", "subsurfaceRadius", "baseDiffuseRoughness"};
        const Json openPbrProtoInputs = makeMaterialGraphNode("OpenPBR", 0).at("inputs");

        const auto collectInputDep = [&](const Json& value, bool surface, std::vector<uint32_t>& deps) {
            if (value.is_object() && value.contains("node")) {
                requireMaterialGraph(value.size() == 1 && value["node"].is_number_integer(), "Invalid graph link");
                const auto targetId = value["node"].get<int64_t>();
                requireMaterialGraph(targetId > 0 && targetId <= 100000 && nodes.contains(static_cast<uint32_t>(targetId)), "Link references missing node");
                const auto& source = descriptor(nodes.at(static_cast<uint32_t>(targetId)).at("kind").get<std::string>());
                requireMaterialGraph(source.surface == surface && source.kind != "Output", "Value / Surface pin type mismatch");
                deps.push_back(static_cast<uint32_t>(targetId));
                return;
            }
            requireMaterialGraph(!surface, "Surface input must be linked");
        };
        const auto resolveInput = [&](const Json& value, bool surface) -> Json {
            if (value.is_object() && value.contains("node")) {
                const auto targetId = static_cast<uint32_t>(value["node"].get<int64_t>());
                return surface ? surfaces.at(targetId) : Json{{"ref", "n" + std::to_string(targetId)}};
            }
            requireMaterialGraph(!surface, "Surface input must be linked");
            // Literals and read-only IR input expressions share the established validator.
            return value;
        };

        requireMaterialGraph(graph.at("output").is_number_integer(), "Output node ID must be an integer");
        const auto rootValue = graph["output"].get<int64_t>();
        requireMaterialGraph(rootValue > 0 && rootValue <= 100000, "Invalid output node ID");
        const auto root = static_cast<uint32_t>(rootValue);
        requireMaterialGraph(nodes.contains(root) && nodes.at(root).at("kind") == "Output", "Graph requires an Output root");
        const auto& rootNode = nodes.at(root);
        OutputMaterialSettings outputSettings;
        if (rootNode.contains("alphaMode")) {
            requireMaterialGraph(rootNode["alphaMode"].is_string(), "Output alphaMode must be a string");
            outputSettings.alphaMode = rootNode["alphaMode"].get<std::string>();
        }
        if (rootNode.contains("thinFabricGrazing")) {
            requireMaterialGraph(rootNode["thinFabricGrazing"].is_number(), "Output thinFabricGrazing must be numeric");
            outputSettings.thinFabricGrazing = rootNode["thinFabricGrazing"].get<double>();
        }
        if (rootNode.contains("thinFabricDenier")) {
            requireMaterialGraph(rootNode["thinFabricDenier"].is_number(), "Output thinFabricDenier must be numeric");
            outputSettings.thinFabricDenier = rootNode["thinFabricDenier"].get<double>();
        }

        // Iterative post-order DFS prevents deep chains (up to 128 nodes) from overflowing
        // default Debug thread stacks while preserving exact cycle and pin-type diagnostics.
        struct VisitFrame
        {
            uint32_t id = 0;
            bool expanded = false;
        };
        std::vector<VisitFrame> workStack;
        workStack.reserve(nodes.size() * 2);
        workStack.push_back(VisitFrame{root, false});
        std::vector<uint32_t> deps;
        deps.reserve(16);

        while (!workStack.empty()) {
            const VisitFrame frame = workStack.back();
            workStack.pop_back();
            const uint32_t id = frame.id;
            const auto& node = nodes.at(id);
            const auto kind = node.at("kind").get<std::string>();
            const auto& nodeInputs = node.at("inputs");

            if (!frame.expanded) {
                if (done.contains(id)) { continue; }
                requireMaterialGraph(!active.contains(id), "Graph cycle at node " + std::to_string(id));
                active.insert(id);
                workStack.push_back(VisitFrame{id, true});
                deps.clear();

                if (kind == "Constant" || kind == "Parameter" || kind == "UV" ||
                    kind == "Position" || kind == "GeometryNormal" || kind == "BaseAlpha") {
                    // Leaf nodes have no graph input dependencies.
                } else if (kind == "Texture") {
                    const auto footprint = node.value("footprint", "RayCone");
                    requireMaterialGraph(footprint == "RayCone" || footprint == "ExplicitLOD", "Graph texture requires RayCone or ExplicitLOD");
                    collectInputDep(nodeInputs.at("uv"), false, deps);
                    collectInputDep(nodeInputs.at("lod"), false, deps);
                } else if (kind == "Noise2D") {
                    collectInputDep(nodeInputs.at("uv"), false, deps);
                    collectInputDep(nodeInputs.at("scale"), false, deps);
                } else if (kind == "NormalMap" || kind == "Swizzle") {
                    collectInputDep(nodeInputs.at("value"), false, deps);
                } else if (kind == "Math") {
                    const auto op = node.at("operation").get<std::string>();
                    const auto foundOp = kMathOps.find(op);
                    requireMaterialGraph(foundOp != kMathOps.end(), "Unsupported Math operation " + op);
                    collectInputDep(nodeInputs.at("a"), false, deps);
                    if (foundOp->second.second > 1) { collectInputDep(nodeInputs.at("b"), false, deps); }
                    if (foundOp->second.second > 2) { collectInputDep(nodeInputs.at("t"), false, deps); }
                } else if (kind == "OpenPBR") {
                    for (const char* key : kOpenPbrCoreKeys) { collectInputDep(nodeInputs.at(key), false, deps); }
                    for (const char* key : kOpenPbrOptionalKeys) {
                        if (nodeInputs.contains(key) && nodeInputs.at(key) != openPbrProtoInputs.at(key)) {
                            collectInputDep(nodeInputs.at(key), false, deps);
                        }
                    }
                } else if (kind == "DielectricCoat") {
                    for (const char* key : {"ior", "roughness", "thickness", "absorption", "normalTS"}) {
                        collectInputDep(nodeInputs.at(key), false, deps);
                    }
                } else if (kind == "CustomClosure") {
                    const auto closureName = node.at("closure").get<std::string>();
                    const auto registered = render::findCustomSurfaceClosure(closureName);
                    requireMaterialGraph(registered.has_value(),
                        "Node " + std::to_string(id) + ": unknown custom closure '" + closureName + "'");
                    for (const auto& inputDesc : registered->inputs) {
                        if (nodeInputs.contains(inputDesc.name)) {
                            collectInputDep(nodeInputs.at(inputDesc.name), false, deps);
                        }
                    }
                } else if (kind == "Slab") {
                    if (nodeInputs.contains("reflectance") && !nodeInputs.contains("diffuseAlbedo")) {
                        collectInputDep(nodeInputs.at("reflectance"), false, deps);
                        if (nodeInputs.contains("opticalDepth")) { collectInputDep(nodeInputs.at("opticalDepth"), false, deps); }
                    } else {
                        collectInputDep(nodeInputs.at("diffuseAlbedo"), false, deps);
                        for (const char* key : {"f0", "f90", "roughness", "anisotropy", "opticalDepth",
                                 "fuzzWeight", "fuzzColor", "fuzzRoughness", "normalTS"}) {
                            if (nodeInputs.contains(key)) { collectInputDep(nodeInputs.at(key), false, deps); }
                        }
                    }
                } else if (kind == "Mix" || kind == "Layer") {
                    collectInputDep(nodeInputs.at("a"), true, deps);
                    collectInputDep(nodeInputs.at("b"), true, deps);
                    if (kind == "Mix") { collectInputDep(nodeInputs.at("weight"), false, deps); }
                } else {
                    collectInputDep(nodeInputs.at("surface"), true, deps);
                    collectInputDep(nodeInputs.at("emissive"), false, deps);
                    collectInputDep(nodeInputs.at("coverage"), false, deps);
                }

                for (auto it = deps.rbegin(); it != deps.rend(); ++it) {
                    workStack.push_back(VisitFrame{*it, false});
                }
                continue;
            }

            const auto get = [&](const char* name, bool surface = false) {
                return resolveInput(nodeInputs.at(name), surface);
            };
            Json value;
            if (kind == "Constant") { value = node.at("value"); }
            else if (kind == "Parameter") {
                requireMaterialGraph(node.at("slot").is_number_integer(), "Parameter slot must be an integer");
                const auto slot = node["slot"].get<int64_t>();
                requireMaterialGraph(slot >= 0 && slot < static_cast<int64_t>(render::kMaterialValueParameterSlotCount), "Parameter slot must be 0..15");
                const auto key = std::to_string(slot);
                requireMaterialGraph(!defaults.contains(key) || defaults[key] == node.at("default"), "Conflicting defaults for shared parameter slot");
                defaults[key] = node.at("default");
                if (node.contains("name") || node.contains("paramType") || node.contains("min") || node.contains("max")) {
                    const std::string paramName = node.contains("name") ? node["name"].get<std::string>() : std::string{};
                    const std::string paramType = node.contains("paramType") ? node["paramType"].get<std::string>() : std::string("vector");
                    const double paramMin = node.contains("min") ? node["min"].get<double>() : 0.0;
                    const double paramMax = node.contains("max") ? node["max"].get<double>() : 1.0;
                    requireMaterialGraph(paramType == "scalar" || paramType == "color" || paramType == "vector", "Unsupported parameter type");
                    requireMaterialGraph(std::isfinite(paramMin) && std::isfinite(paramMax) && paramMin <= paramMax, "Invalid parameter min/max range");
                    Json meta{{"slot", slot}, {"name", paramName}, {"type", paramType}, {"min", paramMin}, {"max", paramMax}};
                    const auto slotKey = static_cast<uint32_t>(slot);
                    requireMaterialGraph(!parameterMetadataBySlot.contains(slotKey) || parameterMetadataBySlot[slotKey] == meta,
                        "Conflicting metadata for shared parameter slot");
                    parameterMetadataBySlot[slotKey] = std::move(meta);
                }
                value = {{"op", "parameter"}, {"index", slot}};
            } else if (kind == "UV" || kind == "Position" || kind == "GeometryNormal" || kind == "BaseAlpha") {
                value = {{"op", kind == "UV" ? "uv" : kind == "Position" ? "position" : kind == "BaseAlpha" ? "alpha" : "geometryNormal"}};
            } else if (kind == "Texture") {
                const auto footprint = node.value("footprint", "RayCone");
                requireMaterialGraph(footprint == "RayCone" || footprint == "ExplicitLOD", "Graph texture requires RayCone or ExplicitLOD");
                value = {{"op","textureSampleLinear"},{"texture",node.at("texture")},{"footprint",footprint},{"args",Json::array({get("uv"),get("lod")})}};
            } else if (kind == "Noise2D") {
                value = {{"op","noise2D"},{"args",Json::array({get("uv"),get("scale")})}};
            } else if (kind == "NormalMap") { value = {{"op","normalMap"},{"args",Json::array({get("value")})}}; }
            else if (kind == "Swizzle") { value = {{"op","swizzle"},{"components",node.at("components")},{"args",Json::array({get("value")})}}; }
            else if (kind == "Math") {
                const auto op = node.at("operation").get<std::string>();
                const auto foundOp = kMathOps.find(op);
                requireMaterialGraph(foundOp != kMathOps.end(), "Unsupported Math operation " + op);
                Json args = Json::array({get("a")});
                if (foundOp->second.second > 1) { args.push_back(get("b")); }
                if (foundOp->second.second > 2) { args.push_back(get("t")); }
                value = {{"op", foundOp->second.first}, {"args", std::move(args)}};
            } else if (kind == "OpenPBR") {
                value = {{"openPBR",Json::object()}};
                for (const char* key : kOpenPbrCoreKeys) { value["openPBR"][key] = get(key); }
                for (const char* key : kOpenPbrOptionalKeys) {
                    if (nodeInputs.contains(key) && nodeInputs.at(key) != openPbrProtoInputs.at(key)) {
                        value["openPBR"][key] = resolveInput(nodeInputs.at(key), false);
                    }
                }
            } else if (kind == "DielectricCoat") {
                value = {{"op", "dielectricCoat"}, {"ior", get("ior")}, {"roughness", get("roughness")},
                         {"thickness", get("thickness")}, {"absorption", get("absorption")}, {"normalTS", get("normalTS")}};
                closureOrigins[id] = ClosureOrigin{.graphNodeId = id, .isOperator = false};
            } else if (kind == "CustomClosure") {
                const auto closureName = node.at("closure").get<std::string>();
                const auto registered = render::findCustomSurfaceClosure(closureName);
                requireMaterialGraph(registered.has_value(),
                    "Node " + std::to_string(id) + ": unknown custom closure '" + closureName + "'");
                Json resolvedInputs = Json::object();
                for (const auto& inputDesc : registered->inputs) {
                    if (nodeInputs.contains(inputDesc.name)) {
                        resolvedInputs[inputDesc.name] = resolveInput(nodeInputs.at(inputDesc.name), false);
                    } else if (inputDesc.isScalar) {
                        resolvedInputs[inputDesc.name] = inputDesc.defaultValue[0];
                    } else {
                        resolvedInputs[inputDesc.name] = Json::array({
                            inputDesc.defaultValue[0], inputDesc.defaultValue[1],
                            inputDesc.defaultValue[2], inputDesc.defaultValue[3]});
                    }
                }
                value = {{"op", "customClosure"}, {"name", closureName}, {"inputs", std::move(resolvedInputs)}};
                closureOrigins[id] = ClosureOrigin{.graphNodeId = id, .isOperator = false};
            } else if (kind == "Slab") {
                if (nodeInputs.contains("reflectance") && !nodeInputs.contains("diffuseAlbedo")) {
                    value = {{"op", "slab"},
                             {"reflectance", resolveInput(nodeInputs.at("reflectance"), false)},
                             {"opticalDepth", nodeInputs.contains("opticalDepth") ? resolveInput(nodeInputs.at("opticalDepth"), false) : Json(0.0)}};
                } else {
                    const auto opt = [&](const char* name, Json fallback) -> Json {
                        return nodeInputs.contains(name) ? resolveInput(nodeInputs.at(name), false) : std::move(fallback);
                    };
                    value = {{"op", "slab"},
                             {"diffuseAlbedo", get("diffuseAlbedo")},
                             {"f0", opt("f0", Json::array({.04, .04, .04, 0.}))},
                             {"f90", opt("f90", Json::array({1., 1., 1., 0.}))},
                             {"roughness", opt("roughness", Json(.35))},
                             {"anisotropy", opt("anisotropy", Json(0.))},
                             {"opticalDepth", opt("opticalDepth", Json::array({0., 0., 0., 0.}))},
                             {"fuzzWeight", opt("fuzzWeight", Json(0.))},
                             {"fuzzColor", opt("fuzzColor", Json::array({1., 1., 1., 0.}))},
                             {"fuzzRoughness", opt("fuzzRoughness", Json(.5))}};
                    if (nodeInputs.contains("normalTS")) {
                        value["normalTS"] = resolveInput(nodeInputs.at("normalTS"), false);
                    }
                }
                closureOrigins[id] = ClosureOrigin{.graphNodeId = id, .isOperator = false};
            } else if (kind == "Mix" || kind == "Layer") {
                const auto a = get("a", true), b = get("b", true);
                requireMaterialGraph(!a.contains("openPBR") && !b.contains("openPBR"), "Mix/Layer accepts Slab closures, not OpenPBR composites");
                value = {{"op",kind == "Mix" ? "mix" : "layer"},{"a",a},{"b",b}};
                if (kind == "Mix") { value["weight"] = get("weight"); }
                closureOrigins[id] = ClosureOrigin{
                    .graphNodeId = id,
                    .leftGraphId = static_cast<uint32_t>(nodeInputs.at("a").at("node").get<int64_t>()),
                    .rightGraphId = static_cast<uint32_t>(nodeInputs.at("b").at("node").get<int64_t>()),
                    .isOperator = true};
            } else {
                value = get("surface", true);
                value["outputs"] = {{"emissive",get("emissive")},{"coverage",get("coverage")}};
            }
            active.erase(id);
            done.insert(id);
            if (descriptor(kind).surface) {
                surfaces[id] = std::move(value);
            } else {
                definitions["n" + std::to_string(id)] = std::move(value);
            }
        }
        auto surface = surfaces.at(root);
        Json ir{{"version", surface.contains("openPBR") ? 2 : 3}, {"nodes",definitions}, {"outputs",surface.at("outputs")}};
        surface.erase("outputs");
        std::map<std::string, uint32_t> closureSourceNodeIds;
        if (surface.contains("openPBR")) {
            const std::map<std::string, std::string> absolute{{"baseColor","surfaceBaseColor"},{"metallic","surfaceMetallic"},{"roughness","surfaceRoughness"}};
            for (const auto& [key, value] : surface["openPBR"].items()) { ir["outputs"][absolute.contains(key) ? absolute.at(key) : key] = value; }
            ir["outputs"]["surfaceEmission"] = ir["outputs"]["emissive"];
            ir["outputs"].erase("emissive");
        } else {
            ir["closure"] = surface;
            if (rootNode.at("inputs").at("surface").is_object() &&
                rootNode.at("inputs").at("surface").contains("node")) {
                const uint32_t surfaceRootId = static_cast<uint32_t>(
                    rootNode.at("inputs").at("surface").at("node").get<int64_t>());
                struct OriginFrame
                {
                    uint32_t nodeId = 0;
                    std::string path;
                    uint32_t depth = 0;
                };
                std::vector<OriginFrame> originStack;
                originStack.push_back(OriginFrame{surfaceRootId, {}, 0});
                while (!originStack.empty()) {
                    auto current = std::move(originStack.back());
                    originStack.pop_back();
                    if (current.depth > 24) { continue; }
                    const auto it = closureOrigins.find(current.nodeId);
                    if (it == closureOrigins.end()) { continue; }
                    closureSourceNodeIds[current.path] = it->second.graphNodeId;
                    if (it->second.isOperator) {
                        const std::string rightPath = current.path.empty() ? "b" : (current.path + ".b");
                        const std::string leftPath = current.path.empty() ? "a" : (current.path + ".a");
                        originStack.push_back(OriginFrame{it->second.rightGraphId, rightPath, current.depth + 1});
                        originStack.push_back(OriginFrame{it->second.leftGraphId, leftPath, current.depth + 1});
                    }
                }
            }
        }
        Json parameterMetadata = Json::array();
        for (const auto& [slot, meta] : parameterMetadataBySlot) {
            parameterMetadata.push_back(meta);
        }
        if (!finish(ir, defaults, parameterMetadata, graph.dump(), outputSettings, output, error, profile,
                closureSourceNodeIds.empty() ? nullptr : &closureSourceNodeIds)) {
            throw std::runtime_error(error);
        }
        return true;
    } catch (const std::exception& exception) { error = "MaterialGraph: " + std::string(exception.what()); return false; }
}

// Implemented by the SDK expression parser; both frontends finish in the same IR validator.
bool compileMaterialFrontendIR(const Json& ir, const Json& defaults, CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile)
{
    return finish(ir, defaults, Json::array(), std::string{}, OutputMaterialSettings{}, output, error, profile, nullptr);
}

bool buildAppliedMaterialProperties(
    const scene::RenderMaterial& base,
    const CompiledMaterialFrontend& compiled,
    scene::RenderMaterial& outMaterial,
    std::string& error)
{
    error.clear();
    if (base.rtxcrHair) {
        error = "MaterialGraph targets lit Surface materials, not Fiber";
        return false;
    }
    if (base.unlit) {
        error = "MaterialGraph targets lit Surface materials, not unlit materials";
        return false;
    }
    if (base.diffuseTransmissionFactor != 0.0f) {
        error = "MaterialGraph does not support diffuse transmission";
        return false;
    }
    if (compiled.definition.surfaceProgram.empty()) {
        error = "Compiled material definition has no surfaceProgram";
        return false;
    }
    render::MaterialValueIR ir;
    try {
        ir = render::MaterialValueIR::parse(compiled.definition.surfaceProgram);
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
    auto after = base;
    after.valueProgram = compiled.definition.surfaceProgram;
    after.materialGraphSource = compiled.definition.materialGraphSource;
    for (const auto& feature : compiled.definition.schema.features) {
        if (feature.name == "alphaMode") {
            after.alphaMode = feature.defaultValue == "blend" ? "BLEND"
                : (feature.defaultValue == "mask" ? "MASK" : "OPAQUE");
        }
    }
    for (const auto& param : compiled.definition.schema.parameters) {
        if (param.name == "thinFabricGrazing" && param.defaultValue.is_number()) {
            after.thinFabricGrazing = param.defaultValue.get<float>();
        } else if (param.name == "thinFabricDenier" && param.defaultValue.is_number()) {
            after.thinFabricDenier = param.defaultValue.get<float>();
        }
    }
    after.valueParameters.fill(0.0f);
    try {
        for (const auto& [slot, value] : compiled.definition.valueParameters.items()) {
            const auto slotIndex = std::stoul(slot);
            if (slotIndex >= scene::kMaterialValueParameterSlots || !value.is_array() || value.size() != 4) {
                error = "Invalid compiled parameter slot '" + slot + "'";
                return false;
            }
            const auto offset = slotIndex * 4;
            for (size_t i = 0; i < 4; ++i) {
                const float v = value[i].get<float>();
                if (!std::isfinite(v) || std::abs(v) > 1e6f) {
                    error = "Compiled parameter slot " + slot + " contains nonfinite or out-of-range value";
                    return false;
                }
                after.valueParameters.at(offset + i) = v;
            }
        }
        after.valueParameterMetadata.clear();
        for (const auto& entry : compiled.definition.valueParameterMetadata) {
            after.valueParameterMetadata.push_back(scene::RenderMaterialValueParameterDesc{
                .slot = static_cast<uint32_t>(entry.at("slot").get<int64_t>()),
                .name = entry.value("name", std::string{}),
                .type = entry.value("type", std::string("vector")),
                .minimum = entry.value("min", 0.0f),
                .maximum = entry.value("max", 1.0f),
            });
        }
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
    const auto coverage = ir.slice(true);
    const auto surface = ir.slice(false);
    if (!coverage.outputs().empty() && after.alphaMode != "MASK") {
        error = "Coverage programs require alphaMode MASK on a Surface material";
        return false;
    }
    // GF2Toon uses the standard base-map opacity and shades each OIT layer
    // independently. Other Slabs retain the opaque / masked contract.
    if (surface.closure() && after.alphaMode == "BLEND" && !surface.isGF2Toon()) {
        error = "Only GF2Toon Slab closures support alphaMode BLEND";
        return false;
    }
    if (after.transmissionFactor != 0.0f && (surface.closure() || !surface.outputs().contains("attenuationColor"))) {
        error = "Transmission requires an OpenPBR program with explicit attenuationColor";
        return false;
    }
    outMaterial = std::move(after);
    return true;
}

bool applyMaterialBatchSnapshots(
    scene::SceneDocument& document,
    std::span<const MaterialPropertiesSnapshot> snapshots,
    std::string& error)
{
    error.clear();
    if (snapshots.empty()) {
        error = "Material batch snapshots must not be empty";
        return false;
    }
    const auto materialCount = document.materials().size();
    std::vector<MaterialPropertiesSnapshot> rollback;
    rollback.reserve(snapshots.size());
    for (const auto& snapshot : snapshots) {
        if (snapshot.materialIndex < 0 || static_cast<size_t>(snapshot.materialIndex) >= materialCount) {
            error = "Material[" + std::to_string(snapshot.materialIndex) + "]: index out of range (scene has " +
                std::to_string(materialCount) + " materials)";
            return false;
        }
    }
    for (const auto& snapshot : snapshots) {
        const auto previous = document.materials()[snapshot.materialIndex];
        if (!document.setMaterialProperties(snapshot.materialIndex, snapshot.properties)) {
            for (auto it = rollback.rbegin(); it != rollback.rend(); ++it) {
                (void)document.setMaterialProperties(it->materialIndex, it->properties);
            }
            error = materialLabel(snapshot.materialIndex, previous.name) + ": SceneDocument rejected material properties";
            return false;
        }
        rollback.push_back(MaterialPropertiesSnapshot{snapshot.materialIndex, previous});
    }
    return true;
}

bool applyCompiledMaterialToScene(
    scene::SceneDocument& document,
    std::span<const int32_t> materialIndices,
    const CompiledMaterialFrontend& compiled,
    MaterialBatchApplyTransaction& transaction,
    std::string& error)
{
    error.clear();
    if (materialIndices.empty()) {
        error = "Select at least one target material";
        return false;
    }
    const auto& currentMaterials = document.materials();
    std::vector<int32_t> uniqueIndices;
    uniqueIndices.reserve(materialIndices.size());
    for (int32_t idx : materialIndices) {
        if (idx < 0 || static_cast<size_t>(idx) >= currentMaterials.size()) {
            error = "Material[" + std::to_string(idx) + "]: index out of range (scene has " +
                std::to_string(currentMaterials.size()) + " materials)";
            return false;
        }
        if (std::find(uniqueIndices.begin(), uniqueIndices.end(), idx) == uniqueIndices.end()) {
            uniqueIndices.push_back(idx);
        }
    }
    std::vector<scene::RenderMaterial> candidates(currentMaterials.begin(), currentMaterials.end());
    MaterialBatchApplyTransaction candidateTx;
    candidateTx.before.reserve(uniqueIndices.size());
    candidateTx.after.reserve(uniqueIndices.size());
    for (int32_t idx : uniqueIndices) {
        const auto& before = currentMaterials[idx];
        scene::RenderMaterial after;
        std::string materialError;
        if (!buildAppliedMaterialProperties(before, compiled, after, materialError)) {
            error = materialLabel(idx, before.name) + ": " + materialError;
            return false;
        }
        candidates[idx] = after;
        candidateTx.before.push_back(MaterialPropertiesSnapshot{idx, before});
        candidateTx.after.push_back(MaterialPropertiesSnapshot{idx, std::move(after)});
    }
    if (!validateSceneProgramBudgets(candidates, error)) {
        return false;
    }
    if (!applyMaterialBatchSnapshots(document, candidateTx.after, error)) {
        return false;
    }
    transaction = std::move(candidateTx);
    return true;
}

bool undoMaterialBatchApply(
    scene::SceneDocument& document,
    const MaterialBatchApplyTransaction& transaction,
    std::string& error)
{
    return applyMaterialBatchSnapshots(document, transaction.before, error);
}

bool redoMaterialBatchApply(
    scene::SceneDocument& document,
    const MaterialBatchApplyTransaction& transaction,
    std::string& error)
{
    return applyMaterialBatchSnapshots(document, transaction.after, error);
}

bool compileSceneMaterialsBatch(
    const std::filesystem::path& inputPath,
    const std::filesystem::path& outputDirectory,
    SceneMaterialBatchCompileResult& result,
    std::string& error,
    const render::RealtimeBackendProfile& profile)
{
    error.clear();
    try {
        struct PreparedMaterialExport
        {
            uint32_t materialIndex = 0;
            std::string materialName;
            std::string stem;
            MaterialDefinition definition;
            MaterialInstance instance;
            Json reflection;
            uint64_t signature = 0;
        };

        std::vector<PreparedMaterialExport> prepared;
        std::vector<scene::RenderMaterial> sceneBudgetMaterials;
        std::set<std::string> usedStems;

        const auto filename = inputPath.filename().string();
        const bool isMetallicSceneJson = filename.size() >= 20 &&
            filename.compare(filename.size() - 20, 20, ".metallic_scene.json") == 0;
        bool handledAsBatchManifest = false;

        if (!isMetallicSceneJson && inputPath.extension() == ".json") {
            const Json manifest = Json::parse(readTextFileLimited(inputPath, 4 * 1024 * 1024));
            if (manifest.is_object() && manifest.contains("materials") && manifest["materials"].is_array()) {
                handledAsBatchManifest = true;
                const auto& items = manifest["materials"];
                requireMaterialGraph(!items.empty(), "Batch manifest contains no materials");
                const auto baseDir = inputPath.parent_path();
                prepared.reserve(items.size());
                sceneBudgetMaterials.reserve(items.size());
                for (size_t i = 0; i < items.size(); ++i) {
                    const auto& item = items[i];
                    requireMaterialGraph(item.is_object(), "Material[" + std::to_string(i) + "]: batch entry must be an object");
                    const std::string name = item.contains("name") && item["name"].is_string() && !item["name"].get<std::string>().empty()
                        ? item["name"].get<std::string>()
                        : ("Material_" + std::to_string(i));
                    const std::string label = materialLabel(static_cast<int32_t>(i), name);
                    const bool hasGraph = item.contains("graph");
                    const bool hasSlang = item.contains("slang");
                    const bool hasValueProgram = item.contains("valueProgram");
                    requireMaterialGraph(int(hasGraph) + int(hasSlang) + int(hasValueProgram) == 1,
                        label + ": batch entry must specify exactly one of 'graph', 'slang', or 'valueProgram'");
                    const Json paramDefaults = item.contains("parameters") ? item["parameters"] : Json::object();
                    requireMaterialGraph(paramDefaults.is_object(), label + ": 'parameters' must be an object");
                    CompiledMaterialFrontend compiled;
                    std::string compileError;
                    bool ok = false;
                    if (hasGraph) {
                        Json graphJson;
                        if (item["graph"].is_object()) {
                            graphJson = item["graph"];
                        } else if (item["graph"].is_string()) {
                            const auto graphPath = baseDir / item["graph"].get<std::string>();
                            graphJson = Json::parse(readTextFileLimited(graphPath, 262144));
                        } else {
                            throw std::runtime_error(label + ": 'graph' must be an object or path string");
                        }
                        ok = compileMaterialGraph(graphJson, compiled, compileError, profile);
                    } else if (hasSlang) {
                        requireMaterialGraph(item["slang"].is_string(), label + ": 'slang' must be source text or a .material.slang path");
                        std::string slangSource = item["slang"].get<std::string>();
                        const std::filesystem::path maybePath = baseDir / slangSource;
                        if (maybePath.extension() == ".slang" && std::filesystem::exists(maybePath)) {
                            slangSource = readTextFileLimited(maybePath, 262144);
                        }
                        ok = compileSlangMaterial(slangSource, paramDefaults, compiled, compileError, profile);
                    } else {
                        Json irJson = item["valueProgram"].is_string()
                            ? Json::parse(item["valueProgram"].get<std::string>())
                            : item["valueProgram"];
                        ok = finish(irJson, paramDefaults, Json::array(), std::string{}, OutputMaterialSettings{},
                            compiled, compileError, profile, nullptr);
                    }
                    if (!ok) {
                        throw std::runtime_error(label + ": " + compileError);
                    }
                    scene::RenderMaterial budgetMat;
                    budgetMat.name = name;
                    if (item.contains("alphaMode") && item["alphaMode"].is_string()) {
                        budgetMat.alphaMode = item["alphaMode"].get<std::string>();
                    }
                    scene::RenderMaterial appliedMat;
                    std::string applyError;
                    if (!buildAppliedMaterialProperties(budgetMat, compiled, appliedMat, applyError)) {
                        throw std::runtime_error(label + ": " + applyError);
                    }
                    sceneBudgetMaterials.push_back(std::move(appliedMat));

                    const std::string stem = makeSafeMaterialStem(static_cast<uint32_t>(i), name, usedStems);
                    MaterialInstance instance;
                    instance.definition = "asset://" + stem + ".materialdef";
                    Json reflection = compiled.reflection;
                    reflection["materialIndex"] = i;
                    reflection["materialName"] = name;
                    reflection["implementation"] = compiled.definition.implementation;
                    prepared.push_back(PreparedMaterialExport{
                        .materialIndex = static_cast<uint32_t>(i),
                        .materialName = name,
                        .stem = stem,
                        .definition = std::move(compiled.definition),
                        .instance = std::move(instance),
                        .reflection = std::move(reflection),
                        .signature = compiled.signature,
                    });
                }
            }
        }

        if (!handledAsBatchManifest) {
            scene::SceneDocument document;
            if (!document.load(inputPath)) {
                throw std::runtime_error("Cannot load scene '" + inputPath.string() + "': " +
                    document.lastLoadResult().error);
            }
            if (!document.documentWarning().empty()) {
                throw std::runtime_error("Scene document warning in '" + inputPath.string() + "': " +
                    document.documentWarning());
            }
            const auto& materials = document.materials();
            requireMaterialGraph(!materials.empty(), "Scene contains no materials: " + inputPath.string());
            prepared.reserve(materials.size());
            sceneBudgetMaterials.assign(materials.begin(), materials.end());
            for (size_t i = 0; i < materials.size(); ++i) {
                const auto& mat = materials[i];
                const std::string name = mat.name.empty() ? ("Material_" + std::to_string(i)) : mat.name;
                const std::string label = materialLabel(static_cast<int32_t>(i), name);
                const std::string stem = makeSafeMaterialStem(static_cast<uint32_t>(i), name, usedStems);

                PreparedMaterialExport entry;
                entry.materialIndex = static_cast<uint32_t>(i);
                entry.materialName = name;
                entry.stem = stem;
                entry.instance.definition = "asset://" + stem + ".materialdef";

                if (!mat.materialGraphSource.empty()) {
                    CompiledMaterialFrontend compiled;
                    std::string compileError;
                    Json graphJson;
                    try {
                        graphJson = Json::parse(mat.materialGraphSource);
                    } catch (const std::exception& ex) {
                        throw std::runtime_error(label + ": Invalid materialGraphSource JSON: " + ex.what());
                    }
                    if (!compileMaterialGraph(graphJson, compiled, compileError, profile)) {
                        throw std::runtime_error(label + ": " + compileError);
                    }
                    entry.definition = std::move(compiled.definition);
                    entry.reflection = std::move(compiled.reflection);
                    entry.signature = compiled.signature;
                    // Preserve runtime instance parameter overrides from the scene material.
                    for (uint32_t slot = 0; slot < scene::kMaterialValueParameterSlots; ++slot) {
                        const auto slotKey = std::to_string(slot);
                        if (entry.definition.valueParameters.contains(slotKey)) {
                            const size_t baseOffset = slot * 4;
                            entry.instance.valueParameters[slotKey] = Json::array({
                                mat.valueParameters[baseOffset + 0], mat.valueParameters[baseOffset + 1],
                                mat.valueParameters[baseOffset + 2], mat.valueParameters[baseOffset + 3]});
                        }
                    }
                } else if (!mat.valueProgram.empty()) {
                    Json paramDefaults = Json::object();
                    Json paramMeta = Json::array();
                    for (const auto& meta : mat.valueParameterMetadata) {
                        paramMeta.push_back({
                            {"slot", meta.slot}, {"name", meta.name}, {"type", meta.type},
                            {"min", meta.minimum}, {"max", meta.maximum}});
                    }
                    render::MaterialValueIR parsed;
                    try {
                        parsed = render::MaterialValueIR::parse(mat.valueProgram, profile);
                    } catch (const std::exception& ex) {
                        throw std::runtime_error(label + ": " + ex.what());
                    }
                    for (uint32_t slot = 0; slot < scene::kMaterialValueParameterSlots; ++slot) {
                        if ((parsed.usage().parameterMask & (1u << slot)) != 0) {
                            const size_t baseOffset = slot * 4;
                            paramDefaults[std::to_string(slot)] = Json::array({
                                mat.valueParameters[baseOffset + 0], mat.valueParameters[baseOffset + 1],
                                mat.valueParameters[baseOffset + 2], mat.valueParameters[baseOffset + 3]});
                        }
                    }
                    OutputMaterialSettings settings;
                    settings.alphaMode = mat.alphaMode == "BLEND" ? "blend"
                        : (mat.alphaMode == "MASK" ? "mask" : "auto");
                    settings.thinFabricGrazing = mat.thinFabricGrazing;
                    settings.thinFabricDenier = mat.thinFabricDenier;
                    CompiledMaterialFrontend compiled;
                    std::string compileError;
                    if (!finish(Json::parse(mat.valueProgram), paramDefaults, paramMeta, std::string{}, settings,
                            compiled, compileError, profile, nullptr)) {
                        throw std::runtime_error(label + ": " + compileError);
                    }
                    entry.definition = std::move(compiled.definition);
                    entry.reflection = std::move(compiled.reflection);
                    entry.signature = compiled.signature;
                } else {
                    // Standard OpenPBRComposite.Surface or RTXCRChiang.DOTS material without custom IR.
                    entry.definition = mat.rtxcrHair ? defaultRTXCRChiangDefinition() : defaultOpenPBRDefinition();
                    const std::string serializedDef = serializeMaterialDefinition(entry.definition);
                    MaterialDefinition checked;
                    std::string checkError;
                    if (!deserializeMaterialDefinition(serializedDef, checked, checkError)) {
                        throw std::runtime_error(label + ": " + checkError);
                    }
                    entry.signature = fnv1a64(entry.definition.implementation + ":" + mat.alphaMode +
                        (mat.unlit ? ":unlit" : ":lit") + (mat.doubleSided ? ":ds" : ":ss"));
                    entry.reflection = {
                        {"signature", entry.signature},
                        {"implementation", entry.definition.implementation},
                        {"alphaMode", mat.alphaMode},
                        {"doubleSided", mat.doubleSided},
                        {"unlit", mat.unlit},
                        {"sideEffects", false},
                        {"sourceColorSpace", "lin_rec709"},
                    };
                    if (!mat.rtxcrHair) {
                        entry.instance.parameters["baseColor"] = {mat.baseColorFactor.x, mat.baseColorFactor.y, mat.baseColorFactor.z};
                        entry.instance.parameters["metalness"] = mat.metallicFactor;
                        entry.instance.parameters["roughness"] = mat.roughnessFactor;
                    }
                }
                entry.reflection["materialIndex"] = i;
                entry.reflection["materialName"] = name;
                entry.reflection["implementation"] = entry.definition.implementation;
                prepared.push_back(std::move(entry));
            }
        }

        // Validate scene-wide 64-program budget before publishing any output file.
        std::string budgetError;
        if (!validateSceneProgramBudgets(sceneBudgetMaterials, budgetError, profile)) {
            throw std::runtime_error(budgetError);
        }

        // All materials validated; atomically write outputs.
        std::filesystem::create_directories(outputDirectory);
        SceneMaterialBatchCompileResult outResult;
        outResult.inputPath = inputPath;
        outResult.outputDirectory = outputDirectory;
        outResult.manifestPath = outputDirectory / "SceneMaterials.manifest.json";
        Json manifestEntries = Json::array();

        for (auto& item : prepared) {
            const auto defPath = outputDirectory / (item.stem + ".materialdef");
            const auto instPath = outputDirectory / (item.stem + ".material");
            const auto reflPath = outputDirectory / (item.stem + ".reflection.json");
            writeTextFileStrict(defPath, serializeMaterialDefinition(item.definition));
            writeTextFileStrict(instPath, serializeMaterialInstance(item.instance));
            writeTextFileStrict(reflPath, item.reflection.dump(2));
            manifestEntries.push_back({
                {"materialIndex", item.materialIndex},
                {"materialName", item.materialName},
                {"stem", item.stem},
                {"implementation", item.definition.implementation},
                {"signature", item.signature},
                {"definition", defPath.filename().generic_string()},
                {"instance", instPath.filename().generic_string()},
                {"reflection", reflPath.filename().generic_string()},
            });
            outResult.materials.push_back(SceneMaterialBatchEntryResult{
                .materialIndex = item.materialIndex,
                .materialName = std::move(item.materialName),
                .stem = std::move(item.stem),
                .definitionPath = defPath,
                .instancePath = instPath,
                .reflectionPath = reflPath,
                .signature = item.signature,
                .reflection = std::move(item.reflection),
            });
        }
        const Json manifestDoc{
            {"type", "Metallic.MaterialSceneCompileManifest"},
            {"version", 1},
            {"input", inputPath.generic_string()},
            {"materialCount", outResult.materials.size()},
            {"materials", std::move(manifestEntries)},
        };
        writeTextFileStrict(outResult.manifestPath, manifestDoc.dump(2));
        result = std::move(outResult);
        return true;
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
}
} // namespace metallic::material
