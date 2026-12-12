#include "Runtime/Material/MaterialGraph.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

namespace metallic::material {
namespace {
using Json = nlohmann::json;
void require(bool valid, const std::string& message)
{
    if (!valid) { throw std::runtime_error(message); }
}
const MaterialGraphNodeDesc& descriptor(std::string_view kind)
{
    for (const auto& desc : materialGraphNodes()) { if (desc.kind == kind) { return desc; } }
    throw std::runtime_error("Unknown MaterialGraph node: " + std::string(kind));
}
struct OutputMaterialSettings
{
    std::string alphaMode = "auto";
    double thinFabricGrazing = 1.0;
    double thinFabricDenier = 0.0;
};

bool finish(const Json& irSource, const Json& defaults, const Json& parameterMetadata,
    const std::string& materialGraphSource, const OutputMaterialSettings& outputSettings,
    CompiledMaterialFrontend& output, std::string& error)
{
    try {
        auto source = irSource;
        auto ir = render::MaterialValueIR::parse(source.dump());
        // Opaque output is the default. Do not publish an unnecessary Coverage
        // program: the runtime deliberately reserves those for MASK surfaces.
        if (const auto coverage = ir.outputs().find("coverage"); coverage != ir.outputs().end()) {
            const auto& node = ir.nodes()[coverage->second];
            if (node.op == render::MaterialValueOp::Constant && node.constant[0] == 1.0f) {
                source["outputs"].erase("coverage");
                ir = render::MaterialValueIR::parse(source.dump());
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
            require(render::isCoverageSupportedOp(node.op), "Coverage supports arithmetic/UV/parameters/BaseAlpha/Noise2D; general texture and geometry operations require Surface");
        }
        for (const auto& node : surfaceIR.nodes()) {
            require(node.op != render::MaterialValueOp::Alpha, "BaseAlpha is a Coverage-only input");
        }
        require(outputSettings.alphaMode == "auto" || outputSettings.alphaMode == "opaque" ||
            outputSettings.alphaMode == "mask" || outputSettings.alphaMode == "blend",
            "Output alphaMode must be auto, opaque, mask, or blend");
        require(std::isfinite(outputSettings.thinFabricGrazing) &&
            outputSettings.thinFabricGrazing >= 0.0 && outputSettings.thinFabricGrazing <= 4.0,
            "Output thinFabricGrazing must be in [0, 4]");
        require(std::isfinite(outputSettings.thinFabricDenier) &&
            outputSettings.thinFabricDenier >= 0.0 && outputSettings.thinFabricDenier <= 120.0,
            "Output thinFabricDenier must be in [0, 120]");
        std::string resolvedAlphaMode = ir.outputs().contains("coverage") ? "mask" : "opaque";
        if (outputSettings.alphaMode == "blend") {
            require(!ir.outputs().contains("coverage"),
                "ALPHA_BLEND uses baseColor alpha with thin-fabric grazing controls; custom Coverage IR requires alphaMode mask");
            resolvedAlphaMode = "blend";
        } else if (outputSettings.alphaMode == "mask") {
            resolvedAlphaMode = "mask";
        } else if (outputSettings.alphaMode == "opaque") {
            require(!ir.outputs().contains("coverage"),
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
            const auto lowered = render::lowerMaterialClosure(*ir.closure());
            candidate.reflection["closureFamily"] = static_cast<uint32_t>(lowered.family);
            candidate.reflection["closureRecords"] = lowered.complexity.closureRecordCount;
            candidate.reflection["operatorCount"] = lowered.complexity.operatorCount;
            candidate.reflection["layerDepth"] = lowered.complexity.layerDepth;
            candidate.reflection["normalBasisCount"] = lowered.complexity.normalBasisCount;
            candidate.reflection["dielectricCoat"] = lowered.packet.control[3] > 0;
            candidate.reflection["reduced"] = lowered.complexity.reduced;
            candidate.reflection["payloadBytes"] = lowered.complexity.payloadBytes;
        } else { candidate.reflection["closureFamily"] = "OpenPBRComposite"; }
        output = std::move(candidate);
        error.clear();
        return true;
    } catch (const std::exception& exception) { error = exception.what(); return false; }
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

bool compileMaterialGraph(const Json& graph, CompiledMaterialFrontend& output, std::string& error)
{
    try {
        require(graph.is_object() && graph.value("type", "") == "Metallic.MaterialGraph" && graph.at("version") == 1,
            "Unsupported MaterialGraph format");
        require(graph.at("nodes").is_array() && graph["nodes"].size() <= 128, "MaterialGraph allows at most 128 nodes");
        std::map<uint32_t, Json> nodes;
        Json defaults = Json::object(), definitions = Json::object();
        std::map<uint32_t, Json> parameterMetadataBySlot;
        for (const auto& node : graph["nodes"]) {
            require(node.at("id").is_number_integer(), "Graph node ID must be an integer");
            const auto id = node["id"].get<int64_t>();
            require(id > 0 && id <= 100000 && !nodes.contains(static_cast<uint32_t>(id)), "Duplicate or invalid graph node ID");
            const auto& desc = descriptor(node.at("kind").get<std::string>());
            require(node.at("inputs").is_object(), "Node inputs must be an object");
            for (const auto& [key, value] : node["inputs"].items()) {
                const bool legacyReflectance = desc.kind == "Slab" && key == "reflectance";
                require(legacyReflectance || std::find(desc.inputs.begin(), desc.inputs.end(), key) != desc.inputs.end(),
                    "Node " + std::to_string(id) + ": unknown input " + key);
            }
            nodes.emplace(static_cast<uint32_t>(id), node);
        }
        std::set<uint32_t> active, done;
        std::map<uint32_t, Json> surfaces;
        std::function<Json(uint32_t)> visit;
        const auto input = [&](const Json& value, bool surface) -> Json {
            if (value.is_object() && value.contains("node")) {
                require(value.size() == 1 && value["node"].is_number_integer(), "Invalid graph link");
                const auto id = value["node"].get<int64_t>();
                require(id > 0 && id <= 100000 && nodes.contains(static_cast<uint32_t>(id)), "Link references missing node");
                const auto& source = descriptor(nodes.at(static_cast<uint32_t>(id)).at("kind").get<std::string>());
                require(source.surface == surface && source.kind != "Output", "Value / Surface pin type mismatch");
                return visit(static_cast<uint32_t>(id));
            }
            require(!surface, "Surface input must be linked");
            // Literals and read-only IR input expressions share the established validator.
            return value;
        };
        visit = [&](uint32_t id) -> Json {
            require(!active.contains(id), "Graph cycle at node " + std::to_string(id));
            const auto& node = nodes.at(id);
            const auto kind = node.at("kind").get<std::string>();
            if (done.contains(id)) { return descriptor(kind).surface ? surfaces.at(id) : Json{{"ref", "n" + std::to_string(id)}}; }
            active.insert(id);
            const auto get = [&](const char* name, bool surface = false) { return input(node.at("inputs").at(name), surface); };
            Json value;
            if (kind == "Constant") { value = node.at("value"); }
            else if (kind == "Parameter") {
                require(node.at("slot").is_number_integer(), "Parameter slot must be an integer");
                const auto slot = node["slot"].get<int64_t>();
                require(slot >= 0 && slot < static_cast<int64_t>(render::kMaterialValueParameterSlotCount), "Parameter slot must be 0..15");
                const auto key = std::to_string(slot);
                require(!defaults.contains(key) || defaults[key] == node.at("default"), "Conflicting defaults for shared parameter slot");
                defaults[key] = node.at("default");
                if (node.contains("name") || node.contains("paramType") || node.contains("min") || node.contains("max")) {
                    const std::string paramName = node.contains("name") ? node["name"].get<std::string>() : std::string{};
                    const std::string paramType = node.contains("paramType") ? node["paramType"].get<std::string>() : std::string("vector");
                    const double paramMin = node.contains("min") ? node["min"].get<double>() : 0.0;
                    const double paramMax = node.contains("max") ? node["max"].get<double>() : 1.0;
                    require(paramType == "scalar" || paramType == "color" || paramType == "vector", "Unsupported parameter type");
                    require(std::isfinite(paramMin) && std::isfinite(paramMax) && paramMin <= paramMax, "Invalid parameter min/max range");
                    Json meta{{"slot", slot}, {"name", paramName}, {"type", paramType}, {"min", paramMin}, {"max", paramMax}};
                    const auto slotKey = static_cast<uint32_t>(slot);
                    require(!parameterMetadataBySlot.contains(slotKey) || parameterMetadataBySlot[slotKey] == meta,
                        "Conflicting metadata for shared parameter slot");
                    parameterMetadataBySlot[slotKey] = std::move(meta);
                }
                value = {{"op", "parameter"}, {"index", slot}};
            } else if (kind == "UV" || kind == "Position" || kind == "GeometryNormal" || kind == "BaseAlpha") {
                value = {{"op", kind == "UV" ? "uv" : kind == "Position" ? "position" : kind == "BaseAlpha" ? "alpha" : "geometryNormal"}};
            } else if (kind == "Texture") {
                const auto footprint = node.value("footprint", "RayCone");
                require(footprint == "RayCone" || footprint == "ExplicitLOD", "Graph texture requires RayCone or ExplicitLOD");
                value = {{"op","textureSampleLinear"},{"texture",node.at("texture")},{"footprint",footprint},{"args",Json::array({get("uv"),get("lod")})}};
            } else if (kind == "Noise2D") {
                value = {{"op","noise2D"},{"args",Json::array({get("uv"),get("scale")})}};
            } else if (kind == "NormalMap") { value = {{"op","normalMap"},{"args",Json::array({get("value")})}}; }
            else if (kind == "Swizzle") { value = {{"op","swizzle"},{"components",node.at("components")},{"args",Json::array({get("value")})}}; }
            else if (kind == "Math") {
                const auto op = node.at("operation").get<std::string>();
                static const std::map<std::string, std::pair<const char*, int>> mathOps{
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
                const auto foundOp = mathOps.find(op);
                require(foundOp != mathOps.end(), "Unsupported Math operation " + op);
                Json args = Json::array({get("a")});
                if (foundOp->second.second > 1) { args.push_back(get("b")); }
                if (foundOp->second.second > 2) { args.push_back(get("t")); }
                value = {{"op", foundOp->second.first}, {"args", args}};
            } else if (kind == "OpenPBR") {
                value = {{"openPBR",Json::object()}};
                static const std::array<const char*, 6> coreKeys{
                    "baseColor", "metallic", "roughness", "normalTS", "coatWeight", "coatRoughness"};
                for (const char* key : coreKeys) { value["openPBR"][key] = get(key); }
                const auto& nodeInputs = node.at("inputs");
                const auto protoInputs = makeMaterialGraphNode("OpenPBR", 0).at("inputs");
                static const std::array<const char*, 10> optionalKeys{
                    "coatIOR", "fuzzWeight", "fuzzColor", "fuzzRoughness", "specularAnisotropy", "anisotropyTangent",
                    "subsurfaceWeight", "subsurfaceColor", "subsurfaceRadius", "baseDiffuseRoughness"};
                for (const char* key : optionalKeys) {
                    if (nodeInputs.contains(key) && nodeInputs.at(key) != protoInputs.at(key)) {
                        value["openPBR"][key] = input(nodeInputs.at(key), false);
                    }
                }
            } else if (kind == "DielectricCoat") {
                value = {{"op", "dielectricCoat"}, {"ior", get("ior")}, {"roughness", get("roughness")},
                         {"thickness", get("thickness")}, {"absorption", get("absorption")}, {"normalTS", get("normalTS")}};
            } else if (kind == "Slab") {
                const auto& nodeInputs = node.at("inputs");
                if (nodeInputs.contains("reflectance") && !nodeInputs.contains("diffuseAlbedo")) {
                    value = {{"op", "slab"},
                             {"reflectance", input(nodeInputs.at("reflectance"), false)},
                             {"opticalDepth", nodeInputs.contains("opticalDepth") ? input(nodeInputs.at("opticalDepth"), false) : Json(0.0)}};
                } else {
                    const auto opt = [&](const char* name, Json fallback) -> Json {
                        return nodeInputs.contains(name) ? input(nodeInputs.at(name), false) : std::move(fallback);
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
                        value["normalTS"] = input(nodeInputs.at("normalTS"), false);
                    }
                }
            } else if (kind == "Mix" || kind == "Layer") {
                const auto a = get("a", true), b = get("b", true);
                require(!a.contains("openPBR") && !b.contains("openPBR"), "Mix/Layer accepts Slab closures, not OpenPBR composites");
                value = {{"op",kind == "Mix" ? "mix" : "layer"},{"a",a},{"b",b}};
                if (kind == "Mix") { value["weight"] = get("weight"); }
            } else {
                value = get("surface", true);
                value["outputs"] = {{"emissive",get("emissive")},{"coverage",get("coverage")}};
            }
            active.erase(id); done.insert(id);
            if (descriptor(kind).surface) { surfaces[id] = value; return value; }
            definitions["n" + std::to_string(id)] = value;
            return Json{{"ref", "n" + std::to_string(id)}};
        };
        require(graph.at("output").is_number_integer(), "Output node ID must be an integer");
        const auto rootValue = graph["output"].get<int64_t>();
        require(rootValue > 0 && rootValue <= 100000, "Invalid output node ID");
        const auto root = static_cast<uint32_t>(rootValue);
        require(nodes.contains(root) && nodes.at(root).at("kind") == "Output", "Graph requires an Output root");
        const auto& rootNode = nodes.at(root);
        OutputMaterialSettings outputSettings;
        if (rootNode.contains("alphaMode")) {
            require(rootNode["alphaMode"].is_string(), "Output alphaMode must be a string");
            outputSettings.alphaMode = rootNode["alphaMode"].get<std::string>();
        }
        if (rootNode.contains("thinFabricGrazing")) {
            require(rootNode["thinFabricGrazing"].is_number(), "Output thinFabricGrazing must be numeric");
            outputSettings.thinFabricGrazing = rootNode["thinFabricGrazing"].get<double>();
        }
        if (rootNode.contains("thinFabricDenier")) {
            require(rootNode["thinFabricDenier"].is_number(), "Output thinFabricDenier must be numeric");
            outputSettings.thinFabricDenier = rootNode["thinFabricDenier"].get<double>();
        }
        auto surface = visit(root);
        Json ir{{"version", surface.contains("openPBR") ? 2 : 3}, {"nodes",definitions}, {"outputs",surface.at("outputs")}};
        surface.erase("outputs");
        if (surface.contains("openPBR")) {
            const std::map<std::string, std::string> absolute{{"baseColor","surfaceBaseColor"},{"metallic","surfaceMetallic"},{"roughness","surfaceRoughness"}};
            for (const auto& [key, value] : surface["openPBR"].items()) { ir["outputs"][absolute.contains(key) ? absolute.at(key) : key] = value; }
            ir["outputs"]["surfaceEmission"] = ir["outputs"]["emissive"];
            ir["outputs"].erase("emissive");
        } else { ir["closure"] = surface; }
        Json parameterMetadata = Json::array();
        for (const auto& [slot, meta] : parameterMetadataBySlot) {
            parameterMetadata.push_back(meta);
        }
        if (!finish(ir, defaults, parameterMetadata, graph.dump(), outputSettings, output, error)) { throw std::runtime_error(error); }
        return true;
    } catch (const std::exception& exception) { error = "MaterialGraph: " + std::string(exception.what()); return false; }
}

// Implemented by the SDK expression parser; both frontends finish in the same IR validator.
bool compileMaterialFrontendIR(const Json& ir, const Json& defaults, CompiledMaterialFrontend& output, std::string& error)
{
    return finish(ir, defaults, Json::array(), std::string{}, OutputMaterialSettings{}, output, error);
}
} // namespace metallic::material
