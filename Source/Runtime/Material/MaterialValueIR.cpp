#include "Runtime/Material/MaterialValueIR.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>

namespace metallic::render {
namespace {
using Json = nlohmann::json;
void require(bool condition, const char* message)
{
    if (!condition) { throw std::runtime_error(message); }
}
void require(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}
bool isValidClosureIdentifier(std::string_view name)
{
    if (name.empty() || name.size() > 64) { return false; }
    const auto first = static_cast<unsigned char>(name[0]);
    if (!std::isalpha(first) && first != '_') { return false; }
    for (char ch : name) {
        const auto c = static_cast<unsigned char>(ch);
        if (!std::isalnum(c) && c != '_') { return false; }
    }
    return true;
}

struct CustomClosureRegistryState
{
    std::mutex mutex;
    std::map<std::string, CustomSurfaceClosureDesc> closures;

    CustomClosureRegistryState()
    {
        CustomSurfaceClosureDesc orenNayar;
        orenNayar.name = "OrenNayar";
        orenNayar.kernelId = kSlabCustomKernelOrenNayar;
        orenNayar.inputs = {
            {"diffuseAlbedo", {0.5f, 0.5f, 0.5f, 0.0f}, false},
            {"roughness", {0.6f, 0.6f, 0.6f, 0.6f}, true},
            {"normalTS", {0.0f, 0.0f, 1.0f, 0.0f}, false},
        };
        orenNayar.lowerToClosureIR = [](const std::map<std::string, Json>& inputs) -> Json {
            Json slab{
                {"op", "slab"},
                {"customKernel", static_cast<uint32_t>(kSlabCustomKernelOrenNayar)},
                {"diffuseAlbedo", inputs.at("diffuseAlbedo")},
                {"f0", Json::array({0.0, 0.0, 0.0, 0.0})},
                {"f90", Json::array({0.0, 0.0, 0.0, 0.0})},
                {"roughness", inputs.at("roughness")},
                {"anisotropy", 0.0},
                {"opticalDepth", Json::array({0.0, 0.0, 0.0, 0.0})},
                {"fuzzWeight", 0.0},
                {"fuzzColor", Json::array({1.0, 1.0, 1.0, 0.0})},
                {"fuzzRoughness", 0.5},
            };
            if (const auto it = inputs.find("normalTS"); it != inputs.end()) {
                slab["normalTS"] = it->second;
            }
            return slab;
        };
        closures.emplace(orenNayar.name, std::move(orenNayar));

        CustomSurfaceClosureDesc stylizedToon;
        stylizedToon.name = "StylizedToon";
        stylizedToon.kernelId = kSlabCustomKernelStylizedToon;
        stylizedToon.inputs = {
            {"baseColor",      {0.75f, 0.75f, 0.75f, 0.0f}, false},
            {"shadowTint",     {0.58f, 0.48f, 0.66f, 0.0f}, false},
            {"terminatorTint", {0.96f, 0.52f, 0.46f, 0.0f}, false},
            {"rimColor",       {0.96f, 0.90f, 1.00f, 0.0f}, false},
            {"roughness",      {0.35f, 0.35f, 0.35f, 0.35f}, true},
            {"stylizedMode",   {0.30f, 0.30f, 0.30f, 0.30f}, true},
            {"rampThreshold",  {0.45f, 0.45f, 0.45f, 0.45f}, true},
            {"rampSmoothness", {0.12f, 0.12f, 0.12f, 0.12f}, true},
            {"specularWeight", {0.45f, 0.45f, 0.45f, 0.45f}, true},
            {"rimStrength",    {0.35f, 0.35f, 0.35f, 0.35f}, true},
            {"rimPower",       {0.50f, 0.50f, 0.50f, 0.50f}, true},
            {"faceSdf",        {0.0f,  0.0f,  0.0f,  0.0f},  false},
            {"normalTS",       {0.0f,  0.0f,  1.0f,  0.0f},  false},
        };
        stylizedToon.lowerToClosureIR = [](const std::map<std::string, Json>& inputs) -> Json {
            Json slab{
                {"op", "slab"},
                {"customKernel", static_cast<uint32_t>(kSlabCustomKernelStylizedToon)},
                {"diffuseAlbedo", inputs.at("baseColor")},
                {"f0", inputs.at("shadowTint")},
                {"f90", inputs.at("terminatorTint")},
                {"roughness", inputs.at("roughness")},
                {"anisotropy", inputs.at("stylizedMode")},
                {"opticalDepth", Json{{"op", "vec3"}, {"args", Json::array({
                    inputs.at("rampThreshold"),
                    inputs.at("rampSmoothness"),
                    inputs.at("specularWeight"),
                })}}},
                {"fuzzWeight", inputs.at("rimStrength")},
                {"fuzzColor", inputs.at("rimColor")},
                {"fuzzRoughness", inputs.at("rimPower")},
            };
            if (const auto it = inputs.find("faceSdf"); it != inputs.end()) {
                slab["auxData"] = it->second;
            }
            if (const auto it = inputs.find("normalTS"); it != inputs.end()) {
                slab["normalTS"] = it->second;
            }
            return slab;
        };
        closures.emplace(stylizedToon.name, std::move(stylizedToon));

        CustomSurfaceClosureDesc gf2;
        gf2.name = "GF2Toon";
        gf2.kernelId = kSlabCustomKernelGF2Toon;
        gf2.inputs = {
            {"baseColor", {1, 1, 1, 1}, false},
            {"roughness", {0.5f}, true},
            {"metalness", {}, true},
            {"shadowTint", {0.55f, 0.45f, 0.5f, 1}, false},
            {"rimColor", {1, 1, 1, 1}, false},
            {"sheenColor", {1, 1, 1, 1}, false},
            {"anisotropy", {}, true},
            {"specularIntensity", {1}, true},
            {"sheenWeight", {}, true},
            {"rimIntensity", {}, true},
            {"specularStylize", {0.2f}, true},
            // Cel blend, diffuse wrap, signed ramp offset + 0.5, atlas row (0 = analytic).
            {"ramp", {0.7f, 0.35f, 0.5f, 0}, false},
        };
        gf2.lowerToClosureIR = [](const std::map<std::string, Json>& inputs) -> Json {
            return Json{
                {"op", "slab"}, {"customKernel", kSlabCustomKernelGF2Toon},
                {"diffuseAlbedo", inputs.at("baseColor")}, {"roughness", inputs.at("roughness")},
                {"f0", inputs.at("shadowTint")}, {"anisotropy", inputs.at("anisotropy")},
                {"f90", inputs.at("rimColor")}, {"fuzzWeight", inputs.at("metalness")},
                {"fuzzColor", inputs.at("sheenColor")}, {"fuzzRoughness", inputs.at("specularStylize")},
                {"opticalDepth", Json{{"op", "vec3"}, {"args", Json::array({
                    inputs.at("specularIntensity"), inputs.at("sheenWeight"), inputs.at("rimIntensity")})}}},
                {"auxData", inputs.at("ramp")},
            };
        };
        closures.emplace(gf2.name, std::move(gf2));
    }
};

CustomClosureRegistryState& customClosureRegistry()
{
    static CustomClosureRegistryState state;
    return state;
}
Json encode(const MaterialValueNode& node)
{
    return Json::array({static_cast<uint32_t>(node.op), node.operandCount, node.operands,
        node.constant, node.index, static_cast<uint32_t>(node.footprint)});
}
float scalar(const Json& value)
{
    require(value.is_number(), "Value IR constant must be numeric");
    const float result = value.get<float>();
    require(std::isfinite(result) && std::abs(result) <= 1e6f, "Value IR constant outside finite +/-1e6 range");
    return result == 0 ? 0 : result;
}
float hash2D(int32_t x, int32_t y)
{
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return static_cast<float>(h & 0x00ffffffu) * (1.0f / 16777216.0f);
}
float valueNoise2D(float ux, float uy, float sx, float sy)
{
    const float px = ux * sx;
    const float py = uy * sy;
    const float ix = std::floor(px);
    const float iy = std::floor(py);
    const float fx = px - ix;
    const float fy = py - iy;
    const float u = fx * fx * (3.0f - 2.0f * fx);
    const float v = fy * fy * (3.0f - 2.0f * fy);
    const int32_t cx = static_cast<int32_t>(ix);
    const int32_t cy = static_cast<int32_t>(iy);
    const float a = hash2D(cx, cy);
    const float b = hash2D(cx + 1, cy);
    const float c = hash2D(cx, cy + 1);
    const float d = hash2D(cx + 1, cy + 1);
    const float ab = a + (b - a) * u;
    const float cd = c + (d - c) * u;
    return ab + (cd - ab) * v;
}
} // namespace

struct MaterialValueIRBuilder
{
    MaterialValueIR ir;
    Json definitions = Json::object();
    std::map<std::string, uint32_t> references, common;
    std::set<std::string> active;
    uint32_t visited = 0;

    std::vector<uint32_t> normalBasisRoots;
    std::vector<std::map<std::string, uint32_t>> closureNodeOutputs;
    const std::map<std::string, uint32_t>* closureSourceNodeIds = nullptr;

    uint32_t lookupSourceNodeId(const std::string& path, uint32_t inherited) const
    {
        if (closureSourceNodeIds) {
            if (const auto it = closureSourceNodeIds->find(path); it != closureSourceNodeIds->end()) {
                return it->second;
            }
        }
        return inherited;
    }

    uint32_t closureExpression(const Json& value, std::vector<MaterialClosureNode>& nodes,
        uint32_t depth = 0, const std::string& path = {}, uint32_t inheritedSourceNodeId = 0)
    {
        require(depth <= 24 && nodes.size() < 256, "Closure expression exceeds safety budget");
        require(value.is_object() && value.contains("op") && value["op"].is_string(), "Closure requires an operator");
        const auto op = value["op"].get<std::string>();
        const uint32_t sourceNodeId = lookupSourceNodeId(path, inheritedSourceNodeId);
        const auto childPath = [&](const char* suffix) {
            return path.empty() ? std::string(suffix) : (path + "." + suffix);
        };
        if (op == "customClosure") {
            require(value.contains("name") && value["name"].is_string(),
                "customClosure requires a registered closure name");
            const auto name = value["name"].get<std::string>();
            const auto registered = findCustomSurfaceClosure(name);
            require(registered.has_value(),
                "Unknown custom closure '" + name + "'" +
                (sourceNodeId != 0 ? " (at graph node #" + std::to_string(sourceNodeId) + ")" : ""));
            for (const auto& [k, _] : value.items()) {
                require(k == "op" || k == "name" || k == "inputs" || k == "normalTS",
                    "Unsupported customClosure field '" + k + "' on '" + name + "'");
            }
            std::map<std::string, Json> resolvedInputs;
            std::set<std::string> declaredInputs;
            for (const auto& inputDesc : registered->inputs) {
                declaredInputs.insert(inputDesc.name);
                if (inputDesc.isScalar) {
                    resolvedInputs[inputDesc.name] = inputDesc.defaultValue[0];
                } else {
                    resolvedInputs[inputDesc.name] = Json::array({
                        inputDesc.defaultValue[0], inputDesc.defaultValue[1],
                        inputDesc.defaultValue[2], inputDesc.defaultValue[3]});
                }
            }
            if (value.contains("inputs")) {
                require(value["inputs"].is_object(), "customClosure inputs must be an object");
                for (const auto& [k, v] : value["inputs"].items()) {
                    require(declaredInputs.contains(k),
                        "Unknown input '" + k + "' for custom closure '" + name + "'" +
                        (sourceNodeId != 0 ? " (at graph node #" + std::to_string(sourceNodeId) + ")" : ""));
                    resolvedInputs[k] = v;
                }
            }
            if (value.contains("normalTS")) {
                require(declaredInputs.contains("normalTS"),
                    "Custom closure '" + name + "' does not declare a normalTS input");
                resolvedInputs["normalTS"] = value["normalTS"];
            }
            if (std::find(ir.customClosures_.begin(), ir.customClosures_.end(), name) == ir.customClosures_.end()) {
                ir.customClosures_.push_back(name);
            }
            const Json loweredJson = registered->lowerToClosureIR(resolvedInputs);
            return closureExpression(loweredJson, nodes, depth + 1, path, sourceNodeId);
        }
        MaterialClosureNode node;
        node.sourceNodeId = sourceNodeId;
        if (op == "dielectricCoat") {
            require(value.contains("ior") && value.contains("roughness") && value.contains("thickness") &&
                value.contains("absorption") && value.size() == (value.contains("normalTS") ? 6 : 5),
                "Dielectric coat requires ior, roughness, thickness, absorption and optional normalTS");
            node.dielectricCoat.emplace();
        } else if (op == "slab") {
            const bool hasDiffuse = value.contains("diffuseAlbedo");
            const bool hasLegacyReflectance = value.contains("reflectance");
            require(hasDiffuse != hasLegacyReflectance,
                "Slab requires either diffuseAlbedo or legacy reflectance");
            static const std::set<std::string> allowedKeys{
                "op", "diffuseAlbedo", "reflectance", "f0", "f90", "roughness", "anisotropy",
                "opticalDepth", "fuzzWeight", "fuzzColor", "fuzzRoughness", "normalTS", "customKernel", "auxData"};
            for (const auto& [k, _] : value.items()) {
                require(allowedKeys.contains(k), "Unsupported Slab parameter '" + k + "'");
            }
        } else {
            require(op != "fiber", "Fiber uses projected scattering and cannot be composed with Surface Slabs");
            require(op == "mix" || op == "layer", "Unsupported closure operator '" + op + "'");
            require(value.contains("a") && value.contains("b") &&
                value.size() == (op == "mix" ? 4 : 3) && (op != "mix" || value.contains("weight")),
                "Mix/Layer requires ordered a/b operands and Mix weight");
            if (op == "mix") {
                const uint32_t weightNode = expression(value["weight"]);
                const auto& wn = ir.nodes_[weightNode];
                if (wn.op == MaterialValueOp::Constant) {
                    const float w = std::clamp(wn.constant[0], 0.0f, 1.0f);
                    if (w == 0.0f) { return closureExpression(value["a"], nodes, depth + 1, childPath("a"), inheritedSourceNodeId); }
                    if (w == 1.0f) { return closureExpression(value["b"], nodes, depth + 1, childPath("b"), inheritedSourceNodeId); }
                    node.weight = w;
                }
                node.op = MaterialClosureOp::Mix;
                node.operands = {
                    closureExpression(value["a"], nodes, depth + 1, childPath("a"), inheritedSourceNodeId),
                    closureExpression(value["b"], nodes, depth + 1, childPath("b"), inheritedSourceNodeId)};
                const auto id = static_cast<uint32_t>(nodes.size());
                nodes.push_back(node);
                closureNodeOutputs.push_back({{"Weight", weightNode}});
                return id;
            }
            node.op = MaterialClosureOp::Layer;
            const uint32_t aId = closureExpression(value["a"], nodes, depth + 1, childPath("a"), inheritedSourceNodeId);
            const uint32_t bId = closureExpression(value["b"], nodes, depth + 1, childPath("b"), inheritedSourceNodeId);
            // Statically prune a provably empty transparent top slab (all constant zero, no explicit normal).
            if (nodes[aId].op == MaterialClosureOp::Slab && !nodes[aId].dielectricCoat && nodes[aId].normalBasis == 0) {
                const auto& aOuts = closureNodeOutputs[aId];
                const auto isConstZeroRgb = [&](const char* field) {
                    const auto& vn = ir.nodes_[aOuts.at(field)];
                    return vn.op == MaterialValueOp::Constant &&
                        vn.constant[0] <= 0.0f && vn.constant[1] <= 0.0f && vn.constant[2] <= 0.0f;
                };
                const auto isConstZeroScalar = [&](const char* field) {
                    const auto& vn = ir.nodes_[aOuts.at(field)];
                    return vn.op == MaterialValueOp::Constant && vn.constant[0] <= 0.0f;
                };
                if (isConstZeroRgb("DiffuseAlbedo") && isConstZeroRgb("F0") && isConstZeroRgb("F90") &&
                    isConstZeroRgb("OpticalDepth") && isConstZeroScalar("FuzzWeight")) {
                    return bId;
                }
            }
            node.operands = {aId, bId};
        }
        const auto id = static_cast<uint32_t>(nodes.size());
        std::map<std::string, uint32_t> nodeOutputs;
        if (node.dielectricCoat) {
            auto& coat = *node.dielectricCoat;
            // Keep exact constants for validation and hashing. Dynamic fields are evaluated per hit.
            const auto scalarField = [&](const char* key, const char* field, float& constant) {
                const uint32_t index = expression(value[key]);
                nodeOutputs[field] = index;
                const auto& source = ir.nodes_[index];
                if (source.op == MaterialValueOp::Constant) { constant = source.constant[0]; }
            };
            scalarField("ior", "CoatIOR", coat.ior);
            scalarField("roughness", "Roughness", coat.roughness);
            scalarField("thickness", "Thickness", coat.thickness);
            const uint32_t absorption = expression(value["absorption"]);
            nodeOutputs["Absorption"] = absorption;
            const auto& source = ir.nodes_[absorption];
            if (source.op == MaterialValueOp::Constant) {
                std::copy_n(source.constant.begin(), 3, coat.absorption.begin());
            }
        } else if (node.op == MaterialClosureOp::Slab) {
            const Json& diffuseExpr = value.contains("diffuseAlbedo") ? value["diffuseAlbedo"] : value["reflectance"];
            const bool hasF0 = value.contains("f0");
            const Json f0Expr = hasF0 ? value["f0"] : Json(0.0);
            const Json f90Expr = value.contains("f90") ? value["f90"] : Json(hasF0 ? 1.0 : 0.0);
            const Json roughnessExpr = value.contains("roughness") ? value["roughness"] : Json(1.0);
            const Json anisotropyExpr = value.contains("anisotropy") ? value["anisotropy"] : Json(0.0);
            const Json opticalDepthExpr = value.contains("opticalDepth") ? value["opticalDepth"] : Json(0.0);
            const Json fuzzWeightExpr = value.contains("fuzzWeight") ? value["fuzzWeight"] : Json(0.0);
            const Json fuzzColorExpr = value.contains("fuzzColor") ? value["fuzzColor"] : Json(1.0);
            const Json fuzzRoughnessExpr = value.contains("fuzzRoughness") ? value["fuzzRoughness"] : Json(0.5);

            const uint32_t diffuseNode = expression(diffuseExpr);
            const uint32_t f0Node = expression(f0Expr);
            const uint32_t f90Node = expression(f90Expr);
            const uint32_t roughNode = expression(roughnessExpr);
            const uint32_t anisoNode = expression(anisotropyExpr);
            const uint32_t depthNode = expression(opticalDepthExpr);
            const uint32_t fuzzWeightNode = expression(fuzzWeightExpr);
            const uint32_t fuzzColorNode = expression(fuzzColorExpr);
            const uint32_t fuzzRoughNode = expression(fuzzRoughnessExpr);

            nodeOutputs["DiffuseAlbedo"] = diffuseNode;
            nodeOutputs["F0"] = f0Node;
            nodeOutputs["F90"] = f90Node;
            nodeOutputs["Roughness"] = roughNode;
            nodeOutputs["Anisotropy"] = anisoNode;
            nodeOutputs["OpticalDepth"] = depthNode;
            nodeOutputs["FuzzWeight"] = fuzzWeightNode;
            nodeOutputs["FuzzColor"] = fuzzColorNode;
            nodeOutputs["FuzzRoughness"] = fuzzRoughNode;

            // Populate symbolic Slab record defaults for Closure IR complexity analysis.
            const auto sampleColor = [&](uint32_t valueNode, float dynamicFallback) -> std::array<float, 3> {
                const auto& vn = ir.nodes_[valueNode];
                if (vn.op == MaterialValueOp::Constant) {
                    return {std::clamp(vn.constant[0], 0.0f, 1.0f),
                            std::clamp(vn.constant[1], 0.0f, 1.0f),
                            std::clamp(vn.constant[2], 0.0f, 1.0f)};
                }
                return {dynamicFallback, dynamicFallback, dynamicFallback};
            };
            const auto sampleDepth = [&](uint32_t valueNode) -> std::array<float, 3> {
                const auto& vn = ir.nodes_[valueNode];
                if (vn.op == MaterialValueOp::Constant) {
                    return {std::clamp(vn.constant[0], 0.0f, 1e6f),
                            std::clamp(vn.constant[1], 0.0f, 1e6f),
                            std::clamp(vn.constant[2], 0.0f, 1e6f)};
                }
                return {0.0f, 0.0f, 0.0f};
            };
            const auto sampleScalar = [&](uint32_t valueNode, float low, float high, float dynamicFallback) -> float {
                const auto& vn = ir.nodes_[valueNode];
                return vn.op == MaterialValueOp::Constant ? std::clamp(vn.constant[0], low, high) : dynamicFallback;
            };
            const auto diff = sampleColor(diffuseNode, 0.5f);
            const auto f0 = sampleColor(f0Node, 0.04f);
            const auto f90 = sampleColor(f90Node, 1.0f);
            const auto depthVal = sampleDepth(depthNode);
            const auto fuzzC = sampleColor(fuzzColorNode, 1.0f);
            uint32_t customKernel = kSlabCustomKernelNone;
            if (value.contains("customKernel")) {
                require(value["customKernel"].is_number_integer(), "Slab customKernel must be an integer");
                const auto kernelValue = value["customKernel"].get<int64_t>();
                require(kernelValue >= 0 && kernelValue <= static_cast<int64_t>(kSlabCustomKernelMax),
                    "Slab customKernel ID is unsupported");
                customKernel = static_cast<uint32_t>(kernelValue);
            }
            node.slab.diffuseRoughness = {diff[0], diff[1], diff[2], sampleScalar(roughNode, 0.0f, 1.0f, 0.5f)};
            node.slab.f0Anisotropy = {f0[0], f0[1], f0[2], sampleScalar(anisoNode, -1.0f, 1.0f, 0.0f)};
            node.slab.f90FuzzWeight = {f90[0], f90[1], f90[2], sampleScalar(fuzzWeightNode, 0.0f, 1.0f, 0.5f)};
            node.slab.opticalDepthFuzzRoughness = {depthVal[0], depthVal[1], depthVal[2], sampleScalar(fuzzRoughNode, 0.0f, 1.0f, 0.5f)};
            node.slab.fuzzColor = {fuzzC[0], fuzzC[1], fuzzC[2], static_cast<float>(customKernel)};
            if (value.contains("auxData")) {
                const uint32_t auxNode = expression(value["auxData"]);
                const auto& an = ir.nodes_[auxNode];
                const bool isConstZero = an.op == MaterialValueOp::Constant &&
                    std::abs(an.constant[0]) < 1e-6f && std::abs(an.constant[1]) < 1e-6f &&
                    std::abs(an.constant[2]) < 1e-6f && std::abs(an.constant[3]) < 1e-6f;
                if (!isConstZero) {
                    nodeOutputs["AuxData"] = auxNode;
                }
            }
        }
        if (value.contains("normalTS")) {
            const uint32_t normalNode = expression(value["normalTS"]);
            const auto& nn = ir.nodes_[normalNode];
            const bool isDefaultNormal = nn.op == MaterialValueOp::Constant &&
                std::abs(nn.constant[0]) < 1e-6f && std::abs(nn.constant[1]) < 1e-6f &&
                std::abs(nn.constant[2] - 1.0f) < 1e-6f;
            if (!isDefaultNormal) {
                nodeOutputs["NormalTS"] = normalNode;
                auto found = std::find(normalBasisRoots.begin(), normalBasisRoots.end(), normalNode);
                if (found == normalBasisRoots.end()) {
                    normalBasisRoots.push_back(normalNode);
                    // Basis 0 is the shared default context normal; explicit distinct normalTS starts at basis 1
                    // when another slab uses default normal, or basis index within distinct bases.
                    node.normalBasis = static_cast<uint32_t>(normalBasisRoots.size());
                } else {
                    node.normalBasis = static_cast<uint32_t>(found - normalBasisRoots.begin()) + 1u;
                }
            }
        }
        nodes.push_back(node);
        closureNodeOutputs.push_back(std::move(nodeOutputs));
        return id;
    }

    uint32_t insert(MaterialValueNode node)
    {
        // Fold only fully constant arithmetic. Do not use x*0 or similar
        // identities that would change finite saturation/NaN behavior.
        bool fold = node.operandCount != 0 && node.op != MaterialValueOp::TextureSample && node.op != MaterialValueOp::TextureSampleLinear;
        for (uint32_t i = 0; i < node.operandCount; ++i) { fold &= ir.nodes_[node.operands[i]].op == MaterialValueOp::Constant; }
        if (fold) {
            const auto a = ir.nodes_[node.operands[0]].constant;
            const auto b = node.operandCount > 1 ? ir.nodes_[node.operands[1]].constant : a;
            const auto c = node.operandCount > 2 ? ir.nodes_[node.operands[2]].constant : a;
            std::array<float, 4> value{};
            float dot = 0;
            for (uint32_t i = 0; i < 4; ++i) { dot += a[i] * b[i]; }
            for (uint32_t i = 0; i < 4; ++i) {
                switch (node.op) {
                case MaterialValueOp::Add: value[i] = a[i] + b[i]; break;
                case MaterialValueOp::Subtract: value[i] = a[i] - b[i]; break;
                case MaterialValueOp::Multiply: value[i] = a[i] * b[i]; break;
                case MaterialValueOp::Divide: {
                    const float denom = std::abs(b[i]) > 1e-6f ? b[i] : (b[i] < 0.0f ? -1e-6f : 1e-6f);
                    value[i] = a[i] / denom;
                    break;
                }
                case MaterialValueOp::Pow: value[i] = std::pow(std::max(a[i], 0.0f), std::clamp(b[i], -32.0f, 32.0f)); break;
                case MaterialValueOp::Min: value[i] = std::min(a[i], b[i]); break;
                case MaterialValueOp::Max: value[i] = std::max(a[i], b[i]); break;
                case MaterialValueOp::Step: value[i] = b[i] >= a[i] ? 1.0f : 0.0f; break;
                case MaterialValueOp::Dot: value[i] = dot; break;
                case MaterialValueOp::Lerp: value[i] = a[i] + (b[i] - a[i]) * std::clamp(c[i], 0.f, 1.f); break;
                case MaterialValueOp::Sin: value[i] = std::sin(a[i]); break;
                case MaterialValueOp::Cos: value[i] = std::cos(a[i]); break;
                case MaterialValueOp::Sqrt: value[i] = std::sqrt(std::max(a[i], 0.0f)); break;
                case MaterialValueOp::Exp: value[i] = std::exp(std::clamp(a[i], -32.0f, 14.0f)); break;
                case MaterialValueOp::Floor: value[i] = std::floor(a[i]); break;
                case MaterialValueOp::OneMinus: value[i] = 1.0f - a[i]; break;
                case MaterialValueOp::Fract: value[i] = a[i] - std::floor(a[i]); break;
                case MaterialValueOp::Abs: value[i] = std::abs(a[i]); break;
                case MaterialValueOp::Saturate: value[i] = std::clamp(a[i], 0.f, 1.f); break;
                case MaterialValueOp::Clamp: value[i] = std::min(std::max(a[i], b[i]), c[i]); break;
                case MaterialValueOp::Smoothstep: {
                    const float span = b[i] - a[i];
                    const float t = std::abs(span) > 1e-6f ? std::clamp((c[i] - a[i]) / span, 0.0f, 1.0f) : (c[i] >= a[i] ? 1.0f : 0.0f);
                    value[i] = t * t * (3.0f - 2.0f * t);
                    break;
                }
                case MaterialValueOp::Select: value[i] = a[0] > 0 ? b[i] : c[i]; break;
                case MaterialValueOp::Swizzle: value[i] = a[(node.index >> (2 * i)) & 3]; break;
                default: break;
                }
            }
            if (node.op == MaterialValueOp::Normalize || node.op == MaterialValueOp::NormalMap) {
                for (uint32_t i = 0; i < 3; ++i) { value[i] = node.op == MaterialValueOp::NormalMap ? a[i] * 2 - 1 : a[i]; }
                const float length = std::sqrt(value[0]*value[0] + value[1]*value[1] + value[2]*value[2]);
                if (length > 1e-10f) { for (uint32_t i = 0; i < 3; ++i) { value[i] /= length; } }
                else { value = {0, 0, 1, 0}; }
            }
            if (node.op == MaterialValueOp::Cross) {
                value = {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0], 0.0f};
            }
            if (node.op == MaterialValueOp::Reflect) {
                const float nLen = std::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]);
                const std::array<float, 3> n = nLen > 1e-10f
                    ? std::array<float, 3>{b[0] / nLen, b[1] / nLen, b[2] / nLen}
                    : std::array<float, 3>{0.0f, 0.0f, 1.0f};
                const float dn = a[0]*n[0] + a[1]*n[1] + a[2]*n[2];
                value = {a[0] - 2.0f * dn * n[0], a[1] - 2.0f * dn * n[1], a[2] - 2.0f * dn * n[2], 0.0f};
            }
            if (node.op == MaterialValueOp::Length) {
                const float len = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
                value = {len, len, len, len};
            }
            if (node.op == MaterialValueOp::Distance) {
                const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
                const float dist = std::sqrt(dx*dx + dy*dy + dz*dz);
                value = {dist, dist, dist, dist};
            }
            if (node.op == MaterialValueOp::ValueNoise2D) {
                const float n = valueNoise2D(a[0], a[1], b[0], b[1]);
                value = {n, n, n, n};
            }
            if (node.op == MaterialValueOp::MakeVec3) {
                value = {a[0], b[0], c[0], 0.0f};
            }
            if (node.op == MaterialValueOp::Append) {
                value = {a[0], a[1], a[2], b[0]};
            }
            if (node.op == MaterialValueOp::UVTransform) { value = {a[0]*b[0] + a[1]*b[1] + b[2], a[0]*c[0] + a[1]*c[1] + c[2], 0, 0}; }
            node = {};
            for (uint32_t i = 0; i < 4; ++i) {
                node.constant[i] = std::isfinite(value[i]) ? std::clamp(value[i], -1e6f, 1e6f) : 0.0f;
                if (node.constant[i] == 0) { node.constant[i] = 0; }
            }
        }
        const auto key = encode(node).dump();
        if (const auto found = common.find(key); found != common.end()) { return found->second; }
        require(ir.nodes_.size() < 256, "Value IR exceeds 256 unique nodes");
        const auto id = static_cast<uint32_t>(ir.nodes_.size());
        ir.nodes_.push_back(node); common.emplace(key, id);
        return id;
    }

    uint32_t expression(const Json& value, uint32_t depth = 0)
    {
        require(depth <= 24 && ++visited <= 1024, "Value IR exceeds depth/visit budget (24/1024)");
        MaterialValueNode node;
        if (value.is_number()) { node.constant.fill(scalar(value)); return insert(node); }
        if (value.is_array()) {
            require(value.size() == 4, "Value IR vectors require four components");
            for (uint32_t i = 0; i < 4; ++i) { node.constant[i] = scalar(value[i]); }
            return insert(node);
        }
        require(value.is_object(), "Value IR expects an expression object");
        if (value.contains("ref")) {
            require(value.size() == 1 && value["ref"].is_string(), "Invalid Value IR reference");
            const auto name = value["ref"].get<std::string>();
            require(definitions.contains(name), "Unknown Value IR reference");
            require(!active.contains(name), "Cyclic Value IR reference");
            if (const auto found = references.find(name); found != references.end()) { return found->second; }
            active.insert(name);
            const auto id = expression(definitions[name], depth + 1);
            active.erase(name); references.emplace(name, id);
            return id;
        }
        require(value.contains("op") && value["op"].is_string(), "Value IR expression requires op");
        const auto op = value["op"].get<std::string>();
        if (op == "parameter") {
            require(value.size() == 2 && value.contains("index") && value["index"].is_number_integer(), "Invalid parameter index");
            const auto index = value["index"].get<int64_t>();
            require(index >= 0 && index < kMaterialValueParameterSlotCount, "Parameter slot must be 0..15");
            node.op = MaterialValueOp::Parameter; node.index = static_cast<uint32_t>(index);
            return insert(node);
        }
        static const std::map<std::string, MaterialValueOp> inputs{
            {"uv", MaterialValueOp::UV}, {"alpha", MaterialValueOp::Alpha}, {"position", MaterialValueOp::Position},
            {"geometryNormal", MaterialValueOp::GeometryNormal}, {"viewDirectionTS", MaterialValueOp::ViewDirectionTS},
            {"baseColor", MaterialValueOp::BaseColor},
            {"metallic", MaterialValueOp::Metallic}, {"roughness", MaterialValueOp::Roughness}, {"emissive", MaterialValueOp::Emissive}};
        if (const auto found = inputs.find(op); found != inputs.end()) {
            require(value.size() == 1, "Value IR input takes no arguments"); node.op = found->second; return insert(node);
        }
        static const std::map<std::string, std::pair<MaterialValueOp, uint32_t>> operations{
            {"add", {MaterialValueOp::Add, 2}}, {"sub", {MaterialValueOp::Subtract, 2}},
            {"mul", {MaterialValueOp::Multiply, 2}}, {"div", {MaterialValueOp::Divide, 2}},
            {"pow", {MaterialValueOp::Pow, 2}}, {"min", {MaterialValueOp::Min, 2}},
            {"max", {MaterialValueOp::Max, 2}}, {"step", {MaterialValueOp::Step, 2}},
            {"dot", {MaterialValueOp::Dot, 2}}, {"mix", {MaterialValueOp::Lerp, 3}},
            {"sin", {MaterialValueOp::Sin, 1}}, {"cos", {MaterialValueOp::Cos, 1}},
            {"sqrt", {MaterialValueOp::Sqrt, 1}}, {"exp", {MaterialValueOp::Exp, 1}},
            {"floor", {MaterialValueOp::Floor, 1}}, {"oneMinus", {MaterialValueOp::OneMinus, 1}},
            {"fract", {MaterialValueOp::Fract, 1}}, {"abs", {MaterialValueOp::Abs, 1}},
            {"saturate", {MaterialValueOp::Saturate, 1}}, {"clamp", {MaterialValueOp::Clamp, 3}},
            {"smoothstep", {MaterialValueOp::Smoothstep, 3}}, {"normalize", {MaterialValueOp::Normalize, 1}},
            {"normalMap", {MaterialValueOp::NormalMap, 1}}, {"cross", {MaterialValueOp::Cross, 2}},
            {"reflect", {MaterialValueOp::Reflect, 2}}, {"length", {MaterialValueOp::Length, 1}},
            {"distance", {MaterialValueOp::Distance, 2}}, {"noise2D", {MaterialValueOp::ValueNoise2D, 2}},
            {"vec3", {MaterialValueOp::MakeVec3, 3}}, {"append", {MaterialValueOp::Append, 2}},
            {"uvTransform", {MaterialValueOp::UVTransform, 3}}, {"swizzle", {MaterialValueOp::Swizzle, 1}},
            {"select", {MaterialValueOp::Select, 3}}, {"textureSample", {MaterialValueOp::TextureSample, 2}},
            {"textureSampleLinear", {MaterialValueOp::TextureSampleLinear, 2}}};
        const auto found = operations.find(op);
        require(found != operations.end(), "Unsupported Value IR operation");
        node.op = found->second.first; node.operandCount = found->second.second;
        uint32_t fields = 2;
        if (node.op == MaterialValueOp::Swizzle) {
            require(value.contains("components") && value["components"].is_string(), "Swizzle requires components");
            const auto components = value["components"].get<std::string>();
            require(components.size() == 4, "Swizzle requires four xyzw components");
            for (uint32_t i = 0; i < 4; ++i) {
                const auto index = std::string_view("xyzw").find(components[i]);
                require(index != std::string_view::npos, "Invalid swizzle component"); node.index |= uint32_t(index) << (i * 2);
            }
            fields = 3;
        }
        if (node.op == MaterialValueOp::TextureSample || node.op == MaterialValueOp::TextureSampleLinear) {
            require(value.contains("texture") && value["texture"].is_string() && value.contains("footprint") && value["footprint"].is_string(),
                "TextureSample requires a texture slot and explicit footprint");
            static constexpr std::array<std::string_view, kMaterialValueTextureSlotCount> slots{
                "baseColor", "metallicRoughness", "normal", "occlusion", "emissive", "specular",
                "custom0", "custom1", "custom2", "custom3", "custom4", "custom5", "custom6", "custom7"};
            const auto slot = std::find(slots.begin(), slots.end(), value["texture"].get<std::string>());
            require(slot != slots.end(), "Unknown Value IR texture slot"); node.index = uint32_t(slot - slots.begin());
            const auto policy = value["footprint"].get<std::string>();
            require(policy == "ExplicitLOD" || policy == "SampleGrad" || policy == "RayCone", "Implicit texture footprint is forbidden");
            node.footprint = policy == "SampleGrad" ? MaterialTextureFootprint::SampleGrad : policy == "RayCone" ? MaterialTextureFootprint::RayCone : MaterialTextureFootprint::ExplicitLOD;
            node.operandCount = policy == "SampleGrad" ? 3 : 2; fields = 4;
        }
        require(value.size() == fields && value.contains("args") && value["args"].is_array() && value["args"].size() == node.operandCount,
            "Wrong Value IR operation arguments");
        node.operands[0] = expression(value["args"][0], depth + 1);
        if (node.op == MaterialValueOp::Select && ir.nodes_[node.operands[0]].op == MaterialValueOp::Constant) {
            // Branch DCE precedes resource validation: a statically unselected
            // texture need not exist on this target or declare a live footprint.
            return expression(value["args"][ir.nodes_[node.operands[0]].constant[0] > 0 ? 1 : 2], depth + 1);
        }
        for (uint32_t i = 1; i < node.operandCount; ++i) { node.operands[i] = expression(value["args"][i], depth + 1); }
        return insert(node);
    }
};

bool registerCustomSurfaceClosure(CustomSurfaceClosureDesc desc, std::string& error)
{
    error.clear();
    if (!isValidClosureIdentifier(desc.name)) {
        error = "Custom closure name must be a valid identifier (1..64 alphanumeric/underscore characters)";
        return false;
    }
    static const std::set<std::string_view> reserved{
        "slab", "mix", "layer", "dielectricCoat", "fiber", "openPBR", "customClosure", "physicalSlab"};
    if (reserved.contains(desc.name)) {
        error = "Custom closure name '" + desc.name + "' conflicts with a built-in operator";
        return false;
    }
    if (desc.kernelId > kSlabCustomKernelMax) {
        error = "Custom closure '" + desc.name + "' references unsupported kernel ID " + std::to_string(desc.kernelId);
        return false;
    }
    if (!desc.lowerToClosureIR) {
        error = "Custom closure '" + desc.name + "' requires a lowerToClosureIR callback";
        return false;
    }
    std::set<std::string> seenInputs;
    for (const auto& input : desc.inputs) {
        if (!isValidClosureIdentifier(input.name) || !seenInputs.insert(input.name).second) {
            error = "Custom closure '" + desc.name + "' has invalid or duplicate input '" + input.name + "'";
            return false;
        }
        for (float v : input.defaultValue) {
            if (!std::isfinite(v) || std::abs(v) > 1e6f) {
                error = "Custom closure '" + desc.name + "' input '" + input.name + "' default must be finite and within +/-1e6";
                return false;
            }
        }
    }
    auto& state = customClosureRegistry();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.closures.contains(desc.name)) {
        error = "Custom closure '" + desc.name + "' is already registered";
        return false;
    }
    state.closures.emplace(desc.name, std::move(desc));
    return true;
}

bool unregisterCustomSurfaceClosure(std::string_view name)
{
    if (name == "OrenNayar" || name == "StylizedToon" || name == "GF2Toon") { return false; }
    auto& state = customClosureRegistry();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.closures.find(std::string(name));
    if (it == state.closures.end()) { return false; }
    state.closures.erase(it);
    return true;
}

std::optional<CustomSurfaceClosureDesc> findCustomSurfaceClosure(std::string_view name)
{
    auto& state = customClosureRegistry();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.closures.find(std::string(name));
    if (it == state.closures.end()) { return std::nullopt; }
    return it->second;
}

std::vector<CustomSurfaceClosureDesc> listCustomSurfaceClosures()
{
    auto& state = customClosureRegistry();
    std::lock_guard<std::mutex> lock(state.mutex);
    std::vector<CustomSurfaceClosureDesc> result;
    result.reserve(state.closures.size());
    for (const auto& [_, desc] : state.closures) { result.push_back(desc); }
    return result;
}

MaterialValueIR MaterialValueIR::parse(std::string_view source,
    const RealtimeBackendProfile& profile,
    const std::map<std::string, uint32_t>* closureSourceNodeIds)
{
    if (source.size() > 16384) {
        throw std::runtime_error("Value source exceeds 16 KiB limit (" +
            std::to_string(source.size()) + " > 16384 bytes)");
    }
    uint32_t nesting = 0; bool quoted = false, escaped = false;
    for (char c : source) {
        if (quoted) { if (escaped) { escaped = false; } else if (c == '\\') { escaped = true; } else if (c == '"') { quoted = false; } }
        else if (c == '"') { quoted = true; }
        else if (c == '{' || c == '[') { require(++nesting <= 64, "Value JSON nesting exceeds 64"); }
        else if (c == '}' || c == ']') { require(nesting != 0, "Unbalanced Value JSON"); --nesting; }
    }
    return lower(Json::parse(source), profile, closureSourceNodeIds);
}

MaterialValueIR MaterialValueIR::lower(const Json& root,
    const RealtimeBackendProfile& profile,
    const std::map<std::string, uint32_t>* closureSourceNodeIds)
{
    require(root.is_object() && root.contains("version") && root["version"].is_number_integer() &&
        (root["version"] == 1 || root["version"] == 2 || root["version"] == 3), "Value program version must be 1, 2 or 3");
    MaterialValueIRBuilder builder;
    builder.closureSourceNodeIds = closureSourceNodeIds;
    Json outputs = root;
    const bool closures = root["version"] == 3;
    if (root["version"] == 2 || closures) {
        require(root.size() == (closures ? 4 : 3) && root.contains("nodes") && root["nodes"].is_object() && root["nodes"].size() <= 256 &&
            root.contains("outputs") && root["outputs"].is_object(), "Value graph requires nodes and outputs objects");
        builder.definitions = root["nodes"]; outputs = root["outputs"];
        if (closures) {
            require(root.contains("closure"), "v3 material requires a closure");
            std::vector<MaterialClosureNode> nodes;
            const auto rootId = builder.closureExpression(root["closure"], nodes);
            // Compact live closure nodes in canonical child-first order so closure<id><Field>
            // Value outputs stay 1:1 aligned with MaterialClosureIR::nodes() even after pruning.
            std::vector<std::pair<uint32_t, bool>> pending{{rootId, false}};
            std::vector<uint32_t> order;
            std::vector<bool> visited(nodes.size(), false);
            while (!pending.empty()) {
                const auto [cid, expanded] = pending.back(); pending.pop_back();
                if (visited[cid]) { continue; }
                if (!expanded && nodes[cid].op != MaterialClosureOp::Slab) {
                    pending.emplace_back(cid, true);
                    pending.emplace_back(nodes[cid].operands[1], false);
                    pending.emplace_back(nodes[cid].operands[0], false);
                } else {
                    visited[cid] = true;
                    order.push_back(cid);
                }
            }
            std::vector<uint32_t> remap(nodes.size(), ~0u);
            std::vector<MaterialClosureNode> canonicalNodes;
            canonicalNodes.reserve(order.size());
            for (uint32_t oldId : order) {
                auto cnode = nodes[oldId];
                if (cnode.op != MaterialClosureOp::Slab) {
                    cnode.operands[0] = remap[cnode.operands[0]];
                    cnode.operands[1] = remap[cnode.operands[1]];
                }
                const auto newId = static_cast<uint32_t>(canonicalNodes.size());
                remap[oldId] = newId;
                const auto prefix = "closure" + std::to_string(newId);
                for (const auto& [field, valueNode] : builder.closureNodeOutputs[oldId]) {
                    builder.ir.outputs_[prefix + field] = valueNode;
                }
                canonicalNodes.push_back(cnode);
            }
            builder.ir.closure_ = MaterialClosureIR::create(canonicalNodes, static_cast<uint32_t>(canonicalNodes.size() - 1));
            (void)lowerMaterialClosure(*builder.ir.closure_, profile);
        }
    } else { outputs.erase("version"); }
    require(closures || !outputs.empty(), "Value program has no outputs");
    for (const auto& [name, value] : outputs.items()) {
        const bool openPBR = name == "coatWeight" || name == "coatRoughness" || name == "coatIOR" ||
            name == "fuzzWeight" || name == "fuzzColor" || name == "fuzzRoughness" ||
            name == "specularAnisotropy" || name == "anisotropyTangent" || name == "attenuationColor" ||
            name == "subsurfaceWeight" || name == "subsurfaceColor" || name == "subsurfaceRadius" ||
            name == "baseDiffuseRoughness" ||
            name == "surfaceBaseColor" || name == "surfaceMetallic" || name == "surfaceRoughness" ||
            name == "surfaceEmission" || name == "normalTS" || name == "coatNormalTS";
        require(name == "baseColor" || name == "metallic" || name == "roughness" || name == "emissive" || name == "coverage" || openPBR, "Unsupported Value IR output");
        require(!closures || name == "emissive" || name == "coverage", "Slab material outputs support only emissive and coverage");
        builder.ir.outputs_[name] = builder.expression(value);
    }
    builder.ir.finalize();
    return std::move(builder.ir);
}

void MaterialValueIR::finalize()
{
    // Compact live nodes in root/dependency order. Definition names, unreachable
    // nodes and source insertion order never enter executable identity.
    const auto source = std::move(nodes_);
    nodes_.clear();
    std::map<uint32_t, uint32_t> remap;
    std::vector<std::pair<uint32_t, bool>> stack;
    stack.reserve(source.size() * 2);
    for (auto& [name, outputId] : outputs_) {
        if (!remap.contains(outputId)) {
            stack.emplace_back(outputId, false);
            while (!stack.empty()) {
                const auto [id, expanded] = stack.back();
                stack.pop_back();
                if (remap.contains(id)) { continue; }
                const auto& node = source.at(id);
                if (!expanded) {
                    stack.emplace_back(id, true);
                    for (uint32_t i = node.operandCount; i-- > 0;) {
                        if (!remap.contains(node.operands[i])) {
                            stack.emplace_back(node.operands[i], false);
                        }
                    }
                } else {
                    auto compacted = node;
                    for (uint32_t i = 0; i < compacted.operandCount; ++i) {
                        compacted.operands[i] = remap.at(compacted.operands[i]);
                    }
                    const auto target = static_cast<uint32_t>(nodes_.size());
                    nodes_.push_back(compacted);
                    remap.emplace(id, target);
                }
            }
        }
        outputId = remap.at(outputId);
    }
    usage_ = {};
    Json encoded = Json::array();
    for (const auto& node : nodes_) {
        encoded.push_back(encode(node));
        if (node.op == MaterialValueOp::Parameter) { usage_.parameterMask |= 1u << node.index; usage_.features |= ValueParameters; }
        const std::array<MaterialValueOp, 8> inputs{MaterialValueOp::Position, MaterialValueOp::GeometryNormal, MaterialValueOp::UV,
            MaterialValueOp::BaseColor, MaterialValueOp::Metallic, MaterialValueOp::Roughness, MaterialValueOp::Emissive,
            MaterialValueOp::ViewDirectionTS};
        const auto input = std::find(inputs.begin(), inputs.end(), node.op);
        if (input != inputs.end()) { usage_.inputMask |= 1u << (input - inputs.begin()); }
        if (node.op == MaterialValueOp::Position || node.op == MaterialValueOp::GeometryNormal ||
            node.op == MaterialValueOp::UV || node.op == MaterialValueOp::ViewDirectionTS) { usage_.features |= ValueGeometry; }
        if (node.op == MaterialValueOp::NormalMap) { usage_.features |= ValueNormalMapping; }
        if (node.op == MaterialValueOp::TextureSample || node.op == MaterialValueOp::TextureSampleLinear || node.op == MaterialValueOp::Alpha) {
            usage_.features |= ValueTextures; usage_.textureMask |= 1u << node.index;
            usage_.footprintMask |= 1u << static_cast<uint32_t>(node.footprint);
            if (node.footprint == MaterialTextureFootprint::RayCone) { usage_.features |= ValueRayCone; }
            if (node.footprint == MaterialTextureFootprint::SampleGrad) { usage_.features |= ValueGradients; }
        }
    }
    if (isGF2Toon()) {
        // The GF2 material source samples the authored maps after the normal
        // map and head frame are known. Include its possible reads in reflection.
        usage_.features |= ValueParameters | ValueTextures | ValueRayCone | ValueGeometry;
        usage_.parameterMask |= 0xff80u;
        usage_.textureMask |= 0x3fu << kMaterialValueStandardTextureSlotCount;
        usage_.footprintMask |= (1u << static_cast<uint32_t>(MaterialTextureFootprint::ExplicitLOD)) |
            (1u << static_cast<uint32_t>(MaterialTextureFootprint::RayCone));
    }
    if (outputs_.contains("coverage")) { usage_.features |= ValueCoverage; }
    Json canonical{{"ir", 1}, {"nodes", encoded}, {"outputs", outputs_}};
    if (closure_) { canonical["closure"] = closure_->canonical(); }
    canonical_ = canonical.dump();
    hash_ = 14695981039346656037ull;
    for (const unsigned char c : canonical_) { hash_ = (hash_ ^ c) * 1099511628211ull; }
}

MaterialValueIR MaterialValueIR::slice(bool coverage) const
{
    auto result = *this;
    if (coverage) { result.closure_.reset(); }
    std::erase_if(result.outputs_, [&](const auto& item) { return (item.first == "coverage") != coverage; });
    result.finalize();
    return result;
}
} // namespace metallic::render
