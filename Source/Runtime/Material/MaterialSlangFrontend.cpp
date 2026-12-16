#include "Runtime/Material/MaterialGraph.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <stdexcept>
#include <cstdlib>

namespace metallic::material {
bool compileMaterialFrontendIR(const nlohmann::json&, const nlohmann::json&, CompiledMaterialFrontend&, std::string&,
    const render::RealtimeBackendProfile&);
namespace {
using Json = nlohmann::json;
struct Expression { Json value; bool material = false; bool isString = false; };

// This grammar is deliberately closed. Source text never enters generated shader includes.
// Slang syntax outside the read-only SDK expression profile is diagnosed, not sanitized.
class Parser
{
public:
    explicit Parser(std::string_view source) : source_(source) { next(); }
    Json parse()
    {
        if (token_ == "import") { next(); take("MaterialAuthoringSDK"); take(";"); }
        take("Material"); take("evaluate"); take("("); take(")"); take("{");
        uint32_t statements = 0;
        while (token_ != "return") {
            check(++statements <= 128, "Too many SDK statements (>128; offending statement #129 near '" + token_ + "')");
            const auto type = token_;
            check(type == "let" || type == "float4" || type == "Material", "Expected let/float4/Material declaration or return");
            next(); const auto name = token_;
            check(identifier(name) && !variables_.contains(name), "Invalid or duplicate local name");
            next(); take("="); auto value = expression(); take(";");
            check(!value.isString, "String literals cannot be bound to local variables");
            check(type == "let" || (type == "Material") == value.material, "Local type mismatch");
            if (!value.material) {
                definitions_[name] = value.value;
                value.value = Json{{"ref", name}};
            }
            variables_[name] = std::move(value);
        }
        next(); auto result = expression(); take(";"); take("}"); take("");
        check(result.material, "evaluate must return Material");
        auto surface = result.value;
        Json outputs = surface.value("outputs", Json{{"emissive",0.0},{"coverage",1.0}});
        surface.erase("outputs");
        Json ir{{"version",surface.contains("openPBR") ? 2 : 3},{"nodes",definitions_},{"outputs",outputs}};
        if (surface.contains("openPBR")) {
            const std::map<std::string,std::string> names{{"baseColor","surfaceBaseColor"},{"metallic","surfaceMetallic"},{"roughness","surfaceRoughness"}};
            for (const auto& [key,value] : surface["openPBR"].items()) { ir["outputs"][names.contains(key) ? names.at(key) : key] = value; }
            ir["outputs"]["surfaceEmission"] = ir["outputs"]["emissive"]; ir["outputs"].erase("emissive");
        } else { ir["closure"] = surface; }
        return ir;
    }
private:
    std::string_view source_;
    size_t offset_ = 0;
    std::string token_;
    uint32_t depth_ = 0;
    std::map<std::string,Expression> variables_;
    Json definitions_ = Json::object();
    void check(bool valid, const std::string& message) const
    {
        if (!valid) { throw std::runtime_error("Slang SDK byte " + std::to_string(offset_) + ": " + message + " (near '" + token_ + "')"); }
    }
    static bool identifier(const std::string& text)
    {
        return !text.empty() && (std::isalpha(static_cast<unsigned char>(text[0])) || text[0] == '_');
    }
    void next()
    {
        for (;;) {
            while (offset_ < source_.size() && std::isspace(static_cast<unsigned char>(source_[offset_]))) { ++offset_; }
            if (source_.substr(offset_, 2) == "//") {
                while (offset_ < source_.size() && source_[offset_] != '\n') { ++offset_; }
            } else if (source_.substr(offset_, 2) == "/*") {
                const auto end = source_.find("*/", offset_ + 2);
                check(end != std::string_view::npos, "Unterminated comment"); offset_ = end + 2;
            } else { break; }
        }
        token_.clear();
        if (offset_ == source_.size()) { return; }
        const auto begin = offset_++;
        const auto c = static_cast<unsigned char>(source_[begin]);
        if (std::isalpha(c) || c == '_') {
            while (offset_ < source_.size() && (std::isalnum(static_cast<unsigned char>(source_[offset_])) || source_[offset_] == '_')) { ++offset_; }
        } else if (c == '"') {
            while (offset_ < source_.size() && source_[offset_] != '"') {
                check(source_[offset_] != '\n' && source_[offset_] != '\r' && source_[offset_] != '\\',
                    "Invalid or unterminated string literal");
                ++offset_;
            }
            check(offset_ < source_.size() && source_[offset_] == '"', "Unterminated string literal");
            ++offset_;
        } else if (std::isdigit(c) || c == '.') {
            while (offset_ < source_.size()) {
                const char next = source_[offset_];
                if (std::isdigit(static_cast<unsigned char>(next)) || next == '.' || next == 'e' || next == 'E' ||
                    ((next == '+' || next == '-') && (source_[offset_-1] == 'e' || source_[offset_-1] == 'E'))) { ++offset_; }
                else { break; }
            }
        }
        token_ = std::string(source_.substr(begin, offset_-begin));
    }
    void take(const char* token)
    {
        check(token_ == token, "Expected '" + std::string(token) + "'"); next();
    }
    Expression expression(int precedence = 0)
    {
        check(++depth_ <= 32, "Expression nesting exceeds 32");
        Expression left;
        if (token_ == "-") {
            next(); left = expression(3); check(!left.material && !left.isString, "Cannot negate a Material or string");
            if (left.value.is_number()) { left.value = -left.value.get<double>(); }
            else { left.value = Json{{"op","mul"},{"args",Json::array({left.value,-1.0})}}; }
        } else if (token_ == "(") { next(); left = expression(); take(")"); }
        else if (token_.size() >= 2 && token_.front() == '"' && token_.back() == '"') {
            left.value = token_.substr(1, token_.size() - 2);
            left.isString = true;
            next();
        } else if (identifier(token_)) {
            const auto name = token_; next();
            if (token_ != "(") {
                check(variables_.contains(name), "Unknown local " + name); left = variables_.at(name);
            } else {
                next(); std::vector<Expression> args;
                if (token_ != ")") {
                    do {
                        if (!args.empty()) { take(","); }
                        check(args.size() < 8, "Too many function arguments"); args.push_back(expression());
                    } while (token_ == ",");
                }
                take(")"); left = call(name,args);
            }
        } else {
            char* end = nullptr;
            const double number = std::strtod(token_.c_str(), &end);
            check(!token_.empty() && end == token_.c_str()+token_.size() && std::isfinite(number), "Expected finite number or SDK function");
            left.value = number; next();
        }
        while ((token_ == "+" || token_ == "-" ? 1 : token_ == "*" ? 2 : 0) > precedence) {
            const auto op = token_; next();
            auto right = expression(op == "*" ? 2 : 1);
            check(!left.material && !right.material && !left.isString && !right.isString, "Arithmetic requires Value pins");
            if (op == "-") { right.value = Json{{"op","mul"},{"args",Json::array({right.value,-1.0})}}; }
            left.value = Json{{"op",op == "*" ? "mul" : "add"},{"args",Json::array({left.value,right.value})}};
        }
        --depth_; return left;
    }
    Expression call(const std::string& name, const std::vector<Expression>& args)
    {
        const auto count = [&](size_t size) { check(args.size() == size, name + " requires " + std::to_string(size) + " arguments"); };
        const auto value = [&](size_t index) -> Json { check(!args.at(index).material && !args.at(index).isString,"Expected Value argument"); return args[index].value; };
        const auto material = [&](size_t index) -> Json { check(args.at(index).material,"Expected Material argument"); return args[index].value; };
        if (name == "parameter") {
            count(1); const auto index = value(0); check(index.is_number() && index == std::floor(index.get<double>()),"Parameter index must be literal");
            check(index.get<double>() >= 0 && index.get<double>() < 16,"Parameter index must be 0..15");
            return {Json{{"op","parameter"},{"index",index.get<int>()}}};
        }
        if (name == "float4") {
            check(args.size() == 1 || args.size() == 4,"float4 requires one or four literal values");
            if (args.size() == 1) { return {value(0)}; }
            Json result = Json::array();
            for (size_t i=0; i<4; ++i) { auto v=value(i); check(v.is_number(),"float4 components must be literals"); result.push_back(v); }
            return {result};
        }
        if (name == "uv" || name == "position" || name == "geometryNormal" || name == "alpha") { count(0); return {Json{{"op",name}}}; }
        if (name == "x" || name == "y" || name == "z" || name == "w") {
            count(1); return {Json{{"op","swizzle"},{"components",std::string(4,name[0])},{"args",Json::array({value(0)})}}};
        }
        const std::map<std::string,std::string> textures{{"sampleBaseColor","baseColor"},{"sampleMetallicRoughness","metallicRoughness"},
            {"sampleNormal","normal"},{"sampleOcclusion","occlusion"},{"sampleEmissive","emissive"},{"sampleSpecular","specular"}};
        if (textures.contains(name)) {
            count(2); return {Json{{"op","textureSampleLinear"},{"texture",textures.at(name)},{"footprint","RayCone"},{"args",Json::array({value(0),value(1)})}}};
        }
        if (name == "sampleCustom") {
            count(3);
            const auto slot = value(0);
            check(slot.is_number() && slot == std::floor(slot.get<double>()), "Custom texture slot must be literal");
            check(slot.get<double>() >= 0 && slot.get<double>() < 8, "Custom texture slot must be 0..7");
            return {Json{{"op","textureSampleLinear"},{"texture","custom" + std::to_string(slot.get<int>())},
                {"footprint","RayCone"},{"args",Json::array({value(1),value(2)})}}};
        }
        if (name == "openPBR") {
            count(3);
            return {Json{{"openPBR",{{"baseColor",value(0)},{"metallic",value(1)},{"roughness",value(2)},
                {"normalTS",Json::array({0.,0.,1.,0.})},{"coatWeight",0.0},{"coatRoughness",.03}}}},true};
        }
        if (name == "slab") { count(2); return {Json{{"op","slab"},{"reflectance",value(0)},{"opticalDepth",value(1)}},true}; }
        if (name == "dielectricCoat") {
            count(4);
            return {Json{{"op", "dielectricCoat"}, {"ior", value(0)}, {"roughness", value(1)},
                {"thickness", value(2)}, {"absorption", value(3)}}, true};
        }
        if (name == "customClosure" || name == "orenNayar" || name == "stylizedToon") {
            std::string closureName;
            size_t firstValueArg = 0;
            if (name == "customClosure") {
                check(!args.empty() && args[0].isString, "customClosure requires a registered closure name string as first argument");
                closureName = args[0].value.get<std::string>();
                firstValueArg = 1;
            } else if (name == "stylizedToon") {
                closureName = "StylizedToon";
            } else {
                closureName = "OrenNayar";
            }
            const auto registered = render::findCustomSurfaceClosure(closureName);
            check(registered.has_value(), "Unknown custom closure '" + closureName + "'");
            const size_t providedValues = args.size() - firstValueArg;
            check(providedValues <= registered->inputs.size(),
                closureName + " accepts at most " + std::to_string(registered->inputs.size()) + " value arguments");
            Json resolvedInputs = Json::object();
            for (size_t i = 0; i < registered->inputs.size(); ++i) {
                const auto& inputDesc = registered->inputs[i];
                if (i < providedValues) {
                    resolvedInputs[inputDesc.name] = value(firstValueArg + i);
                } else if (inputDesc.isScalar) {
                    resolvedInputs[inputDesc.name] = inputDesc.defaultValue[0];
                } else {
                    resolvedInputs[inputDesc.name] = Json::array({
                        inputDesc.defaultValue[0], inputDesc.defaultValue[1],
                        inputDesc.defaultValue[2], inputDesc.defaultValue[3]});
                }
            }
            return {Json{{"op", "customClosure"}, {"name", closureName}, {"inputs", std::move(resolvedInputs)}}, true};
        }
        if (name == "physicalSlab") {
            count(3);
            return {Json{{"op","slab"},{"diffuseAlbedo",value(0)},{"f0",value(1)},{"f90",Json::array({1.,1.,1.,0.})},
                {"roughness",value(2)},{"anisotropy",0.0},{"opticalDepth",Json::array({0.,0.,0.,0.})},
                {"fuzzWeight",0.0},{"fuzzColor",Json::array({1.,1.,1.,0.})},{"fuzzRoughness",0.5}},true};
        }
        if (name == "withEdgeColor" || name == "withAnisotropy" || name == "withOpticalDepth" || name == "withCoatIOR") {
            count(2); auto result = material(0);
            if (name == "withAnisotropy" && result.contains("openPBR")) {
                result["openPBR"]["specularAnisotropy"] = value(1);
                return {result, true};
            }
            if (name == "withCoatIOR") {
                check(result.contains("openPBR"), "withCoatIOR requires an OpenPBR material");
                result["openPBR"]["coatIOR"] = value(1);
                return {result, true};
            }
            check(result.value("op", "") == "slab", name + " requires a Slab closure");
            if (name == "withEdgeColor") { result["f90"] = value(1); }
            else if (name == "withAnisotropy") { result["anisotropy"] = value(1); }
            else { result["opticalDepth"] = value(1); }
            return {result, true};
        }
        if (name == "withFuzz") {
            count(4); auto result = material(0);
            if (result.contains("openPBR")) {
                result["openPBR"]["fuzzWeight"] = value(1);
                result["openPBR"]["fuzzColor"] = value(2);
                result["openPBR"]["fuzzRoughness"] = value(3);
                return {result, true};
            }
            check(result.value("op", "") == "slab", "withFuzz requires a Slab or OpenPBR material");
            result["fuzzWeight"] = value(1);
            result["fuzzColor"] = value(2);
            result["fuzzRoughness"] = value(3);
            return {result, true};
        }
        if (name == "mix" || name == "layer") {
            count(name == "mix" ? 3 : 2);
            const auto a=material(0), b=material(1);
            check(!a.contains("openPBR") && !b.contains("openPBR") && !a.contains("outputs") && !b.contains("outputs"),"Mix/Layer requires direct Slab closures");
            Json result{{"op",name},{"a",a},{"b",b}};
            if (name == "mix") { result["weight"]=value(2); }
            return {result,true};
        }
        if (name == "withNormal" || name == "withCoat" || name == "surface") {
            count(name == "withNormal" ? 2 : 3); auto result=material(0);
            if (name == "surface") { result["outputs"]={{"emissive",value(1)},{"coverage",value(2)}}; }
            else if (name == "withNormal" && (result.value("op", "") == "slab" || result.value("op", "") == "dielectricCoat")) {
                result["normalTS"] = value(1);
            } else if (name == "withNormal" && result.value("op", "") == "customClosure") {
                const auto registered = render::findCustomSurfaceClosure(result.value("name", std::string{}));
                check(registered.has_value(), "Unknown custom closure in withNormal");
                const bool hasNormalInput = std::any_of(registered->inputs.begin(), registered->inputs.end(),
                    [](const auto& desc) { return desc.name == "normalTS"; });
                check(hasNormalInput, "Custom closure '" + registered->name + "' does not declare a normalTS input");
                result["inputs"]["normalTS"] = value(1);
            } else {
                check(result.contains("openPBR"),"Normal/coat modifiers require OpenPBR or Slab");
                if (name == "withNormal") { result["openPBR"]["normalTS"]=value(1); }
                else { result["openPBR"]["coatWeight"]=value(1); result["openPBR"]["coatRoughness"]=value(2); }
            }
            return {result,true};
        }
        static const std::map<std::string, std::pair<const char*, size_t>> sdkOps{
            {"add", {"add", 2}}, {"sub", {"sub", 2}}, {"subtract", {"sub", 2}},
            {"multiply", {"mul", 2}}, {"div", {"div", 2}}, {"divide", {"div", 2}},
            {"pow", {"pow", 2}}, {"min", {"min", 2}}, {"max", {"max", 2}}, {"step", {"step", 2}},
            {"dot", {"dot", 2}}, {"cross", {"cross", 2}}, {"reflect", {"reflect", 2}},
            {"distance", {"distance", 2}}, {"noise2D", {"noise2D", 2}}, {"append", {"append", 2}},
            {"lerp", {"mix", 3}}, {"clamp", {"clamp", 3}}, {"smoothstep", {"smoothstep", 3}},
            {"select", {"select", 3}}, {"vec3", {"vec3", 3}},
            {"sin", {"sin", 1}}, {"cos", {"cos", 1}}, {"sqrt", {"sqrt", 1}}, {"exp", {"exp", 1}},
            {"floor", {"floor", 1}}, {"oneMinus", {"oneMinus", 1}}, {"fract", {"fract", 1}},
            {"abs", {"abs", 1}}, {"saturate", {"saturate", 1}}, {"normalize", {"normalize", 1}},
            {"normalMap", {"normalMap", 1}}, {"length", {"length", 1}}};
        const auto foundOp = sdkOps.find(name);
        check(foundOp != sdkOps.end(), "Unsupported SDK function/capability: " + name);
        count(foundOp->second.second); Json values = Json::array();
        for (size_t i = 0; i < args.size(); ++i) { values.push_back(value(i)); }
        return {Json{{"op", foundOp->second.first}, {"args", values}}};
    }
};
} // namespace

bool compileSlangMaterial(std::string_view source, const Json& defaults, CompiledMaterialFrontend& output, std::string& error,
    const render::RealtimeBackendProfile& profile)
{
    try {
        if (source.size() > 16384) {
            size_t line = 1;
            for (size_t i = 0; i < 16384; ++i) {
                if (source[i] == '\n') { ++line; }
            }
            throw std::runtime_error("Slang SDK source exceeds 16 KiB limit (" + std::to_string(source.size()) +
                " > 16384 bytes; limit exceeded at byte 16384, line " + std::to_string(line) + ")");
        }
        return compileMaterialFrontendIR(Parser(source).parse(), defaults, output, error, profile);
    } catch (const std::exception& exception) { error=exception.what(); return false; }
}
} // namespace metallic::material
