#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Material/MaterialCoverageProgram.h"
#include "Runtime/Scene/scene.h"

#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <cassert>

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
std::string materialDiagnosticPrefix(size_t index, const std::string& name)
{
    return "Material[" + std::to_string(index) + "] '" + (name.empty() ? std::string("<unnamed>") : name) + "': ";
}

constexpr auto kSurfaceInputError = "Surface Value programs require lit Surface materials; transmission requires explicit OpenPBR attenuationColor, and diffuse transmission is unsupported";

bool validSurfaceInputs(const scene::RenderMaterial& material, bool supportsTransmission)
{
    return !material.rtxcrHair && !material.unlit && material.diffuseTransmissionFactor == 0.0f &&
        (material.transmissionFactor == 0.0f || supportsTransmission);
}

bool programUsesInstanceBuffer(const MaterialValueIR& ir)
{
    return ir.usage().parameterMask != 0u || (ir.usage().textureMask & ~0x3fu) != 0u;
}

std::string emitProgram(const MaterialValueIR& ir, uint32_t id, MaterialValueManifest& manifest)
{
    manifest.programId = id;
    manifest.parameterMask = ir.usage().parameterMask;
    manifest.inputMask = ir.usage().inputMask;
    manifest.textureMask = ir.usage().textureMask;
    manifest.footprintMask = ir.usage().footprintMask;
    manifest.featureMask = ir.usage().features;
    manifest.lobeFeatureMask = 0u;
    manifest.irHash = ir.hash();
    manifest.expressionNodes = static_cast<uint32_t>(ir.nodes().size());
    const bool usesInstance = programUsesInstanceBuffer(ir);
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
        case MaterialValueOp::Parameter:
            value = "asfloat(materialValues.Load4(instanceByteOffset+" +
                std::to_string(offsetof(MaterialValueInstance, parameters) + node.index * 16u) + "u))"; break;
        case MaterialValueOp::Position: value = "float4(position,0.0)"; break;
        case MaterialValueOp::GeometryNormal: value = "float4(geometryNormal,0.0)"; break;
        case MaterialValueOp::ViewDirectionTS: value = "float4(materialValueViewDirectionTS(textureContext),0.0)"; break;
        case MaterialValueOp::UV: value = "float4(uv,0.0,0.0)"; break;
        case MaterialValueOp::BaseColor: value = "float4(Metallic.WorkingColor::toLinearRec709(material.baseColor.rgb),material.baseColor.a)"; break;
        case MaterialValueOp::Metallic: value = "float4(material.params.x)"; break;
        case MaterialValueOp::Roughness: value = "float4(material.params.y)"; break;
        case MaterialValueOp::Emissive: value = "float4(Metallic.WorkingColor::toLinearRec709(material.emissive.rgb),material.emissive.a)"; break;
        case MaterialValueOp::Add: value = a + "+" + b; break;
        case MaterialValueOp::Subtract: value = a + "-" + b; break;
        case MaterialValueOp::Multiply: value = a + "*" + b; break;
        case MaterialValueOp::Divide: value = "materialValueSafeDiv(" + a + "," + b + ")"; break;
        case MaterialValueOp::Pow: value = "pow(max(" + a + ",0.0),clamp(" + b + ",-32.0,32.0))"; break;
        case MaterialValueOp::Min: value = "min(" + a + "," + b + ")"; break;
        case MaterialValueOp::Max: value = "max(" + a + "," + b + ")"; break;
        case MaterialValueOp::Step: value = "step(" + a + "," + b + ")"; break;
        case MaterialValueOp::Dot: value = "float4(dot(" + a + "," + b + "))"; break;
        case MaterialValueOp::Lerp: value = "lerp(" + a + "," + b + ",saturate(" + c + "))"; break;
        case MaterialValueOp::Sin: value = "sin(" + a + ")"; break;
        case MaterialValueOp::Cos: value = "cos(" + a + ")"; break;
        case MaterialValueOp::Sqrt: value = "sqrt(max(" + a + ",0.0))"; break;
        case MaterialValueOp::Exp: value = "exp(clamp(" + a + ",-32.0,14.0))"; break;
        case MaterialValueOp::Floor: value = "floor(" + a + ")"; break;
        case MaterialValueOp::OneMinus: value = "(1.0-" + a + ")"; break;
        case MaterialValueOp::Fract: value = "frac(" + a + ")"; break;
        case MaterialValueOp::Abs: value = "abs(" + a + ")"; break;
        case MaterialValueOp::Saturate: value = "saturate(" + a + ")"; break;
        case MaterialValueOp::Clamp: value = "min(max(" + a + "," + b + ")," + c + ")"; break;
        case MaterialValueOp::Smoothstep: value = "materialValueSmoothstep(" + a + "," + b + "," + c + ")"; break;
        case MaterialValueOp::Normalize: value = "materialValueNormalize(" + a + ")"; break;
        case MaterialValueOp::NormalMap: value = "materialValueNormalize(" + a + "*2.0-1.0)"; break;
        case MaterialValueOp::Cross: value = "float4(cross(" + a + ".xyz," + b + ".xyz),0.0)"; break;
        case MaterialValueOp::Reflect: value = "float4(reflect(" + a + ".xyz,materialValueNormalize(" + b + ").xyz),0.0)"; break;
        case MaterialValueOp::Length: value = "float4(length(" + a + ".xyz))"; break;
        case MaterialValueOp::Distance: value = "float4(distance(" + a + ".xyz," + b + ".xyz))"; break;
        case MaterialValueOp::ValueNoise2D: value = "materialValueNoise2D(" + a + "," + b + ")"; break;
        case MaterialValueOp::MakeVec3: value = "float4(" + a + ".x," + b + ".x," + c + ".x,0.0)"; break;
        case MaterialValueOp::Append: value = "float4(" + a + ".xyz," + b + ".x)"; break;
        case MaterialValueOp::UVTransform: value = "float4(dot("+a+".xy,"+b+".xy)+"+b+".z,dot("+a+".xy,"+c+".xy)+"+c+".z,0,0)"; break;
        case MaterialValueOp::Swizzle:
            value = a + ".";
            for (uint32_t i = 0; i < 4; ++i) { value += "xyzw"[(node.index >> (2*i)) & 3]; }
            break;
        case MaterialValueOp::Select: value = "(" + a + ".x>0.0?" + b + ":" + c + ")"; break;
        case MaterialValueOp::TextureSample:
        case MaterialValueOp::TextureSampleLinear:
        {
            std::string texIndexExpr = "0xffffffffu";
            std::string texFlagsExpr = "0u";
            if (node.index >= 6u && node.index < 14u) {
                const uint32_t customSlot = node.index - 6u;
                texIndexExpr = "materialValues.Load(instanceByteOffset+" +
                    std::to_string(offsetof(MaterialValueInstance, customTextureIndices) + customSlot * 4u) + "u)";
                texFlagsExpr = "materialValues.Load(instanceByteOffset+" +
                    std::to_string(offsetof(MaterialValueInstance, customTextureFlags) + customSlot * 4u) + "u)";
            }
            value = "sampleMaterialValueTextureScalar(" + texIndexExpr + "," + texFlagsExpr + ",materialValueParameters(material)," +
                std::to_string(node.index) + "u," + a + ".xy," +
                std::to_string(static_cast<uint32_t>(node.footprint)) + "u," + b + "," +
                (node.operandCount == 3 ? c : "float4(0)") + ",textureContext," +
                (node.op == MaterialValueOp::TextureSampleLinear ? "true" : "false") + ")";
            break;
        }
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
            manifest.lobeFeatureMask |= kMaterialValueLobeNormal;
        }
        if (key == "coatNormalTS") {
            statements += "    surface.coatNormalTS = " + value + ".xyz; surface.hasCoatNormal = true;\n";
            manifest.outputMask |= 16;
            manifest.lobeFeatureMask |= kMaterialValueLobeCoat | kMaterialValueLobeCoatNormal;
        }
        if (key == "coatWeight" || key == "coatRoughness" || key == "fuzzWeight" ||
            key == "fuzzRoughness" || key == "specularAnisotropy" ||
            key == "subsurfaceWeight" || key == "baseDiffuseRoughness") {
            statements += "    surface." + key + " = saturate(" + value + ".x);\n";
            manifest.outputMask |= 16;
            if (key == "coatWeight" || key == "coatRoughness") { manifest.lobeFeatureMask |= kMaterialValueLobeCoat; }
            else if (key == "fuzzWeight" || key == "fuzzRoughness") { manifest.lobeFeatureMask |= kMaterialValueLobeFuzz; }
            else if (key == "specularAnisotropy") { manifest.lobeFeatureMask |= kMaterialValueLobeAnisotropy; }
            else if (key == "subsurfaceWeight") { manifest.lobeFeatureMask |= kMaterialValueLobeSubsurface; }
            else if (key == "baseDiffuseRoughness") { manifest.lobeFeatureMask |= kMaterialValueLobeDiffuseRoughness; }
        }
        if (key == "coatIOR") {
            statements += "    surface.coatIOR = clamp(" + value + ".x,1.0,3.0);\n";
            manifest.outputMask |= 16;
            manifest.lobeFeatureMask |= kMaterialValueLobeCoat;
        }
        if (key == "subsurfaceRadius") {
            statements += "    surface.subsurfaceRadius = clamp(" + value + ".x,0.0,4.0);\n";
            manifest.outputMask |= 16;
            manifest.lobeFeatureMask |= kMaterialValueLobeSubsurface;
        }
        if (key == "fuzzColor" || key == "attenuationColor" || key == "subsurfaceColor") {
            const char* target = key == "fuzzColor" ? "surface.fuzzColor"
                : (key == "subsurfaceColor" ? "surface.subsurfaceColor" : "result.attenuationColor.rgb");
            statements += std::string("    ") + target +
                " = saturate(Metallic.WorkingColor::fromLinearRec709(" + value + ".rgb));\n";
            manifest.outputMask |= 16;
            if (key == "fuzzColor") { manifest.lobeFeatureMask |= kMaterialValueLobeFuzz; }
            else if (key == "subsurfaceColor") { manifest.lobeFeatureMask |= kMaterialValueLobeSubsurface; }
            else { statements += "    surface.volumeColor = true;\n"; manifest.lobeFeatureMask |= kMaterialValueLobeVolumeColor; }
        }
        if (key == "anisotropyTangent") {
            statements += "    surface.anisotropyTangent = " + value + ".xy * 2.0 - 1.0;\n";
            manifest.outputMask |= 16;
            manifest.lobeFeatureMask |= kMaterialValueLobeAnisotropy;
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
        const auto slabAssign = [&](uint32_t nodeId, const std::string& slabTarget, const std::string& normalTarget) {
            std::string code;
            if (nodes[nodeId].dielectricCoat) {
                code += "    float coatIOR = clamp(" + value(nodeId, "CoatIOR") + ".x, 1.0, 3.0);\n";
                code += "    " + slabTarget + " = Metallic.Material.makeDielectricSlab(coatIOR, saturate(" +
                    value(nodeId, "Roughness") + ".x), clamp(" + value(nodeId, "Thickness") + ".x, 0.0, 1000.0), clamp(" +
                    value(nodeId, "Absorption") + ".rgb, 0.0, 1000.0));\n";
            } else {
                code += "    " + slabTarget + ".diffuseRoughness = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                    value(nodeId, "DiffuseAlbedo") + ".rgb)), saturate(" + value(nodeId, "Roughness") + ".x));\n";
                code += "    " + slabTarget + ".f0Anisotropy = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                    value(nodeId, "F0") + ".rgb)), clamp(" + value(nodeId, "Anisotropy") + ".x, -1.0, 1.0));\n";
                code += "    " + slabTarget + ".f90FuzzWeight = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                    value(nodeId, "F90") + ".rgb)), saturate(" + value(nodeId, "FuzzWeight") + ".x));\n";
                code += "    " + slabTarget + ".opticalDepthFuzzRoughness = float4(clamp(" +
                    value(nodeId, "OpticalDepth") + ".rgb, 0.0, 1e6), saturate(" + value(nodeId, "FuzzRoughness") + ".x));\n";
                const uint32_t customKernel = static_cast<uint32_t>(std::lround(nodes[nodeId].slab.fuzzColor[3]));
                code += "    " + slabTarget + ".fuzzColor = float4(saturate(Metallic.WorkingColor::fromLinearRec709(" +
                    value(nodeId, "FuzzColor") + ".rgb)), " +
                    (customKernel == kSlabCustomKernelNone ? "0.0" : std::to_string(customKernel) + ".0") + ");\n";
            }
            const std::string normalKey = "closure" + std::to_string(nodeId) + "NormalTS";
            if (const auto found = ir.outputs().find(normalKey); found != ir.outputs().end()) {
                code += "    " + normalTarget + " = float4(materialValueNormalize(v" +
                    std::to_string(found->second) + ").xyz, 1.0);\n";
            } else {
                code += "    " + normalTarget + " = float4(0.0, 0.0, 1.0, 0.0);\n";
            }
            return code;
        };
        std::vector<bool> emittedBranch(nodes.size(), false);
        std::function<std::string(uint32_t)> emitBranch = [&](uint32_t nodeId) -> std::string {
            const std::string var = "cb" + std::to_string(nodeId);
            if (emittedBranch[nodeId]) { return var; }
            emittedBranch[nodeId] = true;
            const auto& cnode = nodes[nodeId];
            if (cnode.op == MaterialClosureOp::Slab) {
                statements += "    Metallic.Material.SlabBranchState " + var + " = (Metallic.Material.SlabBranchState)0;\n";
                statements += slabAssign(nodeId, var + ".slab", var + ".normalTS");
            } else {
                const auto left = emitBranch(cnode.operands[0]);
                const auto right = emitBranch(cnode.operands[1]);
                if (cnode.op == MaterialClosureOp::Mix) {
                    statements += "    Metallic.Material.SlabBranchState " + var + " = Metallic.Material.slabReduceMix(" +
                        left + ", " + right + ", saturate(" + value(nodeId, "Weight") + ".x));\n";
                } else {
                    statements += "    Metallic.Material.SlabBranchState " + var + " = Metallic.Material.slabReduceLayer(" +
                        left + ", " + right + ");\n";
                }
            }
            return var;
        };
        if (closure.op == MaterialClosureOp::Slab) {
            statements += slabAssign(root, "result.inputs.first", "result.inputs.firstNormalTS");
            statements += "    result.inputs.secondNormalTS = float4(0.0, 0.0, 1.0, 0.0);\n";
            const std::string auxKey = "closure" + std::to_string(root) + "AuxData";
            if (const auto foundAux = ir.outputs().find(auxKey); foundAux != ir.outputs().end()) {
                statements += "    result.inputs.second.diffuseRoughness = saturate(v" +
                    std::to_string(foundAux->second) + ");\n";
            }
        } else {
            const uint32_t leftId = closure.operands[0];
            const uint32_t rightId = closure.operands[1];
            if (nodes[leftId].op == MaterialClosureOp::Slab) {
                statements += slabAssign(leftId, "result.inputs.first", "result.inputs.firstNormalTS");
            } else {
                const auto leftVar = emitBranch(leftId);
                statements += "    result.inputs.first = " + leftVar + ".slab;\n";
                statements += "    result.inputs.firstNormalTS = " + leftVar + ".normalTS;\n";
            }
            if (nodes[rightId].op == MaterialClosureOp::Slab) {
                statements += slabAssign(rightId, "result.inputs.second", "result.inputs.secondNormalTS");
            } else {
                const auto rightVar = emitBranch(rightId);
                statements += "    result.inputs.second = " + rightVar + ".slab;\n";
                statements += "    result.inputs.secondNormalTS = " + rightVar + ".normalTS;\n";
            }
        }
        statements += "    result.inputs.control = float4(" + std::to_string(static_cast<uint32_t>(closure.op)) + "," +
            (closure.op == MaterialClosureOp::Mix ? "saturate(" + value(root, "Weight") + ".x)" : "0") + "," +
            std::to_string(lowered.packet.control[2]) + (lowered.packet.control[3] > 0 ? ",coatIOR);\n" : ",0);\n");
        const std::string instanceParam = usesInstance ? "ByteAddressBuffer materialValues, uint instanceByteOffset, " : "";
        return "SlabMaterialEvaluation materialSlab" + std::to_string(id) +
            "(" + instanceParam + "float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext)\n{\n"
            "    SlabMaterialEvaluation result = (SlabMaterialEvaluation)0;\n" + statements + "    return result;\n}\n";
    }
    const std::string instanceParam = usesInstance ? "ByteAddressBuffer materialValues, uint instanceByteOffset, " : "";
    return "OpenPBRMaterialParameters materialValue" + std::to_string(id) +
        "(" + instanceParam + "float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface)\n{\n"
        "    OpenPBRMaterialParameters result = material;\n" + statements + "    return result;\n}\n";
}

uint64_t fnv1a64(std::string_view text)
{
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : text) { hash = (hash ^ c) * 1099511628211ull; }
    return hash;
}

std::string dispatchPreamble(bool usesTextures)
{
    std::string text = "#language slang 2026\nimplementing SceneSurface;\n// Material Value IR; generated Surface slice, shared 336-byte instance ABI.\n"
        "import SlabClosure;\n"
        "import OpenPBRMaterialParameters;\n"
        "import Core;\nimport Material;\nimport WorkingColor;\n"
        "namespace Metallic.SceneSurface\n{\nusing Metallic;\nusing Metallic.Material;\n"
        "public struct SlabMaterialEvaluation { public Metallic.Material.SlabMaterialInputs inputs; public float3 emission; };\n"
        "public struct MaterialValueTextureContext { public float normalizedRayLod; public uint textureCount; public float3 viewDirectionTS; };\n"
        "public struct MaterialValueOpenPBRInputs { public float coatWeight; public float coatRoughness; public float coatIOR; public float fuzzWeight; public float3 fuzzColor; public float fuzzRoughness; public float specularAnisotropy; public float2 anisotropyTangent; public float subsurfaceWeight; public float3 subsurfaceColor; public float subsurfaceRadius; public float baseDiffuseRoughness; public bool volumeColor; public uint overrideMask; public float3 normalTS; public bool hasNormal; public float3 coatNormalTS; public bool hasCoatNormal; };\n"
        "public MaterialValueOpenPBRInputs defaultMaterialValueOpenPBRInputs() { MaterialValueOpenPBRInputs v = (MaterialValueOpenPBRInputs)0; v.coatIOR=1.5; v.coatRoughness=0.03; v.fuzzRoughness=0.5; v.fuzzColor=1.0; v.anisotropyTangent=float2(1,0); v.subsurfaceColor=Metallic.WorkingColor::fromLinearRec709(float3(1.0,0.38,0.24)); v.subsurfaceRadius=0.5; v.coatNormalTS=float3(0,0,1); return v; }\n"
        "public struct MaterialValueInstance { public uint programId; public uint coverageOffset; public uint coverageCount; public uint coverageFlags; public float4 parameters[16]; public uint customTextureIndices[8]; public uint customTextureFlags[8]; };\n"
        "float3 materialValueViewDirectionTS(MaterialValueTextureContext ctx) { return dot(ctx.viewDirectionTS,ctx.viewDirectionTS)>1e-12?normalize(ctx.viewDirectionTS):float3(0,0,1); }\n"
        "float4 materialValueNormalize(float4 v) { return float4(dot(v.xyz,v.xyz)>1e-20?normalize(v.xyz):float3(0,0,1),0); }\n"
        "float4 materialValueSafeDiv(float4 a, float4 b) { float4 d = float4(abs(b.x)>1e-6?b.x:(b.x<0?-1e-6:1e-6),abs(b.y)>1e-6?b.y:(b.y<0?-1e-6:1e-6),abs(b.z)>1e-6?b.z:(b.z<0?-1e-6:1e-6),abs(b.w)>1e-6?b.w:(b.w<0?-1e-6:1e-6)); return a/d; }\n"
        "float4 materialValueSmoothstep(float4 e0, float4 e1, float4 x) { float4 s = e1 - e0; float4 t = saturate(float4(abs(s.x)>1e-6?(x.x-e0.x)/s.x:(x.x>=e0.x?1.0:0.0),abs(s.y)>1e-6?(x.y-e0.y)/s.y:(x.y>=e0.y?1.0:0.0),abs(s.z)>1e-6?(x.z-e0.z)/s.z:(x.z>=e0.z?1.0:0.0),abs(s.w)>1e-6?(x.w-e0.w)/s.w:(x.w>=e0.w?1.0:0.0))); return t*t*(3.0-2.0*t); }\n"
        "float materialValueHash2D(int2 p) { uint h = uint(p.x)*374761393u + uint(p.y)*668265263u; h = (h^(h>>13u))*1274126177u; h ^= (h>>16u); return float(h&0x00ffffffu)*(1.0/16777216.0); }\n"
        "float4 materialValueNoise2D(float4 uv, float4 sc) { float2 p = uv.xy*sc.xy; float2 i = floor(p); float2 f = p - i; float2 u = f*f*(3.0-2.0*f); int2 c = int2(i); return float4(lerp(lerp(materialValueHash2D(c),materialValueHash2D(c+int2(1,0)),u.x),lerp(materialValueHash2D(c+int2(0,1)),materialValueHash2D(c+int2(1,1)),u.x),u.y)); }\n";
    if (usesTextures) {
        text += "internal float4 sampleMaterialValueTextureScalar(uint customTextureIndex, uint customTextureFlags, MaterialValueParameters material, uint slot, float2 uv, uint policy, float4 dxLod, float4 dy, MaterialValueTextureContext context, bool linearColor);\n";
    }
    return text;
}

std::string emitStandaloneProgramDispatch(const MaterialValueIR& ir, const MaterialValueManifest& manifest)
{
    MaterialValueManifest canonicalManifest{};
    const bool usesInstance = programUsesInstanceBuffer(ir);
    std::string text = dispatchPreamble(ir.usage().textureMask != 0);
    text += emitProgram(ir, 1u, canonicalManifest);
    if (ir.closure()) {
        const char* familyLiteral = manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure ? "1u" : "2u";
        text += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface) { return material; }\n"
            "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext = (MaterialValueTextureContext)0) { return material; }\n"
            "public uint materialClosureFamily(uint materialIndex, uint specializedProgram = 0u) { return " + std::string(familyLiteral) + "; }\n"
            "public SlabMaterialEvaluation evaluateMaterialSlab(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext, uint specializedProgram = 0u)\n{\n";
        if (usesInstance) {
            text += "    ByteAddressBuffer materialValues = sceneMaterialValues();\n"
                "    return materialSlab1(materialValues, materialIndex * " + std::to_string(sizeof(MaterialValueInstance)) + "u, position, geometryNormal, uv, material, textureContext);\n}\n";
        } else {
            text += "    return materialSlab1(position, geometryNormal, uv, material, textureContext);\n}\n";
        }
    } else {
        text += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface)\n{\n";
        if (usesInstance) {
            text += "    ByteAddressBuffer materialValues = sceneMaterialValues();\n"
                "    return materialValue1(materialValues, materialIndex * " + std::to_string(sizeof(MaterialValueInstance)) + "u, position, geometryNormal, uv, material, textureContext, surface);\n}\n";
        } else {
            text += "    return materialValue1(position, geometryNormal, uv, material, textureContext, surface);\n}\n";
        }
        text += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext = (MaterialValueTextureContext)0) { MaterialValueOpenPBRInputs surface = defaultMaterialValueOpenPBRInputs(); return evaluateMaterialValue(materialIndex,position,geometryNormal,uv,material,textureContext,surface); }\n"
            "public uint materialClosureFamily(uint materialIndex, uint specializedProgram = 0u) { return 0u; }\n"
            "public SlabMaterialEvaluation evaluateMaterialSlab(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext, uint specializedProgram = 0u) { return (SlabMaterialEvaluation)0; }\n";
    }
    text += "} // namespace Metallic.SceneSurface\n";
    return text;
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
        auto code = std::make_shared<GeneratedCode>();
        std::map<std::string, uint32_t> programs;
        std::map<std::string, MaterialValueIR> surfaceIR;
        std::vector<std::string> sources;
        std::vector<std::string> coverageSources;
        std::map<std::string, MaterialCoverageSlice> coveragePrograms;
        std::map<std::string, MaterialValueIR> coverageIR;
        for (size_t materialIndex = 0; materialIndex < materials.size(); ++materialIndex) {
            const auto& material = materials[materialIndex];
            const std::string prefix = materialDiagnosticPrefix(materialIndex, material.name);
            require(std::all_of(material.valueParameters.begin(), material.valueParameters.end(),
                [](float v) { return std::isfinite(v) && std::abs(v) <= 1e6f; }),
                prefix + "Value parameters must be finite and within +/-1e6");
            if (material.valueProgram.empty()) { sources.emplace_back(); coverageSources.emplace_back(); continue; }
            MaterialValueIR ir;
            try {
                ir = MaterialValueIR::parse(material.valueProgram);
            } catch (const std::exception& parseError) {
                throw std::runtime_error(prefix + parseError.what());
            }
            const auto coverage = ir.slice(true);
            const auto surface = ir.slice(false);
            std::string coverageSource;
            if (!coverage.outputs().empty()) {
                require(material.alphaMode == "MASK" && !material.rtxcrHair,
                    prefix + "Coverage programs require alphaMode MASK on a Surface material");
                coverageSource = coverage.canonical();
                if (!coveragePrograms.contains(coverageSource)) {
                    try {
                        coveragePrograms.emplace(coverageSource, compileMaterialCoverageSlice(coverage));
                    } catch (const std::exception& covError) {
                        throw std::runtime_error(prefix + covError.what());
                    }
                    coverageIR.emplace(coverageSource, coverage);
                }
            }
            coverageSources.push_back(coverageSource);
            std::string source;
            if (!surface.outputs().empty()) {
                require((material.alphaMode == "OPAQUE" || material.alphaMode == "MASK" || material.alphaMode == "BLEND") &&
                    validSurfaceInputs(material, !surface.closure() && surface.outputs().contains("attenuationColor")),
                    prefix + kSurfaceInputError);
                source = surface.canonical();
                programs.emplace(source, 0);
                surfaceIR.emplace(source, surface);
            }
            require(programs.size() <= kMaxMaterialValuePrograms,
                prefix + "Scene exceeds " + std::to_string(kMaxMaterialValuePrograms) + " custom Value programs (" +
                std::to_string(programs.size()) + " > " + std::to_string(kMaxMaterialValuePrograms) + ")");
            require(coveragePrograms.size() <= kMaxMaterialValuePrograms,
                prefix + "Scene exceeds " + std::to_string(kMaxMaterialValuePrograms) + " Coverage programs (" +
                std::to_string(coveragePrograms.size()) + " > " + std::to_string(kMaxMaterialValuePrograms) + ")");
            sources.push_back(source);
        }
        const bool usesTextures = std::any_of(surfaceIR.begin(), surfaceIR.end(), [](const auto& item) { return item.second.usage().textureMask != 0; });
        code->source = dispatchPreamble(usesTextures);
        std::string openPBRValueHashInput;
        for (auto& [source, id] : programs) {
            id = ++result->programCount_;
            code->manifests.emplace_back();
            const auto& ir = surfaceIR.at(source);
            const std::string emitted = emitProgram(ir, id, code->manifests.back());
            code->source += emitted;
            std::string standalone = emitStandaloneProgramDispatch(ir, code->manifests.back());
            code->manifests.back().programKey = fnv1a64(standalone);
            code->programSources.push_back(std::move(standalone));
            if (!ir.closure()) {
                ++result->openPBRValueProgramCount_;
                openPBRValueHashInput += std::to_string(id) + ":" + std::to_string(code->manifests.back().programKey) + ";";
            }
        }
        result->openPBRValueKey_ = result->openPBRValueProgramCount_ == 0 ? 0ull : fnv1a64(openPBRValueHashInput);
        code->source += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext, inout MaterialValueOpenPBRInputs surface)\n{\n"
            "    ByteAddressBuffer materialValues = sceneMaterialValues();\n"
            "    uint instanceByteOffset = materialIndex * " + std::to_string(sizeof(MaterialValueInstance)) + "u;\n"
            "    switch (materialValues.Load(instanceByteOffset)) {\n";
        for (const auto& [source, id] : programs) {
            const auto& ir = surfaceIR.at(source);
            if (ir.closure()) { continue; }
            const auto name = std::to_string(id);
            const std::string instanceArg = programUsesInstanceBuffer(ir) ? "materialValues, instanceByteOffset, " : "";
            code->source += "    case " + name + ": return materialValue" + name + "(" + instanceArg + "position, geometryNormal, uv, material, textureContext, surface);\n";
        }
        code->source += "    default: return material;\n    }\n}\n";
        code->source += "public OpenPBRMaterialParameters evaluateMaterialValue(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, OpenPBRMaterialParameters material, MaterialValueTextureContext textureContext = (MaterialValueTextureContext)0) { MaterialValueOpenPBRInputs surface = defaultMaterialValueOpenPBRInputs(); return evaluateMaterialValue(materialIndex,position,geometryNormal,uv,material,textureContext,surface); }\n";
        const uint32_t slabWordCount = (result->programCount_ + 31u) / 32u;
        std::vector<uint32_t> singleSlabWords(slabWordCount, 0u);
        std::vector<uint32_t> dualSlabWords(slabWordCount, 0u);
        bool hasSingleSlab = false;
        bool hasDualSlab = false;
        for (const auto& manifest : code->manifests) {
            if (manifest.programId == 0 || manifest.programId > result->programCount_) { continue; }
            const uint32_t idx = manifest.programId - 1u;
            const uint32_t word = idx >> 5u;
            const uint32_t bit = 1u << (idx & 31u);
            if (manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure) {
                singleSlabWords[word] |= bit;
                hasSingleSlab = true;
            } else if (manifest.closureFamily == MaterialClosureFamily::DualSlabClosure) {
                dualSlabWords[word] |= bit;
                hasDualSlab = true;
            }
        }
        code->source += "public uint materialClosureFamily(uint materialIndex, uint specializedProgram = 0u)\n{\n";
        if (!hasSingleSlab && !hasDualSlab) {
            code->source += "    return 0u;\n}\n";
        } else {
            code->source +=
                "    uint id = specializedProgram != 0u ? specializedProgram : sceneMaterialValues().Load(materialIndex * " + std::to_string(sizeof(MaterialValueInstance)) + "u);\n"
                "    if (id == 0u || id > " + std::to_string(result->programCount_) + "u) { return 0u; }\n"
                "    uint idx = id - 1u;\n"
                "    uint bit = 1u << (idx & 31u);\n";
            if (slabWordCount == 1u) {
                if (hasSingleSlab) {
                    code->source += "    if ((" + std::to_string(singleSlabWords[0]) + "u & bit) != 0u) { return 1u; }\n";
                }
                if (hasDualSlab) {
                    code->source += "    return (" + std::to_string(dualSlabWords[0]) + "u & bit) != 0u ? 2u : 0u;\n";
                } else {
                    code->source += "    return 0u;\n";
                }
            } else if (slabWordCount == 2u) {
                if (hasSingleSlab) {
                    code->source += "    if (((idx < 32u ? " + std::to_string(singleSlabWords[0]) +
                        "u : " + std::to_string(singleSlabWords[1]) + "u) & bit) != 0u) { return 1u; }\n";
                }
                if (hasDualSlab) {
                    code->source += "    return (((idx < 32u ? " + std::to_string(dualSlabWords[0]) +
                        "u : " + std::to_string(dualSlabWords[1]) + "u) & bit) != 0u) ? 2u : 0u;\n";
                } else {
                    code->source += "    return 0u;\n";
                }
            } else {
                const auto emitWordArray = [&](const char* name, const std::vector<uint32_t>& words) {
                    code->source += "    static const uint " + std::string(name) + "[" + std::to_string(words.size()) + "] = {";
                    for (size_t w = 0; w < words.size(); ++w) {
                        if (w != 0) { code->source += ","; }
                        code->source += std::to_string(words[w]) + "u";
                    }
                    code->source += "};\n";
                };
                code->source += "    uint wordIdx = idx >> 5u;\n";
                if (hasSingleSlab) {
                    emitWordArray("kSingleSlabWords", singleSlabWords);
                    code->source += "    if ((kSingleSlabWords[wordIdx] & bit) != 0u) { return 1u; }\n";
                }
                if (hasDualSlab) {
                    emitWordArray("kDualSlabWords", dualSlabWords);
                    code->source += "    return (kDualSlabWords[wordIdx] & bit) != 0u ? 2u : 0u;\n";
                } else {
                    code->source += "    return 0u;\n";
                }
            }
            code->source += "}\n";
        }
        code->source +=
            "public SlabMaterialEvaluation evaluateMaterialSlab(uint materialIndex, float3 position, float3 geometryNormal, float2 uv, MaterialValueParameters material, MaterialValueTextureContext textureContext, uint specializedProgram = 0u)\n{\n"
            "    ByteAddressBuffer materialValues = sceneMaterialValues();\n"
            "    uint instanceByteOffset = materialIndex * " + std::to_string(sizeof(MaterialValueInstance)) + "u;\n"
            "    switch (specializedProgram != 0u ? specializedProgram : materialValues.Load(instanceByteOffset)) {\n";
        for (const auto& [source, id] : programs) {
            const auto& ir = surfaceIR.at(source);
            if (!ir.closure()) { continue; }
            const std::string instanceArg = programUsesInstanceBuffer(ir) ? "materialValues, instanceByteOffset, " : "";
            code->source += "    case " + std::to_string(id) + ": return materialSlab" + std::to_string(id) +
                "(" + instanceArg + "position,geometryNormal,uv,material,textureContext);\n";
        }
        code->source += "    default: return (SlabMaterialEvaluation)0; }\n}\n";
        code->source += "} // namespace Metallic.SceneSurface\n";
        result->key_ = 14695981039346656037ull;
        for (unsigned char c : code->source) { result->key_ = (result->key_ ^ c) * 1099511628211ull; }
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
        std::map<std::string, uint32_t> coverageIds;
        code->coverageSource = "#language slang 2026\nmodule MaterialCoverageGenerated;\n"
            "// Independent Coverage IR; no Surface/Closure resources or runtime instruction table.\n"
            "namespace Metallic.MaterialCoverage\n{\n";
        for (const auto& [source, slice] : coveragePrograms) {
            const auto id = ++result->coverageProgramCount_;
            coverageIds[source] = id;
            code->coverageSource += emitMaterialCoverageProgram(coverageIR.at(source), id);
        }
        code->coverageSource += "public float evaluateGeneratedCoverage(ByteAddressBuffer inputs, uint programId, uint parameterOffset, float2 uv, float baseAlpha)\n{\n"
            "    switch (programId) {\n";
        for (const auto& [source, id] : coverageIds) {
            const auto name = std::to_string(id);
            code->coverageSource += "    case " + name + "u: return materialCoverage" + name + "(inputs,parameterOffset,uv,baseAlpha);\n";
        }
        code->coverageSource += "    default: return baseAlpha;\n    }\n}\n} // namespace Metallic.MaterialCoverage\n";
        result->coverageKey_ = 14695981039346656037ull;
        for (unsigned char c : code->coverageSource) { result->coverageKey_ = (result->coverageKey_ ^ c) * 1099511628211ull; }
        for (size_t i = 0; i < coverageSources.size(); ++i) {
            if (coverageSources[i].empty()) { continue; }
            const auto& slice = coveragePrograms.at(coverageSources[i]);
            result->instances_[i].coverageOffset = coverageIds.at(coverageSources[i]);
            result->instances_[i].coverageCount = static_cast<uint32_t>(slice.instructions.size());
            result->instances_[i].coverageFlags = slice.usesBaseAlpha ? 1u : 0u;
        }
        result->code_ = std::move(code);
        return result;
    } catch (const std::exception& error) {
        diagnostics = std::string("Material Value program: ") + error.what();
        return nullptr;
    }
}

std::shared_ptr<const MaterialValueProgramSet> MaterialValueProgramSet::updateParameters(
    const std::shared_ptr<const MaterialValueProgramSet>& previous,
    std::span<const scene::RenderMaterial> materials, std::string& diagnostics)
{
    diagnostics.clear();
    assert(materials.size() == previous->instances_.size() || materials.empty());
    std::shared_ptr<MaterialValueProgramSet> edited;
    for (size_t i = 0; i < materials.size(); ++i) {
        const auto& instance = previous->instances_[i];
        const auto& material = materials[i];
        if (instance.programId != 0) {
            const auto& manifest = previous->manifests()[instance.programId - 1];
            const bool supportsTransmission = manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure &&
                (manifest.lobeFeatureMask & kMaterialValueLobeVolumeColor) != 0;
            if (!validSurfaceInputs(material, supportsTransmission)) {
                diagnostics = "Material Value program: " + materialDiagnosticPrefix(i, material.name) + kSurfaceInputError;
                return {};
            }
        }
        if (instance.parameters == material.valueParameters) { continue; }
        if (!edited) { edited = std::make_shared<MaterialValueProgramSet>(*previous); }
        edited->instances_[i].parameters = material.valueParameters;
    }
    return edited ? edited : previous;
}

bool MaterialValueProgramSet::writeInclude(const std::filesystem::path& root,
    std::filesystem::path& directory, std::string& diagnostics) const
{
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    try {
        directory = root / std::to_string(key_);
        const auto path = directory / "MaterialValueDispatch.slang";
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::binary);
            const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            require(existing == code_->source, "Generated program cache collision or corruption");
        } else {
            std::filesystem::create_directories(directory);
            std::ofstream file(path, std::ios::binary);
            file.write(code_->source.data(), static_cast<std::streamsize>(code_->source.size()));
            file.close();
            require(bool(file), "Cannot write generated program include");
        }
        return true;
    } catch (const std::exception& error) {
        diagnostics = error.what();
        return false;
    }
}

bool MaterialValueProgramSet::writeProgramInclude(const std::filesystem::path& root, uint32_t programId,
    std::filesystem::path& directory, std::string& diagnostics) const
{
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    try {
        require(programId >= 1u && programId <= code_->manifests.size(), "Invalid material program ID");
        const auto& manifest = code_->manifests[programId - 1];
        const auto& standalone = code_->programSources[programId - 1];
        directory = root / ("prog_" + std::to_string(manifest.programKey));
        const auto path = directory / "MaterialValueDispatch.slang";
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::binary);
            const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            require(existing == standalone, "Generated per-program cache collision or corruption");
        } else {
            std::filesystem::create_directories(directory);
            std::ofstream file(path, std::ios::binary);
            file.write(standalone.data(), static_cast<std::streamsize>(standalone.size()));
            file.close();
            require(bool(file), "Cannot write generated per-program include");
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
        const auto path = directory / "MaterialCoverageGenerated.slang";
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::binary);
            const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            require(existing == code_->coverageSource, "Generated Coverage cache collision or corruption");
        } else {
            std::filesystem::create_directories(directory);
            std::ofstream file(path, std::ios::binary);
            file.write(code_->coverageSource.data(), static_cast<std::streamsize>(code_->coverageSource.size()));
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
