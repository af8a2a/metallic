#include "Runtime/Render/Material/MaterialCoverageProgram.h"
#include <stdexcept>

namespace metallic::render {
MaterialCoverageSlice compileMaterialCoverageSlice(const MaterialValueIR& coverage)
{
    if (coverage.outputs().size() != 1 || !coverage.outputs().contains("coverage") || coverage.nodes().size() > 64) {
        throw std::runtime_error("Coverage requires one output and at most 64 live IR instructions");
    }
    MaterialCoverageSlice slice;
    slice.parameterMask = coverage.usage().parameterMask;
    for (const auto& node : coverage.nodes()) {
        if (!isCoverageSupportedOp(node.op)) {
            throw std::runtime_error("Coverage IR permits UV, shared parameters and alpha at finest resident mip; Surface inputs and arbitrary texture footprints are unavailable");
        }
        MaterialCoverageInstruction instruction;
        instruction.operation = {static_cast<uint32_t>(node.op), node.operands[0], node.operands[1], node.operands[2]};
        instruction.constant = node.constant;
        if (node.op == MaterialValueOp::Parameter) { instruction.operation[1] = node.index; }
        if (node.op == MaterialValueOp::Swizzle) { instruction.constant[0] = float(node.index); }
        slice.usesBaseAlpha |= node.op == MaterialValueOp::Alpha;
        slice.instructions.push_back(instruction);
    }
    return slice;
}

MaterialCoverageSlice compileMaterialCoverageSlice(const nlohmann::json& expression)
{
    return compileMaterialCoverageSlice(MaterialValueIR::lower({{"version", 1}, {"coverage", expression}}));
}

std::string emitMaterialCoverageProgram(const MaterialValueIR& coverage, uint32_t programId)
{
    // Keep the same supported language and bounded authored IR as the oracle.
    (void)compileMaterialCoverageSlice(coverage);
    std::string source = "float materialCoverage" + std::to_string(programId) +
        "(ByteAddressBuffer inputs, uint parameterOffset, float2 uv, float baseAlpha)\n{\n";
    for (size_t index = 0; index < coverage.nodes().size(); ++index) {
        const auto& node = coverage.nodes()[index];
        const auto operand = [&](uint32_t i) { return "v" + std::to_string(node.operands[i]); };
        const auto a = operand(0), b = operand(1), c = operand(2);
        std::string value;
        switch (node.op) {
        case MaterialValueOp::Constant:
            value = "float4(";
            for (uint32_t i = 0; i < 4; ++i) { value += (i ? "," : "") + nlohmann::json(node.constant[i]).dump(); }
            value += ")"; break;
        case MaterialValueOp::Parameter:
            value = "asfloat(inputs.Load4(parameterOffset + " + std::to_string(16u + node.index * 16u) + "u))"; break;
        case MaterialValueOp::UV: value = "float4(uv,0.0,0.0)"; break;
        case MaterialValueOp::Alpha: value = "float4(baseAlpha)"; break;
        case MaterialValueOp::Add: value = a + "+" + b; break;
        case MaterialValueOp::Subtract: value = a + "-" + b; break;
        case MaterialValueOp::Multiply: value = a + "*" + b; break;
        case MaterialValueOp::Divide: value = "(" + a + "/float4(abs(" + b + ".x)>1e-6?" + b + ".x:(" + b + ".x<0?-1e-6:1e-6),abs(" + b + ".y)>1e-6?" + b + ".y:(" + b + ".y<0?-1e-6:1e-6),abs(" + b + ".z)>1e-6?" + b + ".z:(" + b + ".z<0?-1e-6:1e-6),abs(" + b + ".w)>1e-6?" + b + ".w:(" + b + ".w<0?-1e-6:1e-6)))"; break;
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
        case MaterialValueOp::Smoothstep: {
            const auto tVar = "st" + std::to_string(index);
            source += "    float4 " + tVar + " = saturate(float4("
                "abs(" + b + ".x-" + a + ".x)>1e-6?(" + c + ".x-" + a + ".x)/(" + b + ".x-" + a + ".x):(" + c + ".x>=" + a + ".x?1.0:0.0),"
                "abs(" + b + ".y-" + a + ".y)>1e-6?(" + c + ".y-" + a + ".y)/(" + b + ".y-" + a + ".y):(" + c + ".y>=" + a + ".y?1.0:0.0),"
                "abs(" + b + ".z-" + a + ".z)>1e-6?(" + c + ".z-" + a + ".z)/(" + b + ".z-" + a + ".z):(" + c + ".z>=" + a + ".z?1.0:0.0),"
                "abs(" + b + ".w-" + a + ".w)>1e-6?(" + c + ".w-" + a + ".w)/(" + b + ".w-" + a + ".w):(" + c + ".w>=" + a + ".w?1.0:0.0)));\n";
            value = tVar + "*" + tVar + "*(3.0-2.0*" + tVar + ")";
            break;
        }
        case MaterialValueOp::Cross: value = "float4(cross(" + a + ".xyz," + b + ".xyz),0.0)"; break;
        case MaterialValueOp::Reflect: {
            const auto rn = "rn" + std::to_string(index);
            source += "    float3 " + rn + " = dot(" + b + ".xyz," + b + ".xyz)>1e-20?normalize(" + b + ".xyz):float3(0,0,1);\n";
            value = "float4(reflect(" + a + ".xyz," + rn + "),0.0)";
            break;
        }
        case MaterialValueOp::Length: value = "float4(length(" + a + ".xyz))"; break;
        case MaterialValueOp::Distance: value = "float4(distance(" + a + ".xyz," + b + ".xyz))"; break;
        case MaterialValueOp::ValueNoise2D: {
            const auto np = "np" + std::to_string(index);
            const auto ni = "ni" + std::to_string(index);
            const auto nf = "nf" + std::to_string(index);
            const auto nu = "nu" + std::to_string(index);
            const auto nc = "nc" + std::to_string(index);
            const auto hashExpr = [&](const std::string& dx, const std::string& dy) {
                return "(float((((uint(" + nc + ".x+" + dx + ")*374761393u+uint(" + nc + ".y+" + dy + ")*668265263u)^((uint(" + nc + ".x+" + dx + ")*374761393u+uint(" + nc + ".y+" + dy + ")*668265263u)>>13u))*1274126177u)^(((((uint(" + nc + ".x+" + dx + ")*374761393u+uint(" + nc + ".y+" + dy + ")*668265263u)^((uint(" + nc + ".x+" + dx + ")*374761393u+uint(" + nc + ".y+" + dy + ")*668265263u)>>13u))*1274126177u)>>16u)&0x00ffffffu)*(1.0/16777216.0))";
            };
            source += "    float2 " + np + " = " + a + ".xy*" + b + ".xy; float2 " + ni + " = floor(" + np + "); float2 " + nf + " = " + np + "-" + ni + "; float2 " + nu + " = " + nf + "*" + nf + "*(3.0-2.0*" + nf + "); int2 " + nc + " = int2(" + ni + ");\n";
            value = "float4(lerp(lerp(" + hashExpr("0", "0") + "," + hashExpr("1", "0") + "," + nu + ".x),lerp(" + hashExpr("0", "1") + "," + hashExpr("1", "1") + "," + nu + ".x)," + nu + ".y))";
            break;
        }
        case MaterialValueOp::MakeVec3: value = "float4(" + a + ".x," + b + ".x," + c + ".x,0.0)"; break;
        case MaterialValueOp::Append: value = "float4(" + a + ".xyz," + b + ".x)"; break;
        case MaterialValueOp::Normalize:
        case MaterialValueOp::NormalMap: {
            const auto normal = "n" + std::to_string(index);
            source += "    float3 " + normal + " = " + a + ".xyz" +
                (node.op == MaterialValueOp::NormalMap ? " * 2.0 - 1.0" : "") + ";\n";
            value = "float4(dot(" + normal + "," + normal + ") > 1e-20 ? normalize(" + normal + ") : float3(0,0,1),0)";
            break;
        }
        case MaterialValueOp::UVTransform:
            value = "float4(dot(" + a + ".xy," + b + ".xy)+" + b + ".z,dot(" + a + ".xy," + c + ".xy)+" + c + ".z,0,0)"; break;
        case MaterialValueOp::Swizzle:
            value = a + ".";
            for (uint32_t i = 0; i < 4; ++i) { value += "xyzw"[(node.index >> (2*i)) & 3]; }
            break;
        case MaterialValueOp::Select: value = "(" + a + ".x>0.0?" + b + ":" + c + ")"; break;
        default: throw std::runtime_error("Unsupported Coverage operation");
        }
        // Unlike Surface, the Coverage interpreter clamps every node, including
        // UV/alpha inputs. Preserve that contract before downstream operations.
        source += "    float4 v" + std::to_string(index) + " = clamp(" + value + ",-1e6,1e6);\n";
    }
    source += "    return v" + std::to_string(coverage.outputs().at("coverage")) + ".x;\n}\n";
    return source;
}
} // namespace metallic::render
