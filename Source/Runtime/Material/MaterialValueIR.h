#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <json.hpp>
#include "MaterialClosureIR.h"
#include <optional>

namespace metallic::render {

// All values are finite float4s. Scalar constants broadcast; scalar consumers
// explicitly select x. IDs address topologically ordered immutable nodes.
enum class MaterialValueOp : uint32_t
{
    Constant, Parameter, UV, Alpha, Add, Multiply, Dot, Lerp, Sin, Fract, Abs, Saturate,
    Clamp, Normalize, NormalMap, UVTransform, Swizzle, Select,
    Position, GeometryNormal, BaseColor, Metallic, Roughness, Emissive, TextureSample,
    TextureSampleLinear, // Linear Rec.709 for Color slots; raw values for Data slots.
    // P3 extended pure math, vector, packing, and procedural ops (Coverage + Surface compatible).
    Subtract, Divide, Pow, Min, Max, Step, Cos, Sqrt, Exp, Floor, OneMinus, Smoothstep,
    Cross, Reflect, Length, Distance, ValueNoise2D, MakeVec3, Append,
    // Surface-only tangent-space view vector (eye refraction parallax, grazing fresnel, etc.).
    ViewDirectionTS
};
inline constexpr bool isCoverageSupportedOp(MaterialValueOp op)
{
    return (op <= MaterialValueOp::Select || op >= MaterialValueOp::Subtract) &&
        op != MaterialValueOp::ViewDirectionTS;
}
enum class MaterialTextureFootprint : uint32_t { ExplicitLOD, SampleGrad, RayCone };
enum class MaterialValueTexture : uint32_t
{
    BaseColor, MetallicRoughness, Normal, Occlusion, Emissive, Specular,
    Custom0, Custom1, Custom2, Custom3, Custom4, Custom5, Custom6, Custom7
};
inline constexpr uint32_t kMaterialValueParameterSlotCount = 16;
inline constexpr uint32_t kMaterialValueTextureSlotCount = 14;
inline constexpr uint32_t kMaterialValueStandardTextureSlotCount = 6;
inline constexpr uint32_t kMaterialValueCustomTextureSlotCount = 8;
enum MaterialValueFeature : uint32_t
{
    ValueParameters = 1, ValueGeometry = 2, ValueTextures = 4, ValueNormalMapping = 8,
    ValueCoverage = 16, ValueRayCone = 32, ValueGradients = 64
};
struct MaterialValueNode
{
    MaterialValueOp op = MaterialValueOp::Constant;
    std::array<uint32_t, 3> operands{};
    uint32_t operandCount = 0;
    std::array<float, 4> constant{};
    uint32_t index = 0; // Parameter slot, texture slot or packed swizzle.
    MaterialTextureFootprint footprint = MaterialTextureFootprint::ExplicitLOD;
};
struct MaterialValueUsage
{
    uint32_t parameterMask = 0, inputMask = 0, textureMask = 0, footprintMask = 0;
    uint32_t features = 0;
};

struct CustomClosureInputDesc
{
    std::string name;
    std::array<float, 4> defaultValue{0.0f, 0.0f, 0.0f, 0.0f};
    bool isScalar = false;
};

struct CustomSurfaceClosureDesc
{
    std::string name;
    uint32_t kernelId = kSlabCustomKernelNone;
    std::vector<CustomClosureInputDesc> inputs;
    std::function<nlohmann::json(const std::map<std::string, nlohmann::json>& inputs)> lowerToClosureIR;
};

// Constrained custom surface closure registry (process-wide, thread-safe).
// Built-in example "OrenNayar" (kSlabCustomKernelOrenNayar) is pre-registered.
// Arbitrary native Slang modules are not loaded; custom closures lower into audited
// closure kernels and canonical v3 Closure IR shared by PT and VBuffer.
bool registerCustomSurfaceClosure(CustomSurfaceClosureDesc desc, std::string& error);
bool unregisterCustomSurfaceClosure(std::string_view name);
std::optional<CustomSurfaceClosureDesc> findCustomSurfaceClosure(std::string_view name);
std::vector<CustomSurfaceClosureDesc> listCustomSurfaceClosures();

class MaterialValueIR final
{
public:
    // v1 nested expressions and v2 {nodes:{name:expression}, outputs:{...}}.
    // v2 references use {"ref":"name"}; unreachable definitions are removed.
    // v3 adds a Slab/Mix/Layer/CustomClosure closure with Value expressions as its inputs.
    // Throws diagnostic exceptions. No partially validated IR is returned.
    static MaterialValueIR parse(std::string_view source,
        const RealtimeBackendProfile& profile = {},
        const std::map<std::string, uint32_t>* closureSourceNodeIds = nullptr);
    static MaterialValueIR lower(const nlohmann::json& root,
        const RealtimeBackendProfile& profile = {},
        const std::map<std::string, uint32_t>* closureSourceNodeIds = nullptr);
    MaterialValueIR slice(bool coverage) const;
    std::span<const MaterialValueNode> nodes() const { return nodes_; }
    const std::map<std::string, uint32_t>& outputs() const { return outputs_; }
    const MaterialValueUsage& usage() const { return usage_; }
    const std::string& canonical() const { return canonical_; }
    uint64_t hash() const { return hash_; }
    // v3 binds closure leaf inputs to named Value outputs. Topology is validated
    // by the same Closure IR/backend profile as the resolved Slab prototype.
    const std::optional<MaterialClosureIR>& closure() const { return closure_; }
    bool isGF2Toon() const
    {
        if (!closure_) { return false; }
        const auto& root = closure_->nodes()[closure_->root()];
        return root.op == MaterialClosureOp::Slab && root.slab.fuzzColor[3] == kSlabCustomKernelGF2Toon;
    }
    const std::vector<std::string>& customClosures() const { return customClosures_; }
private:
    friend struct MaterialValueIRBuilder;
    void finalize();
    std::vector<MaterialValueNode> nodes_;
    std::map<std::string, uint32_t> outputs_;
    MaterialValueUsage usage_;
    std::string canonical_;
    uint64_t hash_ = 0;
    std::optional<MaterialClosureIR> closure_;
    std::vector<std::string> customClosures_;
};

} // namespace metallic::render
