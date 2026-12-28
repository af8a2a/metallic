#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {

enum class MaterialClosureOp : uint32_t { Slab, Mix, Layer };
enum class MaterialClosureFamily : uint32_t { SingleSlabClosure, DualSlabClosure, OpenPBRCompositeClosure };

// Audited GPU closure kernel IDs carried in MaterialSlabRecord::fuzzColor[3].
// 0 = standard Slab (Lambert + anisotropic GGX + Charlie fuzz);
// 1 = Fujii Oren-Nayar rough diffuse;
// 2 = StylizedToon (2/3-band cel ramp + warm terminator + view-driven hair angel-ring + rim).
// 3 = GF2Toon (VividRP ramp atlas, face and hair maps, wrapped diffuse and stylized GGX).
inline constexpr uint32_t kSlabCustomKernelNone = 0u;
inline constexpr uint32_t kSlabCustomKernelOrenNayar = 1u;
inline constexpr uint32_t kSlabCustomKernelStylizedToon = 2u;
inline constexpr uint32_t kSlabCustomKernelGF2Toon = 3u;
inline constexpr uint32_t kSlabCustomKernelMax = kSlabCustomKernelGF2Toon;

// Physical Substrate-like Slab record (80 bytes, 5 x float4, std430-aligned).
// Default values form a pure Lambertian diffuse slab (f0 = f90 = 0, fuzzWeight = 0)
// for exact backward compatibility with legacy diffuse-only Slab definitions.
struct MaterialSlabRecord
{
    // xyz: diffuseAlbedo in [0, 1]; w: roughness in [0, 1].
    std::array<float, 4> diffuseRoughness{0.5f, 0.5f, 0.5f, 1.0f};
    // xyz: specular f0 in [0, 1]; w: anisotropy in [-1, 1].
    std::array<float, 4> f0Anisotropy{0.0f, 0.0f, 0.0f, 0.0f};
    // xyz: grazing specular f90 in [0, 1]; w: microfiber fuzzWeight in [0, 1].
    std::array<float, 4> f90FuzzWeight{0.0f, 0.0f, 0.0f, 0.0f};
    // xyz: RGB optical depth (sigma_t * thickness) in [0, 1e6] for Layer top medium; w: fuzzRoughness in [0, 1].
    std::array<float, 4> opticalDepthFuzzRoughness{0.0f, 0.0f, 0.0f, 0.5f};
    // xyz: fuzzColor in [0, 1]; w: audited custom closure kernel ID (kSlabCustomKernel*).
    std::array<float, 4> fuzzColor{1.0f, 1.0f, 1.0f, 0.0f};
};
static_assert(sizeof(MaterialSlabRecord) == 80);

// A constrained dielectric interface over an opaque diffuse substrate.
// Thickness is in mm, absorption is RGB in inverse mm.
struct MaterialDielectricCoat
{
    float ior = 1.5f;
    float roughness = 0.35f;
    float thickness = 0.0f;
    std::array<float, 3> absorption{};
};

struct MaterialClosureNode
{
    MaterialClosureOp op = MaterialClosureOp::Slab;
    std::array<uint32_t, 2> operands{}; // Top/bottom for Layer; A/B for Mix.
    MaterialSlabRecord slab;
    float weight = 0.5f; // Mix only.
    uint32_t normalBasis = 0; // Symbolic basis identity; DualSlab supports up to 2 independent bases.
    std::optional<MaterialDielectricCoat> dielectricCoat; // Derives the top Slab, never reduced.
    uint32_t sourceNodeId = 0; // Optional authoring node ID for pinpoint diagnostics (excluded from canonical hash).
};

struct MaterialClosureComplexity
{
    uint32_t closureRecordCount = 0;
    uint32_t scatteringLobeCount = 0;
    uint32_t normalBasisCount = 0;
    uint32_t layerDepth = 0;
    uint32_t payloadBytes = 0; // Exact resolved family payload after lowering; 0 before lowering.
    uint32_t operatorCount = 0;
    bool reduced = false; // True when a 3..4-Slab tree reduces non-leaf subtrees into DualSlabClosure.
};

struct RealtimeBackendProfile
{
    uint32_t maxClosures = 4;
    uint32_t maxOperators = 3;
    uint32_t maxNormalBases = 2;
    uint32_t maxLayerDepth = 2;
    uint32_t maxPayloadBytes = 224;
};

// Immutable, reachable, topological DAG. Construction accepts larger graphs;
// the real-time restrictions are checked only by lowerMaterialClosure().
class MaterialClosureIR final
{
public:
    static MaterialClosureIR create(std::span<const MaterialClosureNode> nodes, uint32_t root);
    std::span<const MaterialClosureNode> nodes() const { return nodes_; }
    uint32_t root() const { return static_cast<uint32_t>(nodes_.size() - 1); }
    const MaterialClosureComplexity& complexity() const { return complexity_; }
    const std::string& canonical() const { return canonical_; }
    uint64_t hash() const { return hash_; }
private:
    MaterialClosureIR() = default;
    std::vector<MaterialClosureNode> nodes_;
    MaterialClosureComplexity complexity_;
    std::string canonical_;
    uint64_t hash_ = 0;
};

// Upload ABI shared with SlabClosure.slang: thirteen float4s (208 bytes).
// World-space normals and tangent come from SurfaceMaterialContext + optional normalTS.
struct MaterialClosurePacket
{
    MaterialSlabRecord first;
    MaterialSlabRecord second;
    std::array<float, 4> firstNormalTS{0.0f, 0.0f, 1.0f, 0.0f}; // xyz: tangent-space normal, w: 1 if explicit
    std::array<float, 4> secondNormalTS{0.0f, 0.0f, 1.0f, 0.0f};
    std::array<float, 4> control{}; // x: 0=single, 1=mix, 2=layer; y: mix weight; z: normalBasisMask; w: dielectric coat IOR (0 for ordinary Slabs).
};
static_assert(sizeof(MaterialClosurePacket) == 208);

struct LoweredMaterialClosure
{
    MaterialClosureFamily family;
    MaterialClosureComplexity complexity;
    MaterialClosurePacket packet;
};
LoweredMaterialClosure lowerMaterialClosure(const MaterialClosureIR& ir, const RealtimeBackendProfile& profile = {});

} // namespace metallic::render
