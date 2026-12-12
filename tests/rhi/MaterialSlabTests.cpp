#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Material/MaterialClosureIR.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace metallic::tests {
namespace {
using namespace render;
using Float4 = std::array<float, 4>;
void check(bool value, const std::string& message)
{
    if (!value) { throw std::runtime_error(message); }
}
template<typename F> void rejects(F action, const char* diagnostic)
{
    try { action(); }
    catch (const std::invalid_argument& error) {
        check(std::string(error.what()).find(diagnostic) != std::string::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected Closure IR rejection");
}
MaterialClosureNode slab(float r, float g, float b, float tau = 0)
{
    MaterialClosureNode node;
    node.slab.diffuseRoughness = {r, g, b, 1.0f};
    node.slab.opticalDepthFuzzRoughness = {tau, tau * 0.5f, tau * 0.25f, 0.5f};
    return node;
}
MaterialClosureNode physicalSlabNode(Float4 diffRough, Float4 f0Aniso, Float4 f90FuzzW, Float4 tauFuzzR, Float4 fuzzCol, uint32_t normalBasis = 0)
{
    MaterialClosureNode node;
    node.slab.diffuseRoughness = diffRough;
    node.slab.f0Anisotropy = f0Aniso;
    node.slab.f90FuzzWeight = f90FuzzW;
    node.slab.opticalDepthFuzzRoughness = tauFuzzR;
    node.slab.fuzzColor = fuzzCol;
    node.normalBasis = normalBasis;
    return node;
}
MaterialClosureNode dielectricCoat(float eta, float roughness, float thickness, std::array<float, 3> absorption)
{
    MaterialClosureNode node;
    node.dielectricCoat = MaterialDielectricCoat{eta, roughness, thickness, absorption};
    return node;
}
MaterialClosureNode combine(MaterialClosureOp op, uint32_t a, uint32_t b, float weight = 0.5f)
{
    MaterialClosureNode node;
    node.op = op; node.operands = {a, b}; node.weight = weight;
    return node;
}

class MaterialClosureIRTest final : public RHITest
{
public:
    MaterialClosureIRTest() { name = "material_closure_ir_lowering"; type = RHITestType::Resource; }
    RHITestResult run(RHITestContext&) override
    {
        try {
            std::vector nodes{slab(0.2f, 0.3f, 0.4f), slab(0.8f, 0.6f, 0.4f), combine(MaterialClosureOp::Mix, 0, 1)};
            const auto ir = MaterialClosureIR::create(nodes, 2);
            auto reordered = nodes;
            std::swap(reordered[0], reordered[1]); reordered[2].operands = {1, 0};
            check(MaterialClosureIR::create(reordered, 2).hash() == ir.hash(), "Authoring order changed canonical hash");
            const auto dual = lowerMaterialClosure(ir);
            const auto single = lowerMaterialClosure(MaterialClosureIR::create(nodes, 0));
            check(single.family == MaterialClosureFamily::SingleSlabClosure && single.complexity.payloadBytes == 112,
                "Single family/payload mismatch");
            check(dual.family == MaterialClosureFamily::DualSlabClosure && dual.complexity.closureRecordCount == 2 &&
                dual.complexity.scatteringLobeCount == 2 && dual.complexity.normalBasisCount == 1 &&
                dual.complexity.layerDepth == 0 && dual.complexity.operatorCount == 1 && dual.complexity.payloadBytes == 224,
                "Independent complexity metrics mismatch");
            nodes[2].op = MaterialClosureOp::Layer;
            const auto layer = lowerMaterialClosure(MaterialClosureIR::create(nodes, 2));
            check(layer.family == dual.family && layer.complexity.layerDepth == 1 && layer.packet.control[0] == 2,
                "Different programs did not lower to the same dual family");
            nodes.push_back(combine(MaterialClosureOp::Layer, 0, 2));
            const auto larger = MaterialClosureIR::create(nodes, 3);
            check(larger.complexity().closureRecordCount == 3 && larger.complexity().layerDepth == 2,
                "IR inherited backend limits or counted DAG sharing as one scattering occurrence");
            const auto reduced3 = lowerMaterialClosure(larger);
            check(reduced3.family == MaterialClosureFamily::DualSlabClosure && reduced3.complexity.reduced &&
                reduced3.complexity.payloadBytes == 224, "Bounded 3-Slab depth-2 tree failed to lower via reduction");
            auto tightProfile = RealtimeBackendProfile{};
            tightProfile.maxClosures = 2;
            rejects([&] { lowerMaterialClosure(larger, tightProfile); }, "maxClosures");
            tightProfile.maxOperators = 1;
            tightProfile.maxNormalBases = 2;
            auto pair = nodes;
            pair[0].normalBasis = 1;
            pair[1].normalBasis = 2;
            const auto explicitPair = lowerMaterialClosure(MaterialClosureIR::create(pair, 2), tightProfile);
            check(explicitPair.packet.control[2] == 3.0f && explicitPair.complexity.normalBasisCount == 2 &&
                !explicitPair.complexity.reduced, "Independent normal bases were lost");
            const auto over = MaterialClosureIR::create(pair, 3);
            check(over.complexity().closureRecordCount == 3 && over.complexity().operatorCount == 2 &&
                over.complexity().normalBasisCount == 2, "Wrong over-budget test topology");
            rejects([&] { lowerMaterialClosure(over, tightProfile); }, "RealtimeBackendProfile: maxClosures");
            tightProfile.maxClosures = 3;
            rejects([&] { lowerMaterialClosure(over, tightProfile); }, "RealtimeBackendProfile: maxOperators");
            pair[0] = dielectricCoat(1.5f, 0.5f, 0.25f, {0.1f, 0.5f, 1.0f});
            pair[1].normalBasis = 0;
            const auto coating = MaterialClosureIR::create(pair, 2);
            const auto lowered = lowerMaterialClosure(coating);
            check(lowered.family == MaterialClosureFamily::DualSlabClosure && !lowered.complexity.reduced &&
                lowered.packet.control[3] == 1.5f && std::abs(lowered.packet.first.f0Anisotropy[0] - .04f) < 1e-6f &&
                lowered.packet.first.opticalDepthFuzzRoughness == Float4{.025f, .125f, .25f, .5f},
                "Dielectric packet lost IOR, normal reflectance or optical depth");
            pair[0].dielectricCoat->thickness *= 2;
            for (float& sigma : pair[0].dielectricCoat->absorption) { sigma /= 2; }
            check(coating.hash() != MaterialClosureIR::create(pair, 2).hash(), "Equal depth hid distinct coat inputs");
            rejects([&] { lowerMaterialClosure(MaterialClosureIR::create(pair, 3)); }, "no subtree reduction");
            pair[0].dielectricCoat->ior = std::numeric_limits<float>::infinity();
            rejects([&] { MaterialClosureIR::create(pair, 2); }, "IOR");
            pair[0].dielectricCoat->ior = 1;
            pair[0].dielectricCoat->absorption[1] = -1;
            rejects([&] { MaterialClosureIR::create(pair, 2); }, "absorption");
            nodes.push_back(combine(MaterialClosureOp::Layer, 0, 3));
            const auto depth3 = MaterialClosureIR::create(nodes, 4);
            rejects([&] { lowerMaterialClosure(depth3); }, "maxLayerDepth");
            nodes.pop_back();
            auto profile = RealtimeBackendProfile{};
            profile.maxOperators = 0;
            rejects([&] { lowerMaterialClosure(ir, profile); }, "maxOperators");
            profile = {}; profile.maxPayloadBytes = 112;
            rejects([&] { lowerMaterialClosure(ir, profile); }, "maxPayloadBytes");
            profile = {}; profile.maxLayerDepth = 0;
            rejects([&] { lowerMaterialClosure(MaterialClosureIR::create(nodes, 2), profile); }, "maxLayerDepth");
            nodes[1].normalBasis = 1;
            const auto dualNormal = lowerMaterialClosure(MaterialClosureIR::create(nodes, 2));
            check(dualNormal.complexity.normalBasisCount == 2 && dualNormal.packet.control[2] == 2.0f,
                "Dual normal basis lowering failed");
            profile = {}; profile.maxNormalBases = 1;
            rejects([&] { lowerMaterialClosure(MaterialClosureIR::create(nodes, 2), profile); }, "maxNormalBases");
            nodes[1].normalBasis = 0; nodes.resize(3); nodes[2].op = MaterialClosureOp::Mix;
            nodes.push_back(slab(-1, -1, -1));
            check(MaterialClosureIR::create(nodes, 2).canonical() == ir.canonical(), "Unreachable data changed canonical IR");
            nodes[0].slab.diffuseRoughness[0] = std::numeric_limits<float>::quiet_NaN();
            rejects([&] { MaterialClosureIR::create(nodes, 2); }, "reflectance");
            nodes[0] = slab(0.2f, 0.3f, 0.4f, -1);
            rejects([&] { MaterialClosureIR::create(nodes, 2); }, "optical depth");
            nodes[0] = slab(0.2f, 0.3f, 0.4f); nodes[0].slab.f0Anisotropy[3] = 1.5f;
            rejects([&] { MaterialClosureIR::create(nodes, 2); }, "anisotropy");
            nodes[0] = slab(0.2f, 0.3f, 0.4f); nodes[2].weight = 1.1f;
            rejects([&] { MaterialClosureIR::create(nodes, 2); }, "Mix weight");
            nodes[2].weight = 0.5f; nodes[2].operands[0] = 2;
            rejects([&] { MaterialClosureIR::create(nodes, 2); }, "precede");
            rejects([&] { MaterialClosureIR::create({}, 0); }, "size/root");
            // Verify physical slab lobe accounting (diffuse + specular + fuzz = 3 lobes).
            const auto phys = physicalSlabNode({0.5f, 0.2f, 0.1f, 0.35f}, {0.04f, 0.04f, 0.04f, 0.5f},
                {1.0f, 1.0f, 1.0f, 0.4f}, {0.0f, 0.0f, 0.0f, 0.45f}, {0.9f, 0.8f, 0.7f, 0.0f});
            const std::array physNodes{phys};
            check(MaterialClosureIR::create(physNodes, 0).complexity().scatteringLobeCount == 3,
                "Physical slab lobe count mismatch");
            return RHITestResult::pass("Closure DAG validation, reachability, metrics, profile budgets and canonical family lowering");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialClosureIRTest);

struct SlabProbeParams
{
    GPUBufferSpan packets, output;
    uint32_t caseIndex;
    float cosineOut;
    uint32_t width, height;
};
static_assert(sizeof(SlabProbeParams) == 40 && offsetof(SlabProbeParams, caseIndex) == 24);
constexpr uint64_t kSlabProbeABI = 0x534c414250520001ull;

// Double-precision angular reference. Use direct Snell and Fresnel equations,
// isotropic GGX in terms of cosines, and a separate hemisphere quadrature.
struct CoatReference
{
    double eta, alpha2;
    double fresnel(double mu) const
    {
        if (eta == 1) { return 0; }
        const double transmitted = std::sqrt(1 - (1 - mu * mu) / (eta * eta));
        const double rs = (mu - eta * transmitted) / (mu + eta * transmitted);
        const double rp = (eta * mu - transmitted) / (eta * mu + transmitted);
        return (rs * rs + rp * rp) * 0.5;
    }
    double reflection(double i, double o, double cosPhi) const
    {
        const double half = std::sqrt(0.5 * (1 + i * o + std::sqrt((1 - i * i) * (1 - o * o)) * cosPhi));
        const double nh = (i + o) / (2 * half);
        const double denom = 1 + (alpha2 - 1) * nh * nh;
        const double d = alpha2 / (std::numbers::pi * denom * denom);
        const auto smith = [&](double mu) { return std::sqrt(mu * mu + alpha2 * (1 - mu * mu)); };
        return fresnel(half) * d / (2 * (i * smith(o) + o * smith(i)));
    }
    std::array<double, 3> substrate(const MaterialClosurePacket& packet, double i, double o) const
    {
        const auto path = [&](double mu) { return 1 / std::sqrt(1 - (1 - mu * mu) / (eta * eta)); };
        const double transmission = (1 - fresnel(i)) * (1 - fresnel(o)) / (eta * eta * std::numbers::pi);
        std::array<double, 3> result;
        for (size_t c = 0; c < 3; ++c) {
            result[c] = transmission * packet.second.diffuseRoughness[c] *
                std::exp(-packet.first.opticalDepthFuzzRoughness[c] * (path(i) + path(o)));
        }
        return result;
    }
    std::array<double, 3> energy(const MaterialClosurePacket& packet, double o) const
    {
        constexpr size_t count = 256;
        std::array<double, 3> result{};
        // mu=u^2, phi=pi*(1-v^2) concentrate midpoints around the grazing highlight.
        for (size_t j = 0; j < count; ++j) {
            const double u = (j + .5) / count, i = u * u;
            double specular = 0;
            for (size_t k = 0; k < count * 2; ++k) {
                const double v = (k + .5) / (count * 2);
                specular += reflection(i, o, -std::cos(std::numbers::pi * v * v)) * v / count;
            }
            const auto base = substrate(packet, i, o);
            for (size_t c = 0; c < 3; ++c) {
                result[c] += (specular + base[c]) * (4 * std::numbers::pi * i * u / count);
            }
        }
        return result;
    }
};

class MaterialSlabTest final : public RHITest
{
public:
    MaterialSlabTest() { name = "material_slab_furnace_sample_render"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            std::vector<LoweredMaterialClosure> cases;
            const auto addCase = [&](MaterialClosureNode a, MaterialClosureNode b, MaterialClosureOp op, float weight) {
                const std::array nodes{a, b, combine(op, 0, 1, weight)};
                cases.push_back(lowerMaterialClosure(MaterialClosureIR::create(nodes, op == MaterialClosureOp::Slab ? 0 : 2)));
            };
            const auto top = slab(0.12f, 0.25f, 0.5f, 0.2f), bottom = slab(0.8f, 0.45f, 0.12f);
            addCase(top, bottom, MaterialClosureOp::Slab, 0);
            addCase(top, bottom, MaterialClosureOp::Mix, 0.35f);
            addCase(top, bottom, MaterialClosureOp::Layer, 0);
            addCase(slab(1, 1, 1), bottom, MaterialClosureOp::Slab, 0);
            addCase(slab(0, 0, 0), bottom, MaterialClosureOp::Slab, 0);
            for (float weight : {0.0f, 1.0f, 0.5f}) {
                addCase(top, bottom, MaterialClosureOp::Mix, weight);
                addCase(slab(1, 1, 1), slab(1, 1, 1), MaterialClosureOp::Mix, weight);
            }
            for (float reflectance : {0.0f, 0.2f, 0.8f, 1.0f}) {
                for (float depth : {0.0f, 0.25f, 100.0f}) {
                    addCase(slab(reflectance, reflectance, reflectance, depth), slab(1, 1, 1), MaterialClosureOp::Layer, 0);
                }
            }
            const size_t legacyCaseCount = cases.size();
            // Physical Slab cases: glossy dielectric, white conductor furnace, anisotropic gold, velvet fuzz, and clearcoat dual-normal layer.
            addCase(physicalSlabNode({0.6f, 0.1f, 0.1f, 0.25f}, {0.04f, 0.04f, 0.04f, 0.0f}, {1, 1, 1, 0}, {0, 0, 0, 0.5f}, {1, 1, 1, 0}),
                bottom, MaterialClosureOp::Slab, 0);
            const auto whiteConductor = cases.size();
            addCase(physicalSlabNode({0, 0, 0, 0.5f}, {1, 1, 1, 0.0f}, {1, 1, 1, 0}, {0, 0, 0, 0.5f}, {1, 1, 1, 0}),
                bottom, MaterialClosureOp::Slab, 0);
            addCase(physicalSlabNode({0, 0, 0, 0.35f}, {1.0f, 0.77f, 0.34f, 0.75f}, {1, 1, 1, 0}, {0, 0, 0, 0.5f}, {1, 1, 1, 0}),
                bottom, MaterialClosureOp::Slab, 0);
            addCase(physicalSlabNode({0.15f, 0.03f, 0.08f, 0.6f}, {0.04f, 0.04f, 0.04f, 0.0f}, {1, 1, 1, 0.8f}, {0, 0, 0, 0.45f}, {0.8f, 0.4f, 0.6f, 0}),
                bottom, MaterialClosureOp::Slab, 0);
            {
                const auto coat = physicalSlabNode({0, 0, 0, 0.05f}, {0.04f, 0.04f, 0.04f, 0.0f}, {1, 1, 1, 0}, {0.15f, 0.08f, 0.02f, 0.5f}, {1, 1, 1, 0}, 0);
                const auto brushedGold = physicalSlabNode({0, 0, 0, 0.35f}, {1.0f, 0.77f, 0.34f, 0.7f}, {1, 1, 1, 0}, {0, 0, 0, 0.5f}, {1, 1, 1, 0}, 1);
                addCase(coat, brushedGold, MaterialClosureOp::Layer, 0);
                cases.back().packet.secondNormalTS = {0.25f, -0.15f, 0.956556f, 1.0f};
            }
            const auto white = slab(1, 1, 1);
            addCase(dielectricCoat(1.0f, .5f, 0, {1, 1, 1}), white, MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(1.0f, .5f, .5f, {.02f, .2f, 20}), white, MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(1.5f, .5f, 0, {1, 1, 1}), white, MaterialClosureOp::Layer, 0);
            const auto coatedRender = static_cast<uint32_t>(cases.size());
            addCase(dielectricCoat(1.33f, .45f, .5f, {.2f, .4f, .8f}), bottom, MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(1.5f, .65f, 1000, {1000, 1000, 1000}), white, MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(1.5f, .65f, 0, {0, 0, 0}), slab(0, 0, 0), MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(3, 1, 1, {0, 0, 0}), white, MaterialClosureOp::Layer, 0);
            addCase(dielectricCoat(1.0001f, .5f, 0, {0, 0, 0}), white, MaterialClosureOp::Layer, 0);
            std::vector<MaterialClosurePacket> packets;
            for (const auto& value : cases) { packets.push_back(value.packet); }
            std::atomic_uint validationErrors{0};
            bench::TestDevice device;
            check(bool(bench::createTestDevice(context, {.applicationName = "Slab Closure IR",
                .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
                .validationSink = {[](void* target, const ValidationMessage& message) noexcept {
                    if ((message.severity == render::ValidationSeverity::Error) &&
                        (render::hasFlag(message.type, render::ValidationCategory::Validation))) {
                        ++*static_cast<std::atomic_uint*>(target);
                    }
                }, &validationErrors}}).transform([&](auto value) { device = std::move(value); })), "Device failed");
            ResourceRegistry registry;
            check(bool(registry.initialize(*device)), "Registry failed");
            std::unique_ptr<Buffer> input, output;
            check(bool(device->createBuffer({.size = packets.size() * sizeof(MaterialClosurePacket), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto value) { input = std::move(value); })), "Input allocation failed");
            check(bool(device->createBuffer({.size = 256 * 192 * sizeof(Float4), .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto value) { output = std::move(value); })), "Output allocation failed");
            auto* mapped = input->map(); check(mapped != nullptr, "Input map failed");
            std::memcpy(mapped, packets.data(), packets.size() * sizeof(MaterialClosurePacket)); input->flush(); input->unmap();
            std::array<ComputeKernel, 4> kernels;
            const std::array entries{"singleContractMain", "dualContractMain", "singleRenderMain", "dualRenderMain"};
            std::string log;
            for (size_t i = 0; i < kernels.size(); ++i) {
                auto compiled = compileSlangShaderToSpirv({.moduleName = "MaterialSlabProbe", .entryPointName = entries[i],
                    .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, {.enableDiskCache = false}, log);
                check(bool(compiled), "Slab compile failed: " + log);
                for (const auto& path : compiled->dependencies) {
                    check(path.find("OpenPBR") == std::string::npos && path.find("SceneSurface") == std::string::npos,
                        "Slab probe depends on the production reference BSDF");
                }
                auto initialized = kernels[i].initialize(*device, {.spirv = compiled->spirv,
                    .parameters = parameterAbi<SlabProbeParams>(kSlabProbeABI, ParameterTransport::InlinePush)}, log);
                check(bool(initialized), "Slab pipeline failed: " + log);
            }
            const auto dispatch = [&](uint32_t caseIndex, float mu, bool render) {
                const bool single = cases[caseIndex].family == MaterialClosureFamily::SingleSlabClosure;
                auto& kernel = kernels[(render ? 2 : 0) + (single ? 0 : 1)];
                bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                check(bool(gpu.initialize(*device)), "Commands failed");
                ParameterWriter writer(*device, registry);
                const SlabProbeParams params{writer.bufferSpan<Float4>(input.get()), writer.bufferSpan<Float4>(output.get()), caseIndex, mu, 256, 192};
                auto encoded = writer.encode(params, kSlabProbeABI, ParameterTransport::InlinePush);
                check(bool(encoded), "Encode failed");
                check(bool(kernel.dispatch(*gpu.commands, *encoded, render ? 32 : 64, render ? 24 : 1)), "Dispatch failed");
                check(bool(gpu.submitAndWait()), "GPU submit failed");
                output->invalidate();
                const auto* pixels = static_cast<const Float4*>(output->map());
                check(pixels != nullptr, "Readback failed");
                std::vector<Float4> data(pixels, pixels + (render ? 256 * 192 : 4096 * 9)); output->unmap();
                for (const auto& pixel : data) { for (float value : pixel) { check(std::isfinite(value), "Nonfinite Slab output"); } }
                return data;
            };
            std::filesystem::create_directories(context.outputDirectory);
            std::ofstream report(context.outputDirectory / "SlabEnergy.txt");
            report.precision(9);
            report << "4096 samples/case/view, RGB energy, null samples counted as zero throughput\n";
            const double pi = std::numbers::pi;
            const auto near = [](double a, double b) { return std::abs(a - b) < 5e-5; };
            for (uint32_t caseIndex = 0; caseIndex < cases.size(); ++caseIndex) {
                const auto& value = cases[caseIndex];
                const auto& packet = value.packet;
                const bool isLegacyDiffuse = caseIndex < legacyCaseCount;
                const bool coated = packet.control[3] > 0;
                const double roughness = packet.first.diffuseRoughness[3];
                const double alpha = std::max(roughness * roughness, .002);
                const CoatReference reference{packet.control[3], alpha * alpha};
                for (float muOut : {1.0f, 0.5f, 0.01f}) {
                    const auto data = dispatch(caseIndex, muOut, false);
                    std::array<double, 3> sampled{}, integrated{};
                    double pdfIntegral = 0, meanCosine = 0;
                    double maxAsymmetry = 0;
                    uint32_t rejected = 0;
                    for (size_t lane = 0; lane < 4096; ++lane) {
                        const auto base = lane * 9;
                        const auto& wi = data[base];
                        const double mu = (caseIndex & 1u) ? wi[1] * 0.6 + wi[2] * 0.8 : wi[2];
                        const double quadratureMu = (lane + 0.5) / 4096.0;
                        meanCosine += mu;
                        const double lengthSquared = wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2];
                        if (wi[3] == 0.0f) {
                            ++rejected;
                            check(!isLegacyDiffuse && lengthSquared == 0, "Invalid null scattering event");
                            for (size_t c = 0; c < 4; ++c) {
                                check(data[base + 1][c] == 0 && data[base + 2][c] == 0 && data[base + 7][c] == 0,
                                    "Rejected VNDF reflection kept a lobe, PDF or throughput");
                            }
                        } else {
                            check(wi[3] > 0 && near(lengthSquared, 1), "Invalid sampled direction or density");
                        }
                        check(near(wi[3], data[base + 2][3]) && near(wi[3], data[base + 7][3]), "PDF mismatch");
                        check(data[base + 4][3] == 1 && data[base + 8][3] >= 0, "Eta/endpoint mismatch");
                        check(data[base + 5][3] == value.complexity.payloadBytes, "CPU metrics differ from Slang sizeof(Closure)");
                        if (isLegacyDiffuse) {
                            check(mu > 0 && near(wi[3], mu / pi), "Legacy diffuse PDF mismatch");
                            check(data[base + 1][3] == 5 && data[base + 8][3] > 0, "Legacy flags/endpoint mismatch");
                            for (float component : data[base + 6]) { check(component == 0, "Backface/outside support is nonzero"); }
                            pdfIntegral += data[base + 3][3] * 2 * pi / 4096;
                            for (size_t c = 0; c < 3; ++c) {
                                const double a = packet.first.diffuseRoughness[c], b = packet.second.diffuseRoughness[c];
                                const auto expected = [&](double cosine) {
                                    if (packet.control[0] == 0) { return a / pi; }
                                    if (packet.control[0] == 1) { return ((1 - packet.control[1]) * a + packet.control[1] * b) / pi; }
                                    return (a + (1 - a) * (1 - a) * b * std::exp(-packet.first.opticalDepthFuzzRoughness[c] * (1 / cosine + 1 / muOut))) / pi;
                                };
                                check(near(data[base + 1][c], expected(mu)) && near(data[base + 2][c], expected(mu)), "Sample/eval differs from CPU scattering oracle");
                                check(near(data[base + 3][c], expected(quadratureMu)), "Uniform eval differs from CPU scattering oracle");
                                check(near(data[base + 3][c], data[base + 4][c]) && near(data[base + 3][c], data[base + 5][c]), "Reciprocity/transport mismatch");
                                const double weight = data[base + 1][c] * mu / wi[3];
                                check(near(weight, data[base + 7][c]) && weight >= 0 && weight <= 1.00001, "Weight/energy mismatch");
                                sampled[c] += weight / 4096;
                                integrated[c] += data[base + 3][c] * quadratureMu * 2 * pi / 4096;
                            }
                        } else {
                            // Physical Slab contract: sample/eval match, Helmholtz reciprocity, transport symmetry, bounded furnace energy.
                            for (size_t c = 0; c < 3; ++c) {
                                const double tol = 1e-4 + 1e-3 * std::abs(data[base + 3][c]);
                                check(std::abs(data[base + 1][c] - data[base + 2][c]) <= 1e-4 + 1e-3 * std::abs(data[base + 1][c]),
                                    "Physical sample/eval f mismatch");
                                const double asymmetry = std::abs(data[base + 3][c] - data[base + 4][c]);
                                maxAsymmetry = std::max(maxAsymmetry, asymmetry);
                                if (asymmetry > tol) {
                                    throw std::runtime_error("Physical Slab reciprocity mismatch at case " + std::to_string(caseIndex) +
                                        ", muO=" + std::to_string(muOut) + ", lane=" + std::to_string(lane) + ", forward=" +
                                        std::to_string(data[base + 3][c]) + ", reverse=" + std::to_string(data[base + 4][c]));
                                }
                                check(std::abs(data[base + 3][c] - data[base + 5][c]) <= tol, "Physical Slab transport mismatch");
                                check(data[base + 7][c] >= 0.0 && std::isfinite(data[base + 7][c]), "Negative or nonfinite physical weight");
                                sampled[c] += data[base + 7][c] / 4096.0;
                                integrated[c] += data[base + 3][c] * quadratureMu * 2 * pi / 4096;
                            }
                            if (coated) {
                                for (float component : data[base + 6]) { check(component == 0, "Coat leaked through the backface"); }
                                pdfIntegral += data[base + 3][3] * 2 * pi / 4096;
                                const auto baseF = reference.substrate(packet, quadratureMu, muOut);
                                for (size_t c = 0; c < 3; ++c) {
                                    if (muOut == 1 || reference.eta == 1) {
                                        const double expected = baseF[c] + reference.reflection(quadratureMu, muOut, 0);
                                        check(near(data[base + 3][c], expected), "Dielectric BRDF differs from angular reference");
                                    }
                                    if (wi[3] > 0) {
                                        const double weight = data[base + 1][c] * mu / wi[3];
                                        check(std::abs(weight - data[base + 7][c]) < 2e-5 * (1 + weight),
                                            "Dielectric weight differs from f * cosine / pdf");
                                    }
                                }
                            }
                        }
                    }
                    if (isLegacyDiffuse) {
                        check(near(pdfIntegral, 1) && std::abs(meanCosine / 4096 - 2.0 / 3.0) < 0.0001, "Sampling/PDF normalization failed");
                        report << "case=" << caseIndex << " op=" << packet.control[0] << " muO=" << muOut;
                        for (size_t c = 0; c < 3; ++c) {
                            check(integrated[c] >= 0 && integrated[c] <= 1.00001 && std::abs(sampled[c] - integrated[c]) < 0.0002,
                                "White furnace energy or independent quadrature mismatch");
                            report << " " << sampled[c] << "/" << integrated[c];
                        }
                        report << '\n';
                    } else if (coated) {
                        const auto oracle = reference.energy(packet, muOut);
                        const double mass = pdfIntegral + rejected / 4096.0;
                        report << "dielectric=" << caseIndex << " ior=" << reference.eta << " muO=" << muOut
                               << " rejected=" << rejected << " mass=" << mass << " maxAsymmetry=" << maxAsymmetry
                               << " sampled/integrated/reference";
                        for (size_t c = 0; c < 3; ++c) {
                            report << " " << sampled[c] << "/" << integrated[c] << "/" << oracle[c];
                        }
                        report << '\n';
                        check(std::abs(mass - 1.0) < .004, "Dielectric PDF including null mass is not normalized");
                        for (size_t c = 0; c < 3; ++c) {
                            check(sampled[c] >= 0 && sampled[c] <= 1.00001 && integrated[c] >= 0 && integrated[c] <= 1.00001 &&
                                oracle[c] >= 0 && oracle[c] <= 1.00001, "Dielectric furnace exceeded unity");
                            check(std::abs(sampled[c] - oracle[c]) < .001 && std::abs(integrated[c] - oracle[c]) < .002,
                                "Dielectric energy differs from double-precision quadrature");
                        }
                    } else {
                        if (caseIndex == whiteConductor && muOut == 1) {
                            // Normal incidence, alpha = 0.5^2. Rejection probability is alpha^2/(1+alpha^2).
                            check(rejected == 241, "Normal-incidence VNDF rejection mass differs from 1/17, count=" +
                                std::to_string(rejected) + " E=" + std::to_string(sampled[0]));
                        }
                        report << "physicalCase=" << caseIndex << " op=" << packet.control[0] << " muO=" << muOut << " rejected=" << rejected;
                        for (size_t c = 0; c < 3; ++c) {
                            check(sampled[c] >= 0.0 && sampled[c] <= 1.03, "Physical Slab white-furnace energy exceeded bound, case " +
                                std::to_string(caseIndex) + " muO=" + std::to_string(muOut) + " E=" + std::to_string(sampled[c]));
                            report << " " << sampled[c];
                        }
                        report << '\n';
                    }
                }
            }
            const std::array labels{"SingleSlab", "DualSlabMix", "DualSlabLayer", "DielectricLayer"};
            const std::array renderCases{0u, 1u, 2u, coatedRender};
            std::array<std::vector<Float4>, 4> renders;
            for (size_t index = 0; index < renderCases.size(); ++index) {
                auto& pixels = renders[index]; pixels = dispatch(renderCases[index], 1, true);
                std::ofstream raw(context.outputDirectory / (std::string(labels[index]) + ".rgba32f"), std::ios::binary);
                raw.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(Float4));
                check(bool(raw), "HDR artifact write failed");
                std::vector<uint8_t> rgba(pixels.size() * 4, 255);
                double sum = 0;
                for (size_t pixel = 0; pixel < pixels.size(); ++pixel) {
                    for (size_t c = 0; c < 3; ++c) {
                        check(pixels[pixel][c] >= 0, "Negative radiance"); sum += pixels[pixel][c];
                        const float linear = std::clamp(pixels[pixel][c], 0.0f, 1.0f);
                        const float srgb = linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1/2.4f) - 0.055f;
                        rgba[pixel * 4 + c] = static_cast<uint8_t>(std::lround(srgb * 255));
                    }
                }
                check(sum > 100, "Rendered image is empty");
                const auto saved = saveRgba8Png(context.outputDirectory / (std::string(labels[index]) + ".png"), rgba.data(), 256, 192, log);
                check(saved, log);
            }
            check(renders[0] != renders[1] && renders[1] != renders[2] && renders[2] != renders[3], "Canonical families/operators produced identical images");
            check(bool(report), "Energy report failed");
            check(validationErrors == 0, "Slab workload caused Vulkan validation errors");
            return RHITestResult::pass(std::to_string(cases.size()) +
                " IR-lowered materials x 3 views x 4096 samples, oracle, reciprocity, sample/eval/pdf, payload ABI and 4 renders");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(MaterialSlabTest);
} // namespace
} // namespace metallic::tests
