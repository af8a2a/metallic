#include "MaterialClosureIR.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>
#include <json.hpp>

namespace metallic::render {
namespace {
void requireClosureIR(bool condition, const char* message)
{
    if (!condition) { throw std::invalid_argument(message); }
}
void requireClosureIR(bool condition, const std::string& message)
{
    if (!condition) { throw std::invalid_argument(message); }
}
const char* closureOpName(const MaterialClosureNode& node)
{
    if (node.op == MaterialClosureOp::Slab) {
        if (node.dielectricCoat) { return "DielectricCoat"; }
        const uint32_t customKernel = static_cast<uint32_t>(std::lround(node.slab.fuzzColor[3]));
        if (customKernel == kSlabCustomKernelOrenNayar) {
            return "CustomClosure:OrenNayar";
        }
        if (customKernel == kSlabCustomKernelStylizedToon) {
            return "CustomClosure:StylizedToon";
        }
        if (customKernel == kSlabCustomKernelGF2Toon) {
            return "CustomClosure:GF2Toon";
        }
        return "Slab";
    }
    return node.op == MaterialClosureOp::Mix ? "Mix" : "Layer";
}
std::string describeClosureNode(uint32_t closureIndex, const MaterialClosureNode& node)
{
    std::string label = "closureNode #" + std::to_string(closureIndex) + " (" + closureOpName(node);
    if (node.sourceNodeId != 0) {
        label += ", graph node #" + std::to_string(node.sourceNodeId);
    }
    label += ")";
    return label;
}
uint32_t add(uint32_t a, uint32_t b)
{
    requireClosureIR(b <= std::numeric_limits<uint32_t>::max() - a, "Closure IR complexity overflow");
    return a + b;
}
void checkRange(float& value, float low, float high, const char* message)
{
    requireClosureIR(std::isfinite(value) && value >= low && value <= high, message);
    if (value == 0.0f) { value = 0.0f; }
}
MaterialSlabRecord dielectricSlab(MaterialDielectricCoat& coat)
{
    checkRange(coat.ior, 1.0f, 3.0f, "Dielectric coat IOR must be finite and in [1,3]");
    checkRange(coat.roughness, 0.0f, 1.0f, "Dielectric coat roughness must be finite and in [0,1]");
    checkRange(coat.thickness, 0.0f, 1000.0f, "Dielectric coat thickness must be finite and in [0,1000] mm");
    const float r = (coat.ior - 1.0f) / (coat.ior + 1.0f);
    MaterialSlabRecord slab;
    slab.diffuseRoughness = {0.0f, 0.0f, 0.0f, coat.roughness};
    for (size_t c = 0; c < 3; ++c) {
        checkRange(coat.absorption[c], 0.0f, 1000.0f, "Dielectric coat absorption must be finite and in [0,1000] per mm");
        slab.f0Anisotropy[c] = r * r;
        slab.f90FuzzWeight[c] = coat.ior > 1.0f ? 1.0f : 0.0f;
        slab.opticalDepthFuzzRoughness[c] = coat.absorption[c] * coat.thickness;
    }
    return slab;
}

uint32_t slabLobeCount(const MaterialSlabRecord& slab)
{
    const bool hasDiffuse = slab.diffuseRoughness[0] > 0.0f || slab.diffuseRoughness[1] > 0.0f ||
        slab.diffuseRoughness[2] > 0.0f;
    const bool hasSpecular = slab.f0Anisotropy[0] > 0.0f || slab.f0Anisotropy[1] > 0.0f ||
        slab.f0Anisotropy[2] > 0.0f || slab.f90FuzzWeight[0] > 0.0f ||
        slab.f90FuzzWeight[1] > 0.0f || slab.f90FuzzWeight[2] > 0.0f;
    const bool hasFuzz = slab.f90FuzzWeight[3] > 0.0f &&
        (slab.fuzzColor[0] > 0.0f || slab.fuzzColor[1] > 0.0f || slab.fuzzColor[2] > 0.0f);
    const uint32_t lobes = uint32_t(hasDiffuse) + uint32_t(hasSpecular) + uint32_t(hasFuzz);
    return std::max(lobes, 1u);
}

float slabLuminance(float r, float g, float b)
{
    return std::max(r, 0.0f) * 0.2126f + std::max(g, 0.0f) * 0.7152f + std::max(b, 0.0f) * 0.0722f;
}

struct ReducedSlabBranch
{
    MaterialSlabRecord slab;
    bool hasExplicitNormal = false;
};

ReducedSlabBranch reduceMixBranch(const ReducedSlabBranch& a, const ReducedSlabBranch& b, float weight)
{
    const float w = std::clamp(weight, 0.0f, 1.0f);
    const float invW = 1.0f - w;
    ReducedSlabBranch out;
    for (size_t c = 0; c < 3; ++c) {
        out.slab.diffuseRoughness[c] = std::clamp(a.slab.diffuseRoughness[c] * invW + b.slab.diffuseRoughness[c] * w, 0.0f, 1.0f);
        out.slab.f0Anisotropy[c] = std::clamp(a.slab.f0Anisotropy[c] * invW + b.slab.f0Anisotropy[c] * w, 0.0f, 1.0f);
        out.slab.f90FuzzWeight[c] = std::clamp(a.slab.f90FuzzWeight[c] * invW + b.slab.f90FuzzWeight[c] * w, 0.0f, 1.0f);
        out.slab.opticalDepthFuzzRoughness[c] = std::clamp(
            a.slab.opticalDepthFuzzRoughness[c] * invW + b.slab.opticalDepthFuzzRoughness[c] * w, 0.0f, 1e6f);
    }
    const float rA = a.slab.diffuseRoughness[3];
    const float rB = b.slab.diffuseRoughness[3];
    out.slab.diffuseRoughness[3] = std::clamp(std::sqrt(std::max(rA * rA * invW + rB * rB * w, 0.0f)), 0.0f, 1.0f);
    out.slab.f0Anisotropy[3] = std::clamp(a.slab.f0Anisotropy[3] * invW + b.slab.f0Anisotropy[3] * w, -1.0f, 1.0f);
    const float fwA = invW * a.slab.f90FuzzWeight[3];
    const float fwB = w * b.slab.f90FuzzWeight[3];
    const float fwSum = fwA + fwB;
    out.slab.f90FuzzWeight[3] = std::clamp(fwSum, 0.0f, 1.0f);
    const float fShare = fwSum > 1e-5f ? fwB / fwSum : w;
    for (size_t c = 0; c < 3; ++c) {
        out.slab.fuzzColor[c] = std::clamp(a.slab.fuzzColor[c] * (1.0f - fShare) + b.slab.fuzzColor[c] * fShare, 0.0f, 1.0f);
    }
    out.slab.fuzzColor[3] = a.slab.fuzzColor[3] == b.slab.fuzzColor[3] ? a.slab.fuzzColor[3] : 0.0f;
    out.slab.opticalDepthFuzzRoughness[3] = std::clamp(
        a.slab.opticalDepthFuzzRoughness[3] * (1.0f - fShare) + b.slab.opticalDepthFuzzRoughness[3] * fShare, 0.0f, 1.0f);
    out.hasExplicitNormal = a.hasExplicitNormal || b.hasExplicitNormal;
    return out;
}

ReducedSlabBranch reduceLayerBranch(const ReducedSlabBranch& top, const ReducedSlabBranch& bottom)
{
    ReducedSlabBranch out;
    std::array<float, 3> att2{};
    for (size_t c = 0; c < 3; ++c) {
        const float T = std::exp(-std::clamp(top.slab.opticalDepthFuzzRoughness[c], 0.0f, 1e6f));
        const float tTop = std::clamp(1.0f - top.slab.f0Anisotropy[c], 0.0f, 1.0f);
        const float twoWayT = T * T;
        att2[c] = tTop * tTop * twoWayT;
        out.slab.diffuseRoughness[c] = std::clamp(top.slab.diffuseRoughness[c] + tTop * twoWayT * bottom.slab.diffuseRoughness[c], 0.0f, 1.0f);
        out.slab.f0Anisotropy[c] = std::clamp(top.slab.f0Anisotropy[c] + att2[c] * bottom.slab.f0Anisotropy[c], 0.0f, 1.0f);
        out.slab.f90FuzzWeight[c] = std::clamp(std::max(top.slab.f90FuzzWeight[c], tTop * twoWayT * bottom.slab.f90FuzzWeight[c]), 0.0f, 1.0f);
        out.slab.opticalDepthFuzzRoughness[c] = std::clamp(
            top.slab.opticalDepthFuzzRoughness[c] + bottom.slab.opticalDepthFuzzRoughness[c], 0.0f, 1e6f);
    }
    const float topSpec = slabLuminance(top.slab.f0Anisotropy[0], top.slab.f0Anisotropy[1], top.slab.f0Anisotropy[2]);
    const float botSpec = slabLuminance(att2[0] * bottom.slab.f0Anisotropy[0], att2[1] * bottom.slab.f0Anisotropy[1], att2[2] * bottom.slab.f0Anisotropy[2]);
    const float specSum = topSpec + botSpec;
    const float botShare = specSum > 1e-5f ? botSpec / specSum : 0.5f;
    const float rTop = top.slab.diffuseRoughness[3];
    const float rBot = bottom.slab.diffuseRoughness[3];
    out.slab.diffuseRoughness[3] = std::clamp(std::sqrt(std::max(rTop * rTop * (1.0f - botShare) + rBot * rBot * botShare, 0.0f)), 0.0f, 1.0f);
    out.slab.f0Anisotropy[3] = std::clamp(top.slab.f0Anisotropy[3] * (1.0f - botShare) + bottom.slab.f0Anisotropy[3] * botShare, -1.0f, 1.0f);
    const float fwTop = top.slab.f90FuzzWeight[3];
    const float fwBotAtt = (1.0f - fwTop) * bottom.slab.f90FuzzWeight[3];
    const float fwSum = std::clamp(fwTop + fwBotAtt, 0.0f, 1.0f);
    out.slab.f90FuzzWeight[3] = fwSum;
    const float fShare = fwSum > 1e-5f ? fwBotAtt / fwSum : 0.0f;
    for (size_t c = 0; c < 3; ++c) {
        out.slab.fuzzColor[c] = std::clamp(top.slab.fuzzColor[c] * (1.0f - fShare) + bottom.slab.fuzzColor[c] * fShare, 0.0f, 1.0f);
    }
    out.slab.fuzzColor[3] = top.slab.fuzzColor[3] == bottom.slab.fuzzColor[3] ? top.slab.fuzzColor[3] : 0.0f;
    out.slab.opticalDepthFuzzRoughness[3] = std::clamp(
        top.slab.opticalDepthFuzzRoughness[3] * (1.0f - fShare) + bottom.slab.opticalDepthFuzzRoughness[3] * fShare, 0.0f, 1.0f);
    out.hasExplicitNormal = top.hasExplicitNormal || bottom.hasExplicitNormal;
    return out;
}

uint32_t validateReducedBranchCustomKernel(std::span<const MaterialClosureNode> nodes, uint32_t nodeId)
{
    std::vector<std::pair<uint32_t, bool>> stack{{nodeId, false}};
    std::vector<uint32_t> kernels(nodes.size(), 0);
    while (!stack.empty()) {
        const auto [id, expanded] = stack.back();
        stack.pop_back();
        const auto& node = nodes[id];
        if (node.op == MaterialClosureOp::Slab) {
            kernels[id] = static_cast<uint32_t>(std::lround(node.slab.fuzzColor[3]));
        } else if (!expanded) {
            stack.emplace_back(id, true);
            stack.emplace_back(node.operands[1], false);
            stack.emplace_back(node.operands[0], false);
        } else {
            const uint32_t leftKernel = kernels[node.operands[0]];
            const uint32_t rightKernel = kernels[node.operands[1]];
            requireClosureIR(leftKernel == rightKernel,
                "DualSlabClosure: cannot reduce mixed custom closure kernels at " + describeClosureNode(id, node));
            kernels[id] = leftKernel;
        }
    }
    return kernels[nodeId];
}

ReducedSlabBranch evaluateReducedBranch(std::span<const MaterialClosureNode> nodes, uint32_t nodeId)
{
    std::vector<std::pair<uint32_t, bool>> stack{{nodeId, false}};
    std::vector<ReducedSlabBranch> results(nodes.size());
    while (!stack.empty()) {
        const auto [id, expanded] = stack.back();
        stack.pop_back();
        const auto& node = nodes[id];
        if (node.op == MaterialClosureOp::Slab) {
            results[id] = {node.slab, node.normalBasis != 0};
        } else if (!expanded) {
            stack.emplace_back(id, true);
            stack.emplace_back(node.operands[1], false);
            stack.emplace_back(node.operands[0], false);
        } else {
            const auto& a = results[node.operands[0]];
            const auto& b = results[node.operands[1]];
            results[id] = node.op == MaterialClosureOp::Mix
                ? reduceMixBranch(a, b, node.weight)
                : reduceLayerBranch(a, b);
        }
    }
    return results[nodeId];
}
} // namespace

MaterialClosureIR MaterialClosureIR::create(std::span<const MaterialClosureNode> nodes, uint32_t root)
{
    requireClosureIR(!nodes.empty() && nodes.size() <= 4096 && root < nodes.size(), "Invalid Closure IR size/root (safety limit 4096 nodes)");
    MaterialClosureIR result;
    std::vector<uint32_t> remap(nodes.size(), ~0u);
    // Requiring children before parents rejects cycles without recursion.
    std::vector<bool> live(nodes.size());
    live[root] = true;
    for (size_t i = root + 1; i-- > 0;) {
        if (!live[i]) { continue; }
        const auto& node = nodes[i];
        requireClosureIR(node.op == MaterialClosureOp::Slab || node.op == MaterialClosureOp::Mix || node.op == MaterialClosureOp::Layer,
            "Unknown Closure IR operator");
        if (node.op != MaterialClosureOp::Slab) {
            requireClosureIR(!node.dielectricCoat, "Dielectric coat must be a Slab leaf");
            for (uint32_t child : node.operands) {
                requireClosureIR(child < i, "Closure IR operands must precede their parent");
                live[child] = true;
            }
        }
    }
    std::vector<MaterialClosureComplexity> metrics;
    std::set<uint32_t> bases;
    nlohmann::json encoded = nlohmann::json::array();
    // Canonical child-first traversal removes incidental authoring order and
    // node IDs while retaining ordered Mix A/B and Layer top/bottom semantics.
    std::vector<std::pair<uint32_t, bool>> pending{{root, false}};
    std::vector<uint32_t> order;
    std::vector<bool> visited(nodes.size());
    while (!pending.empty()) {
        const auto [id, expanded] = pending.back(); pending.pop_back();
        if (visited[id]) { continue; }
        if (!expanded && nodes[id].op != MaterialClosureOp::Slab) {
            pending.emplace_back(id, true);
            pending.emplace_back(nodes[id].operands[1], false);
            pending.emplace_back(nodes[id].operands[0], false);
        } else {
            visited[id] = true;
            order.push_back(id);
        }
    }
    for (uint32_t i : order) {
        auto node = nodes[i];
        MaterialClosureComplexity metric;
        if (node.op == MaterialClosureOp::Slab) {
            if (node.dielectricCoat) { node.slab = dielectricSlab(*node.dielectricCoat); }
            for (size_t c = 0; c < 3; ++c) {
                checkRange(node.slab.diffuseRoughness[c], 0.0f, 1.0f, "Slab reflectance/diffuseAlbedo must be finite and in [0,1]");
                checkRange(node.slab.f0Anisotropy[c], 0.0f, 1.0f, "Slab f0 must be finite and in [0,1]");
                checkRange(node.slab.f90FuzzWeight[c], 0.0f, 1.0f, "Slab f90 must be finite and in [0,1]");
                checkRange(node.slab.opticalDepthFuzzRoughness[c], 0.0f, 1e6f, "Slab optical depth must be finite and in [0,1e6]");
                checkRange(node.slab.fuzzColor[c], 0.0f, 1.0f, "Slab fuzzColor must be finite and in [0,1]");
            }
            checkRange(node.slab.diffuseRoughness[3], 0.0f, 1.0f, "Slab roughness must be finite and in [0,1]");
            checkRange(node.slab.f0Anisotropy[3], -1.0f, 1.0f, "Slab anisotropy must be finite and in [-1,1]");
            checkRange(node.slab.f90FuzzWeight[3], 0.0f, 1.0f, "Slab fuzzWeight must be finite and in [0,1]");
            checkRange(node.slab.opticalDepthFuzzRoughness[3], 0.0f, 1.0f, "Slab fuzzRoughness must be finite and in [0,1]");
            const float rawKernel = node.slab.fuzzColor[3];
            requireClosureIR(std::isfinite(rawKernel) && rawKernel == std::floor(rawKernel) &&
                rawKernel >= 0.0f && rawKernel <= static_cast<float>(kSlabCustomKernelMax),
                "Slab customKernel ID must be a supported audited kernel");
            const uint32_t customKernel = static_cast<uint32_t>(rawKernel);
            node.slab.fuzzColor[3] = static_cast<float>(customKernel);
            node.operands = {}; node.weight = 0.0f;
            metric.closureRecordCount = 1;
            metric.scatteringLobeCount = slabLobeCount(node.slab);
            bases.insert(node.normalBasis);
            encoded.push_back({
                0,
                node.slab.diffuseRoughness,
                node.slab.f0Anisotropy,
                node.slab.f90FuzzWeight,
                node.slab.opticalDepthFuzzRoughness,
                node.slab.fuzzColor,
                node.normalBasis,
            });
            if (node.dielectricCoat) {
                const auto& coat = *node.dielectricCoat;
                encoded.back().push_back({"dielectricCoat", coat.ior, coat.thickness, coat.absorption});
            }
            if (customKernel != kSlabCustomKernelNone) {
                encoded.back().push_back({"customKernel", customKernel});
            }
        } else {
            for (auto& child : node.operands) { child = remap[child]; }
            const auto& a = metrics[node.operands[0]];
            const auto& b = metrics[node.operands[1]];
            metric.closureRecordCount = add(a.closureRecordCount, b.closureRecordCount);
            metric.scatteringLobeCount = add(a.scatteringLobeCount, b.scatteringLobeCount);
            metric.operatorCount = add(add(a.operatorCount, b.operatorCount), 1);
            metric.layerDepth = add(std::max(a.layerDepth, b.layerDepth), node.op == MaterialClosureOp::Layer ? 1 : 0);
            if (node.op == MaterialClosureOp::Mix) {
                checkRange(node.weight, 0.0f, 1.0f, "Mix weight must be finite and in [0,1]");
            } else { node.weight = 0.0f; }
            node.slab = {}; node.normalBasis = 0;
            encoded.push_back({static_cast<uint32_t>(node.op), node.operands, node.weight});
        }
        remap[i] = static_cast<uint32_t>(result.nodes_.size());
        result.nodes_.push_back(node);
        metrics.push_back(metric);
    }
    result.complexity_ = metrics.back();
    result.complexity_.normalBasisCount = static_cast<uint32_t>(bases.size());
    result.canonical_ = nlohmann::json{{"closureIR", 2}, {"nodes", encoded}}.dump();
    result.hash_ = 14695981039346656037ull;
    for (unsigned char c : result.canonical_) { result.hash_ = (result.hash_ ^ c) * 1099511628211ull; }
    return result;
}

LoweredMaterialClosure lowerMaterialClosure(const MaterialClosureIR& ir, const RealtimeBackendProfile& profile)
{
    auto metric = ir.complexity();
    const auto nodes = ir.nodes();
    const uint32_t rootIndex = ir.root();
    const auto& root = nodes[rootIndex];
    // GF2's ramp controls occupy the auxiliary record of a single closure.
    if (root.op != MaterialClosureOp::Slab && std::any_of(nodes.begin(), nodes.end(), [](const auto& n) {
            return n.op == MaterialClosureOp::Slab && n.slab.fuzzColor[3] == kSlabCustomKernelGF2Toon;
        })) {
        throw std::invalid_argument("GF2Toon must be the root closure and cannot be mixed or layered");
    }
    if (metric.closureRecordCount > profile.maxClosures) {
        uint32_t seenClosures = 0;
        uint32_t offendingIndex = rootIndex;
        std::vector<uint32_t> stack{rootIndex};
        while (!stack.empty()) {
            const uint32_t idx = stack.back();
            stack.pop_back();
            const auto& n = nodes[idx];
            if (n.op == MaterialClosureOp::Slab) {
                if (++seenClosures > profile.maxClosures) { offendingIndex = idx; break; }
                continue;
            }
            stack.push_back(n.operands[1]);
            stack.push_back(n.operands[0]);
        }
        throw std::invalid_argument("RealtimeBackendProfile: maxClosures exceeded (" +
            std::to_string(metric.closureRecordCount) + " > " + std::to_string(profile.maxClosures) +
            "; offending " + describeClosureNode(offendingIndex, nodes[offendingIndex]) + ")");
    }
    if (metric.operatorCount > profile.maxOperators) {
        uint32_t seenOperators = 0;
        uint32_t offendingIndex = rootIndex;
        std::vector<std::pair<uint32_t, bool>> stack{{rootIndex, false}};
        while (!stack.empty()) {
            const auto [idx, expanded] = stack.back();
            stack.pop_back();
            const auto& n = nodes[idx];
            if (n.op == MaterialClosureOp::Slab) { continue; }
            if (!expanded) {
                stack.emplace_back(idx, true);
                stack.emplace_back(n.operands[1], false);
                stack.emplace_back(n.operands[0], false);
            } else if (++seenOperators > profile.maxOperators) {
                offendingIndex = idx;
                break;
            }
        }
        throw std::invalid_argument("RealtimeBackendProfile: maxOperators exceeded (" +
            std::to_string(metric.operatorCount) + " > " + std::to_string(profile.maxOperators) +
            "; offending " + describeClosureNode(offendingIndex, nodes[offendingIndex]) + ")");
    }
    if (metric.normalBasisCount > profile.maxNormalBases) {
        std::set<uint32_t> seenBases;
        uint32_t offendingIndex = rootIndex;
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].op == MaterialClosureOp::Slab) {
                seenBases.insert(nodes[i].normalBasis);
                if (seenBases.size() > profile.maxNormalBases) { offendingIndex = i; break; }
            }
        }
        throw std::invalid_argument("RealtimeBackendProfile: maxNormalBases exceeded (" +
            std::to_string(metric.normalBasisCount) + " > " + std::to_string(profile.maxNormalBases) +
            "; offending " + describeClosureNode(offendingIndex, nodes[offendingIndex]) + ")");
    }
    if (metric.layerDepth > profile.maxLayerDepth) {
        std::vector<uint32_t> depths(nodes.size(), 0);
        uint32_t offendingIndex = rootIndex;
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            const auto& n = nodes[i];
            if (n.op != MaterialClosureOp::Slab) {
                depths[i] = std::max(depths[n.operands[0]], depths[n.operands[1]]) +
                    (n.op == MaterialClosureOp::Layer ? 1u : 0u);
                if (depths[i] > profile.maxLayerDepth) { offendingIndex = i; break; }
            }
        }
        throw std::invalid_argument("RealtimeBackendProfile: maxLayerDepth exceeded (" +
            std::to_string(metric.layerDepth) + " > " + std::to_string(profile.maxLayerDepth) +
            "; offending " + describeClosureNode(offendingIndex, nodes[offendingIndex]) + ")");
    }
    const bool coated = std::any_of(nodes.begin(), nodes.end(), [](const auto& node) { return node.dielectricCoat.has_value(); });
    if (coated) {
        requireClosureIR(root.op == MaterialClosureOp::Layer && metric.closureRecordCount == 2 && metric.operatorCount == 1,
            "DualSlabClosure: dielectric coat requires exactly one Layer with two leaves, no subtree reduction (at " +
            describeClosureNode(rootIndex, root) + ")");
        const auto& top = nodes[root.operands[0]];
        const auto& base = nodes[root.operands[1]];
        requireClosureIR(top.dielectricCoat && !base.dielectricCoat,
            "DualSlabClosure: dielectric coat must be the top leaf of Layer (at " +
            describeClosureNode(rootIndex, root) + ")");
        requireClosureIR(top.normalBasis == base.normalBasis,
            "DualSlabClosure: dielectric coat and substrate must share a normal basis (at " +
            describeClosureNode(root.operands[1], base) + ")");
        const auto& s = base.slab;
        for (size_t c = 0; c < 3; ++c) {
            requireClosureIR(s.f0Anisotropy[c] == 0 && s.f90FuzzWeight[c] == 0 && s.f90FuzzWeight[3] == 0,
                "DualSlabClosure: dielectric coat requires a diffuse substrate without specular or fuzz lobes (at " +
                describeClosureNode(root.operands[1], base) + ")");
        }
        requireClosureIR(s.fuzzColor[3] == 0.0f,
            "DualSlabClosure: dielectric coat requires a standard Lambertian diffuse substrate without custom closure kernels (at " +
            describeClosureNode(root.operands[1], base) + ")");
    }
    LoweredMaterialClosure result{};
    if (root.op == MaterialClosureOp::Slab) {
        result.family = MaterialClosureFamily::SingleSlabClosure;
        result.packet.first = root.slab;
        result.packet.control = {0.0f, 0.0f, root.normalBasis != 0 ? 1.0f : 0.0f, 0.0f};
        metric.payloadBytes = 112; // SlabRecord (80) + float4 normal (16) + float4 tangent (16).
    } else {
        const auto& a = nodes[root.operands[0]];
        const auto& b = nodes[root.operands[1]];
        requireClosureIR(metric.normalBasisCount <= 2,
            "DualSlabClosure supports at most two normal bases (at " + describeClosureNode(rootIndex, root) + ")");
        if (a.op != MaterialClosureOp::Slab) { (void)validateReducedBranchCustomKernel(nodes, root.operands[0]); }
        if (b.op != MaterialClosureOp::Slab) { (void)validateReducedBranchCustomKernel(nodes, root.operands[1]); }
        const auto firstBranch = evaluateReducedBranch(nodes, root.operands[0]);
        const auto secondBranch = evaluateReducedBranch(nodes, root.operands[1]);
        result.family = MaterialClosureFamily::DualSlabClosure;
        result.packet.first = firstBranch.slab;
        result.packet.second = secondBranch.slab;
        const float normalMask = float((firstBranch.hasExplicitNormal ? 1u : 0u) | (secondBranch.hasExplicitNormal ? 2u : 0u));
        result.packet.control = {static_cast<float>(root.op), root.weight, normalMask, coated ? a.dielectricCoat->ior : 0.0f};
        metric.reduced = (a.op != MaterialClosureOp::Slab) || (b.op != MaterialClosureOp::Slab);
        metric.payloadBytes = 224; // 2x SlabRecord (160) + 2x float4 normal (32) + float4 tangent (16) + float4 control (16).
    }
    requireClosureIR(metric.payloadBytes <= profile.maxPayloadBytes,
        "RealtimeBackendProfile: maxPayloadBytes exceeded (" + std::to_string(metric.payloadBytes) + " > " +
        std::to_string(profile.maxPayloadBytes) + "; offending " + describeClosureNode(rootIndex, root) + ")");
    result.complexity = metric;
    return result;
}
} // namespace metallic::render
