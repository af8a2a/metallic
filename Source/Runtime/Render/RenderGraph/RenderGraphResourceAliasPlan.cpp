#include "Runtime/Render/RenderGraph/RenderGraphResourceAliasPlan.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <unordered_set>

namespace metallic::render::detail {
namespace {

constexpr TextureAspectBits kKnownAliasTextureAspects =
    TextureAspectBits::Color | TextureAspectBits::Depth | TextureAspectBits::Stencil;

struct AliasBufferInterval {
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct AliasTextureBox {
    uint32_t mipBegin = 0;
    uint32_t mipEnd = 1;
    uint32_t layerBegin = 0;
    uint32_t layerEnd = 1;
    TextureAspectBits aspects = TextureAspectBits::Color;
};

bool overlaps(AliasBufferInterval a, AliasBufferInterval b)
{
    return a.begin < b.end && b.begin < a.end;
}

bool overlaps(const AliasTextureBox& a, const AliasTextureBox& b)
{
    return a.mipBegin < b.mipEnd && b.mipBegin < a.mipEnd &&
        a.layerBegin < b.layerEnd && b.layerBegin < a.layerEnd &&
        (a.aspects & b.aspects) != TextureAspectBits::None;
}

AliasTextureBox intersect(const AliasTextureBox& a, const AliasTextureBox& b)
{
    return {
        std::max(a.mipBegin, b.mipBegin),
        std::min(a.mipEnd, b.mipEnd),
        std::max(a.layerBegin, b.layerBegin),
        std::min(a.layerEnd, b.layerEnd),
        a.aspects & b.aspects,
    };
}

void subtractBox(const AliasTextureBox& a, const AliasTextureBox& b, std::vector<AliasTextureBox>& out)
{
    const TextureAspectBits remAspects = a.aspects & ~b.aspects;
    if (remAspects != TextureAspectBits::None) {
        out.push_back({a.mipBegin, a.mipEnd, a.layerBegin, a.layerEnd, remAspects});
    }
    const TextureAspectBits ovAspects = a.aspects & b.aspects;
    if (ovAspects == TextureAspectBits::None) { return; }
    const uint32_t ovMip0 = std::max(a.mipBegin, b.mipBegin);
    const uint32_t ovMip1 = std::min(a.mipEnd, b.mipEnd);
    if (a.mipBegin < ovMip0) {
        out.push_back({a.mipBegin, ovMip0, a.layerBegin, a.layerEnd, ovAspects});
    }
    if (ovMip1 < a.mipEnd) {
        out.push_back({ovMip1, a.mipEnd, a.layerBegin, a.layerEnd, ovAspects});
    }
    const uint32_t ovLayer0 = std::max(a.layerBegin, b.layerBegin);
    const uint32_t ovLayer1 = std::min(a.layerEnd, b.layerEnd);
    if (a.layerBegin < ovLayer0) {
        out.push_back({ovMip0, ovMip1, a.layerBegin, ovLayer0, ovAspects});
    }
    if (ovLayer1 < a.layerEnd) {
        out.push_back({ovMip0, ovMip1, ovLayer1, a.layerEnd, ovAspects});
    }
}

Result<AliasTextureBox> resolveAliasTextureBox(
    const RenderGraphTextureSubresourceRange& range,
    uint32_t totalMips,
    uint32_t totalLayers,
    TextureAspectBits totalAspects)
{
    if (range.baseMip >= totalMips || range.baseLayer >= totalLayers) {
        return makeError(Error::InvalidArgument);
    }
    const uint32_t mipCount = range.mipCount == UINT32_MAX ? totalMips - range.baseMip : range.mipCount;
    const uint32_t layerCount = range.layerCount == UINT32_MAX ? totalLayers - range.baseLayer : range.layerCount;
    if (mipCount == 0 || mipCount > totalMips - range.baseMip ||
        layerCount == 0 || layerCount > totalLayers - range.baseLayer) {
        return makeError(Error::InvalidArgument);
    }
    const TextureAspectBits aspects = range.aspects == TextureAspectBits::None ? totalAspects : range.aspects;
    if (aspects == TextureAspectBits::None || (aspects & ~totalAspects) != TextureAspectBits::None) {
        return makeError(Error::InvalidArgument);
    }
    return AliasTextureBox{
        .mipBegin = range.baseMip,
        .mipEnd = range.baseMip + mipCount,
        .layerBegin = range.baseLayer,
        .layerEnd = range.baseLayer + layerCount,
        .aspects = aspects,
    };
}

} // namespace

Result<GraphResourceAliasPlan> buildGraphResourceAliasPlan(size_t passCount,
    std::span<const GraphResourceAliasCandidate> candidates,
    std::span<const GraphResourceAliasDependency> dependencies)
{
    std::vector<GraphResourceAliasDependency> semanticEdges(dependencies.begin(), dependencies.end());
    std::sort(semanticEdges.begin(), semanticEdges.end(), [](const auto& left, const auto& right) {
        if (left.predecessor != right.predecessor) { return left.predecessor < right.predecessor; }
        return left.successor < right.successor;
    });
    semanticEdges.erase(std::unique(semanticEdges.begin(), semanticEdges.end()), semanticEdges.end());

    std::vector<std::vector<size_t>> successors(passCount);
    std::vector<size_t> indegrees(passCount, 0);
    for (const auto& edge : semanticEdges) {
        if (edge.predecessor >= passCount || edge.successor >= passCount || edge.predecessor == edge.successor) {
            return makeError(Error::InvalidArgument);
        }
        successors[edge.predecessor].push_back(edge.successor);
        ++indegrees[edge.successor];
    }

    // A stable topological order also makes normalization deterministic for a
    // caller whose pass IDs do not themselves follow the graph's GPU order.
    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
    for (size_t pass = 0; pass < passCount; ++pass) {
        if (indegrees[pass] == 0) { ready.push(pass); }
    }
    std::vector<size_t> topologicalOrder;
    topologicalOrder.reserve(passCount);
    while (!ready.empty()) {
        const size_t pass = ready.top();
        ready.pop();
        topologicalOrder.push_back(pass);
        for (const size_t successor : successors[pass]) {
            if (--indegrees[successor] == 0) { ready.push(successor); }
        }
    }
    if (topologicalOrder.size() != passCount) { return makeError(Error::InvalidArgument); }

    std::vector<size_t> orderIndices(passCount);
    for (size_t index = 0; index < topologicalOrder.size(); ++index) {
        orderIndices[topologicalOrder[index]] = index;
    }
    const size_t wordCount = passCount / 64 + (passCount % 64 != 0 ? 1 : 0);
    std::vector<std::vector<uint64_t>> reachability(passCount, std::vector<uint64_t>(wordCount, 0));
    for (auto pass = topologicalOrder.rbegin(); pass != topologicalOrder.rend(); ++pass) {
        for (const size_t successor : successors[*pass]) {
            reachability[*pass][successor / 64] |= uint64_t{1} << (successor % 64);
            for (size_t word = 0; word < wordCount; ++word) {
                reachability[*pass][word] |= reachability[successor][word];
            }
        }
    }
    const auto precedes = [&](size_t before, size_t after) {
        return (reachability[before][after / 64] & (uint64_t{1} << (after % 64))) != 0;
    };

    GraphResourceAliasPlan result;
    result.resourceSlots.assign(candidates.size(), kNoGraphResourceAliasSlot);
    std::vector<std::vector<size_t>> uses(candidates.size());
    std::vector<size_t> eligible;
    std::unordered_set<size_t> resourceIds;
    for (size_t index = 0; index < candidates.size(); ++index) {
        const auto& candidate = candidates[index];
        if (!resourceIds.insert(candidate.resource).second) { return makeError(Error::InvalidArgument); }
        if (!candidate.eligible) { continue; }
        if (!candidate.sizeBytes || !candidate.alignment ||
            (candidate.alignment & (candidate.alignment - 1)) != 0 ||
            !candidate.memoryTypeBits) {
            return makeError(Error::InvalidArgument);
        }
        auto& normalized = uses[index];
        normalized = candidate.uses;
        for (const auto& subUse : candidate.subresourceUses) {
            normalized.push_back(subUse.pass);
        }
        if (normalized.empty()) {
            return makeError(Error::InvalidArgument);
        }
        for (const size_t pass : normalized) {
            if (pass >= passCount) { return makeError(Error::InvalidArgument); }
        }
        std::sort(normalized.begin(), normalized.end(), [&](size_t left, size_t right) {
            return orderIndices[left] < orderIndices[right];
        });
        normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());

        if (candidate.subresourceUses.empty()) {
            const size_t producer = normalized.front();
            for (size_t use = 1; use < normalized.size(); ++use) {
                if (!precedes(producer, normalized[use])) { return makeError(Error::InvalidArgument); }
            }
            eligible.push_back(index);
            continue;
        }

        // Subresource-aware validation: verify bounds, reject unordered
        // overlapping write hazards, and prove every read/partial-write
        // subrange is initialized before use (excluding incomplete candidates
        // from aliasing rather than aliasing stale backing memory).
        if (candidate.resourceType == RenderGraphResourceType::Buffer) {
            if (candidate.logicalBufferSize == 0) {
                return makeError(Error::InvalidArgument);
            }
            struct ResolvedBufferUse {
                size_t pass = 0;
                bool writes = false;
                bool reads = false;
                bool initializes = false;
                AliasBufferInterval range;
            };
            std::vector<ResolvedBufferUse> resolved;
            resolved.reserve(candidate.subresourceUses.size());
            for (const auto& su : candidate.subresourceUses) {
                auto r = su.bufferRange.resolve(candidate.logicalBufferSize);
                if (!r || r->size == 0) { return makeError(Error::InvalidArgument); }
                resolved.push_back({su.pass, su.writes, su.reads, su.initializes, {r->offset, r->offset + r->size}});
            }
            for (size_t a = 0; a < resolved.size(); ++a) {
                for (size_t b = a + 1; b < resolved.size(); ++b) {
                    if (!overlaps(resolved[a].range, resolved[b].range)) { continue; }
                    if (resolved[a].pass == resolved[b].pass) {
                        if (resolved[a].writes && resolved[b].writes) {
                            return makeError(Error::InvalidArgument);
                        }
                        continue;
                    }
                    if (!precedes(resolved[a].pass, resolved[b].pass) &&
                        !precedes(resolved[b].pass, resolved[a].pass) &&
                        (resolved[a].writes || resolved[b].writes)) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            }
            std::sort(resolved.begin(), resolved.end(), [&](const auto& left, const auto& right) {
                if (orderIndices[left.pass] != orderIndices[right.pass]) {
                    return orderIndices[left.pass] < orderIndices[right.pass];
                }
                return left.range.begin < right.range.begin;
            });

            struct Piece { AliasBufferInterval range; bool initialized = false; };
            std::vector<Piece> pieces{{{0, candidate.logicalBufferSize}, false}};
            bool safeToAlias = true;
            bool anyInitialized = false;
            size_t cursor = 0;
            while (cursor < resolved.size() && safeToAlias) {
                const size_t currentPass = resolved[cursor].pass;
                size_t endCursor = cursor;
                while (endCursor < resolved.size() && resolved[endCursor].pass == currentPass) {
                    ++endCursor;
                }
                // Check all reads / non-initializing writes against prior state.
                for (size_t i = cursor; i < endCursor && safeToAlias; ++i) {
                    const auto& su = resolved[i];
                    if ((su.reads || su.writes) && !su.initializes) {
                        for (const auto& piece : pieces) {
                            if (overlaps(piece.range, su.range) && !piece.initialized) {
                                safeToAlias = false;
                                break;
                            }
                        }
                    }
                }
                // Apply initializers for this pass.
                for (size_t i = cursor; i < endCursor && safeToAlias; ++i) {
                    const auto& su = resolved[i];
                    if (!su.initializes) { continue; }
                    anyInitialized = true;
                    std::vector<Piece> next;
                    next.reserve(pieces.size() + 2);
                    for (const auto& piece : pieces) {
                        if (!overlaps(piece.range, su.range)) {
                            next.push_back(piece);
                            continue;
                        }
                        const uint64_t ov0 = std::max(piece.range.begin, su.range.begin);
                        const uint64_t ov1 = std::min(piece.range.end, su.range.end);
                        if (piece.range.begin < ov0) { next.push_back({{piece.range.begin, ov0}, piece.initialized}); }
                        next.push_back({{ov0, ov1}, true});
                        if (ov1 < piece.range.end) { next.push_back({{ov1, piece.range.end}, piece.initialized}); }
                    }
                    pieces = std::move(next);
                }
                cursor = endCursor;
            }
            if (safeToAlias && anyInitialized) {
                eligible.push_back(index);
            }
        } else if (candidate.resourceType == RenderGraphResourceType::Texture2D) {
            if (candidate.mipCount == 0 || candidate.layerCount == 0 ||
                candidate.aspects == TextureAspectBits::None ||
                (candidate.aspects & ~kKnownAliasTextureAspects) != TextureAspectBits::None) {
                return makeError(Error::InvalidArgument);
            }
            struct ResolvedTextureUse {
                size_t pass = 0;
                bool writes = false;
                bool reads = false;
                bool initializes = false;
                AliasTextureBox box;
            };
            std::vector<ResolvedTextureUse> resolved;
            resolved.reserve(candidate.subresourceUses.size());
            for (const auto& su : candidate.subresourceUses) {
                auto box = resolveAliasTextureBox(su.textureRange, candidate.mipCount,
                    candidate.layerCount, candidate.aspects);
                if (!box) { return makeError(box.error()); }
                resolved.push_back({su.pass, su.writes, su.reads, su.initializes, *box});
            }
            for (size_t a = 0; a < resolved.size(); ++a) {
                for (size_t b = a + 1; b < resolved.size(); ++b) {
                    if (!overlaps(resolved[a].box, resolved[b].box)) { continue; }
                    if (resolved[a].pass == resolved[b].pass) {
                        if (resolved[a].writes && resolved[b].writes) {
                            return makeError(Error::InvalidArgument);
                        }
                        continue;
                    }
                    if (!precedes(resolved[a].pass, resolved[b].pass) &&
                        !precedes(resolved[b].pass, resolved[a].pass) &&
                        (resolved[a].writes || resolved[b].writes)) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            }
            std::sort(resolved.begin(), resolved.end(), [&](const auto& left, const auto& right) {
                return orderIndices[left.pass] < orderIndices[right.pass];
            });

            struct Piece { AliasTextureBox box; bool initialized = false; };
            std::vector<Piece> pieces{{{0, candidate.mipCount, 0, candidate.layerCount, candidate.aspects}, false}};
            bool safeToAlias = true;
            bool anyInitialized = false;
            size_t cursor = 0;
            std::vector<AliasTextureBox> remainders;
            while (cursor < resolved.size() && safeToAlias) {
                const size_t currentPass = resolved[cursor].pass;
                size_t endCursor = cursor;
                while (endCursor < resolved.size() && resolved[endCursor].pass == currentPass) {
                    ++endCursor;
                }
                for (size_t i = cursor; i < endCursor && safeToAlias; ++i) {
                    const auto& su = resolved[i];
                    if ((su.reads || su.writes) && !su.initializes) {
                        for (const auto& piece : pieces) {
                            if (overlaps(piece.box, su.box) && !piece.initialized) {
                                safeToAlias = false;
                                break;
                            }
                        }
                    }
                }
                for (size_t i = cursor; i < endCursor && safeToAlias; ++i) {
                    const auto& su = resolved[i];
                    if (!su.initializes) { continue; }
                    anyInitialized = true;
                    std::vector<Piece> next;
                    next.reserve(pieces.size() + 6);
                    for (const auto& piece : pieces) {
                        if (!overlaps(piece.box, su.box)) {
                            next.push_back(piece);
                            continue;
                        }
                        remainders.clear();
                        subtractBox(piece.box, su.box, remainders);
                        for (const auto& rem : remainders) {
                            next.push_back({rem, piece.initialized});
                        }
                        next.push_back({intersect(piece.box, su.box), true});
                    }
                    pieces = std::move(next);
                }
                cursor = endCursor;
            }
            if (safeToAlias && anyInitialized) {
                eligible.push_back(index);
            }
        } else {
            return makeError(Error::InvalidArgument);
        }
    }

    const auto resourcePrecedes = [&](size_t before, size_t after) {
        for (const size_t beforeUse : uses[before]) {
            for (const size_t afterUse : uses[after]) {
                if (!precedes(beforeUse, afterUse)) { return false; }
            }
        }
        return true;
    };
    std::sort(eligible.begin(), eligible.end(), [&](size_t left, size_t right) {
        const auto& before = candidates[left];
        const auto& after = candidates[right];
        if (before.sizeBytes != after.sizeBytes) { return before.sizeBytes > after.sizeBytes; }
        if (before.name != after.name) { return before.name < after.name; }
        return before.resource < after.resource;
    });

    std::vector<std::vector<size_t>> slotCandidates;
    for (const size_t index : eligible) {
        const auto& candidate = candidates[index];
        size_t bestSlot = kNoGraphResourceAliasSlot;
        uint64_t bestWaste = std::numeric_limits<uint64_t>::max();
        for (size_t slotIndex = 0; slotIndex < result.slots.size(); ++slotIndex) {
            const auto& slot = result.slots[slotIndex];
            if ((slot.memoryTypeBits & candidate.memoryTypeBits) == 0) { continue; }
            const bool compatible = std::all_of(slotCandidates[slotIndex].begin(), slotCandidates[slotIndex].end(),
                [&](size_t member) { return resourcePrecedes(member, index) || resourcePrecedes(index, member); });
            if (!compatible) { continue; }
            const uint64_t waste = std::max(slot.sizeBytes, candidate.sizeBytes) - candidate.sizeBytes;
            if (bestSlot == kNoGraphResourceAliasSlot || waste < bestWaste) {
                bestSlot = slotIndex;
                bestWaste = waste;
            }
        }
        if (bestSlot == kNoGraphResourceAliasSlot) {
            bestSlot = result.slots.size();
            result.slots.push_back({.sizeBytes = candidate.sizeBytes,
                .alignment = candidate.alignment, .memoryTypeBits = candidate.memoryTypeBits});
            slotCandidates.emplace_back();
        } else {
            auto& slot = result.slots[bestSlot];
            slot.sizeBytes = std::max(slot.sizeBytes, candidate.sizeBytes);
            slot.alignment = std::max(slot.alignment, candidate.alignment);
            slot.memoryTypeBits &= candidate.memoryTypeBits;
        }
        result.resourceSlots[index] = bestSlot;
        slotCandidates[bestSlot].push_back(index);
    }

    for (size_t slotIndex = 0; slotIndex < slotCandidates.size(); ++slotIndex) {
        auto& members = slotCandidates[slotIndex];
        // Every pair was checked above, so this is a strict total order within
        // the slot, even when separate slots contain concurrent branches.
        std::sort(members.begin(), members.end(), resourcePrecedes);
        auto& slot = result.slots[slotIndex];
        for (const size_t member : members) { slot.resources.push_back(candidates[member].resource); }
        for (size_t member = 1; member < members.size(); ++member) {
            const size_t before = members[member - 1];
            const size_t after = members[member];
            GraphResourceAliasHandoff handoff{
                .beforeResource = candidates[before].resource,
                .afterResource = candidates[after].resource,
            };
            for (const size_t beforeUse : uses[before]) {
                const bool maximal = std::none_of(uses[before].begin(), uses[before].end(),
                    [&](size_t other) { return precedes(beforeUse, other); });
                if (maximal) { handoff.predecessors.push_back(beforeUse); }
            }
            for (const size_t afterUse : uses[after]) {
                const bool minimal = std::none_of(uses[after].begin(), uses[after].end(),
                    [&](size_t other) { return precedes(other, afterUse); });
                if (minimal) { handoff.activationPasses.push_back(afterUse); }
            }
            std::sort(handoff.predecessors.begin(), handoff.predecessors.end());
            std::sort(handoff.activationPasses.begin(), handoff.activationPasses.end());
            handoff.activationPass = handoff.activationPasses.front();
            result.handoffs.push_back(std::move(handoff));
        }
    }
    if (!result.handoffs.empty()) { result.safetyDependencies = std::move(semanticEdges); }
    return result;
}

} // namespace metallic::render::detail
