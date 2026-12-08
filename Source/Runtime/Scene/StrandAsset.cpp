#include "StrandAsset.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <json.hpp>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace metallic::scene {
namespace {
struct BinaryGroomHeaderV1
{
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t strandCount = 0;
    uint32_t pointCount = 0;
};
struct BinaryGroomHeaderV2
{
    uint32_t magic = kStrandBinaryMagic;
    uint32_t version = kStrandBinaryVersionV2;
    uint32_t strandCount = 0;
    uint32_t pointCount = 0;
    uint32_t guideCount = 0;
    uint32_t guidePointCount = 0;
    uint32_t flags = kStrandBinaryV2FlagNone;
    uint32_t reserved0 = 0;
    uint32_t reserved[4]{0, 0, 0, 0};
};
struct BinaryStrandRecord
{
    uint32_t id = 0;
    uint32_t material = 0;
    float opacity = 1.0f;
    float normal[3]{0.0f, 0.0f, 1.0f};
    uint32_t pointOffset = 0;
    uint32_t pointCount = 0;
};
struct BinaryStrandPoint
{
    float position[3]{0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
};
struct BinaryGuideRecord
{
    uint32_t id = 0;
    float rootNormal[3]{0.0f, 0.0f, 1.0f};
    uint32_t pointOffset = 0;
    uint32_t pointCount = 0;
};
struct BinaryGuideBindingRecord
{
    uint32_t guideIndices[kMaxStrandGuidesPerStrand]{0u, 0u, 0u};
    float guideWeights[kMaxStrandGuidesPerStrand]{1.0f, 0.0f, 0.0f};
    float clumpWeight = 0.0f;
    float frizzAmplitude = 0.0f;
    float curlAmplitude = 0.0f;
    float curlFrequency = 0.0f;
};
struct BinaryScalpBindingRecord
{
    uint32_t triangleIndex = StrandScalpBinding::kInvalidTriangle;
    float barycentricUV[2]{0.0f, 0.0f};
    float rootOffset = 0.0f;
    float restPosition[3]{0.0f, 0.0f, 0.0f};
    float restNormal[3]{0.0f, 1.0f, 0.0f};
    float restTangent[3]{1.0f, 0.0f, 0.0f};
};
static_assert(sizeof(BinaryGroomHeaderV1) == 16);
static_assert(sizeof(BinaryGroomHeaderV2) == 48);
static_assert(sizeof(BinaryStrandRecord) == 32);
static_assert(sizeof(BinaryStrandPoint) == 16);
static_assert(sizeof(BinaryGuideRecord) == 24);
static_assert(sizeof(BinaryGuideBindingRecord) == 40);
static_assert(sizeof(BinaryScalpBindingRecord) == 52);

void require(bool valid, const char* reason)
{
    if (!valid) {
        throw std::runtime_error(reason);
    }
}

void validateAndNormalizeVector(std::array<float, 3>& v, const char* errLabel)
{
    float lenSq = 0.0f;
    for (float c : v) {
        require(std::isfinite(c), errLabel);
        lenSq += c * c;
    }
    require(std::isfinite(lenSq) && lenSq > 1e-12f, errLabel);
    const float invLen = 1.0f / std::sqrt(lenSq);
    for (float& c : v) {
        c *= invLen;
    }
}

void validateAndNormalizeNormal(std::array<float, 3>& normal)
{
    validateAndNormalizeVector(normal, "Invalid/degenerate strand normal");
}

void validateScalpBinding(StrandScalpBinding& binding)
{
    if (!binding.bound()) {
        return;
    }
    require(std::isfinite(binding.barycentricUV[0]) && std::isfinite(binding.barycentricUV[1]),
            "Nonfinite scalp barycentric UV");
    require(binding.barycentricUV[0] >= -1e-4f && binding.barycentricUV[1] >= -1e-4f &&
                (binding.barycentricUV[0] + binding.barycentricUV[1]) <= 1.0002f,
            "Out-of-range scalp barycentric UV");
    require(std::isfinite(binding.rootOffset), "Nonfinite scalp rootOffset");
    for (float c : binding.restPosition) {
        require(std::isfinite(c), "Nonfinite scalp restPosition");
    }
    validateAndNormalizeVector(binding.restNormal, "Invalid scalp restNormal");
    validateAndNormalizeVector(binding.restTangent, "Invalid scalp restTangent");
}

void validateGuideBinding(const StrandGuideBinding& binding, uint32_t guideCount)
{
    require(guideCount > 0u, "Guide binding requires at least one guide");
    float weightSum = 0.0f;
    for (uint32_t k = 0; k < kMaxStrandGuidesPerStrand; ++k) {
        require(binding.guideIndices[k] < guideCount, "Guide binding index out of range");
        require(std::isfinite(binding.guideWeights[k]) && binding.guideWeights[k] >= 0.0f,
                "Invalid guide binding weight");
        weightSum += binding.guideWeights[k];
    }
    require(std::isfinite(weightSum) && std::abs(weightSum - 1.0f) <= 1e-3f,
            "Guide binding weights must sum to 1");
    require(std::isfinite(binding.clumpWeight) && binding.clumpWeight >= 0.0f && binding.clumpWeight <= 1.0f,
            "Invalid guide binding clumpWeight");
    require(std::isfinite(binding.frizzAmplitude) && binding.frizzAmplitude >= 0.0f,
            "Invalid guide binding frizzAmplitude");
    require(std::isfinite(binding.curlAmplitude) && binding.curlAmplitude >= 0.0f,
            "Invalid guide binding curlAmplitude");
    require(std::isfinite(binding.curlFrequency) && binding.curlFrequency >= 0.0f,
            "Invalid guide binding curlFrequency");
}

void decodeRenderStrands(
    const std::vector<BinaryStrandRecord>& records,
    const std::vector<BinaryStrandPoint>& points,
    const std::vector<std::array<float, 3>>* previousPositions,
    StrandAsset& candidate)
{
    std::unordered_set<uint32_t> ids;
    ids.reserve(records.size());
    candidate.strands.reserve(records.size());
    for (const auto& rec : records) {
        require(rec.id < UINT32_MAX && ids.insert(rec.id).second, "Invalid/duplicate strand identity");
        require(rec.material < candidate.materials.size(), "Invalid strand material index");
        require(std::isfinite(rec.opacity) && rec.opacity >= 0.0f && rec.opacity <= 1.0f, "Invalid strand opacity");
        require(rec.pointCount >= 2u, "Strand needs at least two control points");
        require(uint64_t(rec.pointOffset) + uint64_t(rec.pointCount) <= points.size(),
                "Binary strand point range out of bounds");

        NativeStrand strand;
        strand.id = rec.id;
        strand.material = rec.material;
        strand.opacity = rec.opacity;
        strand.normal = {rec.normal[0], rec.normal[1], rec.normal[2]};
        validateAndNormalizeNormal(strand.normal);
        strand.points.reserve(rec.pointCount);

        for (uint32_t i = 0; i < rec.pointCount; ++i) {
            const uint32_t ptIdx = rec.pointOffset + i;
            const auto& pt = points[ptIdx];
            require(std::isfinite(pt.radius) && pt.radius > 0.0f, "Strand radius must be positive and finite");
            const std::array<float, 3> p{pt.position[0], pt.position[1], pt.position[2]};
            const std::array<float, 3> prev = previousPositions != nullptr ? (*previousPositions)[ptIdx] : p;
            for (size_t c = 0; c < 3u; ++c) {
                require(std::isfinite(p[c]) && std::isfinite(prev[c]), "Nonfinite strand position");
            }
            if (!strand.points.empty()) {
                float lenSq = 0.0f;
                float prevLenSq = 0.0f;
                for (size_t c = 0; c < 3u; ++c) {
                    const float d = p[c] - strand.points.back().position[c];
                    lenSq += d * d;
                    const float pd = prev[c] - strand.points.back().previousPosition[c];
                    prevLenSq += pd * pd;
                }
                require(std::isfinite(lenSq) && std::isfinite(prevLenSq) && lenSq > 1e-14f && prevLenSq > 1e-14f,
                        "Degenerate/overflowing strand segment");
                require(++candidate.segmentCount <= kMaxStrandSegments,
                        "Native strand backend capacity exceeded");
            }
            strand.points.push_back({p, prev, pt.radius});
        }
        candidate.strands.push_back(std::move(strand));
    }
}

void loadBinaryStrandsV1(std::ifstream& bin, uint64_t totalBytes, const BinaryGroomHeaderV1& header, StrandAsset& candidate)
{
    require(header.strandCount > 0 && header.pointCount >= 2, "Empty binary groom");
    require(header.pointCount <= kMaxStrandSegments + header.strandCount, "Binary groom exceeds point budget");

    const uint64_t expectedBytes = sizeof(BinaryGroomHeaderV1) +
        uint64_t(header.strandCount) * sizeof(BinaryStrandRecord) +
        uint64_t(header.pointCount) * sizeof(BinaryStrandPoint);
    require(totalBytes == expectedBytes, "Binary groom v1 size mismatch");

    std::vector<BinaryStrandRecord> records(header.strandCount);
    std::vector<BinaryStrandPoint> points(header.pointCount);
    bin.read(reinterpret_cast<char*>(records.data()), std::streamsize(records.size() * sizeof(BinaryStrandRecord)));
    bin.read(reinterpret_cast<char*>(points.data()), std::streamsize(points.size() * sizeof(BinaryStrandPoint)));
    require(bin.good(), "Failed reading binary groom v1 payload");

    candidate.binaryVersion = kStrandBinaryVersion;
    decodeRenderStrands(records, points, nullptr, candidate);
}

void loadBinaryStrandsV2(std::ifstream& bin, uint64_t totalBytes, StrandAsset& candidate)
{
    require(totalBytes >= sizeof(BinaryGroomHeaderV2), "Truncated binary groom v2 header");
    bin.seekg(0, std::ios::beg);
    BinaryGroomHeaderV2 header{};
    bin.read(reinterpret_cast<char*>(&header), sizeof(header));
    require(bin.good(), "Failed reading binary groom v2 header");
    require(header.magic == kStrandBinaryMagic && header.version == kStrandBinaryVersionV2,
            "Invalid binary groom v2 header");
    require(header.strandCount > 0 && header.pointCount >= 2, "Empty binary groom v2");
    require(header.pointCount <= kMaxStrandSegments + header.strandCount, "Binary groom v2 exceeds point budget");

    const uint32_t knownFlags =
        kStrandBinaryV2FlagHasGuides | kStrandBinaryV2FlagHasScalpBindings | kStrandBinaryV2FlagHasPreviousPositions;
    require((header.flags & ~knownFlags) == 0u, "Unsupported binary groom v2 flags");

    const bool hasGuides = (header.flags & kStrandBinaryV2FlagHasGuides) != 0u;
    const bool hasScalp = (header.flags & kStrandBinaryV2FlagHasScalpBindings) != 0u;
    const bool hasPrev = (header.flags & kStrandBinaryV2FlagHasPreviousPositions) != 0u;

    if (hasGuides) {
        require(header.guideCount > 0u && header.guidePointCount >= 2u, "Binary groom v2 guide flag set with empty guides");
        require(header.guidePointCount <= kMaxStrandSegments + header.guideCount, "Binary groom v2 guide point budget exceeded");
    }
    else {
        require(header.guideCount == 0u && header.guidePointCount == 0u, "Unexpected guide counts without HasGuides flag");
    }

    uint64_t expectedBytes = sizeof(BinaryGroomHeaderV2) +
        uint64_t(header.strandCount) * sizeof(BinaryStrandRecord) +
        uint64_t(header.pointCount) * sizeof(BinaryStrandPoint);
    if (hasPrev) {
        expectedBytes += uint64_t(header.pointCount) * sizeof(std::array<float, 3>);
    }
    if (hasGuides) {
        expectedBytes += uint64_t(header.guideCount) * sizeof(BinaryGuideRecord);
        expectedBytes += uint64_t(header.guidePointCount) * sizeof(BinaryStrandPoint);
        expectedBytes += uint64_t(header.strandCount) * sizeof(BinaryGuideBindingRecord);
    }
    if (hasScalp) {
        expectedBytes += uint64_t(header.strandCount) * sizeof(BinaryScalpBindingRecord);
        if (hasGuides) {
            expectedBytes += uint64_t(header.guideCount) * sizeof(BinaryScalpBindingRecord);
        }
    }
    require(totalBytes == expectedBytes, "Binary groom v2 size mismatch");

    std::vector<BinaryStrandRecord> records(header.strandCount);
    std::vector<BinaryStrandPoint> points(header.pointCount);
    bin.read(reinterpret_cast<char*>(records.data()), std::streamsize(records.size() * sizeof(BinaryStrandRecord)));
    bin.read(reinterpret_cast<char*>(points.data()), std::streamsize(points.size() * sizeof(BinaryStrandPoint)));
    require(bin.good(), "Failed reading binary groom v2 render payload");

    std::vector<std::array<float, 3>> prevPositions;
    if (hasPrev) {
        prevPositions.resize(header.pointCount);
        bin.read(reinterpret_cast<char*>(prevPositions.data()),
                 std::streamsize(prevPositions.size() * sizeof(std::array<float, 3>)));
        require(bin.good(), "Failed reading binary groom v2 previous positions");
    }

    candidate.binaryVersion = kStrandBinaryVersionV2;
    decodeRenderStrands(records, points, hasPrev ? &prevPositions : nullptr, candidate);

    if (hasGuides) {
        std::vector<BinaryGuideRecord> guideRecs(header.guideCount);
        std::vector<BinaryStrandPoint> guidePts(header.guidePointCount);
        std::vector<BinaryGuideBindingRecord> bindRecs(header.strandCount);
        bin.read(reinterpret_cast<char*>(guideRecs.data()),
                 std::streamsize(guideRecs.size() * sizeof(BinaryGuideRecord)));
        bin.read(reinterpret_cast<char*>(guidePts.data()),
                 std::streamsize(guidePts.size() * sizeof(BinaryStrandPoint)));
        bin.read(reinterpret_cast<char*>(bindRecs.data()),
                 std::streamsize(bindRecs.size() * sizeof(BinaryGuideBindingRecord)));
        require(bin.good(), "Failed reading binary groom v2 guide payload");

        std::unordered_set<uint32_t> guideIds;
        guideIds.reserve(header.guideCount);
        candidate.guides.reserve(header.guideCount);
        for (const auto& rec : guideRecs) {
            require(rec.id < UINT32_MAX && guideIds.insert(rec.id).second, "Invalid/duplicate guide identity");
            require(rec.pointCount >= 2u, "Guide needs at least two control points");
            require(uint64_t(rec.pointOffset) + uint64_t(rec.pointCount) <= guidePts.size(),
                    "Binary guide point range out of bounds");
            StrandGuide guide;
            guide.id = rec.id;
            guide.rootNormal = {rec.rootNormal[0], rec.rootNormal[1], rec.rootNormal[2]};
            validateAndNormalizeNormal(guide.rootNormal);
            guide.points.reserve(rec.pointCount);
            for (uint32_t i = 0; i < rec.pointCount; ++i) {
                const auto& pt = guidePts[rec.pointOffset + i];
                require(std::isfinite(pt.radius) && pt.radius > 0.0f, "Guide radius must be positive and finite");
                const std::array<float, 3> p{pt.position[0], pt.position[1], pt.position[2]};
                for (float c : p) {
                    require(std::isfinite(c), "Nonfinite guide position");
                }
                if (!guide.points.empty()) {
                    float lenSq = 0.0f;
                    for (size_t c = 0; c < 3u; ++c) {
                        const float d = p[c] - guide.points.back().position[c];
                        lenSq += d * d;
                    }
                    require(std::isfinite(lenSq) && lenSq > 1e-14f, "Degenerate/overflowing guide segment");
                    require(++candidate.guideSegmentCount <= kMaxStrandSegments, "Guide segment budget exceeded");
                }
                guide.points.push_back({p, p, pt.radius});
            }
            candidate.guides.push_back(std::move(guide));
        }

        candidate.guideBindings.reserve(header.strandCount);
        for (const auto& rec : bindRecs) {
            StrandGuideBinding binding;
            for (uint32_t k = 0; k < kMaxStrandGuidesPerStrand; ++k) {
                binding.guideIndices[k] = rec.guideIndices[k];
                binding.guideWeights[k] = rec.guideWeights[k];
            }
            binding.clumpWeight = rec.clumpWeight;
            binding.frizzAmplitude = rec.frizzAmplitude;
            binding.curlAmplitude = rec.curlAmplitude;
            binding.curlFrequency = rec.curlFrequency;
            validateGuideBinding(binding, header.guideCount);
            candidate.guideBindings.push_back(binding);
        }
    }

    if (hasScalp) {
        auto decodeScalpList = [&](uint32_t count, std::vector<StrandScalpBinding>& outList) {
            std::vector<BinaryScalpBindingRecord> raw(count);
            bin.read(reinterpret_cast<char*>(raw.data()),
                     std::streamsize(raw.size() * sizeof(BinaryScalpBindingRecord)));
            require(bin.good(), "Failed reading binary groom v2 scalp bindings");
            outList.reserve(count);
            for (const auto& rec : raw) {
                StrandScalpBinding b;
                b.triangleIndex = rec.triangleIndex;
                b.barycentricUV = {rec.barycentricUV[0], rec.barycentricUV[1]};
                b.rootOffset = rec.rootOffset;
                b.restPosition = {rec.restPosition[0], rec.restPosition[1], rec.restPosition[2]};
                b.restNormal = {rec.restNormal[0], rec.restNormal[1], rec.restNormal[2]};
                b.restTangent = {rec.restTangent[0], rec.restTangent[1], rec.restTangent[2]};
                validateScalpBinding(b);
                outList.push_back(b);
            }
        };
        decodeScalpList(header.strandCount, candidate.scalpBindings);
        if (hasGuides) {
            decodeScalpList(header.guideCount, candidate.guideScalpBindings);
        }
    }
}

void loadBinaryStrands(const std::filesystem::path& binPath, StrandAsset& candidate)
{
    std::ifstream bin(binPath, std::ios::binary | std::ios::ate);
    require(bin.good(), "Unable to open binary groom sidecar");
    const std::streamoff totalBytes = bin.tellg();
    require(totalBytes >= static_cast<std::streamoff>(sizeof(BinaryGroomHeaderV1)), "Truncated binary groom header");
    bin.seekg(0, std::ios::beg);

    BinaryGroomHeaderV1 header{};
    bin.read(reinterpret_cast<char*>(&header), sizeof(header));
    require(bin.good(), "Failed reading binary groom header");
    require(header.magic == kStrandBinaryMagic, "Invalid binary groom magic");

    if (header.version == kStrandBinaryVersion) {
        loadBinaryStrandsV1(bin, uint64_t(totalBytes), header, candidate);
    }
    else if (header.version == kStrandBinaryVersionV2) {
        loadBinaryStrandsV2(bin, uint64_t(totalBytes), candidate);
    }
    else {
        require(false, "Unsupported binary groom version");
    }
}

void sortStrandsPreservingBindings(StrandAsset& asset)
{
    const size_t n = asset.strands.size();
    bool sorted = true;
    for (size_t i = 1; i < n; ++i) {
        if (asset.strands[i - 1].id > asset.strands[i].id) {
            sorted = false;
            break;
        }
    }
    if (sorted) {
        return;
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return asset.strands[a].id < asset.strands[b].id;
    });

    std::vector<NativeStrand> sortedStrands;
    sortedStrands.reserve(n);
    for (size_t idx : order) {
        sortedStrands.push_back(std::move(asset.strands[idx]));
    }
    asset.strands = std::move(sortedStrands);

    if (asset.guideBindings.size() == n) {
        std::vector<StrandGuideBinding> sortedBindings;
        sortedBindings.reserve(n);
        for (size_t idx : order) {
            sortedBindings.push_back(asset.guideBindings[idx]);
        }
        asset.guideBindings = std::move(sortedBindings);
    }
    if (asset.scalpBindings.size() == n) {
        std::vector<StrandScalpBinding> sortedScalp;
        sortedScalp.reserve(n);
        for (size_t idx : order) {
            sortedScalp.push_back(asset.scalpBindings[idx]);
        }
        asset.scalpBindings = std::move(sortedScalp);
    }
}
} // namespace

bool loadStrandAsset(const std::filesystem::path& path, StrandAsset& output, std::string& error)
{
    try {
        std::ifstream stream(path);
        const auto json = nlohmann::json::parse(stream);
        require(json.at("version") == 1, "Unsupported strand version");
        StrandAsset candidate;
        candidate.materialRoot =
            std::filesystem::absolute(path.parent_path() / json.at("materialRoot").get<std::string>());
        candidate.materials = json.at("materials").get<std::vector<std::string>>();
        require(!candidate.materials.empty() && candidate.materials.size() <= 64, "Strand material capacity is 1..64");

        if (json.contains("binaryData")) {
            require(json.at("binaryData").is_string(), "binaryData must be a relative path string");
            const auto binPath = path.parent_path() / json.at("binaryData").get<std::string>();
            loadBinaryStrands(binPath, candidate);
        }
        else {
            std::unordered_set<uint32_t> ids;
            for (const auto& value : json.at("strands")) {
                NativeStrand strand;
                require(value.at("id").is_number_integer() && value.at("material").is_number_integer(),
                        "Strand identities and material indices must be integers");
                const auto id = value.at("id").get<int64_t>();
                const auto material = value.at("material").get<int64_t>();
                require(id >= 0 && id < UINT32_MAX && ids.insert(uint32_t(id)).second, "Invalid/duplicate strand identity");
                require(material >= 0 && material < candidate.materials.size(), "Invalid strand material index");
                strand.id = uint32_t(id);
                strand.material = uint32_t(material);
                strand.opacity = value.value("opacity", 1.0f);
                require(std::isfinite(strand.opacity) && strand.opacity >= 0 && strand.opacity <= 1,
                        "Invalid strand opacity");
                strand.normal = value.value("normal", std::array<float, 3>{0, 0, 1});
                validateAndNormalizeNormal(strand.normal);
                for (const auto& point : value.at("points")) {
                    auto p = point.at("position").get<std::array<float, 3>>();
                    auto previous = point.value("previousPosition", p);
                    const float radius = point.at("radius").get<float>();
                    require(std::isfinite(radius) && radius > 0, "Strand radius must be positive and finite");
                    for (size_t i = 0; i < 3; ++i) {
                        require(std::isfinite(p[i]) && std::isfinite(previous[i]), "Nonfinite strand position");
                    }
                    if (!strand.points.empty()) {
                        float length = 0, previousLength = 0;
                        for (size_t i = 0; i < 3; ++i) {
                            const float d = p[i] - strand.points.back().position[i];
                            length += d * d;
                            const float old = previous[i] - strand.points.back().previousPosition[i];
                            previousLength += old * old;
                        }
                        require(std::isfinite(length) && std::isfinite(previousLength) && length > 1e-14f &&
                                    previousLength > 1e-14f,
                                "Degenerate/overflowing strand segment");
                        require(++candidate.segmentCount <= kMaxStrandSegments,
                                "Native strand backend capacity exceeded");
                    }
                    strand.points.push_back({p, previous, radius});
                }
                require(strand.points.size() >= 2, "Strand needs at least two control points");
                candidate.strands.push_back(std::move(strand));
            }
        }
        require(!candidate.strands.empty(), "Empty strand asset");
        sortStrandsPreservingBindings(candidate);
        output = std::move(candidate);
        error.clear();
        return true;
    }
    catch (const std::exception& exception) {
        error = "Strand asset: " + std::string(exception.what());
        return false;
    }
}

bool saveStrandAssetBinaryV2(const std::filesystem::path& mgrmPath, const StrandAsset& asset, std::string& error)
{
    try {
        require(!asset.materials.empty() && asset.materials.size() <= 64u, "Strand material capacity is 1..64");
        require(!asset.strands.empty(), "Cannot save empty strand asset");

        StrandAsset normalized = asset;
        sortStrandsPreservingBindings(normalized);

        const bool hasGuides = !normalized.guides.empty();
        if (hasGuides) {
            require(normalized.guideBindings.size() == normalized.strands.size(),
                    "guideBindings size must match render strand count");
        }
        else {
            require(normalized.guideBindings.empty(), "guideBindings present without guides");
        }

        const bool hasScalp = !normalized.scalpBindings.empty();
        if (hasScalp) {
            require(normalized.scalpBindings.size() == normalized.strands.size(),
                    "scalpBindings size must match render strand count");
            if (hasGuides) {
                require(normalized.guideScalpBindings.size() == normalized.guides.size(),
                        "guideScalpBindings size must match guide count");
            }
        }

        std::vector<BinaryStrandRecord> strandRecs;
        std::vector<BinaryStrandPoint> strandPts;
        std::vector<std::array<float, 3>> prevPts;
        strandRecs.reserve(normalized.strands.size());

        std::unordered_set<uint32_t> strandIds;
        strandIds.reserve(normalized.strands.size());
        uint32_t totalSegments = 0u;
        bool hasAnyPreviousDelta = false;

        for (const NativeStrand& s : normalized.strands) {
            require(s.id < UINT32_MAX && strandIds.insert(s.id).second, "Invalid/duplicate strand identity");
            require(s.material < normalized.materials.size(), "Invalid strand material index");
            require(std::isfinite(s.opacity) && s.opacity >= 0.0f && s.opacity <= 1.0f, "Invalid strand opacity");
            require(s.points.size() >= 2u, "Strand needs at least two control points");

            std::array<float, 3> normal = s.normal;
            validateAndNormalizeNormal(normal);

            BinaryStrandRecord rec{};
            rec.id = s.id;
            rec.material = s.material;
            rec.opacity = s.opacity;
            rec.normal[0] = normal[0];
            rec.normal[1] = normal[1];
            rec.normal[2] = normal[2];
            rec.pointOffset = uint32_t(strandPts.size());
            rec.pointCount = uint32_t(s.points.size());

            for (size_t i = 0; i < s.points.size(); ++i) {
                const StrandPoint& pt = s.points[i];
                require(std::isfinite(pt.radius) && pt.radius > 0.0f, "Strand radius must be positive and finite");
                for (size_t c = 0; c < 3u; ++c) {
                    require(std::isfinite(pt.position[c]) && std::isfinite(pt.previousPosition[c]),
                            "Nonfinite strand position");
                    if (std::abs(pt.position[c] - pt.previousPosition[c]) > 1e-7f) {
                        hasAnyPreviousDelta = true;
                    }
                }
                if (i > 0u) {
                    float lenSq = 0.0f;
                    float prevLenSq = 0.0f;
                    for (size_t c = 0; c < 3u; ++c) {
                        const float d = pt.position[c] - s.points[i - 1].position[c];
                        lenSq += d * d;
                        const float pd = pt.previousPosition[c] - s.points[i - 1].previousPosition[c];
                        prevLenSq += pd * pd;
                    }
                    require(std::isfinite(lenSq) && std::isfinite(prevLenSq) && lenSq > 1e-14f && prevLenSq > 1e-14f,
                            "Degenerate/overflowing strand segment");
                    require(++totalSegments <= kMaxStrandSegments, "Native strand backend capacity exceeded");
                }
                BinaryStrandPoint bp{};
                bp.position[0] = pt.position[0];
                bp.position[1] = pt.position[1];
                bp.position[2] = pt.position[2];
                bp.radius = pt.radius;
                strandPts.push_back(bp);
                prevPts.push_back(pt.previousPosition);
            }
            strandRecs.push_back(rec);
        }

        std::vector<BinaryGuideRecord> guideRecs;
        std::vector<BinaryStrandPoint> guidePts;
        std::vector<BinaryGuideBindingRecord> bindRecs;
        if (hasGuides) {
            guideRecs.reserve(normalized.guides.size());
            std::unordered_set<uint32_t> guideIds;
            guideIds.reserve(normalized.guides.size());
            uint32_t totalGuideSegs = 0u;
            for (const StrandGuide& g : normalized.guides) {
                require(g.id < UINT32_MAX && guideIds.insert(g.id).second, "Invalid/duplicate guide identity");
                require(g.points.size() >= 2u, "Guide needs at least two control points");
                std::array<float, 3> rn = g.rootNormal;
                validateAndNormalizeNormal(rn);
                BinaryGuideRecord rec{};
                rec.id = g.id;
                rec.rootNormal[0] = rn[0];
                rec.rootNormal[1] = rn[1];
                rec.rootNormal[2] = rn[2];
                rec.pointOffset = uint32_t(guidePts.size());
                rec.pointCount = uint32_t(g.points.size());
                for (size_t i = 0; i < g.points.size(); ++i) {
                    const StrandPoint& pt = g.points[i];
                    require(std::isfinite(pt.radius) && pt.radius > 0.0f, "Guide radius must be positive and finite");
                    for (float c : pt.position) {
                        require(std::isfinite(c), "Nonfinite guide position");
                    }
                    if (i > 0u) {
                        float lenSq = 0.0f;
                        for (size_t c = 0; c < 3u; ++c) {
                            const float d = pt.position[c] - g.points[i - 1].position[c];
                            lenSq += d * d;
                        }
                        require(std::isfinite(lenSq) && lenSq > 1e-14f, "Degenerate/overflowing guide segment");
                        require(++totalGuideSegs <= kMaxStrandSegments, "Guide segment budget exceeded");
                    }
                    BinaryStrandPoint bp{};
                    bp.position[0] = pt.position[0];
                    bp.position[1] = pt.position[1];
                    bp.position[2] = pt.position[2];
                    bp.radius = pt.radius;
                    guidePts.push_back(bp);
                }
                guideRecs.push_back(rec);
            }

            bindRecs.reserve(normalized.guideBindings.size());
            for (const StrandGuideBinding& b : normalized.guideBindings) {
                validateGuideBinding(b, uint32_t(normalized.guides.size()));
                BinaryGuideBindingRecord rec{};
                for (uint32_t k = 0; k < kMaxStrandGuidesPerStrand; ++k) {
                    rec.guideIndices[k] = b.guideIndices[k];
                    rec.guideWeights[k] = b.guideWeights[k];
                }
                rec.clumpWeight = b.clumpWeight;
                rec.frizzAmplitude = b.frizzAmplitude;
                rec.curlAmplitude = b.curlAmplitude;
                rec.curlFrequency = b.curlFrequency;
                bindRecs.push_back(rec);
            }
        }

        auto encodeScalpList = [](const std::vector<StrandScalpBinding>& list) {
            std::vector<BinaryScalpBindingRecord> out;
            out.reserve(list.size());
            for (StrandScalpBinding b : list) {
                validateScalpBinding(b);
                BinaryScalpBindingRecord rec{};
                rec.triangleIndex = b.triangleIndex;
                rec.barycentricUV[0] = b.barycentricUV[0];
                rec.barycentricUV[1] = b.barycentricUV[1];
                rec.rootOffset = b.rootOffset;
                for (size_t c = 0; c < 3u; ++c) {
                    rec.restPosition[c] = b.restPosition[c];
                    rec.restNormal[c] = b.restNormal[c];
                    rec.restTangent[c] = b.restTangent[c];
                }
                out.push_back(rec);
            }
            return out;
        };
        std::vector<BinaryScalpBindingRecord> renderScalpRecs;
        std::vector<BinaryScalpBindingRecord> guideScalpRecs;
        if (hasScalp) {
            renderScalpRecs = encodeScalpList(normalized.scalpBindings);
            if (hasGuides) {
                guideScalpRecs = encodeScalpList(normalized.guideScalpBindings);
            }
        }

        BinaryGroomHeaderV2 header{};
        header.magic = kStrandBinaryMagic;
        header.version = kStrandBinaryVersionV2;
        header.strandCount = uint32_t(strandRecs.size());
        header.pointCount = uint32_t(strandPts.size());
        header.guideCount = uint32_t(guideRecs.size());
        header.guidePointCount = uint32_t(guidePts.size());
        header.flags = kStrandBinaryV2FlagNone;
        if (hasGuides) { header.flags |= kStrandBinaryV2FlagHasGuides; }
        if (hasScalp) { header.flags |= kStrandBinaryV2FlagHasScalpBindings; }
        if (hasAnyPreviousDelta) { header.flags |= kStrandBinaryV2FlagHasPreviousPositions; }

        if (mgrmPath.has_parent_path()) {
            std::filesystem::create_directories(mgrmPath.parent_path());
        }
        std::ofstream out(mgrmPath, std::ios::binary | std::ios::trunc);
        require(out.good(), "Unable to open output .mgrm v2 file for writing");

        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        out.write(reinterpret_cast<const char*>(strandRecs.data()),
                  std::streamsize(strandRecs.size() * sizeof(BinaryStrandRecord)));
        out.write(reinterpret_cast<const char*>(strandPts.data()),
                  std::streamsize(strandPts.size() * sizeof(BinaryStrandPoint)));
        if (hasAnyPreviousDelta) {
            out.write(reinterpret_cast<const char*>(prevPts.data()),
                      std::streamsize(prevPts.size() * sizeof(std::array<float, 3>)));
        }
        if (hasGuides) {
            out.write(reinterpret_cast<const char*>(guideRecs.data()),
                      std::streamsize(guideRecs.size() * sizeof(BinaryGuideRecord)));
            out.write(reinterpret_cast<const char*>(guidePts.data()),
                      std::streamsize(guidePts.size() * sizeof(BinaryStrandPoint)));
            out.write(reinterpret_cast<const char*>(bindRecs.data()),
                      std::streamsize(bindRecs.size() * sizeof(BinaryGuideBindingRecord)));
        }
        if (hasScalp) {
            out.write(reinterpret_cast<const char*>(renderScalpRecs.data()),
                      std::streamsize(renderScalpRecs.size() * sizeof(BinaryScalpBindingRecord)));
            if (hasGuides) {
                out.write(reinterpret_cast<const char*>(guideScalpRecs.data()),
                          std::streamsize(guideScalpRecs.size() * sizeof(BinaryScalpBindingRecord)));
            }
        }
        require(out.good(), "Failed writing .mgrm v2 binary payload");
        error.clear();
        return true;
    }
    catch (const std::exception& exception) {
        error = "Save strand binary v2: " + std::string(exception.what());
        return false;
    }
}

bool saveStrandAsset(const std::filesystem::path& strandsJsonPath, const StrandAsset& asset, std::string& error)
{
    try {
        require(!strandsJsonPath.empty(), "Empty strandsJsonPath");
        const auto absJson = std::filesystem::absolute(strandsJsonPath);
        const auto parentDir = absJson.parent_path();
        if (!parentDir.empty()) {
            std::filesystem::create_directories(parentDir);
        }

        std::string stem = absJson.filename().string();
        constexpr std::string_view kSuffix = ".strands.json";
        if (stem.size() > kSuffix.size() &&
            stem.compare(stem.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            stem.erase(stem.size() - kSuffix.size());
        }
        else {
            stem = absJson.stem().string();
        }
        const std::string binFilename = stem + ".mgrm";
        const auto binPath = parentDir / binFilename;

        if (!saveStrandAssetBinaryV2(binPath, asset, error)) {
            return false;
        }

        std::string materialRootStr = ".";
        if (!asset.materialRoot.empty()) {
            std::error_code ec;
            const auto rel = std::filesystem::relative(asset.materialRoot, parentDir, ec);
            materialRootStr = (!ec && !rel.empty()) ? rel.generic_string() : asset.materialRoot.generic_string();
        }

        nlohmann::json manifest{
            {"version", 1},
            {"materialRoot", materialRootStr},
            {"materials", asset.materials},
            {"binaryData", binFilename},
        };
        std::ofstream jsonOut(absJson, std::ios::trunc);
        require(jsonOut.good(), "Unable to open output .strands.json manifest for writing");
        jsonOut << manifest.dump(2) << '\n';
        require(jsonOut.good(), "Failed writing .strands.json manifest");
        error.clear();
        return true;
    }
    catch (const std::exception& exception) {
        error = "Save strand asset: " + std::string(exception.what());
        return false;
    }
}
} // namespace metallic::scene
