#include "StrandAsset.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace metallic::scene {
namespace {
struct BinaryGroomHeader
{
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t strandCount = 0;
    uint32_t pointCount = 0;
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
static_assert(sizeof(BinaryGroomHeader) == 16);
static_assert(sizeof(BinaryStrandRecord) == 32);
static_assert(sizeof(BinaryStrandPoint) == 16);

void require(bool valid, const char* reason)
{
    if (!valid) {
        throw std::runtime_error(reason);
    }
}

void validateAndNormalizeNormal(std::array<float, 3>& normal)
{
    float normalLength = 0.0f;
    for (float v : normal) {
        require(std::isfinite(v), "Nonfinite strand normal");
        normalLength += v * v;
    }
    require(std::isfinite(normalLength) && normalLength > 1e-12f, "Degenerate/overflowing strand normal");
    const float invLen = 1.0f / std::sqrt(normalLength);
    for (float& v : normal) {
        v *= invLen;
    }
}

void loadBinaryStrands(const std::filesystem::path& binPath, StrandAsset& candidate)
{
    std::ifstream bin(binPath, std::ios::binary | std::ios::ate);
    require(bin.good(), "Unable to open binary groom sidecar");
    const std::streamoff totalBytes = bin.tellg();
    require(totalBytes >= static_cast<std::streamoff>(sizeof(BinaryGroomHeader)), "Truncated binary groom header");
    bin.seekg(0, std::ios::beg);

    BinaryGroomHeader header{};
    bin.read(reinterpret_cast<char*>(&header), sizeof(header));
    require(bin.good(), "Failed reading binary groom header");
    require(header.magic == kStrandBinaryMagic, "Invalid binary groom magic");
    require(header.version == kStrandBinaryVersion, "Unsupported binary groom version");
    require(header.strandCount > 0 && header.pointCount >= 2, "Empty binary groom");
    require(header.pointCount <= kMaxStrandSegments + header.strandCount, "Binary groom exceeds point budget");

    const uint64_t expectedBytes = sizeof(BinaryGroomHeader) +
        uint64_t(header.strandCount) * sizeof(BinaryStrandRecord) +
        uint64_t(header.pointCount) * sizeof(BinaryStrandPoint);
    require(uint64_t(totalBytes) == expectedBytes, "Binary groom size mismatch");

    std::vector<BinaryStrandRecord> records(header.strandCount);
    std::vector<BinaryStrandPoint> points(header.pointCount);
    bin.read(reinterpret_cast<char*>(records.data()), std::streamsize(records.size() * sizeof(BinaryStrandRecord)));
    bin.read(reinterpret_cast<char*>(points.data()), std::streamsize(points.size() * sizeof(BinaryStrandPoint)));
    require(bin.good(), "Failed reading binary groom payload");

    std::unordered_set<uint32_t> ids;
    ids.reserve(header.strandCount);
    candidate.strands.reserve(header.strandCount);
    for (const auto& rec : records) {
        require(rec.id < UINT32_MAX && ids.insert(rec.id).second, "Invalid/duplicate strand identity");
        require(rec.material < candidate.materials.size(), "Invalid strand material index");
        require(std::isfinite(rec.opacity) && rec.opacity >= 0.0f && rec.opacity <= 1.0f, "Invalid strand opacity");
        require(rec.pointCount >= 2, "Strand needs at least two control points");
        require(uint64_t(rec.pointOffset) + uint64_t(rec.pointCount) <= header.pointCount,
                "Binary strand point range out of bounds");

        NativeStrand strand;
        strand.id = rec.id;
        strand.material = rec.material;
        strand.opacity = rec.opacity;
        strand.normal = {rec.normal[0], rec.normal[1], rec.normal[2]};
        validateAndNormalizeNormal(strand.normal);
        strand.points.reserve(rec.pointCount);

        for (uint32_t i = 0; i < rec.pointCount; ++i) {
            const auto& pt = points[rec.pointOffset + i];
            require(std::isfinite(pt.radius) && pt.radius > 0.0f, "Strand radius must be positive and finite");
            const std::array<float, 3> p{pt.position[0], pt.position[1], pt.position[2]};
            for (float coord : p) {
                require(std::isfinite(coord), "Nonfinite strand position");
            }
            if (!strand.points.empty()) {
                float lenSq = 0.0f;
                for (size_t c = 0; c < 3; ++c) {
                    const float d = p[c] - strand.points.back().position[c];
                    lenSq += d * d;
                }
                require(std::isfinite(lenSq) && lenSq > 1e-14f, "Degenerate/overflowing strand segment");
                require(++candidate.segmentCount <= kMaxStrandSegments,
                        "Native strand backend capacity exceeded");
            }
            strand.points.push_back({p, p, pt.radius});
        }
        candidate.strands.push_back(std::move(strand));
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
        } else {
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
        std::ranges::sort(candidate.strands, {}, &NativeStrand::id);
        output = std::move(candidate);
        error.clear();
        return true;
    }
    catch (const std::exception& exception) {
        error = "Strand asset: " + std::string(exception.what());
        return false;
    }
}
} // namespace metallic::scene
