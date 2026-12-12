#pragma once

#include "Runtime/Scene/AdaptivePositionEncoding.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace metallic::tests::positions {

using Position = std::array<float, 3>;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Position) == 12 && std::numeric_limits<float>::is_iec559);

struct Cluster
{
    uint64_t              id, space;
    uint32_t              lod;
    std::vector<Position> positions;
    std::vector<uint32_t> indices;
};

// ExportAdaptivePositionFixture.py writes one POS8DOM1 file. Keep borrowed
// spans out of the owning vector until the last reallocation has finished.
inline std::vector<Cluster> readClusters(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if(!file) {
        throw std::runtime_error("Cannot open position fixture: " + path.string());
    }
    const std::streamoff fileSize = file.tellg();
    if(fileSize < 16) {
        throw std::runtime_error("Missing position fixture header");
    }
    file.seekg(0);
    const auto read = [&](void* data, size_t bytes) {
        if(!file.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error("Truncated position fixture: " + path.string());
        }
    };
    char     magic[8];
    uint64_t count;
    read(magic, 8);
    read(&count, 8);
    // Per cluster: 28-byte directory, at least one position and one triangle.
    if(std::memcmp(magic, "POS8DOM1", 8) || !count || count > 1'000'000 || count > uint64_t(fileSize - 16) / (28 + 12 + 12)) {
        throw std::runtime_error("Invalid position fixture header or cluster count");
    }
    std::vector<Cluster> result(static_cast<size_t>(count));
    for(auto& cluster : result) {
        uint32_t vertices, indices;
        read(&cluster.id, 8);
        read(&cluster.space, 8);
        read(&cluster.lod, 4);
        read(&vertices, 4);
        read(&indices, 4);
        // Same cluster limits as the v9 stream used by the exporter.
        if(!vertices || vertices > 128 || !indices || indices > 3 * 128 || indices % 3) {
            throw std::runtime_error("Invalid cluster geometry counts for " + std::to_string(cluster.id));
        }
        cluster.positions.resize(vertices);
        cluster.indices.resize(indices);
        read(cluster.positions.data(), vertices * sizeof(Position));
        read(cluster.indices.data(), indices * sizeof(uint32_t));
    }
    if(file.tellg() != fileSize) {
        throw std::runtime_error("Unexpected position fixture suffix");
    }
    return result;
}

inline std::vector<scene::PositionEncodingClusterInput> inputs(const std::vector<Cluster>& clusters)
{
    std::vector<scene::PositionEncodingClusterInput> views;
    views.reserve(clusters.size());
    for(const auto& c : clusters) {
        views.push_back({c.id, c.space, c.lod, c.positions, c.indices});
    }
    return views;
}

// The perimeter puts literals at the first, middle and last mask words.
// The non-planar interior intentionally needs quantization.
inline Cluster makePatch(uint64_t id, uint32_t lod)
{
    Cluster            c{id, 1, lod};
    constexpr uint32_t width = 9, height = 9;
    for(uint32_t y = 0; y < height; ++y) {
        for(uint32_t x = 0; x < width; ++x) {
            const bool  edge = x == 0 || x == width - 1 || y == 0 || y == height - 1;
            const float z    = edge ? 0.01234567f : 0.01234567f + (x * y + lod) * 0.000101f;
            c.positions.push_back({float(x) * 0.125f, float(y) * 0.125f, z});
            if(x && y) {
                const uint32_t i = y * width + x;
                c.indices.insert(c.indices.end(), {i - width - 1, i - width, i, i - width - 1, i, i - 1});
            }
        }
    }
    return c;
}

// Only called for an admitted plan. Consume Z words sequentially, independently
// of the prefix popcount used by the shader.
inline std::vector<Position> decode(const scene::PositionEncodingClusterPlan& plan)
{
    std::vector<Position> result(plan.vertices.size());
    size_t                z = 0;
    for(size_t i = 0; i < result.size(); ++i) {
        const auto p = plan.vertices[i];
        if(!plan.literalMasks.empty() && (plan.literalMasks.at(i / 32) & (1u << (i % 32)))) {
            result[i] = {std::bit_cast<float>(p.low), std::bit_cast<float>(p.high), std::bit_cast<float>(plan.literalZ.at(z++))};
        } else if(!scene::unpackPosition64(p, plan.grid, result[i])) {
            throw std::runtime_error("Invalid quantized position");
        }
    }
    if(z != plan.literalZ.size()) {
        throw std::runtime_error("Unreferenced literal position");
    }
    return result;
}

}  // namespace metallic::tests::positions
