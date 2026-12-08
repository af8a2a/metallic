#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace metallic::scene {
inline constexpr uint32_t kMaxStrandSegments = 2097152u;
inline constexpr uint32_t kStrandBinaryMagic = 0x4D52474Du; // "MGRM"
inline constexpr uint32_t kStrandBinaryVersion = 1u;
inline constexpr uint32_t kStrandBinaryVersionV2 = 2u;
inline constexpr uint32_t kMaxStrandGuidesPerStrand = 3u;

enum StrandBinaryV2Flags : uint32_t
{
    kStrandBinaryV2FlagNone = 0u,
    kStrandBinaryV2FlagHasGuides = 1u << 0u,
    kStrandBinaryV2FlagHasScalpBindings = 1u << 1u,
    kStrandBinaryV2FlagHasPreviousPositions = 1u << 2u,
};

struct StrandPoint
{
    std::array<float, 3> position{}, previousPosition{};
    float radius = 0;
};
struct NativeStrand
{
    uint32_t id = 0, material = 0;
    float opacity = 1;
    std::array<float, 3> normal{0, 0, 1};
    std::vector<StrandPoint> points;
};
struct StrandGuide
{
    uint32_t id = 0;
    std::array<float, 3> rootNormal{0.0f, 0.0f, 1.0f};
    std::vector<StrandPoint> points;
};
struct StrandGuideBinding
{
    std::array<uint32_t, kMaxStrandGuidesPerStrand> guideIndices{0u, 0u, 0u};
    std::array<float, kMaxStrandGuidesPerStrand> guideWeights{1.0f, 0.0f, 0.0f};
    float clumpWeight = 0.0f;
    float frizzAmplitude = 0.0f;
    float curlAmplitude = 0.0f;
    float curlFrequency = 0.0f;
};
struct StrandScalpBinding
{
    static constexpr uint32_t kInvalidTriangle = 0xFFFFFFFFu;
    uint32_t triangleIndex = kInvalidTriangle;
    std::array<float, 2> barycentricUV{0.0f, 0.0f};
    float rootOffset = 0.0f;
    std::array<float, 3> restPosition{0.0f, 0.0f, 0.0f};
    std::array<float, 3> restNormal{0.0f, 1.0f, 0.0f};
    std::array<float, 3> restTangent{1.0f, 0.0f, 0.0f};

    bool bound() const { return triangleIndex != kInvalidTriangle; }
};
struct StrandAsset
{
    std::filesystem::path materialRoot;
    std::vector<std::string> materials;
    std::vector<NativeStrand> strands;
    uint32_t segmentCount = 0;
    uint32_t binaryVersion = kStrandBinaryVersion;

    // .mgrm v2 dual-layer guide & scalp binding metadata (optional; empty for v1 assets).
    std::vector<StrandGuide> guides;
    uint32_t guideSegmentCount = 0;
    std::vector<StrandGuideBinding> guideBindings;
    std::vector<StrandScalpBinding> scalpBindings;
    std::vector<StrandScalpBinding> guideScalpBindings;

    bool hasGuides() const
    {
        return !guides.empty() && guideBindings.size() == strands.size();
    }
    bool hasScalpBindings() const
    {
        return !scalpBindings.empty() && scalpBindings.size() == strands.size();
    }
};
// Transactional load supporting inline JSON strands and compact binary groom sidecars ("binaryData", .mgrm v1 & v2).
// Stable authored IDs survive file ordering, deformation, and LOD.
bool loadStrandAsset(const std::filesystem::path& path, StrandAsset& output, std::string& error);
// Writes a compact .mgrm v2 binary sidecar (Render strands + optional Guides/Bindings/ScalpBindings/PreviousPositions).
bool saveStrandAssetBinaryV2(const std::filesystem::path& mgrmPath, const StrandAsset& asset, std::string& error);
// Writes a .strands.json v1 manifest paired with a sibling .mgrm v2 binary sidecar.
bool saveStrandAsset(const std::filesystem::path& strandsJsonPath, const StrandAsset& asset, std::string& error);
} // namespace metallic::scene
