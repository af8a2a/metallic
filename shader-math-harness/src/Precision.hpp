#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace precision
{
template<typename T>
using Result = std::expected<T, std::string>;

struct Sample
{
    float input;
    double reference;
};

struct TestCase
{
    std::string title;
    std::filesystem::path shaderPath;
    std::string shader;
    std::string referenceDescription;
    std::vector<Sample> samples;
};

struct GpuRow
{
    float input;
    float baseline;
    float candidate;
};

struct Measurement
{
    std::string adapter;
    std::string compiler;
    std::vector<GpuRow> rows;
};

struct Metrics
{
    double rmse = 0;
    double p95 = 0;
    double maximum = 0;
    uint32_t maxUlp = 0;
    size_t nonfinite = 0;
};

enum Outcome { Gain, Loss, Tie, BothInvalid, OutcomeCount };

struct Example
{
    size_t index;
    double magnitude;
};

struct Analysis
{
    Metrics baseline;
    Metrics candidate;
    size_t pairedFinite = 0;
    std::array<size_t, OutcomeCount> counts{};
    // Null denotes zero, otherwise the key is the lowest binary exponent in the band.
    std::map<std::optional<int>, std::array<size_t, OutcomeCount>> byExponent;
    std::array<std::vector<Example>, OutcomeCount> examples;
};

inline std::string pathText(const std::filesystem::path& path)
{
    auto utf8 = path.u8string();
    return {utf8.begin(), utf8.end()};
}

Result<Measurement> measure(const TestCase& test);
Analysis analyze(const TestCase& test, const Measurement& gpu);
Result<void> writeReport(const std::filesystem::path& path, const TestCase& test,
                         const Measurement& gpu, const Analysis& analysis);
}
