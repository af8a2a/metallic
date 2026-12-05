#include "Precision.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace precision
{
// Monotone binary32 rank. Both signed zeros map to zero, and adjacent
// representable numbers on either side of zero are one step apart.
static int64_t rank(float value)
{
    uint32_t bits = std::bit_cast<uint32_t>(value);
    int64_t magnitude = bits & 0x7fffffffU;
    return bits >> 31 ? -magnitude : magnitude;
}

struct Distribution
{
    std::vector<double> errors;
    uint32_t maxUlp = 0;

    void add(double error, float value, int64_t roundedReference)
    {
        errors.push_back(error);
        auto distance = static_cast<uint32_t>(std::abs(rank(value) - roundedReference));
        maxUlp = std::max(maxUlp, distance);
    }

    void finish(Metrics& metrics)
    {
        if (errors.empty())
            return;
        metrics.maximum = *std::max_element(errors.begin(), errors.end());
        // Scale before squaring. Valid FP64 references can be subnormal.
        if (metrics.maximum > 0)
        {
            double squares = 0;
            for (double error : errors)
            {
                double ratio = error / metrics.maximum;
                squares += ratio * ratio;
            }
            metrics.rmse = metrics.maximum * std::sqrt(squares / static_cast<double>(errors.size()));
        }
        // Nearest rank ceil(0.95 * n), expressed as a zero-based index.
        auto position = errors.end() - 1 - errors.size() / 20;
        std::nth_element(errors.begin(), position, errors.end());
        metrics.p95 = *position;
        metrics.maxUlp = maxUlp;
    }
};

// Compute |candidate-ref| - |baseline-ref| without subtracting two rounded,
// nearly equal absolute errors. The FP32 endpoints are exact in FP64.
static double errorChange(double baseline, double candidate, double ref)
{
    if (ref <= std::min(baseline, candidate))
        return candidate - baseline;
    if (ref >= std::max(baseline, candidate))
        return baseline - candidate;
    // Inside the interval the difference is ±(baseline + candidate - 2*ref).
    // FastTwoSum retains the low endpoint bits when the exponents differ.
    double large = baseline, small = candidate;
    if (std::abs(small) > std::abs(large))
        std::swap(large, small);
    double sum = large + small;
    double residual = small - (sum - large);
    double distance = (sum - 2 * ref) + residual;
    return candidate > baseline ? distance : -distance;
}

Analysis analyze(const TestCase& test, const Measurement& gpu)
{
    Analysis result;
    Distribution baseline, candidate;
    for (size_t i = 0; i < gpu.rows.size(); ++i)
    {
        const auto& row = gpu.rows[i];
        const double reference = test.samples[i].reference;
        const bool b = std::isfinite(row.baseline);
        const bool c = std::isfinite(row.candidate);
        result.baseline.nonfinite += !b;
        result.candidate.nonfinite += !c;
        Outcome outcome;
        double magnitude = std::numeric_limits<double>::infinity();
        if (b && c)
        {
            ++result.pairedFinite;
            const double baseError = std::abs(row.baseline - reference);
            const double candError = std::abs(row.candidate - reference);
            const auto rounded = rank(static_cast<float>(reference));
            baseline.add(baseError, row.baseline, rounded);
            candidate.add(candError, row.candidate, rounded);
            const double change = errorChange(row.baseline, row.candidate, reference);
            outcome = change < 0 ? Gain : (change > 0 ? Loss : Tie);
            magnitude = std::abs(change);
        }
        else if (b)
            outcome = Loss;
        else if (c)
            outcome = Gain;
        else
            outcome = BothInvalid;
        ++result.counts[outcome];
        std::optional<int> band;
        if (row.input != 0)
            band = 8 * static_cast<int>(std::floor(std::ilogb(row.input) / 8.0));
        ++result.byExponent[band][outcome];
        if (outcome != Tie)
            result.examples[outcome].push_back({i, magnitude});
    }
    for (auto& group : result.examples)
    {
        const auto count = std::min<size_t>(group.size(), 5);
        std::partial_sort(group.begin(), group.begin() + count, group.end(),
            [](Example a, Example b) {
                return a.magnitude == b.magnitude ? a.index < b.index : a.magnitude > b.magnitude;
            });
        group.resize(count);
    }
    baseline.finish(result.baseline);
    candidate.finish(result.candidate);
    return result;
}
}
