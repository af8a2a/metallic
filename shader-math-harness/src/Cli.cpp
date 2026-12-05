#include "Precision.hpp"
#include "Assets.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string_view>

namespace precision
{
namespace fs = std::filesystem;

constexpr auto usage = R"(Shader Math Harness | GPU precision measurement

  MetallicShaderMathHarness demo [--output report.html] [--check]
  MetallicShaderMathHarness run <functions.slang> <samples.csv> [--output report.html] [--check]

Slang interface: float baseline(float x), float candidate(float x)
CSV header: input,reference (finite FP32 input and FP64 reference)
Default output: shader-math-harness-output/report.html
--check returns 2 for any regressed sample or non-finite candidate result.
)";

static std::string_view trim(std::string_view s)
{
    const auto start = s.find_first_not_of(" \t\r");
    if (start == s.npos)
        return {};
    return s.substr(start, s.find_last_not_of(" \t\r") - start + 1);
}

template<typename T>
static bool parseFinite(std::string_view field, T& value)
{
    field = trim(field);
    if (field.starts_with('+'))
    {
        field.remove_prefix(1);
        if (field.starts_with('-'))
            return false;
    }
    if (field.empty())
        return false;
    const char* end = field.data() + field.size();
    const auto parsed = std::from_chars(field.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(value);
}

static Result<TestCase> readCase(const fs::path& shader, const fs::path& csv)
{
    std::ifstream source(shader, std::ios::binary);
    if (!source)
        return std::unexpected("Cannot open shader: " + pathText(shader));
    std::ostringstream code;
    code << source.rdbuf();
    if (!code || source.bad() || code.view().find('\0') != std::string_view::npos)
        return std::unexpected("Expected a nonempty Slang source file: " + pathText(shader));
    TestCase test{pathText(shader.stem()), fs::absolute(shader), std::move(code).str(), pathText(csv), {}};
    std::ifstream input(csv);
    if (!input)
        return std::unexpected("Cannot open samples: " + pathText(csv));
    std::string line;
    std::getline(input, line);
    std::string_view header = trim(line);
    if (header.starts_with("\xEF\xBB\xBF"))
        header.remove_prefix(3);
    if (header != "input,reference")
        return std::unexpected("Expected CSV header input,reference in " + pathText(csv));
    size_t lineNumber = 1;
    while (std::getline(input, line))
    {
        ++lineNumber;
        std::string_view row = trim(line);
        if (row.empty())
            continue;
        auto comma = row.find(',');
        Sample sample{};
        if (comma == row.npos || !parseFinite(row.substr(0, comma), sample.input) ||
            !parseFinite(row.substr(comma + 1), sample.reference) ||
            std::abs(sample.reference) > std::numeric_limits<float>::max())
            return std::unexpected(pathText(csv) + ":" + std::to_string(lineNumber) +
                ": expected a finite FP32 input and a finite reference within the FP32 range.");
        test.samples.push_back(sample);
    }
    if (!input.eof() || input.bad())
        return std::unexpected("Failed reading " + pathText(csv));
    if (test.samples.empty())
        return std::unexpected("The CSV contains no samples.");
    return test;
}

static TestCase demo()
{
    TestCase test{"sqrt(1 + x) − 1", "SqrtDifference.slang", demoShader,
                  "FP64 · x / (sqrt(1 + x) + 1)", {{0, 0}}};
    // Include zero and 64 logarithmically spaced FP32 inputs per octave.
    for (int step = -40 * 64; step <= 8 * 64; ++step)
    {
        float x = static_cast<float>(std::exp2(step / 64.0));
        double reference = x / (std::sqrt(1.0 + static_cast<double>(x)) + 1.0);
        test.samples.push_back({x, reference});
    }
    return test;
}

static Result<int> run(const std::vector<fs::path>& args)
{
    if (args.size() == 2 && (args[1] == "--help" || args[1] == "-h"))
    {
        std::cout << usage;
        return 0;
    }
    const bool external = args.size() >= 2 && args[1] == "run";
    if (args.size() < 2 || (!external && args[1] != "demo") || (external && args.size() < 4))
        return std::unexpected(usage);
    fs::path output = "shader-math-harness-output/report.html";
    bool check = false;
    for (size_t i = external ? 4 : 2; i < args.size(); ++i)
    {
        const auto& option = args[i];
        if (option == "--check")
            check = true;
        else if (option == "--output" && i + 1 < args.size())
            output = args[++i];
        else
            return std::unexpected("Unknown or incomplete option: " + pathText(option));
    }
    if (external && fs::exists(output) &&
        (fs::equivalent(output, args[2]) || fs::equivalent(output, args[3])))
        return std::unexpected("The report path points to an input file.");
    Result<TestCase> test = external ? readCase(args[2], args[3]) : Result<TestCase>{demo()};
    if (!test)
        return std::unexpected(test.error());
    auto gpu = measure(*test);
    if (!gpu)
        return std::unexpected(gpu.error());
    auto analysis = analyze(*test, *gpu);
    auto report = writeReport(output, *test, *gpu, analysis);
    if (!report)
        return std::unexpected(report.error());
    std::cout << gpu->adapter << " | Vulkan | Slang " << gpu->compiler << '\n'
              << test->samples.size() << " samples: improved=" << analysis.counts[Gain]
              << " regressed=" << analysis.counts[Loss] << " equal=" << analysis.counts[Tie]
              << " both_nonfinite=" << analysis.counts[BothInvalid] << '\n'
              << "Report: " << pathText(fs::absolute(output)) << '\n';
    return check && (analysis.counts[Loss] || analysis.candidate.nonfinite) ? 2 : 0;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    try
    {
        auto result = precision::run({argv, argv + argc});
        if (result)
            return *result;
        std::cerr << result.error() << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
