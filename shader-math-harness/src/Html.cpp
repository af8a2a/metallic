#include "Precision.hpp"
#include "Assets.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <map>
#include <random>
#include <string_view>

namespace precision
{
namespace fs = std::filesystem;

static std::string escape(std::string_view text)
{
    std::string out;
    for (char ch : text)
    {
        switch (ch)
        {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        default: out += ch; break;
        }
    }
    return out;
}

template<typename T>
static std::string number(T value)
{
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value < 0 ? "−∞" : "+∞";
    char buffer[64];
    auto end = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general).ptr;
    return {buffer, end};
}

static constexpr std::array labels{"收益", "回归", "持平", "双方非有限"};
static constexpr std::array styles{"gain", "loss", "tie", "invalid"};

static std::string metric(std::string_view label, double base, double cand, bool available, bool integer = false)
{
    if (!available)
        return std::format("<tr><th>{}</th><td>—</td><td>—</td><td>—</td><td>—</td></tr>", label);
    double delta = cand - base;
    std::string rate = "—";
    if (base != 0)
    {
        double percent = (delta / base) * 100;
        if (std::isfinite(percent))
            rate = percent < -99.999 && cand > 0 ? "降幅 &gt;99.999%" : std::format("{:+.5g}%", percent);
        else
            rate = "超出 FP64 范围";
    }
    auto cls = delta < 0 ? "gain" : (delta > 0 ? "loss" : "tie");
    return std::format("<tr><th>{}</th><td>{}</td><td>{}</td>"
                       "<td class=\"{}\">{}</td><td class=\"{}\">{}</td></tr>",
                       label, integer ? std::format("{:.0f}", base) : std::format("{:.8g}", base),
                       integer ? std::format("{:.0f}", cand) : std::format("{:.8g}", cand), cls,
                       integer ? std::format("{:+.0f}", delta) : std::format("{:+.8g}", delta), cls, rate);
}

static std::string exampleTables(const TestCase& test, const Measurement& gpu, const Analysis& a)
{
    std::string out;
    for (Outcome group : {Loss, Gain, BothInvalid})
    {
        if (a.examples[group].empty())
            continue;
        out += std::format("<h3 id=\"examples-{}\" class=\"{}\">{}</h3>", styles[group], styles[group], labels[group]);
        out += std::format("<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-labelledby=\"examples-{}\">"
                           "<table><thead><tr><th>样本</th><th>输入 x</th><th>参考值</th>"
                           "<th>基线输出</th><th>候选输出</th><th>绝对误差变化</th></tr></thead><tbody>",
                           styles[group]);
        for (auto [i, magnitude] : a.examples[group])
        {
            const auto& row = gpu.rows[i];
            const double ref = test.samples[i].reference;
            std::string change = "双方非有限";
            if (std::isfinite(magnitude))
                change = std::format("{:+.8g}", group == Gain ? -magnitude : magnitude);
            else if (group != BothInvalid)
                change = group == Gain ? "恢复有限值" : "新增非有限值";
            out += std::format("<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
                               "<td class=\"{}\">{}</td></tr>", i + 1, number(row.input), number(ref),
                               number(row.baseline), number(row.candidate), styles[group], change);
        }
        out += "</tbody></table></div>";
    }
    return out.empty() ? "<p>全部样本的绝对误差持平。</p>" : out;
}

static std::string render(const TestCase& test, const Measurement& gpu, const Analysis& a)
{
    const auto total = test.samples.size();
    std::string counts, track;
    for (int i = 0; i < OutcomeCount; ++i)
    {
        double percent = 100.0 * static_cast<double>(a.counts[i]) / static_cast<double>(total);
        counts += std::format("<div class=\"{}\"><b>{}</b><span>{} · {:.2f}%</span></div>",
                              styles[i], a.counts[i], labels[i], percent);
        track += std::format("<i class=\"{}\" style=\"flex-grow:{}\"></i>", styles[i], a.counts[i]);
    }
    const auto& b = a.baseline;
    const auto& c = a.candidate;
    std::string bands;
    for (const auto& [exponent, outcomes] : a.byExponent)
    {
        auto interval = exponent ? std::format("[2<sup>{}</sup>, 2<sup>{}</sup>)", *exponent, *exponent + 8) : "0";
        bands += std::format("<tr><th>{}</th><td class=\"gain\">{}</td><td class=\"loss\">{}</td>"
                             "<td>{}</td><td>{}</td></tr>", interval, outcomes[Gain], outcomes[Loss],
                             outcomes[Tie], outcomes[BothInvalid]);
    }
    bool paired = a.pairedFinite > 0;
    std::string metrics = metric("均方根误差 · RMSE", b.rmse, c.rmse, paired)
                        + metric("P95 绝对误差", b.p95, c.p95, paired)
                        + metric("最大绝对误差", b.maximum, c.maximum, paired)
                        + metric("最大 ULP 距离", b.maxUlp, c.maxUlp, paired, true)
                        + metric("非有限输出数", static_cast<double>(b.nonfinite),
                                 static_cast<double>(c.nonfinite), true, true);
    auto verdict = a.counts[Gain] && a.counts[Loss] ? "收益与回归并存" :
                   a.counts[Loss] ? "检测到精度回归" : a.counts[BothInvalid] ? "存在非有限结果" :
                   a.counts[Gain] ? "候选精度提升" : "采样精度持平";
    auto headline = paired ? std::format("在 {} 个双方有限的样本上，RMSE 从 {:.5g} 变为 {:.5g}。",
                                        a.pairedFinite, b.rmse, c.rmse)
                           : std::string("每个样本均有一侧或两侧产生非有限值。");
    if (c.nonfinite)
        headline += std::format("候选产生 {} 个非有限结果。", c.nonfinite);
    auto [lo, hi] = std::minmax_element(test.samples.begin(), test.samples.end(),
        [](const Sample& x, const Sample& y) { return x.input < y.input; });
    auto stamp = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
    std::map<std::string_view, std::string, std::less<>> fields{
        {"utc", std::format("{:%F %T} UTC", stamp)}, {"title", escape(test.title)},
        {"verdict", verdict}, {"headline", headline},
        {"total", std::to_string(total)}, {"counts", counts}, {"track", track}, {"metrics", metrics},
        {"bands", bands}, {"paired", std::to_string(a.pairedFinite)}, {"examples", exampleTables(test, gpu, a)},
        {"adapter", escape(gpu.adapter)}, {"compiler", escape(gpu.compiler)},
        {"shaderpath", escape(pathText(test.shaderPath))}, {"reference", escape(test.referenceDescription)},
        {"range", number(lo->input) + " … " + number(hi->input)}, {"source", escape(test.shader)}};
    // Scan only the template. Shader source and filenames can themselves contain braces.
    std::string html;
    std::string_view rest = reportTemplate;
    size_t start;
    while ((start = rest.find("{{")) != rest.npos)
    {
        html.append(rest.substr(0, start));
        rest.remove_prefix(start + 2);
        const auto end = rest.find("}}");
        html += fields.at(rest.substr(0, end));
        rest.remove_prefix(end + 2);
    }
    html += rest;
    return html;
}

Result<void> writeReport(const fs::path& path, const TestCase& test, const Measurement& gpu, const Analysis& a)
{
    auto html = render(test, gpu, a);
    std::error_code error;
    if (path.has_parent_path())
        fs::create_directories(path.parent_path(), error);
    if (error)
        return std::unexpected("Creating report directory: " + error.message());
    fs::path temp = path;
    temp += std::format(".{:08x}.tmp", std::random_device{}());
    std::ofstream file(temp, std::ios::binary | std::ios::noreplace);
    if (!file)
        return std::unexpected("Cannot create report: " + pathText(temp));
    file << html;
    file.close();
    if (file)
        fs::rename(temp, path, error);
    if (!file || error)
    {
        std::error_code cleanup;
        fs::remove(temp, cleanup);
        return std::unexpected("Writing report " + pathText(path) + ": " +
                               (error ? error.message() : "incomplete write"));
    }
    return {};
}
}
